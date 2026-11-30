# Architecture

This document describes how the system is built. For setup see [COMMANDS.md](../COMMANDS.md); for an overview see the [README](../README.md).

## 1. Processes and data flow

```mermaid
flowchart LR
  subgraph V["Vision process (own CPU budget)"]
    CAM[Camera / video file / simulator] --> LM[MediaPipe Face + Pose Landmarker<br/>training settings, 15 Hz]
    LM --> FE[Raw features<br/>EAR, MAR, head angles, gaze, posture]
    FE --> ENR[Enrollment<br/>standing, facing the camera<br/>+ viewpoint transform]
    FE --> POS[Driver-position check]
    POS --> WIN[12-feature frames<br/>45-frame window]
    ENR -- baseline --> WIN
    WIN --> TCN[driver_3s_tcn<br/>ONNX, softmax, thresholds]
    TCN --> GATE[2-of-3 gate<br/>episodes, cooldown]
  end

  subgraph A["Audio (threads in the orchestrator)"]
    MIC[Mic 16 kHz] --> VAD[Silero VAD v5] --> ASR[Parakeet TDT 0.6B v2 int8] --> BUS
    ARB[Audio arbiter] --> TTS[Pocket TTS, streamed<br/>chunker, ring buffer] --> SPK[Speaker]
  end

  subgraph O["Orchestrator (asyncio)"]
    BUS[(Event bus)]
    EXT[Safety extension point<br/>disabled]
    WAKE[Wake Agent<br/>LLM wakes the driver]
    COMP[Companion Agent<br/>LangGraph]
    MEM[Memory Agent]
    API[FastAPI + WebSocket<br/>optional: DC_HTTP_API]
  end

  LLM[[llama.cpp server<br/>separate process]]
  SQL[(SQLite)]
  VEC[(LanceDB)]
  UI[Slint window<br/>main thread]

  GATE -- episode events --> EXT --> BUS
  TCN -- telemetry --> BUS
  ENR -- baseline --> SQL
  BUS --> WAKE & COMP & API & UI
  TCN -- camera frames<br/>shared memory --> UI
  WAKE <--> LLM
  COMP <--> LLM
  WAKE & COMP -- speech --> ARB
  WAKE -- episodes, replies, decisions --> SQL
  COMP --> MEM --> VEC
```

| Component | Where it runs | Code |
|---|---|---|
| Vision pipeline | separate OS process (`multiprocessing`, spawn) | `app/vision/worker.py`, `app/drowsiness/` |
| Speech-to-text, VAD | background thread | `app/audio/stt.py`, `vad.py` |
| Text-to-speech, playback | one synthesis thread + the PortAudio callback, behind the audio arbiter | `app/audio/tts.py`, `arbiter.py` |
| Agents, API, bus | asyncio event loop on the "backend" thread | `app/agents/`, `app/api/`, `app/bus.py` |
| UI | main thread (Slint event loop) | `app/ui/`, `app/main.py` |
| LLM | llama.cpp server (OpenAI-compatible HTTP) | `app/llm/client.py` |
| Settings | `config/companion.toml` (override: `DC_CONFIG`) | `app/settings.py` |

**The LLM is the only responder to drowsiness.** There is no scripted alarm, no deterministic escalation and nothing that preempts or bypasses the LLM. The deterministic Safety Agent (`app/agents/safety.py`) is kept in the tree but disabled in `app/runtime.py`. `app/safety/extension.py` is the one marked extension point for a future deterministic layer: an interface plus `[safety_layer] enabled = false`. The runtime already passes every drowsiness event through it.

## 2. Non-blocking guarantees

| Risk | Mitigation |
|---|---|
| LLM or speech work starves vision | Vision is its own process, on its own core where there are enough, above the LLM in priority ([threading.md](threading.md)). |
| A process dies or stalls | A watchdog restarts vision; the app supervises the llama-server it starts. |
| Blocking work in the event loop | ASR, TTS, embeddings, LanceDB and the episode JSONL log run in threads/executors. |
| Telemetry flooding | Bounded queues drop the oldest item; only the latest frame matters. |
| One drowsy episode spamming the agent | The 2-of-3 gate feeds an episode tracker: one start event per episode, escalation and 2 s updates inside it, a cooldown after it ends. |
| The companion hearing itself | Audio captured while the companion speaks (and 0.3 s after) is discarded; the decision is made in the audio callback, at capture time. |

## 2a. The UI (`app/ui/`)

The window is a Slint UI driven from Python (the `slint` package, 1.19). The Python binding was
checked first and does everything needed (window, renderers, timers, images from NumPy, globals and
callbacks, the MCP server for automated checks), so the app stayed in one language and process.

| Piece | Role |
|---|---|
| `presenter.py` | All UI state and logic, no Slint import. In: bus messages (`handle(topic, msg)`). Out: one frozen `ViewModel` and the `BackendPort` commands (start/cancel enrollment, stop talking, forget me). Unit-tested without a window. |
| `view.py` | The only module that imports slint. Copies changed `ViewModel` fields into the `UiState` global at `ui.refresh_hz` (unchanged values are never written, so nothing redraws for them) and forwards `UiActions` callbacks. |
| `frames.py` | Camera previews from the vision process through shared memory: a double buffer with a sequence number; the UI says which image it wants (none / raw / annotated), so the vision process does no preview work while the cockpit is shown. |
| `renderer.py` | Picks the renderer: probes the GPU candidates (`ui.gpu_renderers`) in a subprocess, falls back to `ui.cpu_renderer`, logs and caches the choice. |
| `slint/*.slint` | Theme, widgets, the orb, the four screens. Screens that are not shown do not exist. |

Threads: the Slint event loop owns the main thread; the asyncio runtime runs on a "backend" thread.
They only exchange plain Python values through `call_soon_threadsafe` in both directions (Slint
values cannot cross threads). Closing the window stops the runtime on its own loop.

Cost rules: idle screens draw nothing (0 fps measured); the orb's animations exist only while it is
in an active state and move with a host clock ticked at `ui.animation_hz` (30 Hz), not at the
display's refresh rate; the camera timer runs only on screens that show the camera and makes one
copy per frame into Slint. Measurements: `docs/reports/phase2_ui.md`.

## 3. Drowsiness pipeline (`app/drowsiness/`)

One 15 Hz frame at a time; the same `DrowsinessPipeline` class runs in the vision process and in the golden-dataset evaluation (`eval/golden_pipeline.py`), so what is measured is what runs.

**Landmarks** (`landmarks.py`). MediaPipe Face Landmarker and Pose Landmarker with the TCN training code's settings (FYP-Training `run_live_3s.py`): VIDEO mode, confidences 0.25 (face) and 0.3 (pose), the facial transformation matrix on, both models on every frame. Frames are centre-cropped to 4:3 and resized to 640×480 (the training videos' size), because the features are computed on normalized coordinates and so depend on the aspect ratio. Video files are read like the training code did: every round(fps/15)-th frame, timestamp = frame index × 1000 / fps.

**Features** (`features.py`). These are ported operation by operation from `build_3s_dataset.py` and `run_live_3s.py`. `tests/test_drowsiness_features.py` compares them with verbatim copies of the training functions. Raw per frame: EAR, MAR, three head angles from the transformation matrix, iris gaze h/v, and shoulder tilt, lean and head height. Two quirks of the training code are kept on purpose, because the model learned them:
- The angle names don't match the anatomy. The rotation is decomposed as Rz·Ry·Rx, so "pitch" is the left/right head turn, "yaw" is the in-plane tilt and "roll" is the nod. This was checked by rotating a photo: a 15° in-plane rotation moves "yaw" by about 15°.
- "tilt" is atan2 from MediaPipe's left shoulder to its right one. For a driver facing the camera that reads about ±180°, not 0° (hence norm_std ≈ 168).

**12-feature frame** (`window.py`): ear_norm = EAR / EAR_base (base clipped to [0.18, 0.42]); every other value minus its baseline; face_mask and pose_mask 1/0. When a detection is lost, the last valid values are held and the mask is 0.

**Calibration = enrollment** (`enrollment.py`, `viewpoint.py`). The driver is asked to stand in front of the camera and the system captures 45 usable frames:
- Each frame must have the face fully in view, the head within 15° of facing the camera (turn) and within 25° of level (nod), and no blink.
- The face baseline is the median of those frames. The pose baseline is the median of the shoulder frames seen meanwhile. This mirrors `run_live_3s.py:181-191`.

Before the baseline is stored, it is moved into the in-car view by the **viewpoint transform**, because in the car the camera sees the seated driver from the side (the NTHU-DDD setup the model was trained on):
- The driver's own 3-D face landmarks are rotated by dR = R_mount · R̄_enrollᵀ.
- They are projected back orthographically, and EAR, MAR and gaze are recomputed with the training formulas.
- The head angles come out as the mount angles.
- The shoulders are rotated by the body's mount rotation.

The mount angles in `[calibration.viewpoint]` were estimated from the golden dev clips (`eval/golden_pipeline.py --estimate`, report in `docs/reports/`). Missing parts fall back to the configured face/pose fallbacks (`build_3s_dataset.py:226-227`), and the stored baseline records which parts are enrolled and which are fallbacks. Baselines are stored per driver (SQLite `calibration_profiles`, newest active) and re-enrollment is one command (`/api/calibrate`).

**Driver-position check** (`readiness.py`). Nothing is inferred and nothing reaches the agent until a driver is seated in front of the camera in driving position: shoulders visible, not moving fast, not raised as when standing, plus (to enter only) a sane distance, shoulder tilt, head height and the whole face in view, all held for 2 s. Standing up or getting out (fast torso movement) leaves the position after 0.25 s. Anything else must persist for 1 s. Head drops, slumping and a lost face never leave the position: those are drowsiness. Leaving the position clears the window and the gate, so frames from standing up or sitting down never reach the model.

**TCN** (`tcn.py`). `driver_3s_tcn.onnx` with input `seq` [1, 45, 12] and output `logits` [1, 3]. Classes, feature order, normalization and thresholds are read only from the meta file, which is validated on load. Normalization: x = (seq − mean) / std, then the face features are multiplied by face_mask and the pose features by pose_mask (`train_3s_tcn.py:71-78`). Probabilities come from a softmax. Thresholded class: yawn if p_yawn ≥ t_yawn, severe_drowsy if p_drowsy ≥ t_drowsy (which overrides yawn), otherwise alert. A window whose face_mask mean is below 0.30 is never run (training excluded such windows) and is reported as "no reliable data", never as alert. The visual state is the TCN's thresholded output, with no smoothing.

**2-of-3 gate and episodes** (`gate.py`):

| Element | Rule |
|---|---|
| Gate | last 3 model outputs; ≥ 2 equal to a non-alert class → that class is agreed (window, agreement and classes configurable); a no-data output occupies a slot and never agrees |
| Episode start | first agreement while idle, unless that class is cooling down → one `episode_started` event (class, probabilities, position, calibration state, timestamp) |
| Inside an episode | a more severe agreement → `episode_escalated` (same episode); every 2 s → `episode_update` with the output mix and mean probabilities since the last update |
| Episode end | 10 s of observed time without agreement (no-data time does not count), or the LLM dismisses the candidate |
| Cooldown | after an episode ends, no new episode of its peak class or a milder one for 60 s (yawn) / 20 s (severe); after a dismissal 120 s / 45 s; a more severe class is never blocked |

**Wake Agent** (`app/agents/wake.py`). While an episode is open, it owns the conversation and every driver utterance is routed to it:
- **One turn = one LLM call** constrained to `{"assessment": "confirmed|dismissed|unsure", "say": "..."}`. The "say" text is spoken sentence by sentence while it streams, louder than normal chat.
- **When it speaks:** when an episode starts or escalates, after every driver reply (with the reply latency), and after 8 s without a reply.
- **Tone:** the system prompt escalates urgency with severity, unanswered prompts and episode age. It asks open questions, suggests pulling over when appropriate, and treats the severe_drowsy flag as a candidate.
- **Decisions:** "dismissed" ends the episode (a dismissal is accepted only after the driver has replied), "confirmed" is recorded. If the LLM is down, nothing is spoken (no scripted fallback) and an `agent_error` is published.
- **Logging:** every candidate, model update, line spoken, driver reply, assessment and end goes to SQLite (`drowsiness_episodes`, `episode_log`) and to `data/episodes/<date>.jsonl` for later labelling.

The pre-TCN modules (`app/vision/monitor.py`, `calibration.py`, `temporal_model.py`, `features.py`, `landmarks.py`) are no longer used by the vision process. They stay in the tree, with their tests, until their removal is approved.

## 4. Telemetry contract (vision → orchestrator, one message per frame)

```json
{
  "ts": 1764000000.12, "source": "camera", "note": "",
  "face_detected": true, "pose_detected": true,
  "position": {"state": "in_position", "reasons": []},
  "state": "alert", "probs": {"alert": 0.91, "yawn": 0.05, "severe_drowsy": 0.04}, "agreed": null,
  "face_coverage": 1.0,
  "features": {"ear_norm": 1.02, "mar_rel": 0.01, "pitch": 1.2, "...": "the 12 TCN inputs"},
  "raw": {"ear": 0.29, "mar": 0.12, "pitch": -14.1, "yaw": 9.8, "roll": 1.1, "gaze_h": 0.01, "gaze_v": -0.02},
  "episode": null,
  "calibration": {"state": "calibrated", "progress": 1.0, "face": "enrolled", "pose": "enrolled"},
  "drowsiness_level": "ALERT", "risk": 0.04, "quality": 1.0, "head_pose": {}, "gaze": {}, "posture": {}
}
```

`state` is `alert` / `yawn` / `severe_drowsy` (the TCN's thresholded output), `no_reliable_data`, `warming_up`, or a position state (`no_driver`, `not_in_position`, `settling`). The last line holds the legacy fields the current web dashboard reads; `drowsiness_level` is derived from the open episode (none → ALERT, yawn → MILD, severe → HIGH). Episode events travel separately as `{"type": "drowsiness", "event": {...}}`.

## 5. Voice pipeline

1. **Capture.** 16 kHz mono, 50 ms blocks. Each block carries a "muted" flag set in the callback while the companion speaks. With `DC_MIC_SOURCE=stream` the audio comes from the `/ws/audio` WebSocket instead of a device (16 kHz int16 PCM, sent in real time); it is re-blocked to 50 ms and gets the same flag on arrival, so VAD, ASR and the echo guard are unchanged.
2. **VAD.** Silero VAD v5 through sherpa-onnx (CPU, about 0.7 % of one core). Utterances end after 0.8 s of silence, so shorter pauses stay inside one utterance. Sounds under 0.25 s are ignored, and speech longer than 20 s is split. Each segment is re-cut with 0.4 s / 0.3 s of context, which measurably lowers the ASR error rate. If the model is missing, an energy VAD takes over; it only works in a quiet room.
3. **ASR.** NVIDIA Parakeet TDT 0.6B v2 int8 through sherpa-onnx, CPU only, 2 threads (configurable to 4 when the LLM is idle). It is English-only and returns punctuation and capitalisation.
4. **Language.** No language code is passed to the recognizer; the published speech event is labelled `en` for downstream compatibility.

VAD choice, measured on speech mixed into synthetic cabin, pink and white noise from 20 dB down to 0 dB SNR:

| VAD | False triggers on pure noise | Utterances found in cabin noise | CER at white noise, 0 dB SNR |
|---|---|---|---|
| energy threshold | 19 | 0 / 16 | — |
| Silero v4 | 1 | 16 / 16 | 0.58 |
| **Silero v5** | **0** | **16 / 16** | **0.20** |
| TEN-VAD | 2 | 16 / 16 | 0.93 |

## 5a. Speech output (`app/audio/tts.py`)

The agents stream the LLM's reply into the audio arbiter token by token (`push_text`), then `flush`;
a barge-in or "stop talking" calls `cancel`. Underneath is Kyutai Pocket TTS on the CPU.

**Pocket TTS has no streaming input**: the text conditions the model as a prefix, so it reads a
whole prompt before generating (its output is streamed, in 80 ms frames). Streaming input is built
around it, and nothing is faked:

1. **Chunker.** The first piece of a reply is cut at its first clause boundary once it has 3 words
   (or after 8 words), so the voice starts early; later pieces end at sentences (at a clause only past
   14 words, hard cut at 28). Only complete words are cut (a boundary counts once whitespace follows
   it); decimals and common abbreviations are not boundaries; a stalled LLM (0.6 s) gets its complete
   words spoken. Each piece is a separate Pocket prompt from the same voice state, which is how Pocket
   itself handles long text. Price: a clause cut ends with falling intonation (Pocket turns a trailing
   comma into a period), so only the first piece is cut at a clause.
2. **Synthesis thread.** Synthesizes the pieces in order with streamed output into a preallocated
   ring buffer (`ring_s`), and starts the next piece as soon as the previous one is generated, so
   synthesis runs ahead of playback; a full ring blocks it (backpressure).
3. **Playout.** The PortAudio callback (20 ms blocks) copies from the ring: a prebuffer before the
   first sample of a turn, a jitter buffer after an underrun. The output stream is opened when a turn
   starts and closed after 2 s of silence, so an idle app runs no audio callback. `cancel` stops the
   synthesis between two frames and clears the ring: silence from the next block.

Per turn it reports time to first audio (from the first text pushed), real-time factor, underruns
(synthesis behind playback) and starvation (playback waiting for the LLM's text) on the `tts` topic.
If the model cannot load, the same path runs on timed silence, so nothing waits forever for speech
that never comes; the error is logged and shown in the UI. Measurements: `docs/reports/phase3_tts.md`.

Two rules protect the conversation. **No silent replies:** every LLM request switches reasoning off
(`[llm] request_extra`, `thinking_budget_tokens = 0`; without it Gemma 4 E2B spends follow-up turns on
hidden reasoning), and a reply with no text is an error. **The driver is not talked over:** while the
voice detector hears them, the wake agent's "no reply" timer waits (bounded), and a follow-up that is not
audible yet is dropped.

## 6. Data stores

- **SQLite** (WAL), schema in `app/db/schema.sql`: `users`, `monitoring_records` (one per session), `monitoring_logs`, `calibration_profiles` (enrolled baselines, last 10 per driver), `drowsiness_episodes` and `episode_log` (candidates, replies, LLM decisions, probabilities).
- **Episode log**: `data/episodes/<date>.jsonl`, the same episode records as JSON lines, for labelling and retraining.
- **LanceDB**: `memories` (`context_text`, 384-d `embedding`, `category`, `topic`, `user_id`).

## 7. Directory structure

```
backend/app/
  main.py, config.py, runtime.py, bus.py, contracts.py, state.py
  api/server.py                FastAPI routes + WebSocket (DC_HTTP_API; the previous dashboard with DC_UI=web)
  ui/                          presenter.py, view.py, frames.py, renderer.py, slint/ (the window)
  system/                      hardware.py (CPUs, cgroups, RAM, GPUs, clock), budget.py (threads, CPUs, load steps), monitor.py (metrics, watchdog)
  settings.py                  loads config/companion.toml
  agents/                      wake.py, companion.py, memory.py, tone_policy.py, safety.py (disabled)
  drowsiness/                  features, landmarks, enrollment, viewpoint, readiness, window, tcn, gate, pipeline
  safety/extension.py          extension point for a deterministic safety layer (off)
  audio/                       stt.py, vad.py, language.py, emotion.py, tts.py, arbiter.py
  vision/worker.py             the vision process
  db/                          schema.sql, relational.py, vector_store.py
  llm/client.py, server.py     the OpenAI-style client; the supervised llama-server
  memory/embeddings.py
backend/tests/                 pytest suite
config/companion.toml          all settings (thresholds come from the model's meta file)
eval/golden_pipeline.py        golden-dataset evaluation of the drowsiness pipeline (one command)
eval/ui_bench.py               UI cost per renderer and screen, and the whole app driven through Slint's MCP server
eval/tts_bench.py              Pocket TTS speed and intelligibility; recorded LLM turns streamed through StreamingTTS
eval/profile_components.py     each heavy component alone, by core type and thread count
eval/load_test.py              the whole app under load on fewer CPUs
eval/linux_budget_check.py     detection and placement on Linux
dashboard/src/                 the previous React dashboard (DC_UI=web), kept until its removal is confirmed
scripts/download_models.py     fetches and verifies all model files into models/
```
