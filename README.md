# Context-Aware Multi-Agent Driver Companion

An in-car assistant that watches for driver fatigue and talks with the driver, running entirely on the device. A camera pipeline classifies the driver's state with a trained temporal model (alert, yawning, severe drowsiness). When a drowsy episode is confirmed by a 2-of-3 agreement gate, a local LLM takes over the conversation to wake the driver up, and decides from their replies whether it was real. A voice companion keeps the driver engaged and remembers them across trips. Everything runs on the device; nothing is sent over the network.

Final year project. The design follows the Implementation chapter of the project report; [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) maps each part of it to code.

## What it does

**Driver monitoring** (MediaPipe Face Landmarker + Pose Landmarker, 15 Hz)
- 12 features per frame (eye and mouth opening, head angles, gaze, shoulder posture, detection masks), computed exactly as the model's training code did
- `driver_3s_tcn`: a temporal convolutional network over 3 s windows (ONNX Runtime, CPU), thresholded into alert / yawn / severe drowsiness
- Enrollment: the driver stands in front of the camera once, and the measured baseline is transformed to the in-car camera view
- A driver-position check: nothing is inferred while nobody is seated in driving position (standing up or sitting down no longer reads as "drowsy")
- A 2-of-3 agreement gate with episodes and cooldowns, so one episode reaches the agent once

**Wake Agent** (LLM, no scripted alarm)
- When a drowsy episode opens, the LLM speaks first: short, firm, open questions that need a real answer, suggesting a break when appropriate, with urgency rising as the episode lasts
- For severe drowsiness, the model's flag is a candidate: the LLM confirms or dismisses it from the driver's replies (latency, coherence)
- Every candidate, reply, decision and probability is logged (SQLite and JSONL) for later labelling
- The old deterministic Safety Agent is disabled; `app/safety/extension.py` is the hook for a future deterministic layer

**Voice companion**
- Silero VAD v5 and NVIDIA Parakeet TDT 0.6B v2 int8 (English) on the CPU, via sherpa-onnx
- No ASR language setting is needed; Parakeet v2 is English-only
- A LangGraph agent on a local llama.cpp model; its tone adapts to fatigue level and speech emotion
- Long-term memory of the driver's facts and preferences (LanceDB)
- Kyutai Pocket TTS on the CPU, streamed: the voice starts on the LLM's first clause while the rest is still being written

**The app window** (Slint, native; GPU renderer when one works, otherwise the CPU renderer)
- Cockpit: the companion's orb (idle is completely still; it shows what you said while it listens and thinks)
- Monitoring: the live camera with landmarks, the model's state and probabilities, its inputs, the event log
- Enrollment and alignment with the live camera and plain instructions
- Redraws only what changed; the camera is only read while a screen shows it

## Architecture

```mermaid
flowchart LR
  CAM[Camera] --> VIS[Vision process<br/>MediaPipe, enrollment,<br/>position check, TCN, 2-of-3 gate]
  MIC[Microphone] --> STT[Silero VAD + Parakeet TDT]
  VIS -- telemetry, episodes --> BUS((Event bus))
  STT -- transcript --> BUS
  BUS --> WAKE[Wake Agent]
  BUS --> COMP[Companion Agent]
  WAKE <--> LLM[[llama.cpp]]
  COMP <--> LLM
  COMP --> MEM[(LanceDB memory)]
  WAKE -- speech --> ARB[Audio arbiter] --> TTS[TTS / speaker]
  COMP -- reply --> ARB
  WAKE --> DB[(SQLite: episodes, replies, decisions)]
  BUS <--> UI[Slint window]
```

Vision runs in its own process, so speech recognition and the LLM can never slow it down. The orchestrator is a single asyncio event loop: speech recognition, text-to-speech and the database run in threads, and the LLM is a separate server. The details, including every formula and threshold, are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Area | Technology |
|---|---|
| Backend | Python 3.10+, FastAPI, WebSocket, asyncio |
| Vision | MediaPipe Tasks (Face Landmarker, Pose Landmarker), OpenCV, NumPy, ONNX Runtime (driver_3s_tcn) |
| Speech-to-text | sherpa-onnx: Silero VAD v5 + Parakeet TDT 0.6B v2 int8 (CPU) |
| Text-to-speech | Kyutai Pocket TTS (PyTorch CPU, int8), streamed through a ring buffer to PortAudio |
| LLM | llama.cpp server (OpenAI-compatible), LangGraph |
| Storage | SQLite (aiosqlite), LanceDB |
| UI | Slint 1.19 (Python binding), Skia/FemtoVG GPU or software renderer |

## Quick start

```powershell
python scripts/download_models.py --test-assets
cd backend; python -m venv .venv; .\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install --pre -r requirements-dev.txt
.\.venv\Scripts\python -m app.main
```

The app window opens on the simulator. For the live camera, voice, a local LLM and the full configuration reference, see **[COMMANDS.md](COMMANDS.md)**.

## Repository layout

```
backend/
  app/
    agents/      Wake, Companion, Memory agents, tone policy (Safety Agent kept but disabled)
    drowsiness/  TCN pipeline: features, enrollment, viewpoint transform, position check, gate
    ui/          the Slint UI: presenter (state), view (Slint adapter), renderer choice, camera frames
    system/      hardware detection, the CPU budget, load shedding and the watchdog
    api/         FastAPI routes and WebSocket (evaluation harness; the previous dashboard)
    audio/       VAD, speech-to-text, language ID, emotion, TTS, audio arbiter
    vision/      the vision process (worker.py)
    db/          SQLite schema and repository, LanceDB memory store
    llm/ memory/
  tests/         pytest suite (unit, model and end-to-end tests)
dashboard/       the previous React dashboard (DC_UI=web), kept until its removal is confirmed
docs/            architecture, reports (golden-dataset results)
config/          companion.toml (all settings)
eval/            evaluation harness, golden dataset, golden_pipeline.py
scripts/         download_models.py
models/          downloaded models (git-ignored)
```

## Testing

```powershell
cd backend; .\.venv\Scripts\python -m pytest
```

The suite has about 280 tests and runs in about 70 s. It covers:

- **Feature maths:** EAR, MAR, gaze and posture checked against hand-calculated geometry; head pose recovered from 20 random synthetic poses within 0.5°.
- **MediaPipe on real photos:** head pose against image rotation, mirroring, scale and position in the frame; gaze, posture, the profile view, VIDEO-mode timestamps and a camera source reading a video file.
- **Calibration and monitoring:** every rule (blinks vs microsleeps, yawns vs speech, head drops, mirror glances vs distraction, posture, tracking quality, the EMA, the risk levels), all seven simulator scenarios, and the ONNX TCN contract.
- **Voice:** VAD under four noise types down to 0 dB SNR, clicks, pauses, long speech, invariance to block size, and fallbacks for missing or corrupt models. Speech-to-text on four languages and any sample rate, plus the microphone listener and echo guard.
- **End to end:** the full app with the vision process, the WebSocket, SQLite, calibration storage and alerts; voice through a simulated microphone; API security (no path traversal).

## Performance

Measured on an Intel i5-13420H laptop CPU, no GPU:

| Stage | Cost |
|---|---|
| Vision (Face + Pose Landmarker and features, 640x480) | 4.5 ms per frame on average (p95 13 ms), comfortably 15 fps |
| VAD (Silero v5) | about 0.7 % of one core |
| Speech-to-text (4 threads) | about 1.3 s for a 4 s utterance (RTF 0.35) |
| Event-loop delay while transcribing | none measurable (decoding releases the GIL) |

How threads and CPUs are shared among these, and the whole app under load on 2 to 12 CPUs: [docs/threading.md](docs/threading.md).

## Limitations

- **False alarms:** on the golden test clips the drowsiness pipeline opens 15.5 false episodes per hour of alert driving (release limit 2; `docs/reports/phase1_golden.md`). The wake agent can dismiss one once the driver answers, but it speaks first.
- The TCN checkpoint is not in the repository (models are never committed); install it with `scripts/download_models.py --tcn-from <folder>`.
- If the LLM server is down, nobody speaks to a drowsy driver: by design there is no scripted fallback (see `app/safety/extension.py`).
- The golden test labels drowsiness only, so the yawn class cannot be scored on it; results are in `docs/reports/`.
- Parakeet v2 is English-only and returns punctuation/capitalisation; number and spelling formatting may differ from other ASR engines.
- Speech emotion without a model (`DC_SER_MODEL`) is a rough loudness heuristic.
- Posture monitoring needs both shoulders in the camera's view.

## Third-party models

| Model | Source | Licence |
|---|---|---|
| Parakeet TDT 0.6B v2 int8 | NVIDIA, exported by k2-fsa/sherpa-onnx | CC BY 4.0 (weights), Apache-2.0 (export) |
| Silero VAD v5 | snakers4/silero-vad, via sherpa-onnx | MIT |
| Face Landmarker, Pose Landmarker | Google MediaPipe | Apache-2.0 |
