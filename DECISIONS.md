# Decisions

Decisions taken while building the TCN pipeline, the Slint UI, streaming TTS and the CPU budget
(branch `feat/tcn-slint-pockettts`). Each entry says what was decided, why, and the evidence.
Numbers come from the golden dataset (`eval/golden`) unless stated; reports are in `docs/reports/`.

## Process

| # | Decision | Why / evidence |
|---|---|---|
| P1 | The feature branch was cut from `eval-harness`, not `main`. | `main` did not contain the golden dataset or the evaluation harness (`eval-harness` was 3 commits ahead, fast-forward). The final merge therefore also brings those 3 commits into `main`. |
| P2 | Golden evaluation on 8 test clips (8 subjects, all 5 conditions, 20 drowsy episodes, 2 clips without drowsiness) + 5 dev clips for installation estimates. | The user asked for 5-10 clips. Dev and test are kept apart: nothing is tuned on the test clips. |

## Phase 1: drowsiness pipeline and wake-up agent

| # | Decision | Why / evidence |
|---|---|---|
| 1.1 | The visual state is the TCN's thresholded output; no EMA / state machine. | User decision. |
| 1.2 | The 2-of-3 gate runs on every 5th model output (`[tcn] inference_stride = 5`), so its last 3 outputs span 1 s. | User decision ("use 5"), based on the dev gate study: at 15 Hz consecutive windows share 44 of 45 frames and 2-of-3 is nearly a no-op. Dev clips, 10 episodes: stride 1 → 10/10 detected, 22.0 false alarms/h; stride 5 → 10/10, 7.3/h (`phase1_gate_study_dev.json`). |
| 1.3 | The deterministic Safety Agent is commented out in `runtime.py`, not deleted; `app/safety/extension.py` is the extension point (`[safety_layer] enabled = false`). | User decision. Its tests are skipped with that reason (module kept, not wired). |
| 1.4 | Calibration = enrollment: the driver stands in front of the camera (45 frames), and the baseline is moved to the in-car view by rotating the driver's own 3-D landmarks to the mount angles before storing. | User decision. The mount ([-23.6, -0.2, -1.2] in the TCN's angle convention) is the chordal mean head rotation of the 5 dev drivers. On the test clips (final run), enrollment + transform: 20/20 episodes, window F1 62.5 %; without the transform: 12/20, F1 31.3 % (`phase1_golden.md`). |
| 1.5 | Driver-position check, torso-based. Staying in position needs only visible shoulders, no fast movement and shoulders not raised; the other checks gate entering only; entering needs a calmer torso (0.3 vs 0.6 shoulder widths/s); episode logic sees outputs 0.6 s late and drops those from just before leaving the position. | User request (standing / sitting down read as "drowsy"). Head drops and slumping must never stop monitoring. Seated golden drivers: 96.5-100 % in position; the 0.6 w/s limit is exceeded 0.21 % of the time by seated dev drivers. Standing up is recognised after ~0.53 s, hence the 0.6 s delay. |
| 1.6 | The wake agent uses two LLM calls per turn: a speaking call (streamed to speech) and a focused judgement call on the question and the driver's reply. | One combined call dismissed coherent replies only 3-4 of 9 times (it decided before writing, then contradicted itself). Current check, Gemma 4 E2B on llama-server, 10 golden episodes at stride 5: coherent replies dismissed 4/4, slow ones confirmed 3/3, no reply confirmed 3/3, no dismissal without a reply; 23 spoken turns, none empty (`phase1_wake_llm.json`). The first version of this check ran on another local model (through Ollama, before the instruction not to use it); its files are replaced. |
| 1.7 | A dismissal needs at least one driver reply; after a dismissal the agent stops prompting until the episode ends. | A judgement of "alert" with no reply is not evidence. Found in the golden LLM check (the agent kept prompting after a dismissal). |
| 1.8 | Every LLM request sends `thinking_budget_tokens: 0` (`[llm] request_extra`), and a reply with no text is an error, never silence. | Found while benchmarking Phase 3: on follow-up turns Gemma 4 E2B wrote hidden reasoning although llama-server ran with `--reasoning off`, used all 220 tokens on it and returned nothing. 13 of the 14 follow-up turns in the golden check were empty, so after the opening line the wake agent was silent (the separate judge calls still scored well, which hid it). Chat sends earlier replies too, so it was exposed in the same way. The failing request replayed 3 times: empty 3/3 as sent, a full reply 3/3 with the budget at 0. |
| 1.9 | While the voice detector hears the driver, the "no reply" timer waits (at most `reply_hold_max_s` = 20 s, then `reply_grace_s` = 4 s after they stop for the transcript), and a follow-up that is not audible yet is dropped when they start talking. | Seen in the live app: the 8 s timer fired 5 s into the driver's 7.4 s answer. Had that follow-up started playing, the microphone (muted while the companion speaks) would have lost the answer, and it could have been judged as no reply. With the fix, no "no reply" during the answer. The cap keeps road noise from silencing the agent. |
| 1.10 | The episode log (`episodes_jsonl`) is relative to the data directory. | It ignored `DC_DATA_DIR`, so test runs wrote into the real labelling log in `data/episodes/`. |

## Phase 2: Slint UI

| # | Decision | Why / evidence |
|---|---|---|
| 2.1 | The Python binding, in the backend's process: the Slint event loop owns the main thread, the asyncio runtime runs unchanged on a "backend" thread; they exchange plain Python values through `call_soon_threadsafe`. | Python was checked first and can do the job (M3), so no second language or IPC layer. A first design ran the backend inside Slint's asyncio loop: shutdown needed a second loop and left processes hanging ("future belongs to a different loop"); the dedicated thread shuts down cleanly in 1.8-4.2 s with no process left (`phase2_ui.md`). |
| 2.2 | The view only gets plain values: lists are `[string]` arrays (pairs as two parallel arrays), never Slint structs. | Slint struct values created on one thread panic when touched on another ("PyStruct is unsendable") — reproduced, then gone with string arrays (40 s live run and both bench runs without a panic). |
| 2.3 | A typed boundary: `Presenter` (no Slint import) turns bus messages into one frozen `ViewModel` and sends commands through a `BackendPort` protocol; `SlintView` writes only the fields that changed, at `ui.refresh_hz` (10 Hz). | State-in / events-out as asked; the presenter is unit-tested without a window; unchanged values never cause a redraw. |
| 2.4 | Renderer: probe `ui.gpu_renderers` (`winit-skia`, then `winit-femtovg`) in a subprocess, reject a run that falls back, else `ui.cpu_renderer` (`winit-software`); log it; cache it in `data/ui_renderer.json` keyed by GPUs + Slint version. `SLINT_BACKEND` set by the user wins. | Auto-detection as asked, without risking a crash in the app process. The probe takes ~4 s, so it is cached. On this laptop: `winit-skia` (RTX 4050 / Intel UHD). |
| 2.5 | The orb's animations are driven by a host clock at `ui.animation_hz` = 30 Hz instead of Slint's `animation-tick()`, and exist only while the orb is in an active state and on screen. | Measured: with `animation-tick()` the orb redrew at the display's 144 Hz: 47 % of a core on Skia, 93 % on the CPU renderer. At 30 Hz: 28 % and 25 % (`phase2_ui.md`, part A). Idle screens: 0 frames/s on every renderer. |
| 2.6 | Camera previews reach the UI through shared memory (`app/ui/frames.py`): a double buffer with a sequence number; the UI says which image it wants, and the vision process makes previews only then, every `ui.preview_every` frames, at 480×360. | No per-frame pickling through queues, no preview work while the cockpit is shown; one copy per shown frame (into Slint, which deep-copies on load). |
| 2.7 | Screens: enrollment, alignment, cockpit, monitoring, a debug overlay. No login screen (S1). The web dashboard and the HTTP API are out of the default runtime path (`DC_UI=slint`); the API stays available (`DC_HTTP_API=1`, the evaluation harness uses it), and the dashboard with `DC_UI=web`. **Not deleted**: waiting for the user's confirmation. | As asked ("do not delete it until I confirm"). |
| 2.8 | `eval/ui_bench.py` measures each renderer and screen alone (Slint's own frame counter, lazy vs. full-speed redraw) and runs the whole app on a golden clip with streamed speech, checked through Slint's MCP server. | "Test both paths", with numbers. Found and fixed with it: the orb's 144 Hz redraws (2.5); a sampler that measured the venv launcher instead of the interpreter. |
| 2.9 | Every report records the power source. | Corrected: an earlier version of this entry said the CPU was capped at 2.1 GHz on battery. The 2100 MHz that Windows reports is the nominal clock and reads the same on mains, so it showed no cap, and the field was removed from the reports. What was measured: Pocket TTS ran about 3x slower on battery (int8, 4 P-cores: real-time factor 0.74 on battery, 0.24 on mains). Phase 2's UI numbers and the first TTS run were on battery; `phase3_tts.md` is on mains. |
| 2.10 | Finding for Phase 4: by default Windows ran speech-to-text on the E-cores. Parakeet on a 7.4 s utterance: 5.1 s unpinned, 5.2 s on E-cores, 1.8 s pinned to 4 P-cores (2 threads). The full-app run measured 1.0 s and 6.4 s on two runs. | Explains the slow transcript in one `phase2_ui.md` run; Phase 4's affinity rules address it. |
| 2.11 | Each list shown by the UI has one Slint model for the life of the window, updated row by row. | Replacing a model let Slint release the old one on whichever thread next called into Slint: "PyModelBase is unsendable, but is being dropped on another thread". That model is then never freed, and the monitoring screen replaced four lists about ten times a second. Reproduced: 14 such errors replacing lists, 0 in 1,500 in-place updates. It is the likely cause of the traceback seen once in a Phase 2 CPU-renderer run. |

## Phase 3: streaming speech

| # | Decision | Why / evidence |
|---|---|---|
| 3.1 | Kyutai's own `pocket-tts` package (4.0.1, PyTorch CPU), English weights without voice cloning, voice `alba`; files pinned by revision and SHA-256, loaded from local paths. | The package streams its output (80 ms frames, cancellable). The Transformers port has no streaming. Offline verified: the engine loaded and spoke with every network call refused. |
| 3.2 | **Pocket TTS has no streaming text input** (it reads a whole prompt before generating), and none is faked. The app cuts the LLM's text into pieces as it arrives: the first at a clause boundary (3 words or more, 8 at most), later ones at sentence ends; one thread synthesizes them in order with streamed output into a ring buffer while earlier audio plays. | The only honest way to start speaking before the reply is complete. Price: a clause cut ends with falling intonation, so only the first piece is cut at a clause. |
| 3.3 | int8 (`[tts] quantize = true`). | Engine alone, 4 P-cores, mains: real-time factor 0.244 vs 0.381, first frame 0.115 vs 0.155 s. Word error rate of Parakeet on the output 1.0 % vs 0.7 % on these 19 lines (0.4 % vs 0.1 % on 58 lines in an earlier run): a handful of words, within noise. It used more RAM, not less (1002 vs 834 MB). On battery float32 was slower than real time (1.03; int8 0.74). |
| 3.4 | Prebuffer 160 ms, jitter buffer 240 ms. | 23 recorded Gemma turns replayed with real token timings (`phase3_tts.md`): time to first audio p50 0.69 s / p95 1.02 s, of which 0.60 s is waiting for the LLM's first clause. No underruns with 4 or 2 P-cores, or Windows default scheduling, at any prebuffer from 0 to 320 ms; on 1 core, 1 turn of 23 had a 0.56 s gap. 160 ms costs about 20 ms at p50 and is kept as margin for a loaded machine (Phase 4 load-tests it). |
| 3.5 | Piper and pyttsx3 are removed, with no fallback voice. If the model or the audio device is unavailable, the same path runs on timed silence, and the error is logged and shown. | User decision. Agents wait for speech to finish, so a missing voice must not make them hang. |
| 3.6 | A review before benchmarking fixed five faults the first tests missed: "speaking" stuck on after a queued turn with nothing to say (microphone stays muted); pending-piece count wrong after a cancel; the 0.6 s stalled-LLM flush taking up to 2 s; an audio device that fails or stops pulling killing or hanging the speech thread; a cut-off reply glued onto the next. | Each has a regression test (`tests/test_tts_stream.py`). |
| 3.7 | Checked in the running app (Slint UI, simulator, llama-server, real audio device with the samples zeroed). | A chat reply, a wake-up turn and replies during the episode were spoken; time to first audio 0.87-1.23 s in the last run (1.60 s for the first reply of an earlier one), no underruns; device latency 95 ms, inside the 300 ms echo tail; the UI shows the voice; clean shutdown, no errors. |

## Phase 4: CPU budget

How it works: `docs/threading.md`. Numbers: `phase4_profile.md`, `phase4_load.md`.

| # | Decision | Why / evidence |
|---|---|---|
| 4.1 | Placement is per process (main, vision, llama-server) by affinity and priority; thread counts per library from weighted shares with min/max and a cap for the LLM; four tiers (2, 4, 6-8, 12+). No real-time classes. | MediaPipe has no thread setting and speech libraries own their pools, so a process is the unit the OS can place. |
| 4.2 | Speech-to-text and the voice get at most 2 threads, the LLM at most 4. | Profile: speech-to-text 0.56 s on 2 threads, 1.6 s on 4; LLM 8 threads slower than 4. |
| 4.3 | Vision gets a whole **performance** core. | The profile alone favoured an E-core (36 ms/frame). Under full load on real video it ran at 49 ms p95 idle and 57 ms with the LLM busy (limit 66.7) and every shed step fired; on a P-core 24 / 29 ms, nothing shed, reply time unchanged (3.40 vs 3.43 s). |
| 4.4 | No core is given to vision below 3 physical cores. | 2 cores / 4 threads: half the machine went to vision; median reply 5.9-6.2 s (one run over the 6.0 s limit), 4.3-4.7 s after the change. |
| 4.5 | The app starts and supervises llama-server (budget's `-t`, `-tb`, placement, `--prio -1`, `--poll 0`); a server already listening is used as it is; `DC_LLM_AUTOSTART=0` never starts one. Affinity instead of `-C`. | The thread count has to come from the budget, so something has to launch the server with it. Affinity covers all threads and is portable. |
| 4.6 | Load shedding: previews, then the orb's rate, then background LLM work. The model's 15 Hz input, the gate and the wake agent are never degraded. A fourth step (move vision to a P-core) was removed with 4.3: it had nothing left to do. | Order by what the driver notices least. |
| 4.7 | Memory extraction is cancelled when the driver speaks or an episode starts, and waits for quiet. | llama-server has one slot: an extraction could hold up a wake-up reply for the length of a 300-token generation. |
| 4.8 | Fixed (Phase 1 bug, found by the load test): an answer to the driver is finished even if the drowsiness episode clears while it is being written. | Ending an episode cancelled the reply in progress; a question got no answer for over 60 s in 2 of 3 budget-off runs on 12 CPUs (traced in the second: the episode cleared while the reply was written). |
| 4.9 | Fixed (found by the Linux check): the CPU quota of a nested cgroup was missed; the quota now also caps prompt threads. The monitor stops first at shutdown. | `systemd-run -p CPUQuota=200%` showed no quota. At shutdown the bridge to vision closed first, so the monitor read a falling frame rate and could have restarted vision. |
| 4.10 | What the budget is for, stated plainly. | On 2 cores it matters: without it vision missed 14 fps in both runs (13.9, 13.8) and every shed step fired; with it 14.7-14.8 fps and none. On 4 cores and more, on mains power, it does **not** make replies faster (without it they were 0.1-0.4 s shorter); it adds bounded thread pools, the supervised llama-server, the watchdog and settings that follow the machine. Not measured on battery, where Windows' own placement was slow in Phases 2-3. Minimum tested and passing: 2 performance cores (simulated by affinity, so an upper bound); recommended: 4 physical cores. |

## Final golden evaluation (2026-12-01)

On the final code (gate stride 5), 8 test clips; golden files verified against their checksums, videos included.

| Check | Result |
|---|---|
| Golden pipeline, drowsy episodes detected | 19/20 (first Phase 1 run, stride 1: 17/20). 14 of the 19 were already open at onset: without the LLM an episode only ends by clearing. 5 fresh detections, delay p50 1.50 s / p95 2.74 s. |
| Release gate `event_recall_high` >= 80 % (severe-level episodes) | **pass**: 19/20, 95 % |
| Release gate `false_alarms_per_hour` <= 2 | **fail**: 15.5 /h (4 in 15.5 min of non-drowsy footage; Phase 1 run: 38.7 /h). With this much footage one false alarm is already 3.9 /h. With enrollment + transform baseline: 11.6 /h; the lowest mode, 7.7 /h, detects only 12/20. |
| Window level (3 s) | drowsy F1 57.6 %, severe F1 52.1 % (enrolled + transform: 62.5 / 56.4 %, 20/20 episodes) |
| Wake agent with Gemma, 10 golden episodes | coherent dismissed 4/4, slow confirmed 3/3, no reply confirmed 3/3, 23 spoken turns none empty (`phase1_wake_llm.json`). It can dismiss a false alarm once the driver answers; it cannot stop the first prompt. |

The release gates are in `eval/config/thresholds.yaml`, marked there as starting values to review. Not run: the
black-box harness (`eval/run_eval.py`; needs a virtual camera, hours of real time per repeat and an online judge,
and many of its cases test the Safety Agent that is disabled by decision), so its other gates are not measured
here. The merge into `main` was held because a gate fails (instruction: stop and report instead of merging).
**The owner then decided to merge anyway** (2026-12-01), with the false-alarm rate as a known limitation
of the current model; the gate itself is unchanged and still fails. Nothing was tuned on the test clips.

## Scope

| # | Decision | Why |
|---|---|---|
| S1 | No login, no driver profiles, no PIN, no sync. The existing sync manager (`app/sync`), its API endpoints, config fields and `sync_state` table were removed. | User decision ("skip it completely ... no dead code"). It also removes the only runtime network call (the sync manager probed 1.1.1.1:53 every 5 min), which the offline requirement forbids. Two unused DB columns (`users.cloud_account`, `monitoring_logs.synced`) stay, so existing databases remain valid. |
| S3 | The pre-TCN vision modules (`app/vision/monitor.py`, `calibration.py`, `temporal_model.py`, `features.py`, `landmarks.py`) and their tests were deleted; the photo-based MediaPipe tests were ported to the TCN feature code. `app/contracts.py` stays (the disabled Safety Agent's telemetry contract). | Nothing imported them after Phase 1 (the TCN pipeline replaces them by user decision); 9 of their tests were already failing. Git history keeps them. |
| S4 | Stale tests were brought up to date instead of deleted: multilingual-ASR tests (a German sample and language-ID ties no longer exist with the English-only Parakeet v2), a VAD test that cut "the first 0.6 s" of a sample which starts with 0.55 s of silence, the shutdown test that waited for partial chat text (removed in f5dbcd1), the download-manifest test. The disabled Safety Agent's tests are skipped with the reason. | The whole suite must pass before the merge; at the start of this work 29 tests failed. Now: 220 passed, 22 skipped (Safety Agent), 0 failed. |
| S2 | Target device = this laptop; hardware is detected at runtime (OS, cores/threads, P/E cores, RAM, GPUs) and logged. Lower core counts are simulated with process CPU-affinity masks for the load test. | User decision. |

## Models and tools

| # | Decision | Why |
|---|---|---|
| M1 | LLM: `gemma-4-E2B-it-Q4_0.gguf` from **unsloth/gemma-4-E2B-it-GGUF**, served by llama.cpp's own `llama-server`, CPU only. No Ollama anywhere. | The file was not on the machine (searched C: and D:). That exact file name exists in unsloth's repo (well-known GGUF publisher, not gated). Google's official repo (`google/gemma-4-E2B-it-qat-q4_0-gguf`) holds a different file, `gemma-4-E2B_q4_0-it.gguf` (QAT, 3,349,516,256 bytes), not the file named in the launch command. |
| M3 | Slint: Python binding `slint` 1.19.1b1 (beta), in the backend's process. Renderers compiled into the wheel (probed): `winit-skia`, `winit-skia-opengl`, `winit-femtovg`, `winit-skia-software`, `winit-software` (`winit-femtovg-wgpu` is not). | Python binding first, as asked: its asyncio loop (`slint.run_event_loop(coro)`, a `SelectorEventLoop` driven by Slint) runs the existing asyncio backend unchanged (sockets, executors, `call_soon_threadsafe` all work; subprocesses don't, none are used). `Image.load_from_array` takes NumPy frames. Limitations found: beta API; no window-close callback in Python; images are deep-copied on load (one copy per preview frame). |
| M2 | llama.cpp: official prebuilt **b12856** `llama-b12856-bin-win-cpu-x64.zip`. | Official CPU build for Windows x64; all flags of the launch command exist in it (`-t -c -np --port --no-mmproj --reasoning off -ngl --device none`), plus `-tb`, `-C` (CPU mask), `--prio` used by the CPU budget. |

## Downloads

| Item | Source | Exact size (bytes) | SHA-256 | Where |
|---|---|---:|---|---|
| llama.cpp b12856 CPU x64 | https://github.com/ggml-org/llama.cpp/releases/download/b12856/llama-b12856-bin-win-cpu-x64.zip | 25,421,035 | `82e238c1170fb6778950abea3b7c7e4813de17e19d9e86a079272060e621af37` (matches GitHub's digest) | `llama.cpp/b12856/` |
| Gemma 4 E2B it Q4_0 | https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf | 3,041,378,400 | `31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132` (Hugging Face LFS hash) | `models/llm/` |
| slint-viewer 1.19.1 (Windows x64; `--check` / `--screenshot` for .slint files) | https://github.com/slint-ui/slint/releases/download/v1.19.1/slint-viewer-windows-x86_64.zip | 16,553,968 | `3963bb1346c4717c5f77b2b23179691428534f281ccb0eae1446c7fdcd6f44ac` (matches GitHub's digest) | `tools/slint-viewer-1.19.1/` |
| psutil 7.2.2 (pip) | https://pypi.org/project/psutil/7.2.2/ — `psutil-7.2.2-cp37-abi3-win_amd64.whl` | 137,737 | `eb7e81434c8d223ec4a219b5fc1c47d0417b12be7ea866e24fb5ad6e84b3d988` | backend venv |
| slint 1.19.1b1 (pip, pre-release) | https://pypi.org/project/slint/1.19.1b1/ — `slint-1.19.1b1-cp311-abi3-win_amd64.whl` | 13,258,666 | `d302bd4ea6171a7338875d1e3f4f8421ac0f2362d1ecb37a94e8fd3fc6e8dafb` | backend venv |
| slint-dev 1.19.1b1 (pip, dev only: MCP server for UI checks) | https://pypi.org/project/slint-dev/1.19.1b1/ — `slint_dev-1.19.1b1-cp311-abi3-win_amd64.whl` | 13,505,670 | `206be8397f82a046cfe7891777bcb2be2ec1e4761cdf05e6584de8d9d2235efb` | backend venv |
| torch 2.15.0+cpu (pip, CPU index) | https://download.pytorch.org/whl/cpu — `torch-2.15.0+cpu-cp314-cp314-win_amd64.whl` | 128,631,133 | `8c145170f1ad54edd1ef1da3c872a4a8ada202e24894893df4ed2fc75a8322af` | backend venv |
| pocket-tts 4.0.1 (pip; its dependencies also from PyPI) | https://pypi.org/project/pocket-tts/4.0.1/ — `pocket_tts-4.0.1-py3-none-any.whl` | 100,708 | `a6baf5fd9195399a632d7ef1cb75d4ee772b8d3534c85b90164b39c687a69961` | backend venv |
| Pocket TTS English weights | https://huggingface.co/kyutai/pocket-tts-without-voice-cloning, `languages/english/model.safetensors` @ `a7056f50` | 219,029,196 | `4c56cbd171c63e8a26ea61f5d48b8a0cd8f3c51f4652c0ab9a19bfcced8c931d` | `models/tts/pocket-tts/` |
| Pocket TTS tokenizer | same repository, `languages/english/tokenizer.json` @ `00eac05e` | 245,020 | `f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687` | `models/tts/pocket-tts/` |
| Pocket TTS voice "alba" | same repository, `languages/english/embeddings/alba.safetensors` @ `a7056f50` | 6,244,152 | `5850f417028fb2bf6de31e5e395e56ee7a21ac0e52ef31aebd4a6a2847d72e9c` | `models/tts/pocket-tts/` |
| psutil 7.2.2 for Linux (only for the WSL check; unpacked in the session's temp folder, not installed) | https://pypi.org/project/psutil/7.2.2/ — `psutil-7.2.2-cp36-abi3-manylinux2010_x86_64.manylinux_2_12_x86_64.manylinux_2_28_x86_64.whl` | 155,560 | `076a2d2f923fd4821644f5ba89f059523da90dc9014e85f8e45a5774ca5bc6f9` | temp folder |
