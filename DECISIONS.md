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
| 1.4 | Calibration = enrollment: the driver stands in front of the camera (45 frames), and the baseline is moved to the in-car view by rotating the driver's own 3-D landmarks to the mount angles before storing. | User decision. The mount ([-23.6, -0.2, -1.2] in the TCN's angle convention) is the chordal mean head rotation of the 5 dev drivers. On the test clips, enrollment + transform: 18/20 episodes, window F1 62.4 %; without the transform: 11/20, F1 31.3 % (`phase1_golden.md`). |
| 1.5 | Driver-position check, torso-based. Staying in position needs only visible shoulders, no fast movement and shoulders not raised; the other checks gate entering only; entering needs a calmer torso (0.3 vs 0.6 shoulder widths/s); episode logic sees outputs 0.6 s late and drops those from just before leaving the position. | User request (standing / sitting down read as "drowsy"). Head drops and slumping must never stop monitoring. Seated golden drivers: 96.5-100 % in position; the 0.6 w/s limit is exceeded 0.21 % of the time by seated dev drivers. Standing up is recognised after ~0.53 s, hence the 0.6 s delay. |
| 1.6 | The wake agent uses two LLM calls per turn: a speaking call (streamed to speech) and a focused judgement call on the question and the driver's reply. | One combined call dismissed coherent replies only 3-4 of 9 times (it decided before writing, then contradicted itself); the focused judge got coherent / slow / missing replies right 9/9 each on scripted golden episodes. |
| 1.7 | A dismissal needs at least one driver reply; after a dismissal the agent stops prompting until the episode ends. | A judgement of "alert" with no reply is not evidence. Found in the golden LLM check (the agent kept prompting after a dismissal). |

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
| 2.9 | Hardware detection records the power source: this laptop was **on battery (CPU capped at 2.1 GHz)** for every measurement in Phases 2-4. | The cap roughly halves CPU speed against AC (turbo up to 4.6 GHz), so every report states the power state; the reports re-run with one command on AC. |
| 2.10 | Finding for Phase 4: by default Windows ran speech-to-text on the E-cores. Parakeet on a 7.4 s utterance: 5.1 s unpinned, 5.2 s on E-cores, 1.8 s pinned to 4 P-cores (2 threads). The full-app run measured 1.0 s and 6.4 s on two runs. | Explains the slow transcript in one `phase2_ui.md` run; Phase 4's affinity rules address it. |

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
