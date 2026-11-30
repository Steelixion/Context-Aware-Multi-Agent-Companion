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
