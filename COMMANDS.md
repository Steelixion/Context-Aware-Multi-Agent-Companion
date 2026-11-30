# Commands

How to set up, run and test the project. Commands are for Windows PowerShell; macOS/Linux equivalents are at the end.

## 1. Prerequisites

- Python 3.10 or newer (tested on 3.14)
- Node.js 18 or newer: only for the previous web dashboard (`DC_UI=web`), which is kept until it is removed
- Git
- Optional: a [llama.cpp](https://github.com/ggml-org/llama.cpp) build and a GGUF model for the companion's replies
- Optional: a webcam and a microphone (the simulator works without either)
- Optional: [DVC](https://dvc.org) with Google Drive support, to pull or share the dataset (section 8)

## 2. One-time setup

From the repository root:

```powershell
python scripts/download_models.py --test-assets
```

This downloads about 700 MB (~900 MB on disk) into `models/` (git-ignored). Every download is checked against a pinned SHA-256; run it again to resume or repair. `--test-assets` adds the three sample photos the vision tests use.

| Folder | Contents |
|---|---|
| `models/stt/` | Parakeet TDT 0.6B v2 int8 (speech-to-text, English) |
| `models/vad/` | Silero VAD v5 |
| `models/vision/` | MediaPipe Face Landmarker and Pose Landmarker (lite) |
| `models/tts/pocket-tts/` | Kyutai Pocket TTS, English: weights, tokenizer, the `alba` voice (public weights, pinned revisions) |
| `models/test-assets/` | sample photos for the tests |
| `models/tcn/` | the drowsiness TCN (`driver_3s_tcn.onnx` + `.json`); no public download, install it from a local copy (below) |

The TCN comes from the training project (FYP-Training, `artifacts_3s/`). Install it with its pinned checksum:

```powershell
python scripts/download_models.py --tcn-from C:\path\to\artifacts_3s
```

Backend:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install --pre -r requirements-dev.txt
cd ..
```

The first `pip install` gets PyTorch's CPU-only build (for the text-to-speech; about 130 MB instead of
the CUDA build's gigabytes). `--pre` is needed because the Slint Python package is a pre-release.
Use `requirements.txt` instead of `requirements-dev.txt` if you don't need the tests.

The UI is a native Slint window (the `slint` Python package, in the requirements); no browser or
Node.js is needed. The previous web dashboard is optional and only used with `DC_UI=web`:

```powershell
cd dashboard
npm install
npm run build
cd ..
```

## 3. Run

All run commands start in `backend/`. Settings are environment variables (section 6). Set them in the same PowerShell window before starting.

**Simulator** (no camera or microphone needed):

```powershell
.\.venv\Scripts\python -m app.main
```

The app window opens. Close it to stop the app (every process shuts down with it).

The window has four screens: **enrollment** (first start, or Settings → Recalibrate), **alignment**
(the live camera while you sit down; it hands over to the cockpit once you are in driving position),
the **cockpit** (the orb; it shows what you said while it listens and thinks) and **monitoring** (the
pulse button: live camera with landmarks, the model's state and inputs, the event log). The chart
button on the monitoring screen shows a debug overlay.

The renderer is chosen at start-up: the first GPU renderer that works (Skia on Direct3D/Vulkan, then
FemtoVG on OpenGL), otherwise Slint's CPU renderer. The choice is logged (`[ui] renderer ...`) and cached
in `data/ui_renderer.json` until the GPUs or the Slint version change. `[ui]` in `config/companion.toml`
sets the candidates; `$env:SLINT_BACKEND = "winit-software"` forces one.

**Live camera:**

```powershell
$env:DC_VISION_MODE = "camera"
.\.venv\Scripts\python -m app.main
```

**Enrollment (once per driver).** The app opens on the enrollment screen until a driver is enrolled (later: Settings → **Recalibrate**). Stand in front of the camera facing it, with your shoulders in view, and hold still for a few seconds. The app captures 45 frames, transforms the measurements to the in-car camera view and stores them as your baseline. Until then it uses the fallback baseline and says so (`calibration.face = "fallback"`). Nothing is inferred until you sit in driving position and hold still for 2 s.

**Live camera and voice:**

```powershell
$env:DC_VISION_MODE = "camera"
$env:DC_ENABLE_MIC = "1"
.\.venv\Scripts\python -m app.main
```

**A video file instead of the webcam** (demos, recorded drives):

```powershell
$env:DC_VISION_MODE = "camera"
$env:DC_VIDEO_FILE = "C:\path\to\drive.mp4"
.\.venv\Scripts\python -m app.main
```

**Local LLM:** nothing to start. The app launches llama.cpp's `llama-server` (official CPU build,
Gemma 4 E2B; `DECISIONS.md`, Downloads) with the CPU budget's threads and CPUs, restarts it if it
dies, and stops it when the app closes. Its log is `data/llama_server.log`; Settings shows
"LLM: online" once the model has loaded. The command, paths and flags are `[llm.server]` in
`config/companion.toml`.

If a server is already listening at `DC_LLM_URL`, the app uses that one instead. To run it yourself,
from the repository root (`-t 4` suits this laptop):

```powershell
.\llama.cpp\b12856\llama-server.exe -m models\llm\gemma-4-E2B-it-Q4_0.gguf -t 4 -c 4096 -np 1 --port 8080 --no-mmproj --reasoning off -ngl 0 --device none
```

**CPU budget** (`docs/threading.md`): on by default. Switch it off, or watch it on the monitoring
screen (chart button) or in a JSON-lines file:

```powershell
$env:DC_BUDGET = "0"
```

```powershell
$env:DC_METRICS_LOG = "metrics.jsonl"
```

**Headless** (no window: load tests, servers), with the HTTP/WebSocket API the evaluation harness uses:

```powershell
$env:DC_UI = "none"
$env:DC_HTTP_API = "1"
.\.venv\Scripts\python -m app.main
```

`DC_HTTP_API=1` also works next to the window. **The previous web dashboard** (kept until its removal
is confirmed): `$env:DC_UI = "web"`, then open http://127.0.0.1:8000 (`npm run dev` in `dashboard/`
for hot reload on http://localhost:5173).

**Clear the settings** in the current window:

```powershell
Remove-Item Env:DC_* -ErrorAction SilentlyContinue
```

## 4. Tools

Transcribe audio files (any sample rate), or the live microphone, without the full app:

```powershell
.\.venv\Scripts\python -m app.audio.stt ..\models\stt\sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8\test_wavs\0.wav
```

```powershell
.\.venv\Scripts\python -m app.audio.stt --mic
```

Start a new enrollment while the app runs with `DC_HTTP_API=1` (same as Settings → Recalibrate):

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/calibrate
```

Check that the Slint files compile (`slint-viewer`, unpacked in `tools/`), and measure the UI on every
renderer (writes `docs/reports/phase2_ui.md`):

```powershell
..\tools\slint-viewer-1.19.1\slint-viewer.exe --check app\ui\slint\
```

```powershell
.\.venv\Scripts\python ..\eval\ui_bench.py
```

Measure the text-to-speech (writes `docs/reports/phase3_tts.md`; about 25 minutes): the engine's speed
and intelligibility, and the recorded Wake Agent turns streamed through it at 1, 2 and 4 cores:

```powershell
.\.venv\Scripts\python ..\eval\tts_bench.py
```

Measure each component alone (about 20 minutes), then the whole app on 2-12 CPUs with GPU and CPU
drawing (about 50 minutes). Close other heavy programs and keep the laptop plugged in:

```powershell
.\.venv\Scripts\python ..\eval\profile_components.py
```

```powershell
.\.venv\Scripts\python ..\eval\load_test.py
```

Download only one model group (`stt`, `vad`, `vision`, `tts` or `test-assets`):

```powershell
python ..\scripts\download_models.py --only vision
```

## 5. Tests

```powershell
.\.venv\Scripts\python -m pytest
```

There are about 280 tests, taking roughly 70 s. Tests that need a model or the sample photos are skipped, with the reason, if those files are missing. Useful variants:

```powershell
.\.venv\Scripts\python -m pytest tests/test_drowsiness_pipeline.py -v
```

```powershell
.\.venv\Scripts\python -m pytest -k "vad or stt"
```

## 6. Configuration

Drowsiness, enrollment, the driver-position check, the gate, the wake-up agent, the UI and the text-to-speech (`[tts]`: model files, int8, threads, prebuffer, chunking) are configured in **`config/companion.toml`** (every value is commented with its source). Use `DC_CONFIG` to point to another file. The model's own values (feature order, normalization, thresholds, classes) are read from `models/tcn/driver_3s_tcn.json` only.

Everything else is an environment variable named `DC_<NAME>`.

| Variable | Default | Meaning |
|---|---|---|
| `DC_UI` | `slint` | `slint` (the window), `none` (headless) or `web` (the previous dashboard, via the HTTP API) |
| `DC_HTTP_API` | `0` | `1` also serves the HTTP/WebSocket API on `DC_HOST:DC_PORT` (evaluation harness) |
| `SLINT_BACKEND` | auto | force a Slint renderer, e.g. `winit-software` (CPU) or `winit-skia` |
| `DC_VISION_MODE` | `sim` | `sim` (simulator) or `camera` |
| `DC_CAMERA_INDEX` | `0` | webcam index |
| `DC_VIDEO_FILE` | | in camera mode, read this video file instead of a webcam |
| `DC_CONFIG` | `config/companion.toml` | the settings file |
| `DC_FACE_MODEL`, `DC_POSE_MODEL` | `models/vision/...` | MediaPipe model files |
| `DC_ENABLE_MIC` | `0` | `1` turns on voice input |
| `DC_MIC_SOURCE` | `device` | `device` = default microphone; `stream` = 16 kHz mono int16 PCM sent in real time to the `/ws/audio` WebSocket (used by the evaluation harness in `eval/`) |
| `DC_ENABLE_SPEAKER` | `1` | `0`: no sound and no TTS model; replies keep their speaking time (timed silence through the same streaming path) |
| `DC_ASR_MODEL_DIR` | `models/stt/...` | speech-to-text model folder |
| `DC_ASR_THREADS` | budget | CPU threads for Parakeet; set it to override the budget. More than 2 was slower (`docs/threading.md`) |
| `DC_VAD_MODEL` | `models/vad/silero_vad_v5.onnx` | VAD model |
| `DC_VAD_THRESHOLD` | `0.5` | speech probability threshold, 0-1 (higher = stricter) |
| `DC_LLM_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible LLM server |
| `DC_LLM_AUTOSTART` | `1` | `0`: never start llama-server |
| `DC_BUDGET` | `1` | `0`: no CPU placement, priorities or tier settings |
| `DC_METRICS_LOG` | | append the budget's measurements to this file, one JSON object per line |
| `DC_LLM_MODEL` | `local` | model name sent to the server |
| `DC_SER_MODEL` | | Hugging Face speech-emotion model id (needs `transformers torch`) |
| `DC_EMBED_MODEL` | multilingual MiniLM | embedding model (needs `fastembed`) |
| `DC_DATA_DIR` | `data/` | SQLite database, vector memory, episode logs |
| `DC_HOST`, `DC_PORT` | `127.0.0.1`, `8000` | server address |

## 6a. Golden-dataset evaluation of the drowsiness pipeline

One command replays the golden clips listed in `eval/config/golden_pipeline.yaml` through the app's own pipeline (MediaPipe → features → position check → TCN → thresholds → 2-of-3 gate → episodes) and writes `docs/reports/phase1_golden.md` and `.json`. The first run extracts landmarks, about 5 minutes per clip with 4 workers, cached in `results/golden_cache`. After that, re-scoring a change to the model, the thresholds, the gate or the position check takes about 30 s per clip.

```powershell
.\backend\.venv\Scripts\python eval\golden_pipeline.py
```

```powershell
.\backend\.venv\Scripts\python eval\golden_pipeline.py --estimate
```

`--estimate` uses the dev clips only. It estimates the in-car camera viewpoint and the position-check ranges, and checks the viewpoint transform on real frames.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `stt: parakeet (no model)` in the header | run `python scripts/download_models.py --only stt` |
| `stt: parakeet (no mic)` | no input device found, or another app holds it exclusively |
| `stt: parakeet + energy VAD` | the Silero model is missing; the energy fallback only works in a quiet room |
| "camera pipeline unavailable" / no face | check the camera isn't in use by another app and isn't covered, and the face is lit and in frame; try `DC_CAMERA_INDEX=1` |
| "Calibration failed" / `calibration.face = "fallback"` | enrollment didn't get 45 usable frames in 30 s: stand facing the camera with your whole face in view, eyes open, and press Recalibrate |
| `position.state` stays `not_in_position` | the telemetry's `position.reasons` say why (shoulders not visible, too far, standing...); the ranges are in `[readiness]` of `config/companion.toml` |
| TCN unavailable in the log | install the model: `python scripts/download_models.py --tcn-from <folder>` |
| Posture shows "shoulders not visible" | move the camera so both shoulders are in frame; posture is then monitored too |
| "LLM offline" | the model is still loading, or `data/llama_server.log` says why the app's llama-server stopped; `[llm] cannot start` in the log names a missing file |
| `[tts] unavailable: ... files missing` and no voice | `python scripts/download_models.py --only tts`; the app keeps running silently until then |
| The window is blank or the GPU renderer fails | delete `data/ui_renderer.json` to probe again, or `$env:SLINT_BACKEND = "winit-software"` |
| Port 8000 in use | `$env:DC_PORT = "8001"` |

DVC errors are listed in section 8.

## 8. Dataset sharing with DVC

The dataset videos are too large for Git, so they are tracked with [DVC](https://dvc.org). Git stores only small `.dvc` pointer files; the videos themselves live in a shared Google Drive folder. Run every `dvc` command from the **repository root**, not from `backend/`.

DVC does not need to be in the backend's requirements. Install it once, either globally (recommended) or in a virtual environment:

```powershell
pipx install "dvc[gdrive]"
```

```powershell
.\backend\.venv\Scripts\pip install "dvc[gdrive]"
```

Plain `pip install dvc` has no Google Drive support, so keep the `[gdrive]` part.

### 8.1 Get the dataset (teammates)

You need access to the shared Drive folder (ask the owner to share it with your Google account) and the OAuth client ID and secret, which the owner sends you privately. Never commit them.

```powershell
git pull
dvc remote modify --local origin gdrive_client_id "<CLIENT_ID>"
dvc remote modify --local origin gdrive_client_secret "<CLIENT_SECRET>"
dvc pull Dataset/Testing_Dataset.dvc
```

The first `dvc pull` opens a browser for Google login. If Google shows an "unverified app" warning, choose **Advanced** and continue. To pull only one dataset, name its `.dvc` file as above; `dvc pull` with no argument pulls everything tracked.

### 8.2 Track and upload the dataset (owner, one time)

Create a Google Cloud project, enable the **Google Drive API**, and create an **OAuth client ID** of type **Desktop app**. Set the app's publishing status to **In production** so logins do not expire after 7 days. Copy the ID of the Drive folder from its URL (`drive.google.com/drive/folders/<FOLDER_ID>`).

```powershell
dvc init
git commit -m "Initialize DVC"

dvc add Dataset/Testing_Dataset
git add Dataset/Testing_Dataset.dvc Dataset/.gitignore
git commit -m "Track Testing_Dataset with DVC"

dvc remote add -d origin gdrive://<FOLDER_ID>
dvc remote modify --local origin gdrive_client_id "<CLIENT_ID>"
dvc remote modify --local origin gdrive_client_secret "<CLIENT_SECRET>"
git add .dvc/config
git commit -m "Add DVC remote"

dvc push
git push
```

Track each extra folder (for example a separate training set) with its own `dvc add`, so teammates can pull just the part they need. Credentials go in `.dvc/config.local`, which Git ignores.

### 8.3 Update the dataset

After changing files in a tracked folder:

```powershell
dvc add Dataset/Testing_Dataset
git add Dataset/Testing_Dataset.dvc
git commit -m "Update Testing_Dataset"
dvc push
git push
```

Old versions stay in Drive and count against its storage quota, so avoid re-uploading the whole dataset for small changes.

### 8.4 Useful commands

```powershell
dvc remote list
dvc status
dvc status -c
dvc pull
dvc push
```

`dvc status` shows local changes to tracked data; `dvc status -c` compares with the remote.

### 8.5 DVC troubleshooting

| Symptom | Fix |
|---|---|
| `bad DVC file name '...dvc' is git-ignored` | `git check-ignore -v Dataset/Testing_Dataset.dvc` shows the rule; remove or narrow that line in `.gitignore`, then run `dvc add` again |
| `extra keys not allowed ... gdrive_client_id` | the Drive plugin is missing or the remote is not a `gdrive://` URL; run `pip install "dvc[gdrive]"` and check `dvc remote list` |
| `'ascii' codec can't encode character '\u200b'` | an invisible character was copied with the ID or secret; copy it from the downloaded JSON in a plain text editor and paste it again |
| `module 'lib' has no attribute 'GEN_EMAIL'` | `pyOpenSSL` and `cryptography` versions clash; run `pip install "pyOpenSSL==24.2.1" "cryptography>=41.0.5,<44"` |
| Asked to log in again every week | the Google app is in "Testing" mode; set its publishing status to "In production" |
| `dvc push` or `dvc pull` stops partway | Drive rate limits; run the same command again and it resumes |
| Access or permission error on the Drive folder | the Google account you logged in with does not have access to the shared folder |

The raw dataset may be covered by its provider's licence terms. Check that you are allowed to share it before pushing it to a shared remote.

## 9. macOS / Linux

The same steps with POSIX paths:

```bash
python3 scripts/download_models.py --test-assets
cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && cd ..
cd dashboard && npm install && npm run build && cd ..
cd backend && DC_VISION_MODE=camera DC_ENABLE_MIC=1 .venv/bin/python -m app.main
```

DVC (from the repository root):

```bash
pipx install "dvc[gdrive]"
dvc remote modify --local origin gdrive_client_id '<CLIENT_ID>'
dvc remote modify --local origin gdrive_client_secret '<CLIENT_SECRET>'
dvc pull Dataset/Testing_Dataset.dvc
```