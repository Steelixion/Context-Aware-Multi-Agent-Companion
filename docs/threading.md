# Threads, CPUs and load (the CPU budget)

One laptop runs vision (MediaPipe + the TCN), speech-to-text, a language model and a neural voice
at once. This page says who gets which threads and CPUs, what happens under load, and what was
measured. Settings: `[budget]` and `[llm.server]` in `config/companion.toml`. Code:
`app/system/` (`hardware.py`, `budget.py`, `monitor.py`) and `app/llm/server.py`.
`DC_BUDGET=0` switches the budget off.

## 1. Processes and threads

| Process | What runs in it | Threads that do the heavy work |
|---|---|---|
| main | Slint UI (main thread), the asyncio backend ("backend" thread), speech-to-text, the voice | `stt` thread + sherpa-onnx pool; `tts-worker` thread + torch pool; PortAudio callback |
| vision | camera, MediaPipe Face + Pose, the TCN, gate | one loop; MediaPipe has no thread setting |
| llama-server | the language model | `-t` (generation), `-tb` (prompt) |

The UI and the agents never run model code on their own threads: speech, the voice, embeddings,
database and file writes run on worker threads or executors, vision and the LLM in other processes.

## 2. What each part costs (measured first)

`eval/profile_components.py` → [`reports/phase4_profile.md`](reports/phase4_profile.md), each part
alone on this laptop (i5-13420H, 4 P-cores with 2 threads each, 4 E-cores, plugged in):

| Part | Finding | Rule |
|---|---|---|
| Vision | one core's worth of work: 17 ms/frame on a P-core, 36 ms on an E-core (limit 66.7) | one core to itself |
| Speech-to-text | 0.56 s for 7.4 s of speech with 2 threads on 4 P-cores; **4 threads: 1.6 s** | at most 2 threads |
| Voice | 2 threads best; E-cores about 2x slower | at most 2 threads, P-cores |
| LLM | 10.6 / 14.3 / 16.1 tok/s on 1 / 2 / 4 threads; 8 threads slower than 4 | at most 4 threads |

**The profile alone was misleading about vision.** On an E-core it looked sufficient. In the full
app, on real video, it ran at 49 ms p95 with the LLM idle and 57 ms with it busy (limit 66.7), and
the load governor shed every step. On a P-core: 24 and 29 ms, nothing shed, same reply time
(`phase4_load.md`, "Rejected"). So `vision_prefers = "performance"`.

## 3. Detection

`hardware.detect()` at start and every `recheck_s` (30 s): the CPUs this process may use (affinity,
Linux cpuset), a cgroup CPU quota (the process's own group and every parent; the tightest wins),
physical cores and which logical CPUs share them, P/E cores (Windows efficiency classes; Linux
`cpu_core`/`cpu_atom` or `cpu_capacity`), RAM, GPUs, power source. Throttling: Windows'
"% Processor Performance" counter, Linux thermal-throttle counters and temperature sensors, shown
in the overlay. The load decisions themselves use vision's frame time, which is what throttling hurts.

If the usable CPUs change while running, the app re-plans and moves its processes; torch's thread
count changes at once, llama-server's `-t` at its next restart.

## 4. The plan

**Tiers** (`[[budget.tiers]]`): the one with the highest `min_cpus` that fits.

| Tier | CPUs | vision core to itself | previews every | orb Hz | memory extraction |
|---|---|---|---|---|---|
| 2 | 1-3 | no | 4th frame | 15 | only at shutdown |
| 4 | 4-5 | yes\* | 3rd | 24 | only at shutdown |
| 6-8 | 6-11 | yes\* | 2nd | 30 | when idle |
| 12+ | 12+ | yes\* | 2nd | 30 | when idle |

\* only with at least `vision_exclusive_min_cores` (3) physical cores. On 2 cores with 4 threads,
giving vision one core took half the machine and replies slowed (median 5.9-6.2 s, against 4.3-4.7 s without).

**Threads:** `round(CPUs × weight / sum of weights)`, clamped to `[min, max]` per component
(`[budget.shares]`); the LLM never exceeds `llm_max_share` (half) of the CPUs. TCN, embeddings,
VAD: 1. OMP / MKL / OpenBLAS pools: `blas_threads` (1), set before numpy and torch load, unless you
set them yourself. `DC_ASR_THREADS` still wins for speech-to-text.

| CPUs | LLM `-t` | speech-to-text | voice |
|---|---|---|---|
| 2 | 1 | 1 | 1 |
| 4 | 2 | 1 | 1 |
| 6 | 3 | 1 | 1 |
| 8 | 4 | 2 | 2 |
| 12 | 4 | 2 | 2 |

**CPUs** (affinity works per process):

* vision: the last physical core of the preferred kind, both of its threads;
* main: the remaining P-cores when at least two remain, otherwise everything but vision's core;
* llama-server: everything but vision's core.

On this laptop: vision `6-7`, main `0-5`, LLM `0-5,8-11`.

llama-server is placed with process affinity, not `-C`: it covers all its threads, HTTP ones
included, and is the same call on both systems. It gets `-t`, `-tb`, `--prio -1` and `--poll 0`
(no busy-waiting between tokens).

**Priorities:** vision above normal, main normal, LLM below normal. **No real-time classes are used**
(`SCHED_FIFO`/`RR`, Windows realtime). None of this needs administrator rights on Windows. On Linux,
*raising* a priority needs root or `CAP_SYS_NICE`, so vision stays at nice 0 and the LLM goes to
nice 5 (applied to every thread, because Linux keeps both settings per thread). Reading the CPU
temperature on Windows needs admin rights, so it is not read.

## 5. Scheduling rules

1. Vision waits for nothing: own process, own core where there are enough.
2. Speech comes before language: the voice and speech-to-text run at normal priority, the LLM below it.
3. **Background LLM work gives way.** llama-server has one slot. Memory extraction runs only with no
   episode, nothing being said and `background_quiet_s` of quiet, and it is **cancelled** the moment
   the driver speaks or an episode starts (the turns are kept for later).
4. A reply to the driver is finished even if the drowsiness episode clears while it is written.
5. The UI draws only what changed; camera previews are made only while a screen shows them.

## 6. Backpressure: every queue is bounded

| Queue | When full |
|---|---|
| camera → vision | only the newest frame is kept |
| vision → app (telemetry, previews) | the oldest is dropped |
| event bus subscribers | the oldest is dropped |
| camera preview to the UI | shared memory, overwritten |
| microphone → speech-to-text (`audio_queue_s`, 30 s) | the oldest audio is dropped and counted |
| voice ring buffer (`ring_s`, 30 s) | synthesis waits |

## 7. When it is overloaded

The governor samples every second. **Overloaded:** vision p95 above 90 % of the frame time, fewer
than 13.5 fps, or the event loop over 250 ms late, for 3 s. **Healthy:** below 70 %, for 20 s.
One step at a time, given back in reverse:

1. camera previews 3x less often;
2. orb animation at 10 Hz;
3. no background LLM work.

**Never degraded:** the model's 15 Hz input, the gate, the wake agent.

**Watchdog:** a vision process that exits or sends nothing for 8 s (90 s while starting) is
restarted, at most 3 times (then the UI says so); an open episode is closed. llama-server is
restarted after a crash or 3 failed health checks, with growing waits, and given up on after four
attempts that never become ready. It is killed with the app, also if the app crashes (Windows job
object; Linux parent-death signal). If a server already listens at `DC_LLM_URL`, the app uses it and
does not set its threads. The voice reopens a stalled or missing audio device (`app/audio/tts.py`).

**Metrics:** every second on the `metrics` topic: the debug overlay (monitoring screen, chart
button; [screenshot](reports/phase4_overlay.png)), and `DC_METRICS_LOG=<file>` for JSON lines.

## 8. Load test

`eval/load_test.py` (config `eval/config/load_test.yaml`) → [`reports/phase4_load.md`](reports/phase4_load.md):
the whole app on a golden clip with six spoken questions, restricted to 2-12 CPUs, GPU and CPU
drawing, and with the budget off for comparison.

With the budget on, **every run passes** every limit, on every CPU set, with GPU and with CPU drawing:
all questions answered, no audible gaps in any reply, vision at 14.7-14.8 fps.

| CPUs | drawing | budget | vision fps / p95 ms | reply s p50 / max | slowest to text s | voice rtf max | result |
|---|---|---|---|---|---:|---:|---|
| 2 cores | GPU | on | 14.74 / 25.9 | 5.13 / 6.4 | 1.01 | 0.38 | pass |
| 2 cores | CPU | on | 14.73 / 21.7 | 4.97 / 5.96 | 1.02 | 0.37 | pass |
| 2 cores | GPU | off | 13.77 / 25.5 | 5.36 / 6.32 | 0.83 | 0.32 | fail: vision_fps_p50 13.77 (< 14.0) |
| 4 threads (2 cores) | GPU | on | 14.77 / 30.4 | 4.3 / 5.41 | 1.06 | 0.43 | pass |
| 4 threads (2 cores) | CPU | on | 14.78 / 21.9 | 4.65 / 5.47 | 1.02 | 0.41 | pass |
| 4 threads (2 cores) | GPU | off | 14.51 / 32.4 | 4.57 / 5.04 | 0.71 | 0.39 | pass |
| 4 cores | GPU | on | 14.77 / 26.1 | 3.91 / 7.98 | 1.01 | 0.37 | pass |
| 4 cores | CPU | on | 14.8 / 26.2 | 3.69 / 4.47 | 0.98 | 0.45 | pass |
| 4 cores | GPU | off | 14.7 / 24.8 | 3.79 / 4.4 | 0.59 | 0.4 | pass |
| 6 cores (4P+2E) | GPU | on | 14.75 / 27.9 | 3.99 / 4.67 | 0.99 | 0.49 | pass |
| 6 cores (4P+2E) | CPU | on | 14.77 / 25.3 | 3.99 / 4.6 | 0.96 | 0.43 | pass |
| 8 cores (4P+4E) | GPU | on | 14.77 / 29.4 | 3.9 / 4.76 | 0.73 | 0.68 | pass |
| 8 cores (4P+4E) | CPU | on | 14.78 / 27.8 | 3.87 / 4.45 | 0.61 | 0.49 | pass |
| 8 cores (4P+4E) | GPU | off | 14.71 / 37.2 | 3.6 / 4.36 | 0.65 | 0.63 | pass |
| all 12 threads | GPU | on | 14.77 / 27.8 | 3.85 / 4.65 | 0.61 | 0.57 | pass |
| all 12 threads | CPU | on | 14.76 / 48.2 | 3.45 / 3.94 | 0.73 | 0.43 | pass |
| all 12 threads | GPU | off | 14.79 / 40.7 | 3.46 / 4.03 | 0.61 | 0.55 | pass |

**Minimum.** The lowest set tested, 2 performance cores, passes with the budget; replies then take
about 5 s (limit 6 s). **Recommended: 4 physical cores**, where the median reply drops to about 3.9 s
and more cores bring little. The app's three processes used about 5.3 GB of RAM at their peaks
(app 2.1, vision 0.3, LLM 2.9); smaller amounts of RAM were not tested.

**GPU or CPU drawing** made no consistent difference to replies or to the limits.

**With the budget against without it** (same load):

* **2 cores: the budget matters.** Without it vision fell below 14 fps in both runs (13.9 and 13.8)
  and the governor shed every step; with it vision held 14.7-14.8 fps and nothing was shed. Reply
  times overlap between runs (5.1-5.4 s with, 5.4-6.3 s without).
* **4 cores and more: it does not make replies faster.** Without it the medians were 0.1-0.4 s
  shorter, and vision's p95 stayed well inside the limit either way. What it adds there is bounded
  thread pools, the supervised llama-server, the watchdog and settings that follow the machine.

Vision's p95 varies between identical runs (26-41 ms across three budget-off runs on 12 threads).
One budget run (8 cores, GPU drawing) shed three steps after a short spike (p95 85 ms) although its
median p95 was 29 ms; it still passed.

## 9. Linux

`eval/linux_budget_check.py` on Ubuntu (WSL2, Python 3.12): detection, the plan, `taskset -c 0-3`
(tier 4), a `systemd-run -p CPUQuota=200%` cgroup (tier 2), and placement of all threads of a running
process, including one started after the budget was applied. All checks passed. The first run found
that the quota of a nested cgroup was missed; fixed. Not covered on Linux: running the whole app and
llama-server (no Linux llama.cpp build or Linux Python environment was set up), P/E detection (WSL2
does not expose core types) and thermal readings (none in WSL2).

## 10. Limits of these measurements

* CPU sets are simulated with affinity on one laptop: a real small machine has less cache, less
  memory bandwidth and a lower clock. Treat the results as an upper bound.
* Everything was measured on mains power. On battery, Phase 3 measured the voice about 3x slower, and
  Phase 2 saw Windows put speech-to-text on E-cores (5.1 s against 1.8 s on P-cores). The budget's
  placement targets exactly that, but the load test was **not** repeated on battery.
* Each configuration was run once with six questions; differences of a few tenths of a second are
  within run-to-run variation.
