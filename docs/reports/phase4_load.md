# Phase 4: the whole app under load

`eval/load_test.py` on Windows 11 AMD64: 13th Gen Intel(R) Core(TM) i5-13420H, 12/12 usable logical CPUs, 8 physical cores, SMT on, 8 P + 4 E logical CPUs; RAM 8316/16013 MB free; GPU: NVIDIA GeForce RTX 4050 Laptop GPU (discrete); Intel(R) UHD Graphics (integrated); power: AC (100 %).

Each run: the app with its window on the monitoring screen, `Dataset/Testing_Dataset/010_glasses_mix.mp4` as the camera, 6 spoken questions (7.4 s each) answered by Gemma 4 E2B on the app's own llama-server and spoken by Pocket TTS to the real audio device (samples zeroed). CPU sets are simulated with process affinity: caches and memory bandwidth stay those of the whole laptop, so a real small machine will be somewhat slower.

Pass limits: `vision_fps_p50` 14.0, `vision_p95_ms` 66.7, `answered_share` 1.0, `stt_s_max` 3.0, `tts_rtf_max` 1.0, `underrun_turn_share` 0.1, `reply_s_p50` 6.0.

## With the CPU budget

| CPUs | drawing | tier | vision fps | vision p95 ms | to text s (max) | voice rtf max | replies with gaps | reply s p50 / max | answered | LLM tok/s | shed | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 cores | winit-skia | 2 | 14.74 | 25.9 | 1.01 | 0.38 | 0/6 (0 s) | 5.13 / 6.4 | 6/6 | 6.0 | none | pass |
| 2 cores | winit-software | 2 | 14.73 | 21.7 | 1.02 | 0.37 | 0/6 (0 s) | 4.97 / 5.96 | 6/6 | 6.1 | none | pass |
| 4 threads (2 cores) | winit-skia | 4 | 14.77 | 30.4 | 1.06 | 0.43 | 0/7 (0 s) | 4.3 / 5.41 | 6/6 | 7.6 | none | pass |
| 4 threads (2 cores) | winit-software | 4 | 14.78 | 21.9 | 1.02 | 0.41 | 0/6 (0 s) | 4.65 / 5.47 | 6/6 | 7.4 | none | pass |
| 4 cores | winit-skia | 4 | 14.77 | 26.1 | 1.01 | 0.37 | 0/7 (0 s) | 3.91 / 7.98 | 6/6 | 8.0 | none | pass |
| 4 cores | winit-software | 4 | 14.8 | 26.2 | 0.98 | 0.45 | 0/6 (0 s) | 3.69 / 4.47 | 6/6 | 7.7 | none | pass |
| 6 cores (4P+2E) | winit-skia | 6-8 | 14.75 | 27.9 | 0.99 | 0.49 | 0/6 (0 s) | 3.99 / 4.67 | 6/6 | 9.6 | none | pass |
| 6 cores (4P+2E) | winit-software | 6-8 | 14.77 | 25.3 | 0.96 | 0.43 | 0/6 (0 s) | 3.99 / 4.6 | 6/6 | 8.9 | none | pass |
| 8 cores (4P+4E) | winit-skia | 6-8 | 14.77 | 29.4 | 0.73 | 0.68 | 0/6 (0 s) | 3.9 / 4.76 | 6/6 | 9.3 | background_llm, previews, ui_rate | pass |
| 8 cores (4P+4E) | winit-software | 6-8 | 14.78 | 27.8 | 0.61 | 0.49 | 0/6 (0 s) | 3.87 / 4.45 | 6/6 | 10.0 | none | pass |
| all 12 threads | winit-skia | 12+ | 14.77 | 27.8 | 0.61 | 0.57 | 0/7 (0 s) | 3.85 / 4.65 | 6/6 | 9.7 | none | pass |
| all 12 threads | winit-software | 12+ | 14.76 | 48.2 | 0.73 | 0.43 | 0/6 (0 s) | 3.45 / 3.94 | 6/6 | 11.0 | none | pass |

| CPUs | drawing | CPU % app / vision / llm (100 = 1 CPU) | RAM MB app / vision / llm | clock % | loop lag max ms | start-up s | restarts | tracebacks |
|---|---|---|---|---:|---:|---:|---|---:|
| 2 cores | winit-skia | 26 / 34 / 30 | 2105 / 259 / 2838 | 177.0 | 239.6 | 12 | vision 0, llm 0 | 0 |
| 2 cores | winit-software | 24 / 33 / 28 | 1967 / 259 / 2867 | 168.0 | 326.4 | 11 | vision 0, llm 0 | 0 |
| 4 threads (2 cores) | winit-skia | 37 / 40 / 52 | 2062 / 259 / 2900 | 182.0 | 210.3 | 12 | vision 0, llm 0 | 0 |
| 4 threads (2 cores) | winit-software | 31 / 37 / 42 | 1962 / 259 / 2856 | 164.0 | 208.4 | 11 | vision 0, llm 0 | 0 |
| 4 cores | winit-skia | 30 / 37 / 56 | 2059 / 258 / 2907 | 172.0 | 141.9 | 12 | vision 0, llm 0 | 0 |
| 4 cores | winit-software | 29 / 39 / 40 | 1952 / 259 / 2856 | 163.0 | 167.0 | 11 | vision 0, llm 0 | 0 |
| 6 cores (4P+2E) | winit-skia | 34 / 37 / 97 | 2111 / 258 / 2843 | 180.0 | 134.7 | 13 | vision 0, llm 0 | 0 |
| 6 cores (4P+2E) | winit-software | 31 / 35 / 103 | 1958 / 258 / 2847 | 176.0 | 137.8 | 11 | vision 0, llm 0 | 0 |
| 8 cores (4P+4E) | winit-skia | 39 / 41 / 100 | 2107 / 258 / 2851 | 174.0 | 163.0 | 12 | vision 0, llm 0 | 0 |
| 8 cores (4P+4E) | winit-software | 40 / 36 / 114 | 1970 / 259 / 2848 | 177.0 | 152.1 | 11 | vision 0, llm 0 | 0 |
| all 12 threads | winit-skia | 51 / 39 / 115 | 2061 / 260 / 2907 | 175.0 | 203.5 | 12 | vision 0, llm 0 | 0 |
| all 12 threads | winit-software | 40 / 49 / 108 | 1956 / 260 / 2846 | 142.0 | 181.5 | 11 | vision 0, llm 0 | 0 |

## Rejected: vision on an efficiency core

| CPUs | drawing | tier | vision fps | vision p95 ms | to text s (max) | voice rtf max | replies with gaps | reply s p50 / max | answered | LLM tok/s | shed | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all 12 threads | winit-skia | 12+ | 14.78 | 55.9 | 0.76 | 0.46 | 0/6 (0 s) | 3.4 / 3.89 | 6/6 | 10.4 | background_llm, previews, ui_rate, vision_boost | pass |

| CPUs | drawing | CPU % app / vision / llm (100 = 1 CPU) | RAM MB app / vision / llm | clock % | loop lag max ms | start-up s | restarts | tracebacks |
|---|---|---|---|---:|---:|---:|---|---:|
| all 12 threads | winit-skia | 43 / 75 / 90 | 2111 / 258 / 2853 | 165.0 | 172.4 | 14 | vision 0, llm 0 | 0 |

## Budget off (DC_BUDGET=0)

| CPUs | drawing | tier | vision fps | vision p95 ms | to text s (max) | voice rtf max | replies with gaps | reply s p50 / max | answered | LLM tok/s | shed | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 cores | winit-skia | 4 | 14.7 | 24.8 | 0.59 | 0.4 | 0/6 (0 s) | 3.79 / 4.4 | 6/6 | 8.4 | none | pass |
| 8 cores (4P+4E) | winit-skia | 6-8 | 14.71 | 37.2 | 0.65 | 0.63 | 0/7 (0 s) | 3.6 / 4.36 | 6/6 | 10.3 | none | pass |
| all 12 threads | winit-skia | 12+ | 14.79 | 40.7 | 0.61 | 0.55 | 0/6 (0 s) | 3.46 / 4.03 | 6/6 | 10.1 | none | pass |
| 2 cores | winit-skia | 2 | 13.77 | 25.5 | 0.83 | 0.32 | 0/6 (0 s) | 5.36 / 6.32 | 6/6 | 5.9 | background_llm, previews, ui_rate | FAIL: vision_fps_p50 13.77 (< 14.0) |
| 4 threads (2 cores) | winit-skia | 4 | 14.51 | 32.4 | 0.71 | 0.39 | 0/6 (0 s) | 4.57 / 5.04 | 6/6 | 7.5 | previews, ui_rate | pass |

| CPUs | drawing | CPU % app / vision / llm (100 = 1 CPU) | RAM MB app / vision / llm | clock % | loop lag max ms | start-up s | restarts | tracebacks |
|---|---|---|---|---:|---:|---:|---|---:|
| 4 cores | winit-skia | 42 / 37 / 63 | 2120 / 261 / 2850 | 173.0 | 127.1 | 11 | vision 0, llm 0 | 0 |
| 8 cores (4P+4E) | winit-skia | 59 / 44 / 104 | 2093 / 262 / 2921 | 175.0 | 156.3 | 11 | vision 0, llm 0 | 0 |
| all 12 threads | winit-skia | 47 / 47 / 115 | 2115 / 262 / 2845 | 181.0 | 229.5 | 11 | vision 0, llm 0 | 0 |
| 2 cores | winit-skia | 31 / 30 / 29 | 2119 / 259 / 2863 | 172.0 | 168.9 | 11 | vision 0, llm 0 | 0 |
| 4 threads (2 cores) | winit-skia | 45 / 38 / 56 | 2131 / 255 / 2824 | 174.0 | 237.5 | 12 | vision 0, llm 0 | 0 |
