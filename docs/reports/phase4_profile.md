# Phase 4, step 1: what each component costs, and where

Generated 2026-11-30 22:53 by `eval/profile_components.py` on Windows 11 AMD64: 13th Gen Intel(R) Core(TM) i5-13420H, 12/12 usable logical CPUs, 8 physical cores, SMT on, 8 P + 4 E logical CPUs; RAM 7914/16013 MB free; GPU: NVIDIA GeForce RTX 4050 Laptop GPU (discrete); Intel(R) UHD Graphics (integrated); power: AC (100 %).

Each component alone, pinned to the named logical CPUs (process affinity). nP = n physical P-cores, one hardware thread each; +SMT = both hardware threads; nE = E-cores. CPU sets: 1P = [0], 2P = [0, 2], 4P = [0, 2, 4, 6], 2P+SMT = [0, 1, 2, 3], 4P+SMT = [0, 1, 2, 3, 4, 5, 6, 7], 1E = [8], 2E = [8, 9], 4E = [8, 9, 10, 11].

## vision

| CPUs | threads | ms/frame mean | p95 | cores busy |
|---|---:|---:|---:|---:|
| 1P | 1 | 17.1 | 19.3 | 0.98 |
| 2P | 1 | 17.0 | 21.8 | 0.86 |
| 1E | 1 | 36.4 | 38.5 | 0.98 |
| 2E | 1 | 36.0 | 37.4 | 0.99 |
| 4E | 1 | 37.1 | 41.2 | 1.01 |

## stt

| CPUs | threads | seconds for 7.4 s audio | RTF |
|---|---:|---:|---:|
| 1P | 1 | 1.08 | 0.145 |
| 2P | 2 | 1.21 | 0.163 |
| 4P | 2 | 0.556 | 0.075 |
| 4P | 4 | 1.6 | 0.215 |
| 2E | 2 | 2.411 | 0.324 |
| 4E | 4 | 1.968 | 0.265 |

## tts

| CPUs | threads | RTF | first frame s |
|---|---:|---:|---:|
| 1P | 1 | 0.305 | 0.059 |
| 2P | 2 | 0.232 | 0.056 |
| 4P | 2 | 0.215 | 0.059 |
| 4P | 4 | 0.246 | 0.059 |
| 2E | 2 | 0.557 | 0.119 |
| 4E | 2 | 0.5 | 0.126 |

## llm

| CPUs | threads | prompt tok/s | generation tok/s |
|---|---:|---:|---:|
| 1P | 1 | 111.34 | 10.56 |
| 2P | 2 | 211.32 | 14.26 |
| 4P | 3 | 275.92 | 15.33 |
| 4P | 4 | 347.3 | 16.08 |
| 4P+SMT | 4 | 328.03 | 16.01 |
| 4P+SMT | 8 | 333.75 | 15.45 |
| 4E | 4 | 122.89 | 12.99 |
