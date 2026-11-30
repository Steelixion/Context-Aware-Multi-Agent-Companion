# Phase 1 golden evaluation: test clips

Generated 2026-12-01 00:54 by `eval/golden_pipeline.py` on Intel64 Family 6 Model 186 Stepping 2, GenuineIntel, Windows 11. Re-run with the same command; landmarks are cached, scoring takes seconds.

## What was run

video (15 Hz) → MediaPipe Face + Pose (training settings) → 12 features → driver-position check → 45-frame window → driver_3s_tcn (ONNX) → softmax → meta thresholds → 2-of-3 gate → episodes. Baseline: first 45 face frames of each case's golden calibration span (excluded from scoring). No LLM in this replay: episodes end only by clearing (no dismissals).

| item | value |
|---|---|
| golden checksum | `b40837945a43c92273be3888e22a215386d4c00823636bf78da361e70cbf3a43` |
| model sha256 | `d7ce0ef167b5f061bde3774a8d8611de0fc4da60fadaf1621eef740b8189a86c` |
| meta sha256 | `340d9b0d9e95ab091d77c88dbb3a8ec2f1e444d273f5b9bf43501fd05ef21999` |
| config sha256 (companion.toml) | `fe19a915d331e14d` |
| thresholds (meta) | `{"severe_drowsy": 0.375, "yawn": 0.35}` |
| gate | `2 of 3, clear 10.0 s, cooldown {'yawn': 60.0, 'severe_drowsy': 20.0}` |
| clips | `010_glasses, 028_nightglasses, 018_nightnoglasses, 029_noglasses, 025_sunglasses, 016_noglasses, 011_noglasses, 027_glasses` |

## Window level (every 15 Hz inference, 3 s windows)

A window is drowsy if ≥ 25% of its labelled frames are drowsy (training rule). The golden labels have **no yawn class**, so yawn precision/recall is not measurable; the yawn row shows where yawn predictions fell.

| prediction \ golden | non-drowsy | drowsy |
|---|---:|---:|
| alert | 10375 | 7950 |
| yawn | 466 | 1155 |
| severe_drowsy | 2224 | 6558 |
| no_reliable_data | 45 | 475 |
| not_inferred | 645 | 241 |

| class (one-vs-rest) | precision | recall | F1 |
|---|---:|---:|---:|
| drowsy (yawn or severe) vs golden drowsy | 74.1 % | 47.1 % | 57.6 % |
| severe_drowsy vs golden drowsy | 74.7 % | 40.0 % | 52.1 % |
| alert vs golden non-drowsy | 56.6 % | 75.4 % | 64.7 % |
| yawn | not measurable (no yawn labels) | | |

Windows inferred (in position, reliable face data): 95.3% of scored windows. 'not_inferred' and 'no_reliable_data' windows count as misses in the recall figures above.

## Event level (what reaches the agent)

| metric | value |
|---|---:|
| golden drowsy episodes | 20 |
| detected (an episode open within onset−1 s … offset+3 s) | 19 (95.0 %) |
| missed episodes | 1 |
| … of the detected, an episode was already open at onset | 14 |
| detection delay p50 / p95, all detected | 0.000 s / 1.830 s |
| detection delay p50 / p95, fresh detections only (no episode open at onset) | 1.500 s / 2.740 s |
| episodes opened | 9 |
| false alarms (episodes outside any golden event ± margins) | 4 |
| non-drowsy footage | 15.5 min |
| false alarms per hour of non-drowsy driving | 15.470 |

## Baseline: seated calibration vs enrollment

Same clips, same model, only the baseline differs. `golden_span` is the seated calibration above. `enrolled_transformed` is what enrollment stores after the viewpoint transform (head angles = the mount angles). `enrolled_untransformed` is a frontal enrollment stored as-is (head angles 0). In both enrolled modes EAR, MAR, gaze and posture are the seated values (see the transform check in `phase1_installation_estimates.json`).

| baseline | drowsy F1 (window) | severe F1 (window) | episodes detected | false alarms / h | fresh delay p50 s |
|---|---:|---:|---:|---:|---:|
| golden_span | 57.6 % | 52.1 % | 19/20 | 15.470 | 1.500 |
| enrolled_transformed | 62.5 % | 56.4 % | 20/20 | 11.600 | 1.600 |
| enrolled_untransformed | 31.3 % | 25.3 % | 12/20 | 7.730 | 7.940 |

## Per clip

| clip | scored min | events (det/total) | delay s | episodes | false alarms | in position | no reliable data | replay s |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 010_glasses | 5.3 | 1/1 | 1.5 | 2 | 1 | 96.8% | 0.4% | 0.5 |
| 028_nightglasses | 5.9 | 2/3 | 3.0, 0.0 | 1 | 0 | 97.1% | 4.9% | 0.5 |
| 018_nightnoglasses | 5.7 | 2/2 | 1.3, 0.0 | 1 | 0 | 99.4% | 4.5% | 0.5 |
| 029_noglasses | 4.5 | 4/4 | 1.7, 0.0, 0.0, 0.0 | 2 | 1 | 99.2% | 0.0% | 0.5 |
| 025_sunglasses | 5.2 | 8/8 | 1.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 1 | 0 | 99.3% | 0.0% | 0.5 |
| 016_noglasses | 4.8 | 2/2 | 0.0, 0.0 | 1 | 1 | 99.3% | 0.0% | 0.5 |
| 011_noglasses | 1.0 | 0/0 | – | 1 | 1 | 100.0% | 1.1% | 0.1 |
| 027_glasses | 1.1 | 0/0 | – | 0 | 0 | 96.5% | 0.0% | 0.1 |

Inference step cost (pipeline step incl. TCN, this machine): p50 0.05 ms, p95 0.24 ms.
