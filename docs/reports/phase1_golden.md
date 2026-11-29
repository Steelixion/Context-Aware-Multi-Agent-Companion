# Phase 1 golden evaluation: test clips

Generated 2026-11-30 00:48 by `eval/golden_pipeline.py` on Intel64 Family 6 Model 186 Stepping 2, GenuineIntel, Windows 11. Re-run with the same command; landmarks are cached, scoring takes seconds.

## What was run

video (15 Hz) → MediaPipe Face + Pose (training settings) → 12 features → driver-position check → 45-frame window → driver_3s_tcn (ONNX) → softmax → meta thresholds → 2-of-3 gate → episodes. Baseline: first 45 face frames of each case's golden calibration span (excluded from scoring). No LLM in this replay: episodes end only by clearing (no dismissals).

| item | value |
|---|---|
| golden checksum | `b40837945a43c92273be3888e22a215386d4c00823636bf78da361e70cbf3a43` |
| model sha256 | `d7ce0ef167b5f061bde3774a8d8611de0fc4da60fadaf1621eef740b8189a86c` |
| meta sha256 | `340d9b0d9e95ab091d77c88dbb3a8ec2f1e444d273f5b9bf43501fd05ef21999` |
| config sha256 (companion.toml) | `60edcc53a123cfbe` |
| thresholds (meta) | `{"severe_drowsy": 0.375, "yawn": 0.35}` |
| gate | `2 of 3, clear 10.0 s, cooldown {'yawn': 60.0, 'severe_drowsy': 20.0}` |
| clips | `010_glasses, 028_nightglasses, 018_nightnoglasses, 029_noglasses, 025_sunglasses, 016_noglasses, 011_noglasses, 027_glasses` |

## Window level (every 15 Hz inference, 3 s windows)

A window is drowsy if ≥ 25% of its labelled frames are drowsy (training rule). The golden labels have **no yawn class**, so yawn precision/recall is not measurable; the yawn row shows where yawn predictions fell.

| prediction \ golden | non-drowsy | drowsy |
|---|---:|---:|
| alert | 10344 | 7980 |
| yawn | 479 | 1143 |
| severe_drowsy | 2240 | 6545 |
| no_reliable_data | 47 | 470 |
| not_inferred | 645 | 241 |

| class (one-vs-rest) | precision | recall | F1 |
|---|---:|---:|---:|
| drowsy (yawn or severe) vs golden drowsy | 73.9 % | 46.9 % | 57.4 % |
| severe_drowsy vs golden drowsy | 74.5 % | 40.0 % | 52.0 % |
| alert vs golden non-drowsy | 56.5 % | 75.2 % | 64.5 % |
| yawn | not measurable (no yawn labels) | | |

Windows inferred (in position, reliable face data): 95.3% of scored windows. 'not_inferred' and 'no_reliable_data' windows count as misses in the recall figures above.

## Event level (what reaches the agent)

| metric | value |
|---|---:|
| golden drowsy episodes | 20 |
| detected (an episode open within onset−1 s … offset+3 s) | 17 (85.0 %) |
| missed episodes | 3 |
| … of the detected, an episode was already open at onset | 10 |
| detection delay p50 / p95, all detected | 0.000 s / 2.628 s |
| detection delay p50 / p95, fresh detections only (no episode open at onset) | 1.230 s / 2.698 s |
| episodes opened | 24 |
| false alarms (episodes outside any golden event ± margins) | 10 |
| non-drowsy footage | 15.5 min |
| false alarms per hour of non-drowsy driving | 38.660 |

## Baseline: seated calibration vs enrollment

Same clips, same model, only the baseline differs. `golden_span` is the seated calibration above. `enrolled_transformed` is what enrollment stores after the viewpoint transform (head angles = the mount angles). `enrolled_untransformed` is a frontal enrollment stored as-is (head angles 0). In both enrolled modes EAR, MAR, gaze and posture are the seated values (see the transform check in `phase1_installation_estimates.json`).

| baseline | drowsy F1 (window) | severe F1 (window) | episodes detected | false alarms / h | fresh delay p50 s |
|---|---:|---:|---:|---:|---:|
| golden_span | 57.4 % | 52.0 % | 17/20 | 38.660 | 1.230 |
| enrolled_transformed | 62.4 % | 56.5 % | 18/20 | 38.660 | 1.420 |
| enrolled_untransformed | 31.3 % | 25.4 % | 11/20 | 7.730 | 6.125 |

## Per clip

| clip | scored min | events (det/total) | delay s | episodes | false alarms | in position | no reliable data | replay s |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 010_glasses | 5.3 | 1/1 | 1.0 | 4 | 1 | 96.8% | 0.4% | 1.3 |
| 028_nightglasses | 5.9 | 3/3 | 1.9, 2.7, 0.0 | 4 | 1 | 97.1% | 4.8% | 2.3 |
| 018_nightnoglasses | 5.7 | 2/2 | 1.0, 0.0 | 2 | 1 | 99.4% | 4.5% | 2.9 |
| 029_noglasses | 4.5 | 1/4 | 1.2 | 5 | 2 | 99.2% | 0.0% | 2.0 |
| 025_sunglasses | 5.2 | 8/8 | 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.6 | 5 | 2 | 99.3% | 0.0% | 2.4 |
| 016_noglasses | 4.8 | 2/2 | 0.0, 0.0 | 3 | 2 | 99.3% | 0.0% | 2.5 |
| 011_noglasses | 1.0 | 0/0 | – | 1 | 1 | 100.0% | 1.4% | 0.6 |
| 027_glasses | 1.1 | 0/0 | – | 0 | 0 | 96.5% | 0.0% | 0.6 |

Inference step cost (pipeline step incl. TCN, this machine): p50 0.31 ms, p95 0.92 ms.
