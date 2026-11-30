# Phase 3: streaming speech with Pocket TTS

Generated 2026-11-30 21:45 by `eval/tts_bench.py` on Windows 11 AMD64: 13th Gen Intel(R) Core(TM) i5-13420H, 12/12 usable logical CPUs, 8 physical cores, SMT on, 8 P + 4 E logical CPUs; RAM 3701/16013 MB free; GPU: NVIDIA GeForce RTX 4050 Laptop GPU (discrete); Intel(R) UHD Graphics (integrated); power: AC (94 %) at 2100/2100 MHz.

Pocket TTS (Kyutai, 100M parameters, CPU) has streaming **output** but no streaming **input**: it reads the whole text prompt before generating. Streaming input is built around it (`backend/app/audio/tts.py`): the LLM's text is cut into pieces as it arrives, each piece is synthesized with streamed output into a ring buffer while the previous one plays, and the audio callback plays from the ring behind a prebuffer and a jitter buffer.

## A. The engine alone

Every distinct line the Wake Agent said in the Phase 1 golden run (19 lines). RTF = synthesis time / audio length (below 1 is faster than real time). WER = Parakeet's transcript of the synthesized audio against the text.

| configuration | load s | RAM MB | RTF mean | RTF p95 | first frame p50 s | p95 s | WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 P-cores (0,2,4,6), 2 threads, float32 | 6.8 | 834 | 0.381 | 0.446 | 0.155 | 0.185 | 0.7 % |
| 4 P-cores (0,2,4,6), 2 threads, int8 | 5.3 | 1002 | 0.244 | 0.259 | 0.115 | 0.148 | 1.0 % |

Runtime default: **int8** (`[tts] quantize`).

## B. Streaming replay of the recorded LLM turns

Real token timings from the Phase 1 golden run (Gemma 4 E2B on llama-server, CPU). TTFA is measured from the first token of the spoken text to the first sample handed to the audio device; it includes waiting for the first piece of text. *Underrun*: playback ran dry while synthesis was behind (audible gap). *Starved*: playback waited for the LLM's text (also a gap, but not the TTS's).

| configuration | turns | TTFA p50 s | TTFA p95 s | of which text wait p50 s | first frame after piece p50 s | RTF | turns with underruns | underrun s | starved s | audio s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 P-cores (0,2,4,6), 2 threads, prebuffer 160 ms | 23 | 0.686 | 1.023 | 0.596 | 0.059 | 0.227 | 0 | 0.0 | 0.0 | 101.9 |
| 2 P-cores (0,2), 2 threads, prebuffer 160 ms | 23 | 0.686 | 0.992 | 0.597 | 0.059 | 0.275 | 0 | 0.0 | 0.0 | 103.8 |
| 1 P-core (0), 1 thread, prebuffer 160 ms | 23 | 0.683 | 1.108 | 0.596 | 0.076 | 0.444 | 1 | 0.56 | 0.0 | 102.8 |
| Windows default scheduling (all CPUs), 2 threads, prebuffer 160 ms | 23 | 0.72 | 1.027 | 0.597 | 0.099 | 0.395 | 0 | 0.0 | 0.0 | 103.7 |
| 4 P-cores (0,2,4,6), 2 threads, prebuffer 0 ms | 23 | 0.667 | 0.974 | 0.596 | 0.058 | 0.225 | 0 | 0.0 | 0.0 | 103.4 |
| 4 P-cores (0,2,4,6), 2 threads, prebuffer 80 ms | 23 | 0.664 | 0.991 | 0.597 | 0.058 | 0.224 | 0 | 0.0 | 0.0 | 102.2 |
| 4 P-cores (0,2,4,6), 2 threads, prebuffer 320 ms | 23 | 0.722 | 1.036 | 0.597 | 0.057 | 0.231 | 0 | 0.0 | 0.0 | 103.0 |
