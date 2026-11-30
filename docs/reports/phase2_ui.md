# Phase 2: Slint UI on the GPU and CPU render paths

Generated 2026-11-30 14:14 by `eval/ui_bench.py` on Windows 11 AMD64: 13th Gen Intel(R) Core(TM) i5-13420H, 12/12 usable logical CPUs, 8 physical cores, SMT on, 8 P + 4 E logical CPUs; RAM 4380/16013 MB free; GPU: NVIDIA GeForce RTX 4050 Laptop GPU (discrete); Intel(R) UHD Graphics (integrated).

## A. The UI alone, per renderer and screen

*Lazy* is what runs in the app: Slint draws a frame only when something changed, so an idle screen must show ~0 frames per second. *Full speed* re-renders continuously; its frame rate gives the cost of one frame. CPU is the UI process (100 % = one logical CPU).

| renderer | screen | lazy fps | CPU % | RAM MB | full-speed fps | frame time ms |
|---|---|---:|---:|---:|---:|---:|
| winit-skia | cockpit idle | 0 | 6.7 | 215.1 | 138 | 7.25 |
| winit-skia | cockpit listening (ripples) | 29.4 | 28.0 | 212.9 | 136.7 | 7.32 |
| winit-skia | cockpit alert (pulse) | 29.6 | 12.9 | 213.7 | 123 | 8.13 |
| winit-skia | alignment, live camera | 7.6 | 8.3 | 265.8 | 144 | 6.94 |
| winit-skia | monitoring, live camera + values | 17.6 | 16.5 | 265.8 | 126.7 | 7.89 |
| winit-femtovg | cockpit idle | 0 | 1.3 | 154.4 | 97 | 10.31 |
| winit-femtovg | cockpit listening (ripples) | 29.5 | 9.5 | 154.6 | 142.2 | 7.03 |
| winit-femtovg | cockpit alert (pulse) | 29.5 | 22.1 | 218.4 | 119.5 | 8.37 |
| winit-femtovg | alignment, live camera | 7.5 | 5.8 | 219.0 | 126.5 | 7.91 |
| winit-femtovg | monitoring, live camera + values | 17.5 | 16.1 | 221.0 | 126 | 7.94 |
| winit-software | cockpit idle | 0 | 0.0 | 79.0 | 23.4 | 42.74 |
| winit-software | cockpit listening (ripples) | 29.5 | 25.5 | 78.7 | 15.4 | 64.94 |
| winit-software | cockpit alert (pulse) | 29.5 | 22.5 | 78.8 | 16.6 | 60.24 |
| winit-software | alignment, live camera | 7.5 | 3.4 | 135.6 | 85.8 | 11.66 |
| winit-software | monitoring, live camera + values | 27.5 | 15.0 | 134.6 | 62.4 | 16.03 |

## B. The whole app, winit-software

Golden clip 027_glasses as the camera, the Parakeet sample utterance streamed into the microphone input, replies from llama-server (Gemma 4 E2B, CPU). Driven and checked through Slint's MCP server.

| check | result |
|---|---|
| reached the cockpit from alignment | yes |
| live transcript shown in the cockpit | Well, I don't wish to see it any more, observed Phebe, turning away her eyes. It is certainly very like the old portrait. |
| monitoring shows the live camera image | yes |
| monitoring shows the model state | Alert |
| event log has the driver's words | yes |
| event log has a reply | Companion: That sounds like a familiar scene. Is everything okay with the road ahead? |
| no process left after closing the window | yes |
| clean shutdown logged | yes |
| no panic / traceback | yes |
| transcript on screen after the speech ended | 7.1 s |
| shutdown after closing the window | 1.76 s |

| screen | UI + backend process CPU % | RAM MB | vision process CPU % | RAM MB |
|---|---:|---:|---:|---:|
| cockpit idle | 3.6 | 925.4 | 104.0 | 257.8 |
| cockpit with speech + reply | 91.6 | 976.2 | 103.9 | 258.1 |
| monitoring (live camera) | 28.1 | 1015.6 | 111.7 | 261.6 |

Screenshots: [cockpit](phase2_ui/software_cockpit.png), [transcript](phase2_ui/software_transcript.png), [monitoring](phase2_ui/software_monitoring.png)

## B. The whole app, winit-skia

Golden clip 027_glasses as the camera, the Parakeet sample utterance streamed into the microphone input, replies from llama-server (Gemma 4 E2B, CPU). Driven and checked through Slint's MCP server.

| check | result |
|---|---|
| reached the cockpit from alignment | yes |
| live transcript shown in the cockpit | Well, I don't wish to see it any more, observed Phebe, turning away her eyes. It is certainly very like the old portrait. |
| monitoring shows the live camera image | yes |
| monitoring shows the model state | Alert |
| event log has the driver's words | yes |
| event log has a reply | Companion: That sounds like a very striking image. Are you referring to a specific portrait? |
| no process left after closing the window | yes |
| clean shutdown logged | yes |
| no panic / traceback | yes |
| transcript on screen after the speech ended | 1.67 s |
| shutdown after closing the window | 3.33 s |

| screen | UI + backend process CPU % | RAM MB | vision process CPU % | RAM MB |
|---|---:|---:|---:|---:|
| cockpit idle | 5.6 | 1077.0 | 91.9 | 257.5 |
| cockpit with speech + reply | 37.9 | 1129.6 | 88.6 | 257.2 |
| monitoring (live camera) | 21.2 | 1178.9 | 95.8 | 261.6 |

Screenshots: [cockpit](phase2_ui/skia_cockpit.png), [transcript](phase2_ui/skia_transcript.png), [monitoring](phase2_ui/skia_monitoring.png)
