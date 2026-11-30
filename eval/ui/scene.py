"""One UI scene for the benchmark (run as a child process): the real app.slint, with UiState set
from a JSON scene and, optionally, live camera frames from a golden clip fed at the preview rate
and the model probabilities changing at the UI refresh rate, like the running app does.

    python eval/ui/scene.py <scene.json> <seconds>
Prints Slint's own frame statistics when SLINT_DEBUG_PERFORMANCE is set.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    scene = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    seconds = float(sys.argv[2])
    import slint
    w = slint.load_file(str(ROOT / "backend" / "app" / "ui" / "slint" / "app.slint")).AppWindow()
    st = w.UiState
    for k, v in scene.get("state", {}).items():
        setattr(st, k, slint.ListModel(v) if isinstance(v, list) else v)
    frames = []
    if scene.get("camera_clip"):
        import cv2
        cap = cv2.VideoCapture(scene["camera_clip"])
        for _ in range(60):
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (480, 360), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(cv2.flip(f, 1), cv2.COLOR_BGR2RGB))
        cap.release()
        st.camera_live = True
    timers = []
    if frames:
        n = [0]

        def next_frame():
            st.camera = slint.Image.load_from_array(frames[n[0] % len(frames)])
            n[0] += 1
        t = slint.Timer()
        t.start(slint.TimerMode.Repeated, timedelta(seconds=1 / float(scene.get("camera_hz", 7.5))), next_frame)
        timers.append(t)
    if scene.get("live_values"):
        k = [0]

        def values():
            k[0] += 1
            p = 0.5 + 0.45 * math.sin(k[0] / 7)
            st.p_severe, st.p_alert, st.p_yawn = p, 1 - p, 0.05
        t = slint.Timer()
        t.start(slint.TimerMode.Repeated, timedelta(milliseconds=100), values)
        timers.append(t)
    if scene.get("state", {}).get("orb_state", "idle") != "idle":
        import time as _time
        t0 = _time.perf_counter()

        def tick():
            st.anim_t = (_time.perf_counter() - t0) % 3600.0
        t = slint.Timer()
        t.start(slint.TimerMode.Repeated, timedelta(seconds=1 / float(scene.get("animation_hz", 30))), tick)
        timers.append(t)
    w.show()
    slint.Timer.single_shot(timedelta(seconds=seconds), slint.quit_event_loop)
    slint.run_event_loop()


if __name__ == "__main__":
    main()
