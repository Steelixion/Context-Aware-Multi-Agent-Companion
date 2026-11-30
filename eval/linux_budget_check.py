"""Phase 4 on Linux: hardware detection, the plan, a CPU quota from a cgroup, and placement of
every thread of a running process. Needs only Python 3.11+ and psutil:

    python3 eval/linux_budget_check.py
    taskset -c 0-3 python3 eval/linux_budget_check.py
    systemd-run --user --scope -q -p CPUQuota=200% python3 eval/linux_budget_check.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import settings  # noqa: E402
from app.system import budget, hardware  # noqa: E402

CHILD = """
import threading, time
for _ in range(3):
    threading.Thread(target=time.sleep, args=(30,), daemon=True).start()
time.sleep(1.5)
threading.Thread(target=time.sleep, args=(30,), daemon=True).start()   # started after the budget
time.sleep(30)
"""


def threads_of(pid: int) -> list[int]:
    return [int(p.name) for p in Path(f"/proc/{pid}/task").iterdir()]


def main() -> int:
    cfg = settings.load()["budget"]
    hw = hardware.detect()
    print("hardware:", hw.summary())
    print("cores:", hw.cores, "| quota:", hw.cpu_quota, "| effective CPUs:", budget.effective_cpus(hw))
    p = budget.plan(hw, cfg)
    print("plan:", p.summary())
    for note in p.notes:
        print("note:", note)
    print("clock probe:", hardware.ClockProbe().sample())

    child = subprocess.Popen([sys.executable, "-c", CHILD])
    try:
        time.sleep(0.8)
        cpus = sorted(hw.usable_cpus)[-2:]
        problems = budget.apply_process(child.pid, cpus, "below_normal")
        time.sleep(1.5)
        affinity = {t: sorted(os.sched_getaffinity(t)) for t in threads_of(child.pid)}
        nice = {t: os.getpriority(os.PRIO_PROCESS, t) for t in affinity}
        checks = {
            "applied without problems": problems == [],
            "all threads (4 old, 1 new) on the chosen CPUs": len(affinity) == 5
                                                            and all(a == cpus for a in affinity.values()),
            "all threads at nice 5": all(n == 5 for n in nice.values()),
            "plan stays inside the usable CPUs": all(set(v) <= set(hw.usable_cpus) for v in p.affinity.values()),
        }
    finally:
        child.kill()
    print(json.dumps(checks, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
