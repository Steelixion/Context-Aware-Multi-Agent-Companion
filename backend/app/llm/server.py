"""The app's own llama-server: started with the CPU budget's thread counts and placement,
restarted if it dies or stops answering, stopped with the app.

If something already answers at the LLM URL, that server is used as it is (its threads are not
ours to set). Nothing is started for a URL on another machine.
"""
from __future__ import annotations

import asyncio
import ctypes
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..system.budget import Plan, apply_process, fmt_cpus, log_line

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def build_command(cfg: dict, binary: Path, model: Path, url: str, plan: Plan) -> list[str]:
    u = urlparse(url)
    return [str(binary), "-m", str(model),
            "-t", str(plan.threads["llm"]), "-tb", str(plan.threads["llm_batch"]),
            "-c", str(int(cfg["ctx"])), "-np", str(int(cfg["parallel"])),
            "--host", u.hostname or "127.0.0.1", "--port", str(u.port or 8080),
            "--prio", str(int(cfg["prio"])), "--poll", str(int(cfg["poll"])),
            *[str(a) for a in cfg["extra_args"]]]


def _kill_with_parent():
    """Windows: a job object that kills the child if this process dies for any reason."""
    from ctypes import wintypes

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("a", "b", "c", "d", "e", "f")]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    info = EXTENDED()
    info.Basic.LimitFlags = 0x2000                            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not job or not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        return None
    return lambda proc: k32.AssignProcessToJobObject(job, int(proc._handle))


def _linux_preexec():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)         # PR_SET_PDEATHSIG


class LlamaServer:
    def __init__(self, cfg: dict, url: str, plan: Plan | None, root: Path, log_path: Path, log=log_line,
                 apply_budget: bool = True):
        self.cfg, self.url, self.plan, self.root, self.log = cfg, url.rstrip("/"), plan, Path(root), log
        self.log_path = Path(log_path)
        self.apply_budget = apply_budget
        self.proc: subprocess.Popen | None = None
        self.mode = "off"                       # off | external | managed | unavailable | failed
        self.restarts = 0
        self.command: list[str] = []
        self._task: asyncio.Task | None = None
        self._stopping = False
        self._job_assign = None
        self._started_at = 0.0
        self._ready = False

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc and self.proc.poll() is None else None

    def _path(self, value: str) -> Path:
        p = Path(value)
        if not p.is_absolute():
            p = self.root / p
        if sys.platform != "win32" and p.suffix == ".exe":
            p = p.with_suffix("")
        return p

    def _health_url(self) -> str:
        u = urlparse(self.url)
        return f"{u.scheme}://{u.netloc}/health"

    async def healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                return (await c.get(self._health_url())).status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def _port_taken(self) -> bool:
        u = urlparse(self.url)
        with socket.socket() as s:
            s.settimeout(0.5)
            return s.connect_ex((u.hostname or "127.0.0.1", u.port or 8080)) == 0

    async def start(self) -> None:
        if not self.cfg.get("autostart") or os.getenv("DC_LLM_AUTOSTART", "1") == "0" or self.plan is None:
            return
        if urlparse(self.url).hostname not in LOCAL_HOSTS:
            self.mode = "external"
            return
        if self._port_taken():
            self.mode = "external"
            self.log(f"[llm] a server is already listening for {self.url}: using it (the CPU budget does not set its threads)")
            return
        binary, model = self._path(self.cfg["binary"]), self._path(self.cfg["model"])
        missing = [str(p) for p in (binary, model) if not p.is_file()]
        if missing:
            self.mode = "unavailable"
            self.log(f"[llm] cannot start llama-server, missing: {', '.join(missing)}")
            return
        self.mode = "managed"
        self._spawn(binary, model)
        self._task = asyncio.create_task(self._watch(binary, model), name="llama-server-watch")

    def _spawn(self, binary: Path, model: Path) -> None:
        self.command = build_command(self.cfg, binary, model, self.url, self.plan)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        kw: dict = {}
        if sys.platform == "win32":
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW
            self._job_assign = self._job_assign or _kill_with_parent()
        elif sys.platform.startswith("linux"):
            kw["preexec_fn"] = _linux_preexec
        with open(self.log_path, "ab") as out:
            self.proc = subprocess.Popen(self.command, stdout=out, stderr=subprocess.STDOUT, **kw)
        if self._job_assign:
            self._job_assign(self.proc)
        problems = []
        if self.apply_budget:
            problems = apply_process(self.proc.pid, self.plan.affinity["llm"], self.plan.priority["llm"])
        self._started_at, self._ready = time.monotonic(), False
        self.log(f"[llm] llama-server started (pid {self.proc.pid}): -t {self.plan.threads['llm']} "
                 f"-tb {self.plan.threads['llm_batch']}, CPUs {fmt_cpus(self.plan.affinity['llm'])}, "
                 f"{self.plan.priority['llm']} priority" + (f"; {'; '.join(problems)}" if problems else ""))

    async def _watch(self, binary: Path, model: Path) -> None:
        """Restart after a crash or after the health check keeps failing, with growing waits; give
        up after the last wait if it still never became ready."""
        backoff = [float(x) for x in self.cfg["restart_backoff_s"]]
        interval = float(self.cfg["health_interval_s"])
        failures = attempts = 0
        while not self._stopping:
            await asyncio.sleep(1.0 if not self._ready else interval)
            if self._stopping:
                return
            dead = self.proc.poll() is not None
            if not dead:
                if await self.healthy():
                    if not self._ready:
                        self.log(f"[llm] ready after {time.monotonic() - self._started_at:.0f} s")
                    self._ready, failures, attempts = True, 0, 0
                    continue
                if not self._ready and time.monotonic() - self._started_at < float(self.cfg["start_timeout_s"]):
                    continue                                    # still loading the model
                failures += 1
                if failures < int(self.cfg["health_failures"]):
                    continue
                self.log("[llm] llama-server stopped answering: restarting it")
                self._kill()
            else:
                self.log(f"[llm] llama-server exited with code {self.proc.returncode} (log: {self.log_path})")
            if attempts >= len(backoff):
                self.mode = "failed"
                self.log("[llm] giving up on llama-server after repeated failures")
                return
            await asyncio.sleep(backoff[attempts])
            attempts, failures = attempts + 1, 0
            if not self._stopping:
                self.restarts += 1
                self._spawn(binary, model)

    def replace_plan(self, plan: Plan) -> list[str]:
        """A new plan: placement applies now; new thread counts apply at the next restart."""
        old, self.plan = self.plan, plan
        if self.pid is None or not self.apply_budget:
            return []
        problems = apply_process(self.pid, plan.affinity["llm"], plan.priority["llm"])
        if old and old.threads["llm"] != plan.threads["llm"]:
            problems.append(f"llama-server keeps -t {old.threads['llm']} until it is restarted")
        return problems

    def _kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    async def stop(self) -> None:
        self._stopping = True
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await asyncio.to_thread(self._kill)
