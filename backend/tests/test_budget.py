"""The CPU budget: tiers, shares and placement on different machines, the load-shedding governor,
the vision watchdog, the llama-server supervisor (against a fake server), preemptible memory
extraction and the bounded audio queue."""
import asyncio
import os
import queue
import socket
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from app import settings as app_settings
from app.agents.memory import MemoryAgent
from app.audio.stt import SpeechListener
from app.llm import server as llm_server
from app.system import budget
from app.system.hardware import Hardware, cgroup_quota
from app.system.monitor import ResourceMonitor, VisionStats

CFG = app_settings.load()["budget"]
SERVER_CFG = app_settings.load()["llm"]["server"]


def machine(perf_cores=4, smt=True, eff=4, usable=None, quota=None) -> Hardware:
    """perf_cores P-cores (2 threads each when smt), then `eff` single-thread E-cores; numbered
    like Windows numbers this laptop."""
    cores, n = [], 0
    for _ in range(perf_cores):
        width = 2 if smt else 1
        cores.append(list(range(n, n + width)))
        n += width
    perf = [c for g in cores for c in g] if eff else []
    efficiency = list(range(n, n + eff))
    cores += [[c] for c in efficiency]
    all_cpus = list(range(n + eff))
    usable = all_cpus if usable is None else usable
    return Hardware(os="Test", os_release="1", machine="x86_64", logical_cpus=len(all_cpus), usable_cpus=usable,
                    cpu_quota=quota, physical_cores=len(cores), smt=smt,
                    perf_cpus=[c for c in perf if c in usable], eff_cpus=[c for c in efficiency if c in usable],
                    cores=[g for g in ([c for c in g if c in usable] for g in cores) if g])


# ------------------------------------------------------------------ the plan
def test_this_laptop_shape_gets_vision_a_whole_p_core_and_speech_the_other_p_cores():
    p = budget.plan(machine(), CFG)
    assert p.tier == "12+" and p.cpus == 12
    assert (p.threads["llm"], p.threads["stt"], p.threads["tts"], p.threads["vision"]) == (4, 2, 2, 1)
    assert p.affinity["vision"] == [6, 7]                        # both threads of the last P-core
    assert p.affinity["main"] == list(range(6))                  # the other P-cores
    assert p.affinity["llm"] == [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]
    assert p.priority == dict(main="normal", vision="above_normal", llm="below_normal")


@pytest.mark.parametrize("cpus,tier,llm,stt,tts,exclusive", [
    ([0, 2], "2", 1, 1, 1, False),
    ([0, 2, 4, 6], "4", 2, 1, 1, True),
    ([0, 2, 4, 6, 8, 9], "6-8", 3, 1, 1, True),
    ([0, 2, 4, 6, 8, 9, 10, 11], "6-8", 4, 2, 2, True),
])
def test_smaller_cpu_sets(cpus, tier, llm, stt, tts, exclusive):
    p = budget.plan(machine(usable=cpus), CFG)
    assert (p.tier, p.threads["llm"], p.threads["stt"], p.threads["tts"]) == (tier, llm, stt, tts)
    assert (p.affinity["vision"] != cpus) == exclusive
    for process, chosen in p.affinity.items():
        assert chosen and set(chosen) <= set(cpus), process
    if exclusive:
        assert not set(p.affinity["vision"]) & set(p.affinity["llm"])
        assert not set(p.affinity["vision"]) & set(p.affinity["main"])


def test_two_physical_cores_with_four_threads_do_not_give_one_to_vision():
    p = budget.plan(machine(usable=[0, 1, 2, 3]), CFG)
    assert p.tier == "4" and p.affinity["vision"] == p.affinity["llm"] == [0, 1, 2, 3]


def test_llm_share_is_capped_whatever_its_weight():
    cfg = dict(CFG, shares=dict(CFG["shares"], llm=dict(weight=100, min=1, max=64)))
    assert budget.share_threads(cfg, 8)["llm"] == 4              # llm_max_share 0.5


def test_vision_can_be_given_an_efficiency_core_but_never_the_only_one():
    cfg = dict(CFG, vision_prefers="efficiency")
    assert budget.plan(machine(), cfg).affinity["vision"] == [11]
    assert budget.plan(machine(perf_cores=4, eff=1), cfg).affinity["vision"] == [6, 7]
    assert budget.plan(machine(perf_cores=4, eff=0), CFG).affinity["vision"] == [6, 7]   # no hybrid: last core


def test_a_cgroup_quota_limits_the_thread_counts():
    p = budget.plan(machine(quota=2.5), CFG)
    assert p.cpus == 2 and p.tier == "2" and p.threads["llm"] == 1
    assert p.threads["llm_batch"] == 2                           # prompt threads follow the quota too
    assert any("quota" in n for n in p.notes)


def test_cgroup_quota_is_found_on_the_process_group_or_any_parent(tmp_path):
    root = tmp_path / "cgroup"
    leaf = root / "user.slice" / "app.scope"
    leaf.mkdir(parents=True)
    membership = tmp_path / "self"
    membership.write_text("0::/user.slice/app.scope\n")
    assert cgroup_quota(root, membership) is None
    (leaf / "cpu.max").write_text("max 100000\n")
    (root / "user.slice" / "cpu.max").write_text("400000 100000\n")
    assert cgroup_quota(root, membership) == 4.0                   # a parent's limit
    (leaf / "cpu.max").write_text("200000 100000\n")
    assert cgroup_quota(root, membership) == 2.0                   # the tightest wins
    membership.write_text("0::/\n")                               # a container: the mount root is its group
    (root / "cpu.max").write_text("150000 100000\n")
    assert cgroup_quota(root, membership) == 1.5


def test_one_cpu_still_gives_a_plan():
    p = budget.plan(machine(perf_cores=1, smt=False, eff=0), CFG)
    assert p.affinity == dict(vision=[0], llm=[0], main=[0]) and p.threads["llm"] == 1


def test_thread_env_does_not_override_the_user(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    done = budget.apply_env(CFG)
    assert os.environ["OMP_NUM_THREADS"] == "7" and os.environ["MKL_NUM_THREADS"] == "1"
    assert not any(d.startswith("OMP") for d in done)


def test_apply_process_sets_affinity_and_priority_on_a_real_child():
    import psutil
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        first = psutil.Process(child.pid).cpu_affinity()[:1]
        problems = budget.apply_process(child.pid, first, "below_normal")
        assert problems == []
        # the venv's python.exe is a launcher on Windows: the process we started is the one set
        assert psutil.Process(child.pid).cpu_affinity() == first
        assert budget.apply_process(99999999, first, "normal")       # a missing process: reported, not raised
    finally:
        child.kill()


# ------------------------------------------------------------------ governor
def test_governor_sheds_in_order_after_sustained_overload_and_returns_with_hysteresis():
    g = budget.Governor(CFG["governor"], 1000 / 15)
    assert not g.update(0.0, 70.0, 12.0, 0.0)                    # not sustained yet
    assert g.update(3.0, 70.0, 12.0, 0.0) and g.active == ["previews"]
    assert not g.update(4.0, 70.0, 12.0, 0.0)
    assert g.update(7.0, 70.0, 12.0, 0.0) and g.active == ["previews", "ui_rate"]
    for t in (8.0, 20.0, 27.0):
        assert not g.update(t, 30.0, 15.0, 0.0)                  # healthy, not long enough
    assert g.update(28.0, 30.0, 15.0, 0.0) and g.active == ["previews"]


def test_governor_holds_between_thresholds_and_reacts_to_a_late_event_loop():
    g = budget.Governor(CFG["governor"], 1000 / 15)
    for t in range(10):
        assert not g.update(float(t), 55.0, 15.0, 0.0)           # between low and high
    g.update(20.0, None, None, 0.5)
    assert g.update(23.0, None, None, 0.5) and "event loop" in g.reason


def test_governor_stops_at_the_last_step():
    g = budget.Governor(CFG["governor"], 1000 / 15)
    for t in range(0, 100):
        g.update(float(t), 90.0, 8.0, 0.0)
    assert g.level == len(CFG["governor"]["steps"])
    assert g.active[-1] == "background_llm"


# ------------------------------------------------------------------ vision stats and watchdog
def test_vision_rate_uses_the_frame_counter_and_falls_when_frames_stop():
    v = VisionStats(6.0)
    for i in range(0, 91, 5):                                    # 15 fps, 4 of 5 messages dropped
        v.add(i / 15, i, 20.0)
    fps, p95 = v.read(6.0)
    assert fps == pytest.approx(15.0, abs=0.1) and p95 == 20.0
    assert v.read(9.0)[0] < 11
    v.add(9.1, 1, 20.0)                                          # restarted process: counter went back
    assert v.read(9.2) == (None, None)


def test_watchdog_restarts_a_silent_vision_process_and_gives_up_after_the_limit():
    restarts, errors = [], []
    rt = SimpleNamespace(alive=True, bus=SimpleNamespace(publish=lambda t, m: errors.append((t, m))))
    rt.vision_alive = lambda: rt.alive
    rt.restart_vision = lambda: restarts.append(1)
    m = ResourceMonitor(rt, CFG, 1000 / 15, log=lambda s: None)
    t0 = m.vision_started_at
    m.check_vision(t0 + 30)                                      # still loading: within the grace
    assert not restarts
    m.vision.add(t0 + 31, 1, 20.0)
    m.check_vision(t0 + 35)
    assert not restarts
    m.check_vision(t0 + 31 + CFG["watchdog"]["vision_timeout_s"] + 1)
    assert len(restarts) == 1
    rt.alive = False
    for k in range(10):
        m.check_vision(t0 + 100 + k)
    assert len(restarts) == CFG["watchdog"]["max_restarts"]
    assert errors == [("agent_error", dict(error="vision_failed"))]


# ------------------------------------------------------------------ llama-server supervisor
def test_command_carries_the_budget_and_the_cpu_only_flags():
    p = budget.plan(machine(), CFG)
    cmd = llm_server.build_command(SERVER_CFG, "bin", "model.gguf", "http://127.0.0.1:8080/v1", p)
    flags = dict(zip(cmd[1::2], cmd[2::2]))
    assert flags["-t"] == "4" and flags["-tb"] == "4" and flags["--port"] == "8080" and flags["--prio"] == "-1"
    text = " ".join(cmd)
    assert "--device none" in text and "-ngl 0" in text and "--no-mmproj" in text and "--reasoning off" in text


FAKE = textwrap.dedent("""
    import sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
        def log_message(self, *a): pass
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
""")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def supervisor(tmp_path, monkeypatch, port, script=FAKE, **over):
    fake = tmp_path / "fake_llama.py"
    fake.write_text(script, encoding="utf-8")
    monkeypatch.setenv("DC_LLM_AUTOSTART", "1")
    monkeypatch.setattr(llm_server, "build_command",
                        lambda cfg, b, m, url, plan: [sys.executable, str(fake), str(port)])
    cfg = dict(SERVER_CFG, binary=sys.executable, model=str(fake), health_interval_s=0.2, health_failures=2,
               restart_backoff_s=[0.1, 0.1], start_timeout_s=10.0, **over)
    logs = []
    s = llm_server.LlamaServer(cfg, f"http://127.0.0.1:{port}/v1", budget.plan(machine(), CFG), tmp_path,
                               tmp_path / "server.log", log=logs.append, apply_budget=False)
    return s, logs


async def until(condition, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if await condition() if asyncio.iscoroutinefunction(condition) else condition():
            return True
        await asyncio.sleep(0.1)
    return False


def test_supervisor_starts_restarts_after_a_crash_and_stops_the_server(tmp_path, monkeypatch):
    async def go():
        s, logs = supervisor(tmp_path, monkeypatch, free_port())
        await s.start()
        assert s.mode == "managed"
        assert await until(s.healthy)
        first = s.pid
        s.proc.kill()                                            # a crash
        assert await until(lambda: s.pid not in (None, first))
        assert await until(s.healthy) and s.restarts == 1
        last = s.proc
        await s.stop()
        assert last.poll() is not None and not await s.healthy()
    asyncio.run(go())


def test_supervisor_gives_up_on_a_server_that_never_comes_up(tmp_path, monkeypatch):
    async def go():
        s, logs = supervisor(tmp_path, monkeypatch, free_port(), script="raise SystemExit(3)")
        await s.start()
        assert await until(lambda: s.mode == "failed")
        assert s.restarts == 2 and any("exited with code 3" in line for line in logs)
        await s.stop()
    asyncio.run(go())


def test_supervisor_uses_a_server_that_is_already_there_and_respects_the_off_switch(tmp_path, monkeypatch):
    async def go():
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            s, _ = supervisor(tmp_path, monkeypatch, other.getsockname()[1])
            await s.start()
            assert s.mode == "external" and s.pid is None
        s, _ = supervisor(tmp_path, monkeypatch, free_port())
        monkeypatch.setenv("DC_LLM_AUTOSTART", "0")
        await s.start()
        assert s.mode == "off" and s.pid is None
        await s.stop()
    asyncio.run(go())


# ------------------------------------------------------------------ memory extraction gives way
def test_memory_extraction_is_preempted_and_done_later(monkeypatch):
    calls = []

    async def extract(self, turns):
        calls.append(list(turns))
        await asyncio.sleep(30 if len(calls) == 1 else 0)

    async def go():
        session = SimpleNamespace(turn_queue=[dict(user=f"u{i}", assistant="a") for i in range(4)])
        agent = MemoryAgent(SimpleNamespace(memory_extract_every=4, memory_idle_seconds=999), None, session,
                            None, None)
        monkeypatch.setattr(MemoryAgent, "_extract", extract)
        allowed = [False]
        agent.allowed = lambda: allowed[0]
        real_sleep = asyncio.sleep
        monkeypatch.setattr("app.agents.memory.asyncio.sleep",
                            lambda s: real_sleep(0.01 if s == 2.0 else s))
        task = asyncio.create_task(agent.run())
        await real_sleep(0.1)
        assert not calls                                         # not while the LLM is needed
        allowed[0] = True
        assert await until(lambda: len(calls) == 1, 5)
        allowed[0] = False
        assert agent.preempt()
        await real_sleep(0.1)
        assert agent.cursor == 0                                 # nothing lost
        allowed[0] = True
        assert await until(lambda: len(calls) == 2, 5)
        assert calls[1] == calls[0] and not agent.preempt()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(go())


# ------------------------------------------------------------------ backpressure
def test_audio_queue_drops_the_oldest_block_and_counts_it():
    listener = SpeechListener(None, None, SimpleNamespace(speaking=False), None, "", None, source="stream",
                              audio_queue_s=0.2)
    q = listener._stream_q
    assert q.maxsize == 4                                        # 50 ms blocks
    for i in range(7):
        listener._put_latest(q, i)
    assert [q.get_nowait() for _ in range(q.qsize())] == [3, 4, 5, 6]
    assert listener.dropped_audio_s == pytest.approx(0.15)
    with pytest.raises(queue.Empty):
        q.get_nowait()
