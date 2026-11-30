"""Start the driver companion.

    python -m app.main                 # the Slint UI (default)
    DC_UI=none python -m app.main      # headless: no window (tests, load runs)
    DC_HTTP_API=1 ...                  # also serve the HTTP/WebSocket API (evaluation harness)
    DC_UI=web python -m app.main       # the previous web dashboard through the HTTP API only

Threads in the main process (the vision process and the LLM server run beside it):
  * main thread: the Slint event loop and the UI (presenter + view)
  * "backend" thread: the asyncio runtime (agents, speech, database, optional HTTP API)
The two only talk through `call_soon_threadsafe`: backend bus messages are handed to the UI
thread, UI commands to the backend loop. Closing the window stops the runtime on its own loop,
so every task, connection and the vision process shut down cleanly.
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import sys
import threading


def _log(line: str) -> None:
    print(line, flush=True)


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def run_web(cfg) -> None:
    import uvicorn

    from .api.server import create_app
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="info")


async def _serve_http(cfg, rt):
    import uvicorn

    from .api.server import create_app
    server = uvicorn.Server(uvicorn.Config(create_app(cfg, rt), host=cfg.host, port=cfg.port, log_level="warning"))
    await server.serve()


def run_headless(cfg) -> None:
    from .runtime import Runtime

    async def main():
        rt = Runtime(cfg, http_previews=_env_bool("DC_HTTP_API"))
        await rt.start()
        try:
            if _env_bool("DC_HTTP_API"):
                await _serve_http(cfg, rt)
            else:
                await asyncio.Event().wait()
        finally:
            await rt.stop()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


class BackendThread:
    """The asyncio runtime on its own thread and loop."""

    def __init__(self, rt, cfg, http: bool):
        self.rt, self.cfg, self.http = rt, cfg, http
        self.loop = asyncio.new_event_loop()
        self.started = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="backend", daemon=True)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self.rt.start())
            if self.http:
                self.rt.tasks.append(self.loop.create_task(_serve_http(self.cfg, self.rt), name="http-api"))
        except BaseException as e:  # noqa: BLE001
            self.error = e
        finally:
            self.started.set()
        if self.error is None:
            self.loop.run_forever()

    def start(self) -> None:
        self.thread.start()

    def call(self, fn, *args) -> None:
        """Run fn(*args) on the backend loop (from the UI thread)."""
        self.loop.call_soon_threadsafe(fn, *args)

    def stop(self, timeout: float = 30.0) -> None:
        if not self.thread.is_alive() and not self.started.is_set():
            return                                         # never started
        self.started.wait(120)                             # the window was closed during start-up
        if self.error is None and self.started.is_set():
            fut = asyncio.run_coroutine_threadsafe(self.rt.stop(), self.loop)
            try:
                fut.result(timeout)
            except Exception as e:  # noqa: BLE001
                _log(f"[main] shutdown problem: {e!r}")
            self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)


class ThreadSafePort:
    """The presenter's BackendPort, marshalled onto the backend loop."""

    def __init__(self, backend: BackendThread):
        self.b = backend

    def start_enrollment(self):
        self.b.call(self.b.rt.start_enrollment)

    def cancel_enrollment(self):
        self.b.call(self.b.rt.cancel_enrollment)

    def cancel_speech(self):
        self.b.call(self.b.rt.cancel_speech)

    def clear_memory(self):
        self.b.call(self.b.rt.clear_memory)


def run_slint(cfg) -> None:
    from . import settings as app_settings
    from .system import hardware
    from .ui import renderer

    s = app_settings.load()
    hw = hardware.detect()
    _log(f"[system] {hw.summary()}")
    choice = renderer.select(s["ui"], hw, cache_path=cfg.data_dir / "ui_renderer.json", log=_log)
    os.environ["SLINT_BACKEND"] = choice.backend          # before slint is imported
    if s["ui"].get("fullscreen"):
        os.environ.setdefault("SLINT_FULLSCREEN", "1")

    import slint

    from .runtime import Runtime
    from .ui.presenter import Presenter
    from .ui.view import SlintView

    rt = Runtime(cfg, ui_frames=True, http_previews=_env_bool("DC_HTTP_API"))
    backend = BackendThread(rt, cfg, _env_bool("DC_HTTP_API"))
    llm_name = os.path.basename(cfg.llm_model) if cfg.llm_model not in ("", "local") else "local llama.cpp"
    presenter = Presenter(ThreadSafePort(backend), renderer=f"{choice.backend} ({'GPU' if choice.gpu else 'CPU'})",
                          llm_name=llm_name)
    view = SlintView(presenter, None, s["ui"])

    async def ui_main():
        ui_loop = asyncio.get_running_loop()
        view.apply()
        view.show()                                        # at once, showing "Starting the camera…"
        backend.start()
        await asyncio.to_thread(backend.started.wait)
        if backend.error is not None:
            _log(f"[main] the backend failed to start: {backend.error!r}")
            presenter.handle("agent_error", dict(error="backend_failed"))
            return
        async def forward():                               # runs on the backend loop
            q = rt.bus.subscribe("*", maxsize=1024)
            while True:
                topic, msg = await q.get()
                ui_loop.call_soon_threadsafe(presenter.handle, topic, msg)
        backend.call(lambda: rt.tasks.append(backend.loop.create_task(forward(), name="ui-forward")))
        view.frames = rt.frames
        presenter.tts_name = rt.arbiter.engine_name + ("" if rt.tts.ready.is_set() else " (loading)")
        presenter.start(rt.calibration, rt.llm_online, rt.listener.engine if rt.listener else "off")
        view.apply()

    slint.run_event_loop(ui_main())                        # returns when the window is closed
    _log("[ui] window closed, stopping the backend")
    backend.stop()
    _log("[main] stopped")


def main() -> None:
    from . import settings as app_settings
    from .system import budget
    if os.getenv("DC_BUDGET", "1") != "0":          # before numpy or torch are imported
        done = budget.apply_env(app_settings.load()["budget"])
        if done:
            _log(f"[budget] thread pools: {', '.join(done)}")
    from .config import Config
    cfg = Config()
    mode = os.getenv("DC_UI", "slint").strip().lower()
    if mode == "web":
        run_web(cfg)
    elif mode in ("none", "headless"):
        run_headless(cfg)
    else:
        run_slint(cfg)


if __name__ == "__main__":
    mp.freeze_support()
    main()
