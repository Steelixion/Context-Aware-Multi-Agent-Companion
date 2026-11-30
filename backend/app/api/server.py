from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import Config, ROOT
from ..runtime import Runtime

DIST = ROOT / "dashboard" / "dist"


class Profile(BaseModel):
    display_name: str
    lang: str = "en"


class SimMode(BaseModel):
    mode: str


class ChatIn(BaseModel):
    text: str
    lang: str | None = None
    emotion: str | None = None


class MemoryIn(BaseModel):
    text: str
    category: str = "other"
    topic: str = ""


def create_app(cfg: Config | None = None, rt: Runtime | None = None) -> FastAPI:
    """The HTTP/WebSocket API (evaluation harness, the old web dashboard). With `rt`, it serves an
    already running runtime (the Slint app owns its lifecycle); without, it runs its own."""
    cfg = cfg or Config()
    owns = rt is None
    rt = rt or Runtime(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if owns:
            await rt.start()
        yield
        if owns:
            await rt.stop()

    app = FastAPI(title="Driver Companion", lifespan=lifespan)

    @app.get("/api/session")
    async def session():
        s = rt.session
        return dict(user_id=s.user_id, name=s.name, lang=s.lang, record_id=s.record_id,
                    vision_mode=cfg.vision_mode, mic=cfg.enable_mic, tts=rt.arbiter.engine_name,
                    stt=rt.listener.engine if rt.listener else "off",
                    embedder=rt.embedder.name, llm_online=rt.llm_online)

    @app.post("/api/profile")
    async def profile(p: Profile):
        await rt.db.update_user(rt.session.user_id, p.display_name, p.lang)
        rt.session.name, rt.session.lang = p.display_name, p.lang
        return {"ok": True}

    @app.get("/api/history")
    async def history():
        uid = rt.session.user_id
        return dict(records=await rt.db.list_records(uid), logs=await rt.db.recent_logs(uid, 60))

    @app.get("/api/memories")
    async def memories():
        return await rt.store.list(rt.session.user_id)

    @app.post("/api/memories")
    async def add_memory(m: MemoryIn):
        added = await rt.store.add(rt.session.user_id, m.text, m.category, m.topic)
        return {"added": added}

    @app.delete("/api/memories/{memory_id}")
    async def del_memory(memory_id: str):
        await rt.store.delete(rt.session.user_id, memory_id)
        return {"ok": True}

    @app.get("/api/calibration")
    async def calibration():
        return rt.calibration

    @app.post("/api/calibrate")
    async def calibrate():
        """Start a new calibration: look ahead normally for ~10 s."""
        rt.calibrate()
        return {"ok": True}

    @app.post("/api/sim")
    async def sim(m: SimMode):
        if cfg.vision_mode != "sim":
            raise HTTPException(400, "simulator only available when DC_VISION_MODE=sim")
        rt.set_sim(m.mode)
        return {"ok": True}

    @app.post("/api/chat")
    async def chat(c: ChatIn):
        rt.bus.publish("speech", dict(text=c.text, lang=c.lang or rt.session.lang,
                                      emotion=c.emotion or rt.session.emotion, source="text"))
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q = rt.bus.subscribe("*", maxsize=200)
        s = rt.session
        # status changes after this arrive as 'stt' events on the same (ordered) socket
        stt = rt.listener.engine if rt.listener else "off"
        await sock.send_text(json.dumps(dict(type="snapshot", chat=s.chat_log,
                                             name=s.name, lang=s.lang, stt=stt, llm_online=rt.llm_online,
                                             calibration=rt.calibration)))

        async def sender():
            last_tel = 0.0
            while True:
                topic, msg = await q.get()
                if topic == "telemetry":
                    if msg["ts"] - last_tel < 0.09:
                        continue
                    last_tel = msg["ts"]
                await sock.send_text(json.dumps(dict(type=topic, data=msg)))

        send_task = asyncio.create_task(sender())
        try:
            while True:
                try:
                    data = json.loads(await sock.receive_text())
                except ValueError:
                    continue                      # ignore malformed messages, keep the socket
                if not isinstance(data, dict):
                    continue
                text = data.get("text")
                if data.get("type") == "chat" and isinstance(text, str) and text.strip():
                    rt.bus.publish("speech", dict(text=text.strip(), lang=data.get("lang") or s.lang,
                                                  emotion=data.get("emotion") or s.emotion, source="text"))
                elif data.get("type") == "sim" and cfg.vision_mode == "sim":
                    rt.set_sim(str(data.get("mode", "normal")))
                elif data.get("type") == "calibrate":
                    rt.calibrate()
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()
            rt.bus.unsubscribe("*", q)

    @app.websocket("/ws/audio")
    async def ws_audio(sock: WebSocket):
        """Streamed microphone (DC_ENABLE_MIC=1, DC_MIC_SOURCE=stream): binary messages of
        16 kHz mono int16 little-endian PCM, sent in real time. One sender at a time."""
        await sock.accept()
        lst = rt.listener
        if lst is None or lst.source != "stream":
            await sock.close(code=1008, reason="streamed audio needs DC_ENABLE_MIC=1 and DC_MIC_SOURCE=stream")
            return
        try:
            while True:
                data = await sock.receive_bytes()
                if len(data) % 2:
                    continue                      # not int16 PCM: ignore, keep the socket
                pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                lst.feed(pcm)
        except (WebSocketDisconnect, KeyError):   # KeyError: a text frame where bytes were expected
            pass

    if DIST.exists():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/{path:path}")
        async def spa(path: str):
            root = DIST.resolve()
            f = (root / path).resolve()
            if f.is_file() and root in f.parents and f.name != "index.html":   # never outside dist/
                return FileResponse(f)
            # index.html must be revalidated, or browsers keep loading the previous build's bundle
            return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})

    return app
