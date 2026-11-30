"""Wake Agent: when the drowsiness gate opens an episode, the LLM takes over the conversation and
tries to wake and re-engage the driver by voice. There is no scripted alarm: every word comes from
the LLM (the deterministic Safety Agent is disabled; app/safety/extension.py is the hook for a
future deterministic layer).

Each turn has two LLM calls with separate jobs:
  * speak: JSON {"say": ...}; the text is streamed to speech sentence by sentence as it arrives;
  * judge: after the driver replied (or failed to reply), a short focused call on just the question
    and the reply (text, latency, words) -> {"assessment": "alert" | "drowsy" | "unsure"}. It runs
    after the reply was generated, while it is being spoken, so it adds no speech latency.
Measured on the golden episodes with scripted replies (docs/reports/phase1_wake_llm.json): one call
doing both dismissed coherent replies only 3-4 times in 9; the focused judge got 9/9 coherent, 9/9
slow and 9/9 missing replies right.
Turns happen when an episode starts or escalates, when the driver replies, and when the driver
has not replied for reply_timeout_s after the companion finished speaking. Model updates during
the episode are added to the LLM's context. For a severe_drowsy candidate the judge decides from
the replies whether it was real (confirmed) or a false positive (dismissed: the episode ends and
monitoring resumes). Everything is logged to SQLite and to data/episodes/<date>.jsonl.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..llm.client import LLMUnavailable

ASSESSMENTS = ("confirmed", "dismissed", "unsure")
SAY_SCHEMA = {"type": "object", "properties": {"say": {"type": "string"}},
              "required": ["say"], "additionalProperties": False}
JUDGE_SCHEMA = {"type": "object",
                "properties": {"assessment": {"type": "string", "enum": ["alert", "drowsy", "unsure"]}},
                "required": ["assessment"], "additionalProperties": False}
JUDGEMENT = {"alert": "dismissed", "drowsy": "confirmed", "unsure": "unsure"}
JUDGE_PROMPT = (
    "You judge whether a car driver is alert from one spoken reply. A drowsiness monitor flagged them, "
    "but the monitor is often wrong; you decide from the reply alone.\n"
    "alert: the reply answers the question with a clear, sensible, specific sentence, started within "
    "about 3 seconds.\n"
    "drowsy: the reply is late (more than about 4 seconds), slurred, confused, off-topic, or only a few "
    "mumbled words; or the driver did not reply.\n"
    "unsure: anything else.\n"
    'Answer only with JSON: {"assessment": "alert|drowsy|unsure"}'
)
_SENT_END = re.compile(r"(?<=[.!?])\s+")
CLASS_WORDS = {"yawn": "yawning", "severe_drowsy": "severe drowsiness (eyes closing / head nodding)"}


def system_prompt(name: str, cls: str, urgency: int) -> str:
    tone = {1: "Calm, warm and clear.",
            2: "Firmer and more direct; keep the driver talking.",
            3: "Urgent and firm (still calm, never panicked): tell the driver plainly to pull over "
               "somewhere safe as soon as possible and take a break."}[urgency]
    return (
        f"You are the voice companion in a car, talking with {name}. The driver monitor has flagged "
        f"possible {CLASS_WORDS.get(cls, cls)}. Your job now is to wake the driver up and keep them "
        "engaged by voice until they are clearly alert.\n"
        "How to talk: at most two short sentences per turn, plain spoken English, no lists, no emojis. "
        "Every turn ends with ONE open question that needs a real, specific answer: start it with What, "
        "Where, Which, How many or Tell me. Never ask a question that can be answered with yes or no "
        "(no 'Are you okay', 'Do you want', 'Can you', 'Would you'). Good examples: 'What is the next "
        "town on your route?', 'Which song should I play next?', 'Tell me what you can see ahead.' "
        "Keep the conversation going. Suggest pulling over or taking a break when the signs persist or "
        "are severe. Never ask the driver to look at a screen. Do not mention cameras, models or "
        "probabilities unless the driver asks.\n"
        f"Urgency now: level {urgency} of 3. {tone}\n"
        'Answer only with JSON: {"say": "<words to speak>"}'
    )


class SayStream:
    """Incrementally extracts the "say" string from streamed JSON, unescaping as it goes: hands
    out the new text as it arrives (take_text, for streaming speech) or complete sentences."""

    _ESC = {'"': '"', "\\": "\\", "/": "/", "b": "", "f": "", "n": " ", "r": " ", "t": " "}

    def __init__(self):
        self.raw = ""
        self._pos: int | None = None      # index in raw where the say string's content starts
        self._done = False
        self._text = ""                     # unescaped say content so far
        self._emitted = 0
        self._taken = 0

    def feed(self, tok: str) -> list[str]:
        self.raw += tok
        if self._pos is None:
            m = re.search(r'"say"\s*:\s*"', self.raw)
            if not m:
                return []
            self._pos = m.end()
        if not self._done:
            self._text, self._done = self._unescape(self.raw[self._pos:])
        return self._sentences(final=self._done)

    def _unescape(self, s: str) -> tuple[str, bool]:
        out, i = [], 0
        while i < len(s):
            ch = s[i]
            if ch == "\\":
                if i + 1 >= len(s):
                    break                   # escape split across tokens: wait for more
                nxt = s[i + 1]
                if nxt == "u":
                    if i + 6 > len(s):
                        break
                    try:
                        out.append(chr(int(s[i + 2:i + 6], 16)))
                    except ValueError:
                        pass
                    i += 6
                    continue
                out.append(self._ESC.get(nxt, nxt))
                i += 2
                continue
            if ch == '"':
                return "".join(out), True
            out.append(ch)
            i += 1
        return "".join(out), False

    def _sentences(self, final: bool) -> list[str]:
        """Complete sentences not yet handed out (everything that is left, if final)."""
        pending = self._text[self._emitted:]
        if final:
            self._emitted = len(self._text)
            chunk = pending
        else:
            ends = list(_SENT_END.finditer(pending))
            if not ends:
                return []
            chunk = pending[:ends[-1].start()]
            self._emitted += ends[-1].end()
        return [p.strip() for p in _SENT_END.split(chunk) if re.search(r"\w", p)]

    def take_text(self) -> str:
        """The say text that arrived since the last call (unescaped; may end mid-word)."""
        new, self._taken = self._text[self._taken:], len(self._text)
        return new

    def finish(self) -> str:
        """The full say text after the stream ended; tolerant of malformed output."""
        try:
            return str(json.loads(self.raw).get("say", ""))
        except (ValueError, AttributeError):
            return self._text

    def remainder(self) -> list[str]:
        """Sentences not yet emitted (e.g. the model forgot the closing quote)."""
        if self._pos is None:
            return []
        return self._sentences(final=True)


@dataclass
class EpisodeContext:
    episode_id: str
    cls: str
    peak: str
    started_wall: float
    start_event: dict
    last_update: dict | None = None
    replies: int = 0
    unanswered: int = 0
    confirmed: bool = False
    closing: bool = False                   # dismissed: waiting for the episode to end, no more prompts
    last_said: str = ""                     # the companion's last line (the question being answered)
    spoke_end: float | None = None          # wall time the companion's last turn finished playing
    history: list = field(default_factory=list)   # chat messages of this episode

    def urgency(self, now: float) -> int:
        level = 1 + (self.peak == "severe_drowsy") + (self.unanswered >= 2 or now - self.started_wall > 60)
        return min(3, level)


class WakeAgent:
    def __init__(self, cfg: dict, bus, session, llm, arbiter, db, decide: Callable[[str, str], None],
                 cancel_companion: Callable[[], None] | None = None, clock=time.time):
        self.cfg, self.bus, self.s, self.llm, self.arbiter, self.db = cfg["agent"], bus, session, llm, arbiter, db
        self.decide, self.cancel_companion, self.clock = decide, cancel_companion, clock
        self.ep: EpisodeContext | None = None
        self.turn: asyncio.Task | None = None
        self._timer: asyncio.Task | None = None
        self._holding = False                  # the timer is waiting out the driver's speech
        self._turn_reason = ""
        root = Path(cfg.get("_data_dir") or Path(cfg.get("_root", ".")) / "data")
        self.jsonl_dir = Path(self.cfg["episodes_jsonl"])
        if not self.jsonl_dir.is_absolute():
            self.jsonl_dir = root / self.jsonl_dir

    @property
    def active(self) -> bool:
        return self.ep is not None

    # ---- lifecycle ----
    async def run(self) -> None:
        q = self.bus.subscribe("drowsiness", maxsize=256)
        while True:
            msg = await q.get()
            try:
                await self.on_event(msg["event"], msg.get("wall_ts", self.clock()))
            except Exception as e:  # noqa: BLE001 - one bad event must not stop the agent
                print(f"[wake] event handling failed: {e}", flush=True)

    async def on_event(self, e: dict, wall: float) -> None:
        kind = e.get("type")
        if kind == "episode_started":
            await self._start(e, wall)
        elif self.ep is None or e.get("episode_id") != self.ep.episode_id:
            return
        elif kind == "episode_escalated":
            self.ep.peak = e["cls"]
            await self._log("model", data=e, ts=wall)
            await self.db.episode_update(self.ep.episode_id, peak_class=e["cls"])
            self._start_turn(driver=None, reason="escalated")
        elif kind == "episode_update":
            self.ep.last_update = e
            await self._log("model", data=e, ts=wall)
        elif kind == "episode_confirmed":
            await self._log("model", data=e, ts=wall)
        elif kind == "episode_ended":
            await self._end(e, wall)

    async def _start(self, e: dict, wall: float) -> None:
        if self.ep is not None:                     # a new episode replaces a stale one
            await self._end(dict(type="episode_ended", reason="replaced", episode_id=self.ep.episode_id), wall)
        self.ep = EpisodeContext(e["episode_id"], e["cls"], e["cls"], wall, e)
        if self.cancel_companion:
            self.cancel_companion()                 # the casual reply in progress gives way
        await self.db.episode_started(self.s.record_id, e["episode_id"], wall, e["cls"], e)
        await self._log("model", data=e, ts=wall)
        self.bus.publish("episode", dict(active=True, episode_id=e["episode_id"], cls=e["cls"]))
        self._start_turn(driver=None, reason="started")

    async def _end(self, e: dict, wall: float) -> None:
        ep = self.ep
        self.ep = None
        self._cancel_timer()
        if self.turn and not self.turn.done():
            # An answer to the driver is still finished: the episode can clear on its own while it
            # is being written, and dropping it would leave the driver talking to silence.
            if self._turn_reason != "reply" or e.get("reason") == "replaced":
                self.turn.cancel()
                self.arbiter.drop_partial()
        await self.db.episode_update(ep.episode_id, ended_at=wall, end_reason=e.get("reason"))
        await self._log("end", data=e, ts=wall, episode=ep)
        self.bus.publish("episode", dict(active=False, episode_id=ep.episode_id, reason=e.get("reason")))

    def abandon_reply(self) -> None:
        """The conversation moved on: drop an answer still being written after its episode ended."""
        if self.ep is None and self.turn is not None and not self.turn.done():
            self.turn.cancel()

    # ---- driver speech (routed here by the CompanionAgent while an episode is open) ----
    def on_driver_speech(self, msg: dict) -> None:
        ep = self.ep
        if ep is None:
            return
        self._cancel_timer()
        if self.turn and not self.turn.done():      # barge-in: the driver talks over the companion
            self.turn.cancel()
            self.arbiter.cancel()
        start = msg.get("speech_start_ts")
        latency = None if ep.spoke_end is None or start is None else round(max(0.0, start - ep.spoke_end), 2)
        ep.replies += 1
        ep.unanswered = 0
        self._start_turn(driver=dict(text=msg.get("text", ""), latency_s=latency,
                                     words=len(str(msg.get("text", "")).split())), reason="reply")

    # ---- the driver's voice (VAD), before any transcript exists ----
    def on_driver_voice(self, speaking: bool) -> None:
        """While the driver is answering, don't count "no reply" and don't talk over them (the
        microphone is muted while the companion speaks, so their answer would be lost)."""
        if self.ep is None:
            return
        waiting = self._timer is not None and not self._timer.done()
        if speaking:
            nudging = (self.turn is not None and not self.turn.done() and self._turn_reason == "no_reply"
                       and not self.arbiter.speaking)
            if nudging:                          # a nudge nobody has heard yet: let the driver speak
                self.turn.cancel()
                self.arbiter.cancel()
                self.ep.unanswered = max(0, self.ep.unanswered - 1)
            if waiting or nudging:               # bounded, so noise can't silence the agent for good
                self._arm_timer(float(self.cfg["reply_hold_max_s"]))
                self._holding = True
        elif waiting and self._holding:          # they stopped: give the transcript time to arrive
            self._arm_timer(float(self.cfg["reply_grace_s"]))

    # ---- turns ----
    def _start_turn(self, driver: dict | None, reason: str) -> None:
        if self.ep is not None and self.ep.closing and driver is None:
            return                                  # dismissed: no more prompts from us
        if self.turn and not self.turn.done():
            self.turn.cancel()
            self.arbiter.drop_partial()           # don't glue the new turn onto half a sentence
        self._turn_reason = reason
        # the turn keeps its episode: it may outlive it (see _end)
        self.turn = asyncio.create_task(self._turn(self.ep, driver, reason), name="wake-turn")

    def _context(self, ep: EpisodeContext, driver: dict | None, reason: str, now: float) -> str:
        upd = ep.last_update or {}
        monitor = dict(
            flagged=ep.cls, most_severe_so_far=ep.peak, seconds_since_start=round(now - ep.started_wall, 1),
            why_this_turn=reason,
            recent_model_outputs=upd.get("output_share"),
            recent_mean_probabilities=upd.get("mean_probs"),
            seconds_since_last_drowsy_agreement=upd.get("seconds_since_agreement"),
            driver_position=(upd.get("snapshot") or ep.start_event.get("snapshot") or {}).get("position"),
            unanswered_prompts=ep.unanswered, driver_replies_so_far=ep.replies,
        )
        return "[monitor] " + json.dumps(dict(monitor=monitor, driver_reply=driver))

    async def _turn(self, ep: EpisodeContext | None, driver: dict | None, reason: str) -> None:
        if ep is None:
            return
        now = self.clock()
        if driver is not None:
            await self._log("driver", text=driver["text"], reply_latency_s=driver["latency_s"], data=driver, episode=ep)
        elif reason == "no_reply":
            await self._log("no_reply", data=dict(unanswered=ep.unanswered), episode=ep)
        ctx = self._context(ep, driver, reason, now)
        question = ep.last_said                     # what the driver was answering (or ignoring)
        msgs = [{"role": "system", "content": system_prompt(self.s.name, ep.peak, ep.urgency(now))},
                *ep.history[-10:], {"role": "user", "content": ctx}]
        parser, gain = SayStream(), float(self.cfg["episode_volume_gain"])
        mid = uuid.uuid4().hex
        self._emit(mid, "", final=False)
        try:
            async for tok in self.llm.stream(msgs, max_tokens=int(self.cfg["turn_max_tokens"]),
                                             temperature=float(self.cfg["temperature"]), json_schema=SAY_SCHEMA):
                parser.feed(tok)
                self.arbiter.push_text(parser.take_text(), gain=gain)     # streamed into the TTS
            parser.remainder()
            self.arbiter.push_text(parser.take_text(), gain=gain)
            self.arbiter.flush()
            say = parser.finish()
            self._emit(mid, say, final=True)
            ep.last_said = say
            ep.history += [{"role": "user", "content": ctx}, {"role": "assistant", "content": parser.raw}]
            await self._log("companion", text=say, data=dict(reason=reason, raw=parser.raw), episode=ep)
            if driver is not None or reason == "no_reply":       # evidence to judge
                await self._apply(await self._judge(ep, question, driver))
        except LLMUnavailable as e:
            # No scripted fallback by design (the LLM is the only responder): report it loudly.
            print(f"[wake] LLM unavailable during an episode: {e}", flush=True)
            self.arbiter.flush()                       # speak whatever had arrived before the drop
            self.bus.publish("agent_error", dict(error="llm_unavailable", episode_id=ep.episode_id))
            await self._log("error", text=str(e), episode=ep)
            self._emit(mid, "", final=True, interrupted=True)
            if self.ep is ep:
                self._arm_timer()
            return
        if self.ep is ep:
            await self._wait_until_spoken()
            ep.spoke_end = self.clock()
            if not ep.closing:
                self._arm_timer()

    async def _judge(self, ep: EpisodeContext, question: str, driver: dict | None) -> str:
        """The focused judgement call: is this reply (or the lack of one) an alert driver's?"""
        msg = json.dumps(dict(question=question or None, driver_reply=driver))
        raw = "".join([t async for t in self.llm.stream(
            [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": msg}],
            max_tokens=24, temperature=0.0, json_schema=JUDGE_SCHEMA)])
        try:
            verdict = str(json.loads(raw).get("assessment", "unsure")).lower()
        except (ValueError, AttributeError):
            verdict = "unsure"
        assessment = JUDGEMENT.get(verdict, "unsure")
        await self._log("assessment", assessment=assessment, text=verdict, data=dict(question=question, reply=driver),
                        episode=ep)
        return assessment

    async def _apply(self, assessment: str) -> None:
        ep = self.ep
        if ep is None:
            return
        if assessment == "dismissed":
            if ep.replies == 0:
                # a dismissal needs evidence: the driver has to have said something
                await self._log("decision", assessment="dismissed", text="ignored: no driver reply yet")
                return
            ep.closing = True
            await self.db.episode_update(ep.episode_id, llm_decision="dismissed", decided_at=self.clock())
            await self._log("decision", assessment="dismissed")
            self.decide(ep.episode_id, "dismiss")
        elif assessment == "confirmed" and not ep.confirmed:
            ep.confirmed = True
            await self.db.episode_update(ep.episode_id, llm_decision="confirmed", decided_at=self.clock())
            await self._log("decision", assessment="confirmed")
            self.decide(ep.episode_id, "confirm")

    async def _wait_until_spoken(self, poll: float = 0.05, limit: float = 60.0) -> None:
        end = time.monotonic() + limit
        while not self.arbiter.idle and time.monotonic() < end:
            await asyncio.sleep(poll)

    # ---- no-reply timer ----
    def _arm_timer(self, delay: float | None = None) -> None:
        self._cancel_timer()
        delay = float(self.cfg["reply_timeout_s"]) if delay is None else delay
        self._timer = asyncio.create_task(self._no_reply(delay), name="wake-no-reply")

    def _cancel_timer(self) -> None:
        if self._timer and not self._timer.done() and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None
        self._holding = False

    async def _no_reply(self, delay: float) -> None:
        await asyncio.sleep(delay)
        if self.ep is not None:
            self.ep.unanswered += 1
            self._start_turn(driver=None, reason="no_reply")

    # ---- output ----
    def _emit(self, mid: str, text: str, final: bool, **extra) -> None:
        m = dict(id=mid, role="assistant", text=text, final=final, ts=self.clock(), source="wake", **extra)
        if final:
            self.s.chat_log = (self.s.chat_log + [m])[-60:]
        self.bus.publish("chat", m)

    async def _log(self, kind: str, *, text: str | None = None, reply_latency_s: float | None = None,
                   assessment: str | None = None, data: dict | None = None, ts: float | None = None,
                   episode: EpisodeContext | None = None) -> None:
        ep = episode or self.ep
        if ep is None:
            return
        ts = ts or self.clock()
        try:
            await self.db.episode_log(ep.episode_id, kind, ts=ts, text=text, reply_latency_s=reply_latency_s,
                                      assessment=assessment, data=data)
        except Exception as e:  # noqa: BLE001
            print(f"[wake] db log failed: {e}", flush=True)
        rec = dict(ts=ts, record_id=self.s.record_id, user_id=self.s.user_id, episode_id=ep.episode_id,
                   cls=ep.cls, peak=ep.peak, kind=kind, text=text, reply_latency_s=reply_latency_s,
                   assessment=assessment, data=data)
        await asyncio.to_thread(self._append_jsonl, rec)

    def _append_jsonl(self, rec: dict) -> None:
        self.jsonl_dir.mkdir(parents=True, exist_ok=True)
        day = time.strftime("%Y-%m-%d", time.localtime(rec["ts"]))
        with open(self.jsonl_dir / f"{day}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
