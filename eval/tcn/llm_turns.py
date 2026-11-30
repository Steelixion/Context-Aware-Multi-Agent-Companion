"""LLM-in-the-loop check on golden episodes, and realistic token streams for the TTS work.

For every episode the golden replay opens (test clips), the real Wake Agent runs three turns against
a local LLM server: the opening turn, a scripted driver reply, and then one "no reply" turn. The
driver replies are scripted per episode (cycled): coherent, slow and slurred, or none. Recorded:
the LLM's assessment per turn (does it dismiss coherent replies and confirm slow / missing ones?),
time to first token, tokens per second, and every token with its arrival time
(docs/reports/phase1_wake_turns.jsonl), so Phase 3 can replay real streams into the TTS.
"""
from __future__ import annotations

import asyncio
import copy
import json
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("coherent", "slow", "none")
COHERENT = ["I'm heading home to Lahore, about forty minutes left, and the road is quite empty tonight.",
            "We just passed the toll plaza, the next exit is for the motorway service area.",
            "I can see a blue truck ahead of me and the sign for Rawalpindi coming up.",
            "I'm listening to the cricket commentary, Pakistan needs twenty runs from two overs."]
SLOW = ["uh... what... yeah", "mm... fine... I'm", "the road... uh", "yeah... yeah"]


class Recorder:
    """Wraps an LLMClient and keeps every token with its arrival time."""

    def __init__(self, llm):
        self.llm, self.turns = llm, []

    async def stream(self, messages, **kw):
        rec = dict(start=time.perf_counter(), tokens=[])
        self.turns.append(rec)
        async for tok in self.llm.stream(messages, **kw):
            rec["tokens"].append((round(time.perf_counter() - rec["start"], 4), tok))
            yield tok


class Speaker:
    """Stands in for the audio arbiter: keeps each spoken turn (text pushed between flushes)."""

    def __init__(self):
        self.said, self.idle, self.speaking, self._buf = [], True, False, ""

    def push_text(self, text, gain=1.0):
        self._buf += text

    def flush(self):
        if self._buf.strip():
            self.said.append(self._buf.strip())
        self._buf = ""

    async def say(self, text, lang="en", gain=1.0):
        self.push_text(text)
        self.flush()

    def drop_partial(self):
        self._buf = ""

    def cancel(self):
        self._buf = ""


async def run_episodes(starts: list[dict], cfg: dict, llm_url: str, llm_model: str, out_jsonl: Path) -> dict:
    from app.agents.wake import WakeAgent
    from app.bus import Bus
    from app.db.relational import Database
    from app.llm.client import LLMClient
    from app.state import Session
    llm = LLMClient(llm_url, llm_model, cfg["llm"]["request_extra"])
    if not await llm.available():
        raise SystemExit(f"LLM server not reachable at {llm_url}")
    cfg = copy.deepcopy(cfg)
    cfg["agent"]["reply_timeout_s"] = 3600.0          # turns are driven explicitly below
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        cfg["agent"]["episodes_jsonl"] = str(Path(tmp) / "ep")
        db = Database(Path(tmp) / "t.db")
        await db.open()
        uid = await db.create_user("Sam")
        rid = await db.start_record(uid)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(out_jsonl, "w", encoding="utf-8") as fh:
            for n, start in enumerate(starts):
                profile = PROFILES[n % len(PROFILES)]
                rec, spk, decisions = Recorder(llm), Speaker(), []
                agent = WakeAgent(cfg, Bus(), Session(uid, rid, name="Sam"), rec, spk, db,
                                  decide=lambda eid, a: decisions.append(a))
                ev = dict(start, episode_id=f"{start['clip']}_{n}")
                await agent.on_event(ev, time.time())
                await agent.turn
                assessments = []
                if profile != "none":
                    text = (COHERENT if profile == "coherent" else SLOW)[n % 4]
                    agent.ep.spoke_end = time.time()
                    agent.on_driver_speech(dict(text=text, speech_start_ts=time.time() + (0.8 if profile == "coherent" else 6.0)))
                    await agent.turn
                if agent.ep is not None:
                    agent.ep.unanswered += 1
                    agent._start_turn(driver=None, reason="no_reply")
                    await agent.turn
                verdicts = []
                for t in rec.turns:
                    raw = "".join(tok for _, tok in t["tokens"])
                    try:
                        obj = json.loads(raw)
                    except ValueError:
                        obj = {}
                    kind = "judge" if "assessment" in obj else "say"
                    if kind == "judge":
                        verdicts.append(obj["assessment"])
                    toks = t["tokens"]
                    ttft = toks[0][0] if toks else None
                    tps = (len(toks) - 1) / (toks[-1][0] - toks[0][0]) if len(toks) > 2 and toks[-1][0] > toks[0][0] else None
                    if kind == "say":
                        fh.write(json.dumps(dict(clip=start["clip"], episode=n, cls=start["cls"], profile=profile,
                                                 ttft_s=ttft, tokens_per_s=tps, tokens=toks, text=raw)) + "\n")
                    t["ttft"], t["tps"], t["kind"] = ttft, tps, kind
                assessments = verdicts
                agent._cancel_timer()
                say_turns = [t for t in rec.turns if t["kind"] == "say"]
                results.append(dict(clip=start["clip"], cls=start["cls"], profile=profile,
                                    assessments=assessments, decisions=decisions,
                                    ttft=[t["ttft"] for t in say_turns], tps=[t["tps"] for t in say_turns],
                                    said=spk.said, spoken_turns=len(say_turns),
                                    empty_turns=sum(1 for t in say_turns if not t["tokens"])))
                print(f"  {start['clip']} {start['cls']:13} {profile:8} -> {assessments} decisions={decisions}", flush=True)
        await db.close()
    await llm.close()
    return summarize(results, llm_model)


def summarize(results: list[dict], model: str) -> dict:
    import numpy as np
    by = {p: [r for r in results if r["profile"] == p] for p in PROFILES}
    after_reply = lambda r: r["assessments"][0] if r["assessments"] else None   # first judgement = on the reply
    ttft = [x for r in results for x in r["ttft"] if x is not None]
    tps = [x for r in results for x in r["tps"] if x is not None]
    return dict(
        model=model, episodes=len(results), turns=sum(len(r["assessments"]) for r in results),
        spoken_turns=sum(r["spoken_turns"] for r in results),
        empty_spoken_turns=sum(r["empty_turns"] for r in results),      # must be 0
        coherent_dismissed=sum("dismiss" in r["decisions"] for r in by["coherent"]), coherent_total=len(by["coherent"]),
        slow_confirmed=sum("confirm" in r["decisions"] for r in by["slow"]), slow_total=len(by["slow"]),
        none_confirmed=sum("confirm" in r["decisions"] for r in by["none"]), none_total=len(by["none"]),
        dismissed_without_reply=sum("dismiss" in r["decisions"] for r in by["none"]),
        assessment_after_coherent_reply=[after_reply(r) for r in by["coherent"]],
        assessment_after_slow_reply=[after_reply(r) for r in by["slow"]],
        judge_verdicts={p: [r["assessments"] for r in by[p]] for p in PROFILES},
        ttft_p50_s=float(np.percentile(ttft, 50)) if ttft else None,
        ttft_p95_s=float(np.percentile(ttft, 95)) if ttft else None,
        tokens_per_s_p50=float(np.percentile(tps, 50)) if tps else None,
        sample_lines=[r["said"][:3] for r in results[:6]],
    )
