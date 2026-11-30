"""Wake Agent: the LLM takes over during a drowsiness episode (no scripted alarm)."""
import asyncio
import copy
import json
import time

import pytest

from app import settings
from app.agents.wake import JUDGE_SCHEMA, SAY_SCHEMA, SayStream, WakeAgent
from app.bus import Bus
from app.db.relational import Database
from app.llm.client import LLMUnavailable
from app.state import Session

CFG = settings.load()


def chunks(text, n=3):
    return [text[i:i + n] for i in range(0, len(text), n)]


# ---------------------------------------------------------------- streamed JSON -> sentences
def test_say_stream_emits_sentences_while_streaming_and_unescapes():
    raw = json.dumps({"say": 'Hey Sam, stay with me. What do you see "ahead"? Tell me now'})
    s, out, first_at = SayStream(), [], None
    for i, tok in enumerate(chunks(raw, 2)):
        got = s.feed(tok)
        if got and first_at is None:
            first_at = i
        out += got
    out += s.remainder()
    assert out == ["Hey Sam, stay with me.", 'What do you see "ahead"?', "Tell me now"]
    assert first_at < len(raw) // 2 - 5                    # the first sentence is spoken before the JSON ends
    assert s.finish() == 'Hey Sam, stay with me. What do you see "ahead"? Tell me now'


def test_say_stream_tolerates_malformed_output():
    s, out = SayStream(), []
    for tok in chunks('{"say": "Pull over at the next exit. Now'):
        out += s.feed(tok)
    assert out == ["Pull over at the next exit."]           # spoken while streaming
    assert s.remainder() == ["Now"]                          # the unterminated rest at the end
    assert s.finish() == "Pull over at the next exit. Now"
    s = SayStream()
    s.feed("not json at all")
    assert s.finish() == "" and s.remainder() == []


# ---------------------------------------------------------------- agent
class FakeLLM:
    """Speaking calls pop `replies` (say texts or "down"); judgement calls pop `verdicts`."""

    def __init__(self, replies, verdicts=()):
        self.replies, self.verdicts, self.calls, self.judged = list(replies), list(verdicts), [], []

    async def stream(self, messages, max_tokens=160, temperature=0.4, json_schema=None):
        if json_schema == JUDGE_SCHEMA:
            self.judged.append(json.loads(messages[-1]["content"]))
            v = self.verdicts.pop(0) if self.verdicts else "unsure"
            for tok in chunks(json.dumps({"assessment": v}), 4):
                yield tok
            return
        self.calls.append(dict(messages=messages, json_schema=json_schema))
        r = self.replies.pop(0) if self.replies else {"say": "Which town is next on your route?"}
        if r == "down":
            raise LLMUnavailable("connection refused")
        for tok in chunks(json.dumps(r), 4):
            await asyncio.sleep(0)
            yield tok


class FakeArbiter:
    """Records each spoken turn: the text pushed between flushes."""

    def __init__(self):
        self.said, self.cancelled, self._buf, self._gain = [], 0, "", 1.0
        self.idle, self.speaking = True, False

    def push_text(self, text, gain=1.0):
        self._buf += text
        self._gain = gain

    def flush(self):
        if self._buf.strip():
            self.said.append((self._buf.strip(), self._gain))
        self._buf = ""

    async def say(self, text, lang="en", gain=1.0):
        self.push_text(text, gain)
        self.flush()

    def drop_partial(self):
        self._buf = ""

    def cancel(self):
        self.cancelled += 1
        self._buf = ""


@pytest.fixture
def env(tmp_path):
    async def make(replies, reply_timeout=30.0, verdicts=()):
        db = Database(tmp_path / "t.db")
        await db.open()
        uid = await db.create_user("Sam")
        rid = await db.start_record(uid)
        cfg = copy.deepcopy(CFG)
        cfg["agent"]["reply_timeout_s"] = reply_timeout
        cfg["agent"]["episodes_jsonl"] = str(tmp_path / "episodes")
        bus, decisions = Bus(), []
        llm, arb = FakeLLM(replies, verdicts), FakeArbiter()
        agent = WakeAgent(cfg, bus, Session(uid, rid, name="Sam"), llm, arb, db,
                          decide=lambda eid, a: decisions.append((eid, a)))
        made.append((agent, db))
        return agent, llm, arb, db, decisions, bus
    made = []
    yield make
    made.clear()


async def close(agent, db):
    agent._cancel_timer()
    if agent.turn and not agent.turn.done():
        agent.turn.cancel()
    await asyncio.sleep(0)
    await db.close()


NOW = time.time()
START = dict(type="episode_started", episode_id="e1", cls="severe_drowsy", ts=1.0,
             snapshot=dict(state="severe_drowsy", probs={"alert": 0.1, "yawn": 0.1, "severe_drowsy": 0.8},
                           position="in_position", calibration=dict(calibrated=True, face="enrolled")))


async def settle(agent):
    for _ in range(50):
        await asyncio.sleep(0)
        if agent.turn is None or agent.turn.done():
            return
    await asyncio.wait_for(agent.turn, 2)


def test_episode_start_makes_the_llm_speak_first_louder_and_logs_everything(env, tmp_path):
    async def go():
        agent, llm, arb, db, decisions, _ = await env([{"say": "Sam, talk to me. Where are you driving to right now?"}])
        await agent.on_event(START, NOW)
        await settle(agent)
        assert [t for t, _ in arb.said] == ["Sam, talk to me. Where are you driving to right now?"]
        assert all(g == CFG["agent"]["episode_volume_gain"] for _, g in arb.said)
        call = llm.calls[0]
        assert call["json_schema"] == SAY_SCHEMA and llm.judged == []     # nothing to judge yet
        assert "severe drowsiness" in call["messages"][0]["content"]
        ctx = json.loads(call["messages"][-1]["content"].removeprefix("[monitor] "))
        assert ctx["monitor"]["why_this_turn"] == "started" and ctx["driver_reply"] is None
        ep = (await db.episodes(agent.s.record_id))[0]
        assert ep["initial_class"] == "severe_drowsy" and json.loads(ep["start_json"])["snapshot"]["probs"]
        kinds = [r["kind"] for r in await db.episode_entries("e1")]
        assert kinds == ["model", "companion"]
        assert decisions == []                                     # no decision without a reply
        lines = list((tmp_path / "episodes").glob("*.jsonl"))[0].read_text().splitlines()
        assert [json.loads(l)["kind"] for l in lines] == ["model", "companion"]
        await close(agent, db)
    asyncio.run(go())


def test_coherent_reply_dismisses_the_candidate(env):
    async def go():
        agent, llm, arb, db, decisions, _ = await env([
            {"say": "Sam, which town is next on your route?"},
            {"say": "Great, you sound wide awake. Which song should I play?"}], verdicts=["alert"])
        await agent.on_event(START, NOW)
        await settle(agent)
        assert decisions == []
        agent.ep.spoke_end = NOW + 5.0
        agent.on_driver_speech(dict(text="I'm heading to Lahore, the road is clear and I'm fine",
                                    speech_start_ts=NOW + 6.2))
        await settle(agent)
        assert decisions == [("e1", "dismiss")]
        judged = llm.judged[0]
        assert judged["question"] == "Sam, which town is next on your route?"
        assert judged["driver_reply"]["latency_s"] == pytest.approx(1.2) and judged["driver_reply"]["words"] == 11
        entries = await db.episode_entries("e1")
        driver = [e for e in entries if e["kind"] == "driver"][0]
        assert driver["reply_latency_s"] == pytest.approx(1.2)
        assert (await db.episodes(agent.s.record_id))[0]["llm_decision"] == "dismissed"
        await agent.on_event(dict(type="episode_ended", episode_id="e1", reason="dismissed"), NOW + 10)
        assert not agent.active
        assert (await db.episodes(agent.s.record_id))[0]["end_reason"] == "dismissed"
        await close(agent, db)
    asyncio.run(go())


def test_no_reply_triggers_another_more_urgent_turn_and_confirmation(env):
    async def go():
        agent, llm, arb, db, decisions, _ = await env([
            {"say": "Sam, what song should I play next?"},
            {"say": "Sam, answer me please. What exit are you looking for?"},
            {"say": "Sam, pull over somewhere safe now and rest. Where is the next service area?"}],
            reply_timeout=0.05, verdicts=["unsure", "drowsy"])
        await agent.on_event(START, NOW)
        for _ in range(3):
            await settle(agent)
            await asyncio.sleep(0.12)
            await settle(agent)
        assert len(llm.calls) >= 3
        ctx = [json.loads(c["messages"][-1]["content"].removeprefix("[monitor] ")) for c in llm.calls]
        assert ctx[1]["monitor"]["why_this_turn"] == "no_reply" and ctx[1]["monitor"]["unanswered_prompts"] == 1
        assert "level 3 of 3" in llm.calls[2]["messages"][0]["content"]       # escalated tone
        assert ("e1", "confirm") in decisions
        assert llm.judged[0]["driver_reply"] is None                       # judged on the missing reply
        await agent.on_event(dict(type="episode_ended", episode_id="e1", reason="cleared"), NOW + 100)
        await close(agent, db)
    asyncio.run(go())


def test_model_updates_reach_the_llm_context(env):
    async def go():
        agent, llm, arb, db, decisions, _ = await env([])
        await agent.on_event(START, NOW)
        await settle(agent)
        await agent.on_event(dict(type="episode_update", episode_id="e1", output_share={"alert": 0.9},
                                  mean_probs=[0.8, 0.1, 0.1], seconds_since_agreement=4.0), NOW + 2)
        agent.on_driver_speech(dict(text="what", speech_start_ts=None))
        await settle(agent)
        ctx = json.loads(llm.calls[-1]["messages"][-1]["content"].removeprefix("[monitor] "))
        assert ctx["monitor"]["recent_model_outputs"] == {"alert": 0.9}
        assert ctx["driver_reply"]["latency_s"] is None
        await close(agent, db)
    asyncio.run(go())


def test_llm_down_means_no_scripted_speech_but_a_reported_error(env):
    async def go():
        agent, llm, arb, db, decisions, bus = await env(["down"])
        errors = bus.subscribe("agent_error")
        await agent.on_event(START, NOW)
        await settle(agent)
        assert arb.said == []
        assert (await errors.get())["error"] == "llm_unavailable"
        agent._cancel_timer()
        await close(agent, db)
    asyncio.run(go())


def test_events_for_another_episode_are_ignored(env):
    async def go():
        agent, llm, arb, db, decisions, _ = await env([])
        await agent.on_event(dict(type="episode_update", episode_id="nope"), 1.0)
        assert not agent.active and llm.calls == []
        await close(agent, db)
    asyncio.run(go())


def test_no_more_prompts_after_a_dismissal(env):
    async def go():
        agent, llm, arb, db, decisions, _ = await env([
            {"say": "Sam, which town is next on your route?"},
            {"say": "Good, you sound sharp. Which song should I play?"}],
            reply_timeout=0.05, verdicts=["alert"])
        await agent.on_event(START, NOW)
        await settle(agent)
        agent.on_driver_speech(dict(text="Rawalpindi is next, about twenty minutes away.", speech_start_ts=NOW + 1))
        await settle(agent)
        assert decisions == [("e1", "dismiss")] and agent.ep.closing
        await asyncio.sleep(0.15)                    # longer than the reply timeout
        assert len(llm.calls) == 2                   # no "no reply" turn while the episode closes
        await close(agent, db)
    asyncio.run(go())


def test_a_dismissal_needs_a_driver_reply(env):
    async def go():
        agent, llm, arb, db, decisions, _ = await env([{"say": "Which town is next?"}, {"say": "Tell me where you are."}],
                                                      reply_timeout=0.05, verdicts=["alert"])
        await agent.on_event(START, NOW)
        for _ in range(2):
            await settle(agent)
            await asyncio.sleep(0.1)
        assert decisions == []                       # judged "alert" without any reply: ignored
        entries = await db.episode_entries("e1")
        assert any(e["kind"] == "decision" and "ignored" in (e["text"] or "") for e in entries)
        await close(agent, db)
    asyncio.run(go())


def test_no_reply_waits_while_the_driver_is_talking(env):
    async def go():
        agent, llm, arb, db, decisions, bus = await env([{"say": "Talk to me."}], reply_timeout=0.2)
        agent.cfg["reply_hold_max_s"], agent.cfg["reply_grace_s"] = 5.0, 0.3
        await agent.on_event(dict(type="episode_started", episode_id="h1", cls="severe_drowsy"), 0.0)
        await agent.turn
        await asyncio.sleep(0.05)
        agent.on_driver_voice(True)                     # they start answering before the timeout
        await asyncio.sleep(0.5)
        assert len(llm.calls) == 1 and agent.ep.unanswered == 0
        agent.cfg["reply_timeout_s"] = 30.0             # only the grace timer is under test from here
        agent.on_driver_voice(False)                    # no transcript follows: it counts after the grace
        await asyncio.sleep(0.15)
        assert agent.ep.unanswered == 0
        await asyncio.sleep(0.4)
        assert agent.ep.unanswered == 1 and len(llm.calls) == 2
        await close(agent, db)
    asyncio.run(go())


def test_a_nudge_not_yet_heard_is_dropped_when_the_driver_starts_talking(env):
    async def go():
        agent, llm, arb, db, decisions, bus = await env([{"say": "Talk to me."}], reply_timeout=30.0)
        agent.cfg["reply_hold_max_s"], agent.cfg["reply_grace_s"] = 5.0, 5.0
        await agent.on_event(dict(type="episode_started", episode_id="h2", cls="severe_drowsy"), 0.0)
        await agent.turn
        await asyncio.sleep(0.05)
        agent.ep.unanswered += 1
        agent._start_turn(driver=None, reason="no_reply")      # the nudge is being generated
        agent.on_driver_voice(True)
        await asyncio.sleep(0.2)
        assert agent.turn.cancelled() and arb.cancelled >= 1
        assert agent.ep.unanswered == 0
        assert [t for t, _ in arb.said] == ["Talk to me."]     # the nudge was never spoken
        assert agent._timer is not None and not agent._timer.done()
        await close(agent, db)
    asyncio.run(go())


def test_the_answer_to_the_driver_survives_the_episode_ending_while_it_is_written(env):
    async def go():
        agent, llm, arb, db, decisions, bus = await env([{"say": "Talk to me."}, {"say": "Good, which town is next?"}])
        await agent.on_event(dict(type="episode_started", episode_id="x1", cls="yawn"), 0.0)
        await agent.turn
        agent.on_driver_speech(dict(text="I am heading home", speech_start_ts=None))
        await agent.on_event(dict(type="episode_ended", episode_id="x1", reason="cleared"), 1.0)
        assert not agent.active
        await agent.turn
        assert [t for t, _ in arb.said] == ["Talk to me.", "Good, which town is next?"]
        assert agent._timer is None or agent._timer.done()          # no "no reply" for an ended episode
        await close(agent, db)
    asyncio.run(go())


def test_ending_an_episode_still_drops_an_unprompted_turn_and_a_stale_answer_can_be_abandoned(env):
    async def go():
        agent, llm, arb, db, decisions, bus = await env([{"say": "Talk to me."}, {"say": "Still there?"}])
        await agent.on_event(dict(type="episode_started", episode_id="x2", cls="yawn"), 0.0)
        await agent.on_event(dict(type="episode_ended", episode_id="x2", reason="cleared"), 1.0)
        await asyncio.sleep(0.05)
        assert agent.turn.cancelled() and arb.said == []
        await agent.on_event(dict(type="episode_started", episode_id="x3", cls="yawn"), 2.0)
        await agent.turn
        agent.on_driver_speech(dict(text="yes", speech_start_ts=None))
        await agent.on_event(dict(type="episode_ended", episode_id="x3", reason="cleared"), 3.0)
        agent.abandon_reply()                                       # the driver spoke again
        await asyncio.sleep(0.05)
        assert agent.turn.cancelled()
        await close(agent, db)
    asyncio.run(go())
