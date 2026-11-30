"""Streaming TTS: chunking, the ring buffer, and the playout state machine (prebuffer, jitter
buffer, underrun vs. waiting-for-text accounting, cancel), driven with a fake engine and a sink
whose blocks the test pulls by hand."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from app.audio.tts import Chunker, ChunkPolicy, RingBuffer, SilentEngine, StreamingTTS, clean

POLICY = ChunkPolicy(first_min_words=3, first_max_words=8, clause_min_words=14, max_words=28,
                     idle_flush_s=0.6, turn_timeout_s=10.0)


def feed(chunker: Chunker, text: str, step: int = 3) -> list[str]:
    """Push text a few characters at a time, like LLM tokens."""
    out = []
    for i in range(0, len(text), step):
        out += chunker.push(text[i:i + step], now=0.0)
    return out


# ------------------------------------------------------------------ chunking
def test_first_piece_cut_at_first_clause_then_whole_sentences():
    c = Chunker(POLICY)
    pieces = feed(c, "I noticed you seem a bit sleepy, have you been driving a long time? Let's find a "
                     "safe place, maybe a service area, to stop for a while. ")
    assert pieces == ["I noticed you seem a bit sleepy,", "have you been driving a long time?",
                      "Let's find a safe place, maybe a service area, to stop for a while."]
    assert c.flush() == []


def test_short_first_clause_waits_for_more_words():
    c = Chunker(POLICY)
    assert feed(c, "Hey, Sam, ") == []                   # two words before the clause marks
    assert feed(c, "are you, ") == ["Hey, Sam, are you,"]


def test_first_piece_hard_cut_without_boundary():
    c = Chunker(POLICY)
    pieces = feed(c, "one two three four five six seven eight nine ten ")
    assert pieces == ["one two three four five six seven eight"]


def test_never_cuts_a_half_streamed_word_or_a_decimal_or_an_abbreviation():
    c = Chunker(POLICY)
    c.first = False                                       # past the first piece (no 8-word cut)
    assert c.push("Turn right in 3.", 0) == []           # "3." might be "3.5"
    assert c.push("5 km and ask Dr. Smith whether it", 0) == []
    assert c.push(" is open. Then", 0) == ["Turn right in 3.5 km and ask Dr. Smith whether it is open."]
    assert c.flush() == ["Then"]


def test_idle_flush_speaks_complete_words_only():
    c = Chunker(POLICY)
    c.push("well I think that we sho", now=10.0)
    assert c.poll(now=10.3) == []                         # not idle long enough
    assert c.poll(now=10.7) == ["well I think that we"]
    assert c.buf.strip() == "sho"


def test_clean_drops_markup_and_emoji():
    assert clean("**Stop** at the _next_ exit 😀 # now") == "Stop at the next exit now"


# ------------------------------------------------------------------ ring buffer
def test_ring_wraps_and_applies_gain_with_clipping():
    r = RingBuffer(10)
    stop = threading.Event()
    assert r.write(np.full(7, 0.25, np.float32), stop)
    out = np.zeros(5, np.float32)
    assert r.read_into(out) == 5
    assert r.write(np.full(6, 0.8, np.float32), stop, gain=2.0)   # wraps; 1.6 clipped to 1.0
    big = np.zeros(10, np.float32)
    assert r.read_into(big) == 8
    assert np.allclose(big[:2], 0.25) and np.allclose(big[2:8], 1.0)


def test_ring_backpressure_and_stop():
    r = RingBuffer(4)
    stop = threading.Event()
    done = []
    t = threading.Thread(target=lambda: done.append(r.write(np.ones(10, np.float32), stop)))
    t.start()
    time.sleep(0.2)
    assert t.is_alive() and r.available() == 4            # blocked: ring full
    stop.set()
    t.join(1)
    assert done == [False]


# ------------------------------------------------------------------ the service
SR = 1000                                                 # 1 kHz keeps the numbers readable
CFG = dict(ring_s=5.0, prebuffer_ms=100, jitter_ms=60, block_ms=20, close_after_s=30.0, stall_restart_s=30.0,
           chunking=dict(first_min_words=3, first_max_words=8, clause_min_words=14, max_words=28,
                         idle_flush_s=0.6, turn_timeout_s=10.0))


class FakeEngine:
    """40 ms of audio per word, in 80-sample frames; `gate` (if set) releases one frame per set()."""
    name = "fake"
    sample_rate = SR

    def __init__(self):
        self.gate: threading.Semaphore | None = None
        self.texts = []

    def load(self):
        pass

    def stream(self, text, stop):
        self.texts.append(text)
        n = 40 * len(text.split())
        for i in range(0, n, 80):
            if self.gate is not None:
                while not self.gate.acquire(timeout=0.05):
                    if stop.is_set():
                        return
            if stop.is_set():
                return
            yield np.full(min(80, n - i), 0.5, np.float32)


class ManualSink:
    def __init__(self, sr, block):
        self.block, self.fill, self.opened = block, None, 0

    @property
    def running(self):
        return self.fill is not None

    def open(self, fill):
        self.fill, self.opened = fill, self.opened + 1

    def close(self):
        self.fill = None


@pytest.fixture
def svc():
    events = []
    eng = FakeEngine()
    sinks = []

    def sink(sr, block):
        sinks.append(ManualSink(sr, block))
        return sinks[-1]
    s = StreamingTTS(eng, CFG, sink, on_event=lambda k, d: events.append((k, d)))
    s.start()
    assert s.ready.wait(2)
    yield s, eng, sinks[0], events
    s.close()


def wait(pred, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def pull(sink, blocks, now=0.0):
    """Pull `blocks` audio blocks; returns the concatenated output."""
    out = []
    for i in range(blocks):
        buf = np.zeros(sink.block, np.float32)
        sink.fill(buf, now + i * sink.block / SR, 0.0)
        out.append(buf)
    return np.concatenate(out)


def test_prebuffer_then_continuous_playback_and_turn_metrics(svc):
    s, eng, sink, events = svc
    s.say("one two three four five six seven eight nine ten.")      # 10 words = 400 samples
    assert wait(lambda: s.ring is not None and s.ring.available() == 400 and s.idle is False)
    assert wait(lambda: sink.running)
    audio = pull(sink, 25)
    assert np.count_nonzero(audio) == 400                 # all of it, no gap
    assert ("speaking", dict(speaking=True, text="one two three four five six seven eight nine ten.")) in events
    assert events[-1] == ("speaking", dict(speaking=False, text=""))
    turn = [d for k, d in events if k == "turn"][-1]
    assert turn["underruns"] == 0 and turn["starved"] == 0 and turn["pieces"] == 2
    assert turn["ttfa_s"] is not None and turn["audio_s"] == pytest.approx(0.4)
    assert s.idle and not s.speaking


def test_prebuffer_holds_until_enough_audio(svc):
    s, eng, sink, events = svc
    eng.gate = threading.Semaphore(0)
    s.push_text("alpha beta gamma delta, ")               # first piece: 4 words = 160 samples
    assert wait(lambda: sink.running)
    eng.gate.release()                                    # one 80-sample frame (< 100 ms prebuffer)
    assert wait(lambda: s.ring.available() == 80)
    assert np.count_nonzero(pull(sink, 2)) == 0            # still prebuffering
    eng.gate.release()
    assert wait(lambda: s.ring.available() == 160)
    assert np.count_nonzero(pull(sink, 1)) == 20           # playing now
    s.cancel()


def test_slow_synthesis_is_an_underrun_and_waiting_for_text_is_starvation(svc):
    s, eng, sink, events = svc
    eng.gate = threading.Semaphore(0)
    s.push_text("alpha beta gamma delta epsilon zeta, ")  # 6 words = 240 samples, three frames
    assert wait(lambda: sink.running)
    eng.gate.release(2)
    assert wait(lambda: s.ring.available() == 160)
    pull(sink, 8)                                         # 160 played, then the ring runs dry
    pull(sink, 3)                                         # synthesis still owes a frame: underrun
    eng.gate.release(1)
    assert wait(lambda: s.ring.available() == 80 and s._busy == 0)
    pull(sink, 4)                                         # plays the last frame (80 >= 60 jitter)
    pull(sink, 3)                                         # nothing queued, not flushed: starved
    eng.gate = None
    s.push_text("and the end.")
    s.flush()
    assert wait(lambda: s.ring.available() > 0 and s._busy == 0)
    pull(sink, 20)
    turn = [d for k, d in events if k == "turn"][-1]
    assert turn["underruns"] == 1 and turn["underrun_s"] > 0
    assert turn["starved"] == 1 and turn["starved_s"] > 0
    assert s.idle


def test_cancel_silences_the_next_block_and_drops_queued_text(svc):
    s, eng, sink, events = svc
    s.say("one two three four five six seven eight nine ten eleven twelve.")
    assert wait(lambda: s.ring.available() >= 200)
    assert np.count_nonzero(pull(sink, 3)) > 0
    s.cancel()
    assert np.count_nonzero(pull(sink, 3)) == 0
    assert not s.speaking and s.idle
    assert [d for k, d in events if k == "turn"][-1]["cancelled"] is True
    s.say("after the cancel.")                             # the service is usable again
    assert wait(lambda: s.ring.available() > 0)
    assert np.count_nonzero(pull(sink, 10)) > 0


def test_turn_with_nothing_speakable_ends_cleanly(svc):
    s, eng, sink, events = svc
    s.say(" ... ")
    assert wait(lambda: any(k == "turn" for k, _ in events))
    assert s.idle and eng.texts == []


def test_silent_engine_takes_the_time_the_words_would():
    e = SilentEngine(sample_rate=1000, words_per_s=2.0)
    n = sum(len(f) for f in e.stream("four words right here", threading.Event()))
    assert n == 2000


# ------------------------------------------------------------------ regressions
def test_speaking_ends_when_a_silent_turn_was_queued_behind_audio(svc):
    s, eng, sink, events = svc
    s.say("one two three four.")
    assert wait(lambda: sink.running and s.ring.available() == 160)
    pull(sink, 3)                                          # first turn is playing
    assert s.speaking
    s.push_text(" ... ")                                   # a second turn with nothing to say
    pull(sink, 10)                                         # drains the first while the second is open
    s.flush()
    assert wait(lambda: s.idle)
    pull(sink, 2)
    assert not s.speaking                                  # the microphone would stay muted otherwise


def test_cancelled_synthesis_finishing_late_does_not_uncount_the_next_reply(svc):
    s, eng, sink, events = svc
    eng.gate = threading.Semaphore(0)
    s.say("alpha beta gamma delta epsilon.")
    assert wait(lambda: len(eng.texts) == 1)
    s.cancel()
    s.say("one two three.")                                # queued while the old one is still unwinding
    assert wait(lambda: len(eng.texts) == 2)
    time.sleep(0.2)
    assert s._busy == 1
    s.cancel()


def test_drop_partial_keeps_spoken_pieces_and_does_not_glue_the_next_reply(svc):
    s, eng, sink, events = svc
    s.push_text("Hey Sam are you, ")                       # first piece goes to synthesis
    s.push_text("with me beca")                            # unfinished fragment
    s.drop_partial()
    s.say("Wake up now.")
    assert wait(lambda: len(eng.texts) == 2)
    assert eng.texts == ["Hey Sam are you,", "Wake up now."]
    s.cancel()


def test_stalled_llm_is_spoken_after_idle_flush_even_after_a_quiet_spell(svc):
    s, eng, sink, events = svc
    s.push_text("Hello there my friend, ")                 # first piece synthesized, buffer empty
    assert wait(lambda: len(eng.texts) == 1)
    time.sleep(0.5)
    t0 = time.monotonic()
    s.push_text("one two three four five six seven eight nine ten eleven twelve thirteen fourteen and ")
    assert wait(lambda: len(eng.texts) == 2, timeout=1.5)
    assert time.monotonic() - t0 < 1.2                     # idle_flush_s 0.6, not close_after_s
    s.cancel()


def test_output_device_that_cannot_open_falls_back_to_a_silent_clock():
    class BrokenSink(ManualSink):
        def open(self, fill):
            raise OSError("no output device")
    events = []
    s = StreamingTTS(FakeEngine(), CFG, BrokenSink, on_event=lambda k, d: events.append((k, d)))
    s.start()
    try:
        s.say("one two three four.")
        assert wait(lambda: any(k == "turn" for k, _ in events), timeout=3)
        assert wait(lambda: s.idle)
        assert any(k == "error" and "audio output" in d["error"] for k, d in events)
    finally:
        s.close()


def test_output_that_stops_pulling_is_reopened():
    events, sinks = [], []

    def make(sr, block):
        sinks.append(ManualSink(sr, block))
        return sinks[-1]
    s = StreamingTTS(FakeEngine(), CFG | dict(stall_restart_s=0.3), make,
                     on_event=lambda k, d: events.append((k, d)))
    s.start()
    try:
        s.say("one two three four.")
        assert wait(lambda: sinks and sinks[0].opened >= 2, timeout=3)   # nobody pulled: reopened
        pull(sinks[0], 20)
        assert s.idle
    finally:
        s.close()
