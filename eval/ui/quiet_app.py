"""The real app with the real PortAudio output device, but every block zeroed just before it
reaches the device: the whole audio path and its timing run, and the speakers stay silent."""
import runpy
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

if __name__ == "__main__":
    from app.audio import tts
    original_open = tts.SoundDeviceSink.open
    stats = dict(blocks=0, loud=0)

    def quiet_open(self, fill):
        def muted(out, now, delay):
            fill(out, now, delay)
            stats["blocks"] += 1
            if abs(out).max() > 0.01:
                stats["loud"] += 1
                if stats["loud"] in (1, 100) or stats["loud"] % 500 == 0:
                    print(f"[verify] device blocks with speech: {stats['loud']} (device delay {delay * 1000:.0f} ms)",
                          flush=True)
            out[:] = 0
        original_open(self, muted)
        print(f"[verify] real output stream opened: latency {self.stream.latency * 1000:.0f} ms", flush=True)

    tts.SoundDeviceSink.open = quiet_open
    runpy.run_module("app.main", run_name="__main__")
