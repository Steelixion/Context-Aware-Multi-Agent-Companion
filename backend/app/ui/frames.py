"""Camera previews from the vision process to the UI through shared memory (no JPEG, no base64,
no queue): a small header and two preallocated RGB buffers.

The vision process writes the back buffer, then publishes it (front index, then sequence number).
The UI reads the front buffer only when the sequence moved and hands it to Slint, which makes the
one copy it needs. A torn header read is harmless (it either shows the previous complete frame or
the same frame twice); a frame overwritten while the UI copied it would need two writes during
one copy, which `still_valid()` detects. The UI also tells the vision process which picture it
wants: none (cockpit: the vision process skips all preview work), the plain mirrored camera
(alignment, enrollment) or the annotated one (monitoring).
"""
from __future__ import annotations

import struct
import time
from multiprocessing import shared_memory

import numpy as np

MAGIC = b"DCF1"
OFF_MAGIC, OFF_W, OFF_H, OFF_MODE, OFF_FRONT, OFF_SEQ, OFF_TS = 0, 4, 8, 12, 16, 24, 32
HEADER_SIZE = 64
MODE_NONE, MODE_RAW, MODE_ANNOTATED = 0, 1, 2


class FrameChannel:
    def __init__(self, width: int, height: int, name: str | None = None, create: bool = False):
        self.width, self.height = int(width), int(height)
        self.frame_bytes = self.width * self.height * 3
        if create:
            self.shm = shared_memory.SharedMemory(create=True, size=HEADER_SIZE + 2 * self.frame_bytes)
            buf = self.shm.buf
            buf[OFF_MAGIC:OFF_MAGIC + 4] = MAGIC
            struct.pack_into("<IIII", buf, OFF_W, self.width, self.height, MODE_NONE, 0)
            struct.pack_into("<Qd", buf, OFF_SEQ, 0, 0.0)
        else:
            self.shm = shared_memory.SharedMemory(name=name)
            if bytes(self.shm.buf[OFF_MAGIC:OFF_MAGIC + 4]) != MAGIC:
                raise ValueError("not a frame channel")
        self.name = self.shm.name
        self.owner = create
        self._bufs = [np.ndarray((self.height, self.width, 3), np.uint8, self.shm.buf,
                                 offset=HEADER_SIZE + i * self.frame_bytes) for i in range(2)]

    def _u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.shm.buf, off)[0]

    def _seq(self) -> int:
        return struct.unpack_from("<Q", self.shm.buf, OFF_SEQ)[0]

    # ---- UI side ----
    def want(self, mode: int) -> None:
        struct.pack_into("<I", self.shm.buf, OFF_MODE, int(mode))

    def wanted(self) -> int:
        return self._u32(OFF_MODE)

    def read(self, last_seq: int) -> tuple[int, np.ndarray | None]:
        """(seq, frame view) if a frame newer than last_seq was published, else (last_seq, None).
        The view points into shared memory: copy it right away (Slint's load_from_array does)."""
        seq = self._seq()
        if seq == last_seq or seq == 0:
            return last_seq, None
        return seq, self._bufs[self._u32(OFF_FRONT) & 1]

    def still_valid(self, seq: int) -> bool:
        """After copying frame `seq`: False if it may have been overwritten meanwhile."""
        return self._seq() - seq < 2

    def last_write_age(self) -> float:
        ts = struct.unpack_from("<d", self.shm.buf, OFF_TS)[0]
        return time.time() - ts if ts else float("inf")

    # ---- vision side ----
    def write(self, rgb: np.ndarray) -> None:
        """rgb: (height, width, 3) uint8: written to the back buffer, then published."""
        back = 1 - (self._u32(OFF_FRONT) & 1)
        np.copyto(self._bufs[back], rgb)
        struct.pack_into("<I", self.shm.buf, OFF_FRONT, back)
        struct.pack_into("<Qd", self.shm.buf, OFF_SEQ, self._seq() + 1, time.time())

    def close(self) -> None:
        self._bufs = []
        try:
            self.shm.close()
            if self.owner:
                self.shm.unlink()
        except (FileNotFoundError, BufferError):
            pass
