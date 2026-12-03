"""Read the firmware's USB stream: binary CSI frames or text lines, auto-detected.

The firmware sends binary frames by default (firmware/src/csi_common.c) and plain-text
log lines in between; firmware built with CSI_TEXT_OUTPUT=1 sends "CSI,..." hex lines
instead. LineReader turns either into the same text lines,

    CSI,<seq>,<esp_us>,<rssi>,<rate>,<sig_mode>,<first_word_invalid>,<len>,<hex>[,<noise_floor>]

so every tool and every recording keeps one format.

    reader = LineReader()
    for line in reader.feed(ser.read(ser.in_waiting or 1)):
        ...
"""

import struct

SYNC = b"\xc5\x1a"
HEADER = struct.Struct("<HIIbBBBb")         # len, seq, ts_us, rssi, rate, sig_mode, fwi, noise_floor
MAX_LEN = 612
_TEXT = set(range(0x20, 0x7F)) | {0x09, 0x0D, 0x1B}   # printable ASCII, tab, CR, ANSI escape


def _text(chunk):
    """Log text, or None if the bytes are leftover binary (after a damaged frame)."""
    if chunk and all(c in _TEXT for c in chunk):
        return chunk.decode("ascii").rstrip("\r")
    return None


class LineReader:
    def __init__(self):
        self.buf = bytearray()
        self.bad_frames = 0
        self.frames = 0

    def feed(self, data):
        """Add bytes; return the complete lines now available (CSI lines and log text)."""
        self.buf += data
        out = []
        b = self.buf
        while b:
            i = b.find(SYNC)
            nl = b.find(b"\n")
            # text before the next frame: emit complete lines (binary leftovers are dropped)
            if nl != -1 and (i == -1 or nl < i):
                t = _text(b[:nl])
                if t is not None:
                    out.append(t)
                del b[:nl + 1]
                continue
            if i == -1:
                if len(b) > 4096:          # no frame and no newline: drop junk, keep a partial sync
                    del b[:-1]
                break
            if i > 0:                      # text without a newline right before a frame
                t = _text(b[:i])
                if t and t.strip():
                    out.append(t.strip())
                del b[:i]
            if len(b) < 2 + HEADER.size:
                break
            n, seq, ts, rssi, rate, sig, fwi, nf = HEADER.unpack_from(b, 2)
            if n > MAX_LEN:
                self.bad_frames += 1
                del b[:2]                  # false sync; resync on the next one
                continue
            total = 2 + HEADER.size + n + 1
            if len(b) < total:
                break
            body = bytes(b[2:total - 1])
            if sum(body) & 0xFF != b[total - 1]:
                self.bad_frames += 1
                del b[:2]
                continue
            payload = body[HEADER.size:]
            out.append(f"CSI,{seq},{ts},{rssi},{rate},{sig},{fwi},{n},{payload.hex()},{nf}")
            self.frames += 1
            del b[:total]
        return out
