"""Decode the CSI payload the firmware prints, for every capture mode.

The payload is int8 pairs [imag, real] per subcarrier slot, in FFT order
(slot k = subcarrier k for k < N/2, slot k = subcarrier k - N for k >= N/2).
Its byte length says what it contains (firmware/src/csi_common.c):

    128  L-LTF, 20 MHz                64 slots, 52 carry signal (+-1..26)
    256  L-LTF + HT-LTF, 20 MHz       HT-LTF: 64 slots, 56 carry signal (+-1..28)
    384  L-LTF + HT-LTF, 40 MHz       HT-LTF: 128 slots, 114 carry signal (+-2..58)

`amplitudes()` returns the signal-carrying subcarriers in frequency order
(lowest to highest). For 256-byte packets it uses the L-LTF: on the ESP32-S3 the
20 MHz HT-LTF comes out at about half the magnitude (int8 values ~7 vs ~14), so
rounding noise swamps hand motion (measured 2026-11-24: swipe 1.2x vs 4.8x the
still level from the same packets). Pass field="ht" to get the HT-LTF anyway.
40 MHz packets use the HT-LTF, the only field that covers the full 40 MHz. Unused slots (DC, guard bands) are dropped by the 802.11 layout,
so a given mode always yields the same number of columns, which keeps features
comparable across sessions.
"""

import numpy as np


def _layout(n_slots, lo, hi):
    """FFT-order indices of subcarriers -hi..-lo and lo..hi, in frequency order."""
    neg = [n_slots - k for k in range(hi, lo - 1, -1)]   # -hi .. -lo
    pos = list(range(lo, hi + 1))                          # lo .. hi
    return np.array(neg + pos)


# byte length -> (name, first slot of the field used, slots in that field, signal indices)
MODES = {
    128: ("L-LTF 20 MHz", 0, 64, _layout(64, 1, 26)),
    256: ("L-LTF 20 MHz (+HT-LTF)", 0, 64, _layout(64, 1, 26)),
    384: ("HT-LTF 40 MHz", 64, 128, _layout(128, 2, 58)),
}
# the HT-LTF field of a 256-byte packet, for field="ht"
HT_20 = ("HT-LTF 20 MHz", 64, 64, _layout(64, 1, 28))


def _mode(raw, field):
    return HT_20 if field == "ht" and len(raw) == 256 else MODES[len(raw)]


def mode_name(n_bytes):
    return MODES[n_bytes][0] if n_bytes in MODES else f"unknown ({n_bytes} bytes)"


def n_subcarriers(n_bytes):
    return len(MODES[n_bytes][3])


def decode_hex(hex_str):
    """Hex payload -> int8 array, or None if malformed or an unsupported length."""
    if not hex_str or len(hex_str) // 2 not in MODES:
        return None
    try:
        return np.frombuffer(bytes.fromhex(hex_str), dtype=np.int8)
    except ValueError:
        return None


def amplitudes(raw, field="auto"):
    """int8 payload -> float32 amplitude of each signal-carrying subcarrier, low to high frequency."""
    _, first, n_slots, idx = _mode(raw, field)
    seg = raw[2 * first: 2 * (first + n_slots)].astype(np.float32)
    amp = np.hypot(seg[1::2], seg[0::2])        # real, imag
    return amp[idx]


def complex_csi(raw, field="auto"):
    """int8 payload -> complex CSI of each signal-carrying subcarrier (for phase work)."""
    _, first, n_slots, idx = _mode(raw, field)
    seg = raw[2 * first: 2 * (first + n_slots)].astype(np.float32)
    return (seg[1::2] + 1j * seg[0::2])[idx]


def open_csv(path):
    """Open a session CSV for reading, falling back to the compressed path + ".gz"."""
    import gzip
    import os
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt", newline="")
    return open(path, newline="")
