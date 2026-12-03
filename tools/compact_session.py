"""Shrink a recorded session for the repo: drop long idle stretches, then gzip.

    python tools/compact_session.py data/jack/<session> [more sessions]

- "idle" / "setup" / "pause" rows more than KEEP_S seconds from any other row are dropped
  (the intro screen and waiting screens can run for many minutes).
- In sessions recorded before 2026-12-03 the "Sit back down" wait after free movement was
  labeled "other"; anything past the planned free-movement time (meta other_s) is
  relabeled "idle" first.
- csi.csv / csi_b.csv become csi.csv.gz / csi_b.csv.gz (hex text compresses ~2x). Every
  tool reads the .gz transparently (csi_format.open_csv).
Rows are otherwise unchanged, so analysis results don't move.
"""

import csv
import gzip
import json
import os
import sys

KEEP_S = 5.0
IDLE = {"idle", "setup", "pause"}


def compact(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    other_s = float(meta.get("other_s", 45)) + 0.5
    # only old sessions labeled the "Sit back down" wait as "other"; music-v3 has
    # several short "other" runs (near-miss movements) that must be kept whole
    legacy = meta.get("gesture_set", "v0") in ("music-v1", "music-v2")
    for name in ("csi.csv", "csi_b.csv"):
        src = os.path.join(path, name)
        if not os.path.exists(src):
            continue
        with open(src, newline="") as f:
            rows = list(csv.reader(f))
        head, rows = rows[0], rows[1:]
        t = [float(r[0]) if r and r[0][:1].isdigit() else None for r in rows]
        # relabel the tail of each "other" run beyond the planned free-movement time
        run_start = None
        relabeled = 0
        for i, r in enumerate(rows):
            if legacy and len(r) > 1 and r[1] == "other" and t[i] is not None:
                run_start = t[i] if run_start is None else run_start
                if t[i] - run_start > other_s:
                    r[1] = "idle"
                    relabeled += 1
            else:
                run_start = None
        # keep idle rows only within KEEP_S of a non-idle row
        busy = [t[i] for i, r in enumerate(rows) if t[i] is not None and len(r) > 1 and r[1] not in IDLE]
        keep = []
        j = 0
        for i, r in enumerate(rows):
            if t[i] is None:
                continue
            if len(r) > 1 and r[1] in IDLE:
                while j < len(busy) and busy[j] < t[i] - KEEP_S:
                    j += 1
                if not (j < len(busy) and abs(busy[j] - t[i]) <= KEEP_S) and \
                        not (j > 0 and abs(busy[j - 1] - t[i]) <= KEEP_S):
                    continue
            keep.append(r)
        dst = src + ".gz"
        with gzip.open(dst, "wt", newline="", compresslevel=6) as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(head)
            w.writerows(keep)
        before, after = os.path.getsize(src), os.path.getsize(dst)
        os.remove(src)
        print(f"{path}/{name}: {len(rows)} -> {len(keep)} rows ({relabeled} 'other' relabeled idle), "
              f"{before / 1e6:.0f} MB -> {after / 1e6:.0f} MB")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        compact(p.rstrip("/\\"))
