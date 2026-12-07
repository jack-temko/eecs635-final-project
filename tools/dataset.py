"""Which recordings are used for training and evaluation.

    python tools/dataset.py            # list included and excluded sessions

Two filters:
  * whole sessions listed in data/exclude.txt (empty sessions, badly set-up rigs, ...)
  * single trials whose packet rate dropped below MIN_PKT_RATE (applied in
    analyze_session.Session, since it needs the packets themselves)
"""

import fnmatch
import os
import sys

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
EXCLUDE_FILE = os.path.join(DATA, "exclude.txt")
# A trial's GO window arrives at ~100 pkt/s. Below 80 the 2 s window is missing
# a fifth or more of its packets and the gesture is no longer reliably captured.
MIN_PKT_RATE = 80


def exclude_patterns(path=EXCLUDE_FILE):
    """Patterns from exclude.txt, with comments and blank lines removed."""
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line.replace("\\", "/").strip("/"))
    return out


def session_id(session_dir):
    """'person/session' for a session folder anywhere under data/."""
    parts = os.path.normpath(os.path.abspath(session_dir)).split(os.sep)
    return "/".join(parts[-2:])


def is_excluded(session_dir, patterns=None):
    patterns = exclude_patterns() if patterns is None else patterns
    sid = session_id(session_dir)
    return any(fnmatch.fnmatch(sid, p) for p in patterns)


def all_sessions(root=DATA):
    """Every data/<person>/<session> folder that has a csi.csv, sorted."""
    out = []
    for person in sorted(os.listdir(root)):
        pdir = os.path.join(root, person)
        if not os.path.isdir(pdir):
            continue
        for s in sorted(os.listdir(pdir)):
            if os.path.exists(os.path.join(pdir, s, "csi.csv")):
                out.append(os.path.join(pdir, s))
    return out


def sessions(root=DATA):
    """Session folders to train and evaluate on: all of them minus exclude.txt."""
    patterns = exclude_patterns()
    return [s for s in all_sessions(root) if not is_excluded(s, patterns)]


if __name__ == "__main__":
    patterns = exclude_patterns()
    keep = sessions()
    print(f"{len(keep)} sessions included:")
    for s in keep:
        print("  " + session_id(s))
    out = [s for s in all_sessions() if s not in keep]
    print(f"{len(out)} excluded by {os.path.relpath(EXCLUDE_FILE)}:")
    for s in out:
        print("  " + session_id(s))
    unused = [p for p in patterns if not any(fnmatch.fnmatch(session_id(s), p) for s in all_sessions())]
    if unused:
        print("patterns matching nothing (typo?): " + ", ".join(unused), file=sys.stderr)
