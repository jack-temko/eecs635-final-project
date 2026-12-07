"""Which recordings are used for training and evaluation.

    python tools/dataset.py            # list included and excluded sessions

Three filters:
  * whole sessions listed in data/exclude.txt (empty sessions, badly set-up rigs, ...)
  * single gestures of a session, when a line in exclude.txt names them after the pattern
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


def exclude_rules(path=EXCLUDE_FILE):
    """(pattern, labels) per line of exclude.txt. Empty labels = the whole session."""
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        words = line.split("#", 1)[0].split()
        if words:
            out.append((words[0].replace("\\", "/").strip("/"), frozenset(words[1:])))
    return out


def exclude_patterns(path=EXCLUDE_FILE):
    """Patterns that exclude whole sessions."""
    return [p for p, labels in exclude_rules(path) if not labels]


def dropped_labels(session_dir, rules=None):
    """Gesture labels to leave out of this session (whole-session exclusion aside)."""
    rules = exclude_rules() if rules is None else rules
    sid = session_id(session_dir)
    return set().union(*[labels for p, labels in rules if labels and fnmatch.fnmatch(sid, p)])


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
        drop = dropped_labels(s)
        print("  " + session_id(s) + (f"  (without {', '.join(sorted(drop))})" if drop else ""))
    out = [s for s in all_sessions() if s not in keep]
    print(f"{len(out)} excluded by {os.path.relpath(EXCLUDE_FILE)}:")
    for s in out:
        print("  " + session_id(s))
    unused = [p for p, _ in exclude_rules() if not any(fnmatch.fnmatch(session_id(s), p) for s in all_sessions())]
    if unused:
        print("patterns matching nothing (typo?): " + ", ".join(unused), file=sys.stderr)
