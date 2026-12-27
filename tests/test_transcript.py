#!/usr/bin/env python3
"""Transcript lag: known offset, repeated phrases, misheard words."""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import syncingfeeling

SPEECH = ("we are gathered here today to witness the marriage of edlyn and gary "
          "do you take this woman to be your wife i do do you take this man "
          "to be your husband i do by the power vested in me i now pronounce "
          "you husband and wife you may kiss the bride").split()


BASE = []
_t = 10.0
_rng = random.Random(1)
for _w in SPEECH:
    BASE.append((_t, _w))
    _t += _rng.uniform(0.25, 0.45)


def words(offset=0.0, drop=0.0, seed=2):
    rng = random.Random(seed)
    return [(t - offset + rng.uniform(-0.08, 0.08), w)
            for t, w in BASE if rng.random() > drop]


def main():
    a = words()                          # reference clip
    b = words(offset=17.7, drop=0.15)    # b starts 17.7s after a
    hit = syncingfeeling.transcript_lag(a, b)
    print("hit:", hit)
    assert hit and abs(hit["lag_s"] - 17.7) < 0.3, hit
    assert hit["matched"] >= 5 and hit["margin"] > 0.3

    # unrelated speech must not match
    other = [(i * 0.4, w) for i, w in enumerate(
        "the quick brown fox jumps over the lazy dog near the river bank today".split())]
    assert syncingfeeling.transcript_lag(a, other) is None
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
