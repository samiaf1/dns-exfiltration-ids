#!/usr/bin/env python3
"""Tests for slow_stretch.py (no data needed).  python test_slow_stretch.py  -> prints PASS lines, exit 1 on failure.

T1 reorder: a capped key overtakes another key in time. The old unsorted replay corrupts the other key's state
   (global 24 h sweep run on a future clock); recompute_retimed must equal an independent reference that
   processes every key on its own (valid because no key has an internal gap > 24 h, so no state should expire).
T2 exact cap: for every rate, max queries of one key inside the extractor's 60 s window == max(1, ceil(r)),
   on bursty input (equal timestamps, sub-ms gaps) and on input already slower than the cap.
T3 cap keeps slower gaps unchanged and within-key order; native timing is untouched by sorting.
T4 integer timestamps: cap_times returns float64 and keeps the 1 ms margin (no truncation to exactly 60/r).
"""
import sys

import numpy as np

sys.argv = [sys.argv[0], "0"]
import features as fx                                  # noqa: E402
from slow_stretch import (BEH, RATES, cap_times, max_window, recompute,  # noqa: E402
                          recompute_retimed)

fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    fails += 0 if ok else 1


def reference(ts, keys, subs, ent, slen):
    """Each key alone, no sweep: exact when no key is idle > IDLE_EXPIRE_S inside its own timeline."""
    out = np.empty((len(ts), len(BEH)))
    for key in set(keys):
        idx = [i for i in range(len(ts)) if keys[i] == key]
        idx.sort(key=lambda i: (ts[i], i))
        st = fx.KeyState()
        for i in idx:
            b = fx.behaviour(st, ts[i], subs[i], ent[i], slen[i])
            out[i] = [b[c] for c in BEH]
    return out


rng = np.random.default_rng(0)
# T1: key A = fast tunnel, 3000 queries in 5 min; key B = 200 queries spread over the same 5 min (interleaved)
t0 = 1.7e9
tA = t0 + np.sort(rng.uniform(0, 300, 3000)); tB = t0 + np.sort(rng.uniform(0, 300, 200))
ts = np.concatenate([tA, tB]); keys = [("1.1.1.1", "evil.com")] * 3000 + [("2.2.2.2", "ok.com")] * 200
order = np.argsort(ts, kind="stable")
ts = ts[order]; keys = [keys[i] for i in order]
subs = [f"s{i % 50}" for i in range(len(ts))]; ent = rng.uniform(1, 5, len(ts)); slen = rng.integers(5, 60, len(ts)).astype(float)
for r in (1, 0.1):                       # A at 0.1/min spans ~3000*600 s = 20 days -> overtakes B by far
    nt = cap_times(ts, keys, r)
    ref = reference(nt, keys, subs, ent, slen)
    new = recompute_retimed(nt, keys, subs, ent, slen)
    old = recompute(nt, keys, subs, ent, slen)          # the buggy unsorted replay
    check(f"T1 rate {r}: retimed replay == per-key reference", np.allclose(new, ref, rtol=0, atol=1e-12),
          f"{np.abs(new - ref).max()}")
    check(f"T1 rate {r}: old unsorted replay differs (bug reproduced)", not np.allclose(old, ref), "old == ref")
check("T1 native: retimed replay of original timing == stored-order replay",
      np.array_equal(recompute_retimed(ts, keys, subs, ent, slen), recompute(ts, keys, subs, ent, slen)))

# T2: exact cap, bursty input incl. equal timestamps and sub-ms gaps, several keys
n = 5000
tb = t0 + np.sort(np.concatenate([rng.uniform(0, 30, n - 500), np.full(500, 10.0)]))   # 500 identical stamps
kb = [("h%d" % (i % 3), "t.lab") for i in range(n)]
sb = [f"q{i}" for i in range(n)]; eb = np.ones(n); lb = np.full(n, 30.0)
EXPECTED = {60: 60, 10: 10, 1: 1, 0.1: 1, 1.5: 2, 2.5: 3, 0.75: 1}   # hand-written, not from max_window()
for r, want in EXPECTED.items():
    nt = cap_times(tb, kb, r)
    w = recompute_retimed(nt, kb, sb, eb, lb)[:, 0]
    check(f"T2 rate {r}/min: max window queries == {want} (and max_window agrees)",
          w.max() == want and max_window(r) == want, f"measured {w.max()}, max_window {max_window(r)}")
# input already slower than every cap: unchanged
ts_slow = t0 + np.arange(100) * 700.0
k1 = [("h", "t.lab")] * 100
for r in RATES:
    check(f"T3 rate {r}/min: slower input kept unchanged", np.array_equal(cap_times(ts_slow, k1, r), ts_slow))
# T4 integer timestamps: margin must survive (no truncation back to exactly 60/r)
ti = (1_700_000_000 + np.arange(200)).astype(np.int64)                # 1 query per second, integer dtype; > 61 queries
for r in (1, 10, 60):
    nt_i = cap_times(ti, [("h", "t.lab")] * 200, r)
    g = np.diff(nt_i)
    check(f"T4 int64 input, rate {r}/min: float64 output, every gap > 60/r",
          nt_i.dtype == np.float64 and np.all(g > 60.0 / r) and np.allclose(g, 60.0 / r + 1e-3, rtol=0, atol=1e-6),
          f"dtype {nt_i.dtype}, min gap {g.min()!r}")
    w = recompute_retimed(nt_i, [("h", "t.lab")] * 200, [f"q{i}" for i in range(200)], np.ones(200), np.full(200, 30.0))[:, 0]
    check(f"T4 int64 input, rate {r}/min: max window queries == {max(1, r)}", w.max() == max(1, r), f"got {w.max()}")

nt = cap_times(tb, kb, 1)
for key in set(kb):
    v = nt[[i for i in range(n) if kb[i] == key]]
    if not np.all(np.diff(v) > 0):
        check("T3 within-key order strictly increasing", False, str(key)); break
else:
    check("T3 within-key order strictly increasing", True)

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
