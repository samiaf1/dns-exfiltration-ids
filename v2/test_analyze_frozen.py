#!/usr/bin/env python3
"""Tests for frozen_metrics.py with HAND-CALCULATED expected values (no data, no model).
python test_analyze_frozen.py -> PASS lines, ALL PASS, exit 1 on failure.

M1 per_capture: big capture (99/100 detected) + small capture (0/2) -> pooled recall hides the missed capture
M2 unique_names: repeats; any vs all; denominator = distinct (capture, qname), case kept
M3 host_fp: per-host FPR incl. zero-alarm hosts; active clock hours (partial hour = 1, which LOWERS rates);
   network rate; peak alarms in one host-hour (burst hidden by per-hour averaging)
M4 group_fp: per-group FPR
M5 compare_to_saved: identical passes; changed value / missing key / extra key / float last digit all caught
M6 tolerance rule: real seed-4 last-digit differences pass only with rtol and are listed; anything larger, any int,
   bool (True vs 1, False vs 0), None, string, type or key difference still fails; 0.0 vs a tiny nonzero float fails
M7 lists: compared recursively element by element (types exact, tolerance inside, lengths exact, index in path)
"""
import sys

import numpy as np

import frozen_metrics as fm

fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    fails += 0 if ok else 1


T = {"t": 0.5}
# ---------------- M1
s = np.r_[np.full(99, 0.9), 0.1, 0.2, 0.3]
c = np.array(["big"] * 100 + ["small"] * 2, object)
tab, summ = fm.per_capture(s, c, T)
S = summ["t"]
check("M1 pooled query recall = 99/102", abs(S["query_recall"] - round(99 / 102, 6)) < 1e-12, S)
check("M1 macro capture recall = (0.99 + 0)/2 = 0.495", S["macro_capture_recall"] == 0.495, S)
check("M1 min capture recall = 0", S["min_capture_recall"] == 0.0, S)
check("M1 captures detected = 1 of 2", S["captures_detected_any"] == 1 and S["captures"] == 2, S)
r = tab.set_index("capture_id")
check("M1 per-capture rows: big 100/99/1, small 2/0/2",
      (r.loc["big", "queries"], r.loc["big", "detected"], r.loc["big", "missed"]) == (100, 99, 1)
      and (r.loc["small", "queries"], r.loc["small", "detected"], r.loc["small", "missed"]) == (2, 0, 2), r)
check("M1 alarm is strictly score > threshold (0.5 exactly is NOT an alarm)",
      fm.per_capture(np.array([0.5]), np.array(["x"], object), T)[1]["t"]["query_recall"] == 0.0)

# ---------------- M2   capture A: 'aa' x5 all alarm, 'bb' x3 one alarm, 'cc' x1 none; capture B: 'aa' x1 alarm
#                       'AA' (different case) x1 no alarm -> distinct key
q = np.array(["aa"] * 5 + ["bb"] * 3 + ["cc"] + ["aa"] + ["AA"], object)
cp = np.array(["A"] * 9 + ["B"] + ["A"], object)
sc = np.r_[np.full(5, 0.9), 0.9, 0.1, 0.1, 0.1, 0.9, 0.1]
u = fm.unique_names(sc, cp, q, T)
check("M2 queries = 11, unique names = 5 ((A,aa),(A,bb),(A,cc),(B,aa),(A,AA))",
      u["queries"] == 11 and u["unique_names"] == 5, u)
check("M2 query recall = 7/11", u["t"]["query_recall"] == round(7 / 11, 6), u)
check("M2 any = 3/5 ((A,aa),(A,bb),(B,aa))", u["t"]["unique_name_recall_any"] == 0.6, u)
check("M2 all = 2/5 ((A,aa),(B,aa))", u["t"]["unique_name_recall_all"] == 0.4, u)

# ---------------- M3   hours: h1 has queries at 0.5h, 0.9h (hour 0) and 2.1h (hour 2) -> 2 active hours
#   h1: 3 queries, 3 alarms;  h2: 4 queries in hour 0, 1 alarm;  h3: 1 query hour 5, 0 alarms
H = 3600.0
ts = np.array([0.5, 0.9, 2.1, 0.1, 0.2, 0.3, 0.4, 5.5]) * H + 1.7e9 - (1.7e9 % H)
hosts = np.array([1, 1, 1, 2, 2, 2, 2, 3])
scs = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1])
o, bins = fm.host_fp(scs, hosts, ts, T)
t = o["t"]
check("M3 rows 8, hosts 3, observed clock hours 3 (0, 2, 5)", (o["rows"], o["hosts"], o["observed_clock_hours"]) == (8, 3, 3), o)
check("M3 fpr = 4/8, alarms 4, hosts alarmed 2", (t["fpr"], t["alarms"], t["hosts_alarmed"]) == (0.5, 4, 2), t)
# host FPRs: h1 1.0, h2 0.25, h3 0.0 -> median 0.25, p95 = 0.25 + 0.9*(1-0.25) = 0.925, max 1
check("M3 host FPR median 0.25, p95 0.925, max 1.0 (zero-alarm host included)",
      t["host_fpr"] == {"median": 0.25, "p95": 0.925, "max": 1.0}, t["host_fpr"])
# alerts per active hour: h1 3/2 = 1.5, h2 1/1, h3 0/1 -> median 1, p95 = 1 + 0.9*0.5 = 1.45, max 1.5
check("M3 alerts/active hour per host: median 1, p95 1.45, max 1.5 (partial hour = 1 hour)",
      t["alerts_per_active_hour_per_host"] == {"median": 1.0, "p95": 1.45, "max": 1.5}, t["alerts_per_active_hour_per_host"])
check("M3 network alerts per observed hour = 4/3", t["network_alerts_per_observed_hour"] == round(4 / 3, 4), t)
# peak: alarmed bins (1,h0)=2, (1,h0+2)=1, (2,h0)=1 -> max 2, p95 = 1 + 0.9*(2-1) = 1.9, 3 alarmed bins
check("M3 peak alarms in one host-hour: max 2, p95 1.9, 3 alarmed bins",
      t["peak_alarms_in_one_host_hour"] == {"p95_over_alarmed_bins": 1.9, "max": 2, "alarmed_bins": 3},
      t["peak_alarms_in_one_host_hour"])
# burst: 3 alarms within 5 minutes of one hour -> 3 per active hour although the burst rate is 36/hour
ob, _ = fm.host_fp(np.full(3, 0.9), np.array([7, 7, 7]), np.array([0, 60, 300.0]) + 1.7e9 - (1.7e9 % H), T)
check("M3 burst of 3 alarms in 5 min -> 3 per active hour (partial hour lowers the rate), peak 3",
      ob["t"]["alerts_per_active_hour_per_host"]["max"] == 3.0 and ob["t"]["peak_alarms_in_one_host_hour"]["max"] == 3, ob)
b = bins.set_index(["host", "hour"])
h0 = int(np.floor(ts[0] / H))
check("M3 host-hour bins: (1,h0) q2 a2, (1,h0+2) q1 a1, (2,h0) q4 a1, (3,h0+5) q1 a0",
      len(b) == 4 and tuple(b.loc[(1, h0)]) == (2, 2) and tuple(b.loc[(1, h0 + 2)]) == (1, 1)
      and tuple(b.loc[(2, h0)]) == (4, 1) and tuple(b.loc[(3, h0 + 5)]) == (1, 0), bins)

# ---------------- M4
g = fm.group_fp(np.array([0.9, 0.1, 0.1, 0.9]), np.array(["x", "x", "y", "y"], object), T).set_index("group")
check("M4 group FPR x = 1/2, y = 1/2", g.loc["x", "fpr"] == 0.5 and g.loc["y", "alarms"] == 1 and g.loc["y", "queries"] == 2, g)

# ---------------- M5
saved = {"a": 1, "b": {"c": 0.1234, "d": [1, 2]}, "thr": 5.546487424181589e-07, "seconds": 9, "run_id": "x"}
same = {"a": 1, "b": {"c": 0.1234, "d": [1, 2]}, "thr": 5.546487424181589e-07, "seconds": 1}
check("M5 identical (ignoring seconds/run_id) -> no differences", fm.compare_to_saved(same, saved) == [])
check("M5 changed nested value caught", len(fm.compare_to_saved({**same, "b": {"c": 0.1235, "d": [1, 2]}}, saved)) == 1)
check("M5 missing key caught", len(fm.compare_to_saved({k: v for k, v in same.items() if k != "a"}, saved)) == 1)
check("M5 extra key caught", len(fm.compare_to_saved({**same, "new": 0}, saved)) == 1)
check("M5 float last-digit change caught", len(fm.compare_to_saved({**same, "thr": 5.546487424181590e-07}, saved)) == 1)

# ---------------- M6 tolerance rule (REPRO_RTOL = 1e-12), using the two real seed-4 differences
check("M6 REPRO_RTOL is 1e-12", fm.REPRO_RTOL == 1e-12, fm.REPRO_RTOL)
for rr, sv in [(7.161401289564649e-07, 7.161401289564638e-07), (9.461641800536662e-07, 9.461641800536645e-07)]:
    nr = []
    check(f"M6 observed last-digit difference {rr!r} vs {sv!r}: fails exact, passes rtol and is listed",
          len(fm.compare_to_saved({"t": rr}, {"t": sv})) == 1
          and fm.compare_to_saved({"t": rr}, {"t": sv}, rtol=fm.REPRO_RTOL, near=nr) == [] and len(nr) == 1, nr)
check("M6 relative 1e-9 difference still FAILS with rtol", len(fm.compare_to_saved({"t": 1.000000001}, {"t": 1.0}, rtol=fm.REPRO_RTOL)) == 1)
check("M6 rounded metric off by one in 4th decimal FAILS", len(fm.compare_to_saved({"r": 0.9996}, {"r": 0.9995}, rtol=fm.REPRO_RTOL)) == 1)
check("M6 integers stay exact under rtol (1000001 vs 1000000 fails)", len(fm.compare_to_saved({"n": 1000001}, {"n": 1000000}, rtol=fm.REPRO_RTOL)) == 1)
check("M6 int vs float of equal value is NOT silently equal", len(fm.compare_to_saved({"n": 1}, {"n": 1.0}, rtol=fm.REPRO_RTOL)) == 1)
check("M6 strings / missing / extra keys stay exact under rtol",
      len(fm.compare_to_saved({"s": "a"}, {"s": "b"}, rtol=fm.REPRO_RTOL)) == 1
      and len(fm.compare_to_saved({}, {"x": 1.0}, rtol=fm.REPRO_RTOL)) == 1
      and len(fm.compare_to_saved({"x": 1.0, "y": 2}, {"x": 1.0}, rtol=fm.REPRO_RTOL)) == 1)
check("M6 booleans exact: True vs 1 and False vs 0 both FAIL (with and without rtol)",
      all(len(fm.compare_to_saved({"b": x}, {"b": y}, rtol=r)) == 1
          for x, y in [(True, 1), (1, True), (False, 0), (0, False)] for r in (0.0, fm.REPRO_RTOL)))
check("M6 booleans equal to themselves pass", fm.compare_to_saved({"b": True, "c": False}, {"b": True, "c": False}, rtol=fm.REPRO_RTOL) == [])
check("M6 zero vs tiny nonzero float FAILS (0.0 vs 1e-300 and 1e-300 vs 0.0)",
      len(fm.compare_to_saved({"z": 0.0}, {"z": 1e-300}, rtol=fm.REPRO_RTOL)) == 1
      and len(fm.compare_to_saved({"z": 1e-300}, {"z": 0.0}, rtol=fm.REPRO_RTOL)) == 1)
check("M6 None stays exact (None vs 0.0 fails)", len(fm.compare_to_saved({"x": None}, {"x": 0.0}, rtol=fm.REPRO_RTOL)) == 1)
# ---------------- M7 lists: recursive, element types exact, tolerance applies inside, lengths exact
L = lambda r, s, **k: fm.compare_to_saved({"l": r}, {"l": s}, rtol=fm.REPRO_RTOL, **k)
check("M7 [True] vs [1] FAILS", len(L([True], [1])) == 1, L([True], [1]))
check("M7 [False] vs [0] FAILS", len(L([False], [0])) == 1, L([False], [0]))
check("M7 [1] vs [1.0] FAILS", len(L([1], [1.0])) == 1, L([1], [1.0]))
nl = []
check("M7 [0.5] vs [0.5000000000000001] PASSES within tolerance and is recorded with its index",
      L([0.5], [0.5000000000000001], near=nl) == [] and len(nl) == 1 and "[0]" in nl[0], nl)
check("M7 [0.5] vs [0.500001] FAILS", len(L([0.5], [0.500001])) == 1, L([0.5], [0.500001]))
check("M7 [1, 2] vs [1] FAILS (length)", len(L([1, 2], [1])) == 1 and "length" in L([1, 2], [1])[0], L([1, 2], [1]))
check("M7 mismatch path names the list index", "/l[1]" in L([1, 2], [1, 3])[0], L([1, 2], [1, 3]))
check("M7 nested list inside dict inside list compared recursively",
      len(fm.compare_to_saved({"a": [{"b": [True]}]}, {"a": [{"b": [1]}]}, rtol=fm.REPRO_RTOL)) == 1)
check("M7 list vs scalar / dict vs list FAIL (structure)",
      len(L([1], 1)) == 1 and len(fm.compare_to_saved({"a": {"x": 1}}, {"a": [1]}, rtol=fm.REPRO_RTOL)) == 1)
check("M7 identical lists pass with nothing recorded", (lambda n_: L([1, 0.5, "s", None, True], [1, 0.5, "s", None, True], near=n_) == [] and n_ == [])([]))
nr = []
check("M6 exact match records nothing in near", fm.compare_to_saved({"t": 0.5, "n": 3}, {"t": 0.5, "n": 3}, rtol=fm.REPRO_RTOL, near=nr) == [] and nr == [])

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
