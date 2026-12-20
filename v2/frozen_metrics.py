#!/usr/bin/env python3
"""Pure metric functions for analyze_frozen.py (no data access; unit-tested in test_analyze_frozen.py).

Alarm rule everywhere: score > threshold (same as train_eval).
Quantiles: numpy default (linear interpolation).
"""
import json

import numpy as np
import pandas as pd


def per_capture(scores, captures, thr):
    """Held-out ATTACK rows. Per capture and threshold: queries, detected, missed, recall, detected_any.
    Summary: query-level recall (pooled), macro recall (mean of capture recalls), min capture recall,
    captures detected (>= 1 alarm). Capture = one capture file; NOT a tunnel session."""
    df = pd.DataFrame({"cap": captures, "s": scores})
    table, summary = [], {}
    for name, t in thr.items():
        g = (df.s > t).groupby(df.cap)
        per = pd.DataFrame({"queries": g.size(), "detected": g.sum().astype(int)})
        per["missed"] = per.queries - per.detected
        per["recall"] = per.detected / per.queries
        per["detected_any"] = per.detected > 0
        per["threshold_rule"] = name
        table.append(per.reset_index().rename(columns={"cap": "capture_id"}))
        summary[name] = {"captures": int(len(per)),
                         "query_recall": round(float(per.detected.sum() / per.queries.sum()), 6),
                         "macro_capture_recall": round(float(per.recall.mean()), 6),
                         "min_capture_recall": round(float(per.recall.min()), 6),
                         "captures_detected_any": int(per.detected_any.sum())}
    return (pd.concat(table, ignore_index=True) if table else pd.DataFrame()), summary


def unique_names(scores, captures, qnames, thr):
    """Unique queried names among held-out attack rows. Key = (capture, stored qname, case kept).
    Denominator = number of distinct keys. any = >= 1 occurrence alarms (max score > t);
    all = every occurrence alarms (min score > t). Names are NOT tunnels or sessions."""
    df = pd.DataFrame({"cap": captures, "q": qnames, "s": scores})
    g = df.groupby(["cap", "q"]).s
    mx, mn = g.max(), g.min()
    out = {"queries": int(len(df)), "unique_names": int(len(mx))}
    for name, t in thr.items():
        out[name] = {"query_recall": round(float((df.s > t).mean()), 6),
                     "unique_name_recall_any": round(float((mx > t).mean()), 6),
                     "unique_name_recall_all": round(float((mn > t).mean()), 6)}
    return out


def _dist(x):
    x = np.asarray(x, dtype=np.float64)
    return {"median": round(float(np.median(x)), 6), "p95": round(float(np.quantile(x, 0.95)), 6),
            "max": round(float(x.max()), 6)} if len(x) else {}


def host_fp(scores, hosts, ts, thr):
    """Benign rows of one source. Per host: FPR = alarms / host queries (every host with >= 1 query counts,
    including hosts with 0 alarms). Exposure for rates = ACTIVE CLOCK HOURS: distinct floor(ts/3600) bins
    (UTC) in which the host sent >= 1 query. A partially observed hour counts as one full hour, which OVERSTATES
    exposure and therefore can only LOWER alerts/hour (e.g. 3 alarms in a 5-minute burst -> 3 per active hour).
    To expose bursts that this averaging hides, the peak is also reported: alarms in a single host-hour bin
    (max and p95 over bins with >= 1 alarm). Network rate = all alarms / distinct clock hours with >= 1 query of
    the source (same partial-hour caveat). Returns (summary, host-hour bins DataFrame)."""
    hosts = np.asarray(hosts); ts = np.asarray(ts, dtype=np.float64); scores = np.asarray(scores)
    hour = np.floor(ts / 3600.0).astype(np.int64)
    df = pd.DataFrame({"host": hosts, "hour": hour})
    bins = df.groupby(["host", "hour"]).size().rename("queries").to_frame()
    q_host = df.groupby("host").size()
    active = bins.groupby(level=0).size()
    net_hours = int(len(np.unique(hour)))
    out = {"rows": int(len(scores)), "hosts": int(len(q_host)), "observed_clock_hours": net_hours,
           "exposure_definition": ("active clock hours (UTC floor(ts/3600)); a partial hour counts as 1 full hour, "
                                   "which overstates exposure, so per-hour rates are LOWER bounds of the true "
                                   "within-activity rate; see peak_alarms_in_one_host_hour for bursts")}
    for name, t in thr.items():
        a = scores > t
        a_host = pd.Series(a.astype(np.int64)).groupby(hosts).sum().reindex(q_host.index, fill_value=0)
        bins[f"alarms_{name}"] = pd.Series(a.astype(np.int64)).groupby([hosts, hour]).sum().reindex(bins.index, fill_value=0).to_numpy()
        hot = bins[f"alarms_{name}"].to_numpy()
        hot = hot[hot > 0]
        fpr = a_host / q_host
        out[name] = {"fpr": round(float(a.mean()), 6), "alarms": int(a.sum()),
                     "hosts_alarmed": int((a_host > 0).sum()),
                     "host_fpr": _dist(fpr), "alarms_per_host": _dist(a_host),
                     "alerts_per_active_hour_per_host": _dist(a_host / active.reindex(q_host.index)),
                     "network_alerts_per_observed_hour": round(float(a.sum() / net_hours), 4) if net_hours else None,
                     "peak_alarms_in_one_host_hour": ({"p95_over_alarmed_bins": round(float(np.quantile(hot, 0.95)), 6),
                                                       "max": int(hot.max()), "alarmed_bins": int(len(hot))}
                                                      if len(hot) else {"max": 0, "alarmed_bins": 0})}
    return out, bins.reset_index()


def group_fp(scores, groups, thr):
    """Benign FPR per group (capture file or source). One row per group x threshold."""
    df = pd.DataFrame({"g": groups, "s": scores})
    rows = []
    for name, t in thr.items():
        g = (df.s > t).groupby(df.g)
        per = pd.DataFrame({"queries": g.size(), "alarms": g.sum().astype(int)})
        per["fpr"] = per.alarms / per.queries
        per["threshold_rule"] = name
        rows.append(per.reset_index().rename(columns={"g": "group"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


REPRO_RTOL = 1e-12   # fixed BEFORE use: two reruns showed float differences of ~1.5e-15 and ~1.8e-15 relative in one
                     # threshold each (source not isolated; LightGBM multithreaded training is a plausible cause).
                     # Reported metrics are rounded to 4-6 decimals, i.e. about 1e8 times coarser than this tolerance.


def compare_to_saved(res, saved, ignore=("seconds", "run_id"), rtol=0.0, near=None):
    """Reproduction check: every key of the saved eval JSON must exist in the rerun and vice versa; dicts and lists
    are compared recursively (lists element by element, lengths exact, index in the path); strings,
    booleans, integers and None must match EXACTLY; floats must match exactly, or (if rtol > 0) within relative
    difference rtol. Every float accepted only within tolerance is appended to `near` (if given) so it can be
    reported. Returns list of differences (empty = reproduced)."""
    a = json.loads(json.dumps(res))
    b = {k: v for k, v in saved.items() if k not in ignore}
    a = {k: v for k, v in a.items() if k not in ignore}
    diffs = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                if k not in x:
                    diffs.append(f"{path}/{k}: missing in rerun")
                elif k not in y:
                    diffs.append(f"{path}/{k}: not in saved result")
                else:
                    walk(x[k], y[k], f"{path}/{k}")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                diffs.append(f"{path}: list length rerun {len(x)} != saved {len(y)}")
            else:
                for i, (xi, yi) in enumerate(zip(x, y)):
                    walk(xi, yi, f"{path}[{i}]")
        elif isinstance(x, (dict, list)) or isinstance(y, (dict, list)):
            diffs.append(f"{path}: structure differs (rerun {type(x).__name__} vs saved {type(y).__name__})")
        elif x == y and type(x) is type(y):
            return
        elif (rtol > 0 and type(x) is float and type(y) is float
              and abs(x - y) <= rtol * max(abs(x), abs(y))):
            if near is not None:
                near.append(f"{path}: rerun {x!r} vs saved {y!r} (relative {abs(x - y) / max(abs(x), abs(y)):.1e})")
        else:
            diffs.append(f"{path}: rerun {x!r} != saved {y!r}")
    walk(a, b, "")
    return diffs
