#!/usr/bin/env python3
"""Slow-tunnel stress test (arm A = rate cap, arm B = thinning) on the held-out attacks of every fold.

Question: does the detector still catch an unseen tunnel when the attacker slows it down?

Only the 3 window features depend on time (WINDOW_S = 60 s). Name-shape features are per query, history is the
last HIST_N queries (count-based). So for each held-out attack capture we keep every query and its content and
recompute window + history features with the extractor's OWN KeyState/behaviour() and the extractor's loop
(same key = (src, reg_domain), same per-file state, same idle sweep), under modified timing:

  arm A  cap_<r>   rate cap of r queries/min per key: t'_i = t'_{i-1} + max(t_i - t_{i-1}, 60/r + 1 ms)
                   (gaps already slower than the cap are kept; faster bursts are spread out, like a rate limiter;
                   a 60 s window then holds at most max(1, ceil(r)) queries of the key). Retimed keys can
                   overtake each other, so features are replayed in global order of the NEW timestamps.
  arm B  thin_<k>  keep every k-th query of each key, original timestamps (feature-window sensitivity ONLY,
                   not a real slower tunnel: it deletes chunks a real tool would still send)

Integrity checks (script stops on failure):
  1. identity: recomputing with the ORIGINAL timestamps must reproduce the stored window+history features
  2. same model: retrained fold model must reproduce the saved frozen thresholds and native test recall
     of data/results/eval_<scheme>_<fold>_seed<S>.json (training code copied from train_eval.run_fold)
Benign traffic is untouched, so campus / top-1M false-alarm rates are those of the saved eval files.

Report per fold x mode: row recall at each frozen threshold, capture-key detection (capture-key = (capture, src,
reg_domain) with >= 10 queries, detected = at least one alarm; NOT split into sessions at 24 h idle gaps, so it
is a per-key, not a per-session, metric), and an UPPER BOUND on leak volume: r*60 queries/hour x mean encoded
subdomain length (characters of encoded data, not raw bytes).

Usage: python slow_stretch.py [seed] [fold ...]   (run alone: not while training or the audit is running)
"""
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ONLY = set(sys.argv[2:])
sys.argv = [sys.argv[0], str(SEED)]                 # train_eval reads its seed from argv at import
import train_eval as te                              # noqa: E402  (reuse its helpers, same code)
import fold_loader as fl                             # noqa: E402
import features as fx                                # noqa: E402  (extractor: KeyState, behaviour, constants)
from campus_cache import Campus                      # noqa: E402
from lightgbm import LGBMClassifier                  # noqa: E402

F = fl.FEATURES_26
BEH = ["win_queries", "win_unique_subs", "win_unique_ratio",
       "hist_mean_entropy", "hist_mean_sub_len", "hist_max_sub_len", "hist_unique_ratio"]
RATES = [60, 10, 1, 0.1]                             # queries per minute per key
THINS = [10, 100]
MIN_KEY_Q = 10
COLS = F + ["ts", "src", "qname", "reg_domain"]


def recompute(ts, keys, subs, ent, slen):
    """The extractor's loop (features.extract_pcap) over one capture, rows already in time order."""
    states, last_sweep = {}, None
    out = np.empty((len(ts), len(BEH)), np.float64)
    for i in range(len(ts)):
        st = states.get(keys[i])
        if st is None:
            st = states[keys[i]] = fx.KeyState()
        b = fx.behaviour(st, ts[i], subs[i], ent[i], slen[i])
        out[i] = [b[c] for c in BEH]
        if last_sweep is None or ts[i] - last_sweep > 3600:
            states = {k: v for k, v in states.items() if ts[i] - v.last <= fx.IDLE_EXPIRE_S}
            last_sweep = ts[i]
    return out


CAP_MARGIN_S = 1e-3   # gap must EXCEED 60/r: the extractor keeps entries with ts - first <= WINDOW_S


def cap_times(ts, keys, rate):
    """Per-key rate limiter: t'_i = t'_{i-1} + max(t_i - t_{i-1}, 60/r + margin). Keeps every query and its
    within-key order; a 60 s window then holds at most max(1, ceil(r)) queries of one key."""
    ts = np.asarray(ts, dtype=np.float64)            # never inherit an integer dtype (would drop the margin)
    gap = 60.0 / rate + CAP_MARGIN_S
    new, prev = np.empty(len(ts), dtype=np.float64), {}
    for i in range(len(ts)):
        p = prev.get(keys[i])
        new[i] = ts[i] if p is None else p[1] + max(ts[i] - p[0], gap)
        prev[keys[i]] = (ts[i], new[i])
    return new


def max_window(rate):
    """Most queries of one key inside the extractor's window (kept while ts - first <= WINDOW_S) under cap_times:
    n queries fit iff (n-1)*gap <= 60 with gap > 60/r, i.e. n-1 < r, so n = ceil(r) (and >= 1). Any rate r > 0."""
    return max(1, int(np.ceil(rate)))


def recompute_retimed(new_ts, keys, subs, ent, slen):
    """Retimed keys can overtake each other, so replay in GLOBAL order of the new timestamps (as the extractor
    would see that traffic: its idle sweep is global), then return rows in the original order.
    Ties keep the original order (stable sort), as the extractor's stable sort does."""
    order = np.argsort(new_ts, kind="stable")
    out_sorted = recompute(new_ts[order], [keys[i] for i in order], [subs[i] for i in order],
                           ent[order], slen[order])
    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def thin_mask(keys, k):
    seen, m = defaultdict(int), np.zeros(len(keys), bool)
    for i, key in enumerate(keys):
        m[i] = seen[key] % k == 0
        seen[key] += 1
    return m


def heldout_captures(scheme, fold):
    """Held-out attack test rows per capture, in stored (time) order."""
    for row, df in fl.iter_fold(scheme, fold, SEED, "test", cols=COLS, skip_campus=True):
        if int(row.label) != 1 or not len(df):
            continue
        ts = fl.parse_ts(df.ts)
        assert np.all(np.diff(ts) >= 0), f"{row.capture_id}: rows not in time order"
        reg = df.reg_domain.astype(str).to_numpy()
        keys = list(zip(df.src.astype(str).to_numpy(), reg))
        subs = [fx.static_features(q, r)[1] for q, r in zip(df.qname.astype(str), reg)]
        yield row.capture_id, df, ts, keys, subs


def train_fold(scheme, fold, campus, part_codes, params):
    """Exact copy of train_eval.run_fold training + threshold steps."""
    p = params[(params.scheme == scheme) & (params.fold == fold) & (params.seed == SEED)].iloc[0]
    Xn, yn, _, _, _ = te.non_campus(scheme, fold, "train", with_domain=True)
    parts, ys = [Xn], [yn]
    keep = campus.train_keep(SEED, p.campus_host_cap, part_codes)
    assert int(keep.sum()) == int(p.campus_train_queries), "campus train rows != plan"
    parts.append(np.asarray(campus.X[np.flatnonzero(keep)])); ys.append(np.zeros(int(keep.sum()), np.int8))
    X = np.vstack(parts); y = np.concatenate(ys)
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=SEED,
                           n_jobs=4, verbose=-1)
    model.fit(X, y, sample_weight=w, feature_name=F)
    del X, y, w, parts, ys
    Xv, yv, _, _, _ = te.non_campus(scheme, fold, "val")
    sv = model.predict_proba(Xv)[:, 1] if len(Xv) else np.zeros(0)
    val_benign = {"top1m": sv[yv == 0], "campus": te.predict_rows(model, campus.X, np.flatnonzero(part_codes == 1))}
    thr, _ = te.thresholds(val_benign)
    return model, thr


def score(model, X):
    return model.predict_proba(X.astype(np.float32))[:, 1] if len(X) else np.zeros(0)


def summarize(scores, keys, slen, winq, thr, qpm):
    r = {"rows": int(len(scores)), "mean_win_queries": round(float(np.mean(winq)), 2) if len(winq) else None}
    r["recall"] = {k: round(float((scores > t).mean()), 4) for k, t in thr.items()}
    kq = pd.Series(1, index=pd.MultiIndex.from_tuples(keys)).groupby(level=[0, 1, 2]).size()
    big = kq[kq >= MIN_KEY_Q].index
    r["capture_keys_ge10"] = int(len(big))
    r["capture_key_detected"] = {}
    for k, t in thr.items():
        hit = pd.Series(scores > t, index=pd.MultiIndex.from_tuples(keys)).groupby(level=[0, 1, 2]).any()
        r["capture_key_detected"][k] = round(float(hit.loc[big].mean()), 4) if len(big) else None
    if qpm is not None:
        r["leak_upper_bound_encoded_chars_per_hour_per_key"] = round(qpm * 60 * float(np.mean(slen)))
    return r


def run_fold(scheme, fold, campus, part_codes, params, saved):
    t0 = time.time()
    model, thr = train_fold(scheme, fold, campus, part_codes, params)
    for k, t in thr.items():                                              # check 2a: same thresholds
        assert np.isclose(t, saved["thresholds"][k], rtol=1e-9, atol=0), f"threshold {k}: {t} vs {saved['thresholds'][k]}"
    modes = {"native": None, **{f"cap_{r}": r for r in RATES}, **{f"thin_{k}": k for k in THINS}}
    acc = {m: {"s": [], "keys": [], "slen": [], "winq": []} for m in modes}
    n_ident = 0
    for cap, df, ts, keys, subs in heldout_captures(scheme, fold):
        X0 = df[F].to_numpy(np.float64)
        ent = df.sub_entropy.to_numpy(np.float64); slen = df.sub_len.to_numpy(np.float64)
        ib = [F.index(c) for c in BEH]
        same = recompute(ts, keys, subs, ent, slen)                       # check 1: identity
        bad = ~np.isclose(same, X0[:, ib], rtol=1e-9, atol=1e-12)
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise SystemExit(f"IDENTITY FAIL {cap}: {bad.any(1).sum()} rows differ, first row {i} "
                             f"{BEH[j]} stored={X0[i, ib[j]]} recomputed={same[i, j]}")
        n_ident += len(ts)
        ckeys = [(cap,) + k for k in keys]
        for m, prm in modes.items():
            X, kk, sl = X0.copy(), ckeys, slen
            if m.startswith("cap_"):
                X[:, ib] = recompute_retimed(cap_times(ts, keys, prm), keys, subs, ent, slen)
                assert X[:, ib[0]].max() <= max_window(prm), f"{m}: window holds more queries than the cap allows"
            elif m.startswith("thin_"):
                sel = thin_mask(keys, prm)
                sub_k = [k for k, s in zip(keys, sel) if s]
                X = X0[sel].copy()
                X[:, ib] = recompute(ts[sel], sub_k, [s for s, z in zip(subs, sel) if z], ent[sel], slen[sel])
                kk = [k for k, s in zip(ckeys, sel) if s]; sl = slen[sel]
            acc[m]["s"].append(score(model, X)); acc[m]["keys"] += kk; acc[m]["slen"].append(sl); acc[m]["winq"].append(X[:, ib[0]])
    res = {"scheme": scheme, "fold": fold, "seed": SEED, "thresholds": thr, "identity_rows_checked": n_ident,
           "modes": {}}
    for m, a in acc.items():
        s = np.concatenate(a["s"]) if a["s"] else np.zeros(0)
        res["modes"][m] = summarize(s, a["keys"], np.concatenate(a["slen"]) if a["slen"] else np.zeros(0),
                                    np.concatenate(a["winq"]) if a["winq"] else np.zeros(0), thr,
                                    modes[m] if m.startswith("cap_") else None)
    nat = res["modes"]["native"]["recall"]                                 # check 2b: same native recall
    for k, v in saved["heldout_attack"]["recall"].items():
        assert abs(nat[k] - v) < 1e-9, f"native recall {k}: {nat[k]} vs saved {v}"
    assert res["modes"]["native"]["rows"] == saved["heldout_attack"]["rows"], "held-out attack row count differs"
    res["seconds"] = round(time.time() - t0)
    return res


def main():
    params = fl.params()
    campus = Campus()
    part_codes = campus.partition(SEED)
    out_rows, all_res = [], []
    for scheme, fold in params[params.seed == SEED][["scheme", "fold"]].itertuples(index=False, name=None):
        if fold == "lab_singh" or (ONLY and fold not in ONLY):
            continue
        saved = json.load(open(os.path.join(te.OUT, f"eval_{scheme}_{fold}_seed{SEED}.json")))
        print(f"\n=== {scheme}/{fold} seed {SEED} ===", flush=True)
        r = run_fold(scheme, fold, campus, part_codes, params, saved)
        all_res.append(r)
        print(f"  identity OK on {r['identity_rows_checked']} rows; thresholds + native recall match saved run")
        for m, d in r["modes"].items():
            print(f"  {m:9s} rows {d['rows']:>8}  mean win_queries {d['mean_win_queries']:>7}  recall@0.1% {d['recall']['worst_0.1pct']:.4f}  "
                  f"recall@1% {d['recall']['worst_1pct']:.4f}  capture-keys>=10 detected@0.1% {d['capture_key_detected']['worst_0.1pct']}",
                  flush=True)
            out_rows.append({"scheme": scheme, "fold": fold, "mode": m, "rows": d["rows"], **{f"recall_{k}": v for k, v in d["recall"].items()},
                             "mean_win_queries": d["mean_win_queries"], "capture_keys_ge10": d["capture_keys_ge10"], **{f"capkey_det_{k}": v for k, v in d["capture_key_detected"].items()},
                             "leak_ub_chars_per_hour": d.get("leak_upper_bound_encoded_chars_per_hour_per_key")})
        print(f"  ({r['seconds']}s)", flush=True)
    tag = "" if not ONLY else "_" + "_".join(sorted(ONLY))
    json.dump(all_res, open(os.path.join(te.OUT, f"slow_stretch_seed{SEED}{tag}.json"), "w"), indent=2)
    tab = pd.DataFrame(out_rows)
    tab.to_csv(os.path.join(te.OUT, f"slow_stretch_seed{SEED}{tag}.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\n" + tab.pivot_table(index=["scheme", "fold"], columns="mode", values="recall_worst_0.1pct", sort=False)
          [["native"] + [f"cap_{r}" for r in RATES] + [f"thin_{k}" for k in THINS]].to_string())


if __name__ == "__main__":
    main()
