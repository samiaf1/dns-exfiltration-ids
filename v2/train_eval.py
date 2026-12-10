#!/usr/bin/env python3
"""First honest detector run: LightGBM on the 26 features, every LOLO/LOTO fold, one seed.

Rows: non-campus via fold_loader.iter_fold (verified routing); campus via campus_cache (same route + sampler,
re-checked against the manifests on every use).
Threshold: chosen on VALIDATION benign scores only, frozen, then applied to test. Four rules, all reported:
  fixed_0.5 | pooled_1pct (99th pct of all val benign) | worst_1pct / worst_0.1pct (max over benign sources of
  each source's 99th / 99.9th pct, so every source is <=1% / <=0.1% on validation). Alarm = score > threshold.
Test reporting (never mixed into one score):
  held-out attacks: recall overall and per tool_group
  campus benign (held-out hosts, or all campus when Singh is held out): FPR, alarms, hosts alarmed, alarms/host
  top-1M benign: FPR on all test rows and on the CLEAN subset (domain never in top-1M training)
  held-out lab benign (Gao fold only): FPR, plus PR-AUC within the held-out lab (its attacks + its benign)
Usage: python train_eval.py [seed] [fold ...]      e.g.  python train_eval.py 0      or  python train_eval.py 0 lab_chen
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

import fold_loader as fl
from campus_cache import Campus

warnings.filterwarnings("ignore", message="X does not have valid feature names")
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ONLY = set(sys.argv[2:])
OUT = os.path.join(fl.DATA, "results")
F = fl.FEATURES_26
CHUNK = 2_000_000


def run_id():
    """Identity of this run: data fingerprint + exact code of the scripts that produce results.
    A saved fold result is reused only if its run_id matches (no stale or fake results mixed in)."""
    import hashlib
    h = hashlib.sha256(open(os.path.join(fl.SPL, "cache_fingerprint.txt"), "rb").read())
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("train_eval.py", "fold_loader.py", "campus_cache.py", "splits.py"):
        h.update(open(os.path.join(here, f), "rb").read())
    h.update(open(os.path.join(fl.SPL, "folds.csv"), "rb").read())
    return h.hexdigest()[:16]


def lab_map():
    cap = pd.read_csv(os.path.join(fl.DATA, "capture_provenance.csv"))
    return dict(zip(cap.capture_id, cap.lab)), dict(zip(cap.capture_id, cap.tool))


def non_campus(scheme, fold, part, with_domain=False):
    """Non-campus rows of one partition as (X float32, y, lab, tool, reg_domain|None)."""
    labs, tools = lab_map()
    X, y, lab, tool, dom = [], [], [], [], []
    cols = F + (["reg_domain"] if with_domain else [])
    for row, df in fl.iter_fold(scheme, fold, SEED, part, cols=cols, skip_campus=True):
        n = len(df)
        X.append(df[F].to_numpy(dtype=np.float32)); y.append(np.full(n, int(row.label), np.int8))
        lab.append(np.full(n, labs[row.capture_id], object)); tool.append(np.full(n, row.tool_group, object))
        if with_domain:
            dom.append(df.reg_domain.astype(str).to_numpy())
    if not X:
        return np.zeros((0, len(F)), np.float32), np.zeros(0, np.int8), np.zeros(0, object), np.zeros(0, object), None
    return (np.vstack(X), np.concatenate(y), np.concatenate(lab), np.concatenate(tool),
            np.concatenate(dom) if with_domain else None)


def predict_rows(model, X, idx=None):
    idx = np.arange(len(X)) if idx is None else idx
    out = np.empty(len(idx), np.float64)
    for a in range(0, len(idx), CHUNK):
        out[a:a + CHUNK] = model.predict_proba(np.asarray(X[idx[a:a + CHUNK]]))[:, 1]
    return out


def thresholds(val_scores):
    """val_scores: dict source -> benign validation scores. Returns frozen thresholds + their basis."""
    allb = np.concatenate([v for v in val_scores.values() if len(v)])
    srcs = {k: v for k, v in val_scores.items() if len(v)}
    return {"fixed_0.5": 0.5,
            "pooled_1pct": float(np.quantile(allb, 0.99)),
            "worst_1pct": float(max(np.quantile(v, 0.99) for v in srcs.values())),
            "worst_0.1pct": float(max(np.quantile(v, 0.999) for v in srcs.values()))}, \
           {k: int(len(v)) for k, v in srcs.items()}


def top1m_masks(yt, labt, dt, top_train_domains):
    """Row selection for top-1M benign test rows: 'top' = every top-1M benign test row; 'clean' = those whose
    registered domain never occurs in top-1M training. Boolean masks over the test array (= row identities)."""
    top = (yt == 0) & (labt == "lab_gao")
    # hash lookup: np.isin on large string (object) arrays compares every pair (hours on 840k x 640k)
    clean = top & ~pd.Series(dt).isin(top_train_domains).to_numpy(dtype=bool)
    return top, clean


def fpr_block(scores, thr, hosts=None):
    r = {"rows": int(len(scores))}
    if not len(scores):
        return r
    for name, t in thr.items():
        a = scores > t
        d = {"fpr": round(float(a.mean()), 6), "alarms": int(a.sum()), "ties_at_threshold": int((scores == t).sum())}
        if hosts is not None:
            per = pd.Series(a.astype(np.int32)).groupby(hosts).sum()
            hit = per[per > 0]
            d.update(hosts=int(len(per)), hosts_alarmed=int(len(hit)),
                     alarms_per_alarmed_host_median=float(hit.median()) if len(hit) else 0.0,
                     alarms_per_alarmed_host_p95=float(hit.quantile(0.95)) if len(hit) else 0.0)
        r[name] = d
    return r


def run_fold(scheme, fold, campus, part_codes, params):
    t0 = time.time()
    p = params[(params.scheme == scheme) & (params.fold == fold) & (params.seed == SEED)].iloc[0]
    singh_held = fold == "lab_singh"
    # ---------- training data ----------
    Xn, yn, _, _, dn = non_campus(scheme, fold, "train", with_domain=True)
    top_train_domains = set(dn[yn == 0]) if dn is not None else set()        # top-1M is the only non-campus benign
    parts = [Xn]; ys = [yn]
    if not singh_held:
        keep = campus.train_keep(SEED, p.campus_host_cap, part_codes)
        assert int(keep.sum()) == int(p.campus_train_queries), "campus train rows != plan"
        parts.append(np.asarray(campus.X[np.flatnonzero(keep)])); ys.append(np.zeros(int(keep.sum()), np.int8))
    X = np.vstack(parts); y = np.concatenate(ys)
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=SEED,
                           n_jobs=4, verbose=-1)
    model.fit(X, y, sample_weight=w, feature_name=F)
    n_train = {"benign": int((y == 0).sum()), "attack": int((y == 1).sum())}
    del X, y, w, parts, ys
    # ---------- validation: threshold only ----------
    Xv, yv, labv, _, _ = non_campus(scheme, fold, "val")
    sv = model.predict_proba(Xv)[:, 1] if len(Xv) else np.zeros(0)
    val_benign = {"top1m": sv[(yv == 0)]}
    if not singh_held:
        val_benign["campus"] = predict_rows(model, campus.X, np.flatnonzero(part_codes == 1))
    thr, basis = thresholds(val_benign)
    val_attack_recall = {k: round(float((sv[yv == 1] > t).mean()), 4) for k, t in thr.items()} if (yv == 1).any() else {}
    # ---------- test (thresholds already frozen) ----------
    Xt, yt, labt, toolt, dt = non_campus(scheme, fold, "test", with_domain=True)
    st = model.predict_proba(Xt)[:, 1] if len(Xt) else np.zeros(0)
    res = {"scheme": scheme, "fold": fold, "seed": SEED, "valid_metrics": p.valid_metrics,
           "threshold_note": ("calibrated on top-1M validation only: campus is fully held out, so worst_1pct does NOT "
                              "guarantee 1% campus false alarms here (out-of-source test)") if singh_held else
                             "calibrated on validation benign of every training-side source",
           "train_rows": n_train, "threshold_basis_val_benign_rows": basis,
           "thresholds": {k: float(v) for k, v in thr.items()}, "val_attack_recall": val_attack_recall}
    att = yt == 1
    res["heldout_attack"] = {"rows": int(att.sum()),
                             "recall": {k: round(float((st[att] > t).mean()), 4) for k, t in thr.items()} if att.any() else {},
                             "per_tool_recall": {tg: {k: round(float((st[att & (toolt == tg)] > t).mean()), 4)
                                                      for k, t in thr.items()} for tg in sorted(set(toolt[att]))}}
    # campus benign
    cidx = np.flatnonzero(part_codes == 2) if not singh_held else np.arange(len(campus.host))
    sc = predict_rows(model, campus.X, cidx)
    res["campus_benign" + ("_ALL (Singh held out)" if singh_held else "_heldout_hosts")] = \
        fpr_block(sc, thr, hosts=np.asarray(campus.host[cidx]))
    # top-1M benign (not held out) and held-out-lab benign
    top, clean = top1m_masks(yt, labt, dt, top_train_domains)
    if fold == "lab_gao":
        res["heldout_lab_benign (Gao top-1M)"] = fpr_block(st[top], thr)
        g = labt == "lab_gao"
        res["heldout_lab_pr_auc (Gao attacks vs Gao benign)"] = round(float(average_precision_score(yt[g], st[g])), 4)
    else:
        res["top1m_benign_all"] = fpr_block(st[top], thr)
        res["top1m_benign_clean (domain never in top-1M training)"] = fpr_block(st[clean], thr)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=F)
    res["top_features_by_gain_share"] = (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict()
    res["seconds"] = round(time.time() - t0)
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    params = fl.params()
    rid = run_id()
    print(f"run_id {rid}")
    campus = Campus()
    part_codes = campus.partition(SEED)
    keys = params[params.seed == SEED][["scheme", "fold"]].itertuples(index=False, name=None)
    all_res = []
    for scheme, fold in keys:
        if ONLY and fold not in ONLY:
            continue
        path = os.path.join(OUT, f"eval_{scheme}_{fold}_seed{SEED}.json")
        if os.path.exists(path):
            old = json.load(open(path))
            if old.get("run_id") == rid:
                print(f"{scheme}/{fold}: already done in this exact run, reusing")
                all_res.append(old)
                continue
            os.replace(path, path + f".stale_{old.get('run_id', 'unknown')}")
            print(f"{scheme}/{fold}: old result from a different run_id moved aside (*.stale_*)")
        print(f"\n=== {scheme}/{fold} seed {SEED} ===", flush=True)
        r = run_fold(scheme, fold, campus, part_codes, params)
        r["run_id"] = rid
        json.dump(r, open(path + ".tmp", "w"), indent=2)
        os.replace(path + ".tmp", path)
        all_res.append(r)
        c = r.get("campus_benign_heldout_hosts") or r.get("campus_benign_ALL (Singh held out)")
        print(f"  thresholds {r['thresholds']}")
        print(f"  held-out attack recall {r['heldout_attack']['recall']}")
        print(f"  campus FPR " + " ".join(f"{k}={c[k]['fpr']}" for k in r['thresholds']) + f"  ({r['seconds']}s)", flush=True)
    rows = []
    for r in all_res:
        c = r.get("campus_benign_heldout_hosts") or r.get("campus_benign_ALL (Singh held out)") or {}
        t = r.get("top1m_benign_all") or r.get("heldout_lab_benign (Gao top-1M)") or {}
        for k in r["thresholds"]:
            rows.append({"scheme": r["scheme"], "fold": r["fold"], "threshold_rule": k, "threshold": r["thresholds"][k],
                         "heldout_attack_recall": r["heldout_attack"]["recall"].get(k),
                         "campus_fpr": c.get(k, {}).get("fpr"), "campus_alarms": c.get(k, {}).get("alarms"),
                         "campus_hosts_alarmed": c.get(k, {}).get("hosts_alarmed"), "campus_hosts": c.get(k, {}).get("hosts"),
                         "top1m_fpr": t.get(k, {}).get("fpr")})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, f"summary_seed{SEED}.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\n" + tab[tab.threshold_rule == "worst_1pct"].drop(columns="threshold_rule").to_string(index=False))


if __name__ == "__main__":
    main()
