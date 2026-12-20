#!/usr/bin/env python3
"""Phase 3: feature ablation + full-model shuffled-label control, on the SAME folds, splits, seeds, model settings
and threshold rule as the baseline. Never uses test labels for any choice. Baseline files are never touched.

Variants (feature lists fixed here, before any ablation result exists):
  lexical      the 19 per-query name-shape features (no 60 s window, no last-10 history)
  no_hmsl      all 26 baseline features except hist_mean_sub_len (the dominant gain feature)
  shuffled     all 26 features, TRAINING labels randomly permuted (rng seed = split seed); NEGATIVE CONTROL: with
               a sound pipeline, recall on held-out attacks should collapse far below the baseline. It need not equal
               the validation FPR exactly (validation and test distributions differ).
Harness check (stops before any variant runs): the same code with all 26 features and real labels must reproduce
every value of the saved baseline eval JSON (frozen_metrics.compare_to_saved, floats within REPRO_RTOL) on THREE folds covering every code
branch: LOTO/dnspot (ordinary), LOLO/lab_gao (held-out lab with benign + attacks, PR-AUC branch) and
LOLO/lab_singh (campus fully held out, no campus training rows). Ablation differences then come only from the
feature list / labels, not from a different training path.
Reuse of an existing variant result requires matching ablation_id AND variant, seed, scheme, fold and feature list.
Output: data/results_ablation/<variant>/eval_<scheme>_<fold>_seed<S>.json (same schema as baseline, plus
"variant", "features", "ablation_id"), summary_<variant>_seed<S>.csv, and comparison_seed<S>.csv (variant vs
baseline per fold and threshold rule).
Usage: python ablation.py [seed] [variant ...]      (default: lexical no_hmsl; shuffled only when named)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
VARIANTS = sys.argv[2:] or ["lexical", "no_hmsl"]
sys.argv = [sys.argv[0], str(SEED)]                 # train_eval reads its seed from argv at import
import train_eval as te                              # noqa: E402
import fold_loader as fl                             # noqa: E402
import frozen_metrics as fm                          # noqa: E402
from campus_cache import Campus                      # noqa: E402
from lightgbm import LGBMClassifier                  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

F26 = fl.FEATURES_26
BEHAVIOUR = ["win_queries", "win_unique_subs", "win_unique_ratio",
             "hist_mean_entropy", "hist_mean_sub_len", "hist_max_sub_len", "hist_unique_ratio"]
DEF = {
    "lexical": {"features": [f for f in F26 if f not in BEHAVIOUR], "shuffle": False},
    "no_hmsl": {"features": [f for f in F26 if f != "hist_mean_sub_len"], "shuffle": False},
    "shuffled": {"features": list(F26), "shuffle": True},
}
OUT = os.path.join(fl.DATA, "results_ablation")
HARNESS_FOLDS = [("LOTO", "dnspot"), ("LOLO", "lab_gao"), ("LOLO", "lab_singh")]


def run_variant_fold(scheme, fold, campus, part_codes, params, feats, shuffle):
    """train_eval.run_fold with a feature subset (column selection only) and optional training-label shuffle."""
    idx = [F26.index(f) for f in feats]
    p = params[(params.scheme == scheme) & (params.fold == fold) & (params.seed == SEED)].iloc[0]
    singh_held = fold == "lab_singh"
    Xn, yn, _, _, dn = te.non_campus(scheme, fold, "train", with_domain=True)
    top_train_domains = set(dn[yn == 0]) if dn is not None else set()
    parts = [Xn[:, idx]]; ys = [yn]
    if not singh_held:
        keep = campus.train_keep(SEED, p.campus_host_cap, part_codes)
        assert int(keep.sum()) == int(p.campus_train_queries), "campus train rows != plan"
        parts.append(np.asarray(campus.X[np.flatnonzero(keep)])[:, idx]); ys.append(np.zeros(int(keep.sum()), np.int8))
    X = np.vstack(parts); y = np.concatenate(ys)
    if shuffle:
        y = np.random.default_rng(SEED).permutation(y)
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=SEED,
                           n_jobs=4, verbose=-1)
    model.fit(X, y, sample_weight=w, feature_name=feats)
    n_train = {"benign": int((y == 0).sum()), "attack": int((y == 1).sum())}
    del X, y, w, parts, ys

    def pred_campus(rows):
        out = np.empty(len(rows), np.float64)
        for a in range(0, len(rows), te.CHUNK):
            out[a:a + te.CHUNK] = model.predict_proba(np.asarray(campus.X[rows[a:a + te.CHUNK]])[:, idx])[:, 1]
        return out
    Xv, yv, labv, _, _ = te.non_campus(scheme, fold, "val")
    sv = model.predict_proba(Xv[:, idx])[:, 1] if len(Xv) else np.zeros(0)
    val_benign = {"top1m": sv[(yv == 0)]}
    if not singh_held:
        val_benign["campus"] = pred_campus(np.flatnonzero(part_codes == 1))
    thr, basis = te.thresholds(val_benign)
    val_attack_recall = {k: round(float((sv[yv == 1] > t).mean()), 4) for k, t in thr.items()} if (yv == 1).any() else {}
    Xt, yt, labt, toolt, dt = te.non_campus(scheme, fold, "test", with_domain=True)
    st = model.predict_proba(Xt[:, idx])[:, 1] if len(Xt) else np.zeros(0)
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
    cidx = np.flatnonzero(part_codes == 2) if not singh_held else np.arange(len(campus.host))
    sc = pred_campus(cidx)
    res["campus_benign" + ("_ALL (Singh held out)" if singh_held else "_heldout_hosts")] = \
        te.fpr_block(sc, thr, hosts=np.asarray(campus.host[cidx]))
    top, clean = te.top1m_masks(yt, labt, dt, top_train_domains)
    if fold == "lab_gao":
        res["heldout_lab_benign (Gao top-1M)"] = te.fpr_block(st[top], thr)
        g = labt == "lab_gao"
        res["heldout_lab_pr_auc (Gao attacks vs Gao benign)"] = round(float(average_precision_score(yt[g], st[g])), 4)
    else:
        res["top1m_benign_all"] = te.fpr_block(st[top], thr)
        res["top1m_benign_clean (domain never in top-1M training)"] = te.fpr_block(st[clean], thr)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=feats)
    res["top_features_by_gain_share"] = (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict()
    return res


def reusable(old, aid, variant, scheme, fold, feats):
    """An existing result is reused only if it is from this exact ablation code/data AND is the same experiment."""
    return (old.get("ablation_id") == aid and old.get("variant") == variant and old.get("seed") == SEED
            and old.get("scheme") == scheme and old.get("fold") == fold and old.get("features") == feats)


def ablation_id(rid):
    h = hashlib.sha256(rid.encode())
    h.update(open(os.path.abspath(__file__), "rb").read())
    return h.hexdigest()[:16]


def main():
    bad = [v for v in VARIANTS if v not in DEF]
    assert not bad, f"unknown variant(s) {bad}; choose from {list(DEF)}"
    params = fl.params()
    rid = te.run_id()
    aid = ablation_id(rid)
    keys = list(params[params.seed == SEED][["scheme", "fold"]].itertuples(index=False, name=None))
    for s, f in keys:
        saved = json.load(open(os.path.join(te.OUT, f"eval_{s}_{f}_seed{SEED}.json")))
        assert saved.get("run_id") == rid, f"baseline {s}/{f} seed {SEED} is from run_id {saved.get('run_id')}, not {rid}"
    campus = Campus()
    part_codes = campus.partition(SEED)
    # harness check: all 26 features + real labels must reproduce the saved baseline exactly, every branch
    for hs, hf in HARNESS_FOLDS:
        t0 = time.time()
        res = run_variant_fold(hs, hf, campus, part_codes, params, list(F26), False)
        near = []
        diffs = fm.compare_to_saved(res, json.load(open(os.path.join(te.OUT, f"eval_{hs}_{hf}_seed{SEED}.json"))),
                                    rtol=fm.REPRO_RTOL, near=near)
        if diffs:
            raise SystemExit(f"HARNESS CHECK FAIL ({hs}/{hf} seed {SEED}): {len(diffs)} differences, first: " + "; ".join(diffs[:5]))
        print(f"harness check: all-26 rerun of {hs}/{hf} seed {SEED} reproduces every saved baseline metric "
              f"({round(time.time() - t0)}s)", flush=True)
        for x in near:
            print(f"    within tolerance only: {x}", flush=True)
    comp = []
    for v in VARIANTS:
        d = os.path.join(OUT, v); os.makedirs(d, exist_ok=True)
        feats, shuffle = DEF[v]["features"], DEF[v]["shuffle"]
        rows = []
        for scheme, fold in keys:
            path = os.path.join(d, f"eval_{scheme}_{fold}_seed{SEED}.json")
            old = json.load(open(path)) if os.path.exists(path) else {}
            if reusable(old, aid, v, scheme, fold, feats):
                r = old; print(f"{v} {scheme}/{fold}: already done in this exact ablation run, reusing")
            else:
                t0 = time.time()
                print(f"\n=== {v} {scheme}/{fold} seed {SEED} ({len(feats)} features{', SHUFFLED labels' if shuffle else ''}) ===", flush=True)
                r = run_variant_fold(scheme, fold, campus, part_codes, params, feats, shuffle)
                r.update(variant=v, features=feats, shuffled_training_labels=shuffle, run_id=rid, ablation_id=aid,
                         seconds=round(time.time() - t0))
                json.dump(r, open(path + ".tmp", "w"), indent=2); os.replace(path + ".tmp", path)
                print(f"  recall {r['heldout_attack']['recall']}  ({r['seconds']}s)", flush=True)
            base = json.load(open(os.path.join(te.OUT, f"eval_{scheme}_{fold}_seed{SEED}.json")))
            for k in r["thresholds"]:
                c = r.get("campus_benign_heldout_hosts") or r.get("campus_benign_ALL (Singh held out)")
                cb = base.get("campus_benign_heldout_hosts") or base.get("campus_benign_ALL (Singh held out)")
                row = {"variant": v, "scheme": scheme, "fold": fold, "threshold_rule": k,
                       "recall": r["heldout_attack"]["recall"].get(k), "baseline_recall": base["heldout_attack"]["recall"].get(k),
                       "campus_fpr": c[k]["fpr"], "baseline_campus_fpr": cb[k]["fpr"],
                       "campus_hosts_alarmed": c[k]["hosts_alarmed"], "baseline_campus_hosts_alarmed": cb[k]["hosts_alarmed"]}
                rows.append(row); comp.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(d, f"summary_{v}_seed{SEED}.csv"), index=False)
    tab = pd.DataFrame(comp)
    tag = "_".join(VARIANTS)
    tab.to_csv(os.path.join(OUT, f"comparison_{tag}_seed{SEED}.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    for rule in ("worst_0.1pct", "fixed_0.5"):
        print(f"\n=== {rule}: variant vs baseline (seed {SEED}) ===")
        print(tab[tab.threshold_rule == rule].drop(columns="threshold_rule").to_string(index=False))


if __name__ == "__main__":
    main()
