#!/usr/bin/env python3
"""Source-identification test: can the 26 detector features tell WHICH benign dataset a query came from?

Benign only: Singh campus (target 1) vs Gao top-1M crawl (target 0).
Rows come only through fold_loader (verified routing), from one fold/seed whose benign split is the
standard one: campus split by host, top-1M split by capture file. Attack rows are dropped.
Note: top-1M is split by FILE, and 3,104 (src, reg_domain) pairs occur in both its train and test files,
so the clean subset (top-1M test rows whose domain never appears in top-1M training) is reported too.
Train = capped campus train hosts + top-1M train files. Test = campus test hosts + top-1M test files
(natural, unsampled). Report: balanced accuracy, ROC-AUC, confusion matrix, feature importance,
single-feature AUCs, and the top-1M result on the CLEAN subset (test domains never seen in training).

High scores = the features carry a strong dataset fingerprint (expected, given different networks and
years); it does NOT by itself prove or disprove the attack detector. It tells us how carefully
cross-source results must be read, and which features carry the fingerprint.
Usage: python source_id.py [seed]
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

import fold_loader as fl

warnings.filterwarnings("ignore", message="X does not have valid feature names")

SCHEME, FOLD = "LOTO", "iodine"          # any LOTO fold: benign split is identical across LOTO folds
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
COLS = fl.FEATURES_26 + ["reg_domain"]      # loader reads src/ts itself for routing; label comes from the manifest
OUT = os.path.join(fl.SPL, f"source_id_seed{SEED}.json")


def lab_of():
    cap = pd.read_csv(os.path.join(fl.DATA, "capture_provenance.csv"))
    return dict(zip(cap.capture_id, cap.lab))


def benign_train():
    """Training rows, kept lean: float32 features + target per capture; top-1M domains kept as a set."""
    labs = lab_of()
    X, y, seen = [], [], set()
    for row, df in fl.iter_fold(SCHEME, FOLD, SEED, "train", cols=COLS):
        if row.label != 0:
            continue
        t = int(labs[row.capture_id] == "lab_singh")
        if not t:
            seen.update(df.reg_domain.astype(str).unique())
        X.append(df[fl.FEATURES_26].to_numpy(dtype=np.float32))
        y.append(np.full(len(df), t, dtype=np.int8))
        del df
        print(f"  train: {row.capture_id[:8]} {labs[row.capture_id]} rows={len(y[-1]):,}", flush=True)
    return np.vstack(X), np.concatenate(y), seen


def main():
    X, yt, seen_domains = benign_train()
    print(f"\ntrain rows: campus {int(yt.sum()):,} | top-1M {int((yt == 0).sum()):,} | top-1M train domains {len(seen_domains):,}")
    w = np.where(yt == 1, 0.5 / yt.mean(), 0.5 / (1 - yt.mean()))   # balance classes
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=SEED,
                           n_jobs=4, verbose=-1)
    model.fit(X, yt, sample_weight=w, feature_name=fl.FEATURES_26)
    del X, yt, w

    # test is streamed capture by capture (7M+ campus rows): keep only scores, labels and a feature sample
    labs = lab_of()
    ys, ps, cl, samples = [], [], [], []
    rng = np.random.default_rng(SEED)
    for row, df in fl.iter_fold(SCHEME, FOLD, SEED, "test", cols=COLS):
        if row.label != 0:
            continue
        t = int(labs[row.capture_id] == "lab_singh")
        ps.append(model.predict_proba(df[fl.FEATURES_26].to_numpy(dtype=np.float32))[:, 1])
        ys.append(np.full(len(df), t))
        cl.append(np.ones(len(df), bool) if t else ~df.reg_domain.astype(str).isin(seen_domains).values)
        k = min(len(df), 20_000)
        samples.append(df[fl.FEATURES_26].iloc[rng.choice(len(df), k, replace=False)].astype(np.float32).assign(target=t))
        print(f"  test: {row.capture_id[:8]} {labs[row.capture_id]} rows={len(df):,}", flush=True)
    y, p, clean = np.concatenate(ys), np.concatenate(ps), np.concatenate(cl)
    pred = (p >= 0.5).astype(int)
    sample = pd.concat(samples, ignore_index=True)

    def scores(mask):
        cm = confusion_matrix(y[mask], pred[mask], labels=[0, 1])
        return {"rows": int(mask.sum()), "balanced_accuracy": round(balanced_accuracy_score(y[mask], pred[mask]), 4),
                "roc_auc": round(roc_auc_score(y[mask], p[mask]), 4),
                "confusion [[top1M->top1M, top1M->campus], [campus->top1M, campus->campus]]": cm.tolist()}

    res = {"seed": SEED, "fold_used_for_benign_split": f"{SCHEME}/{FOLD}",
           "all_test_rows": scores(np.ones(len(y), bool)),
           "clean_subset (top-1M test domains never in training)": scores(clean),
           "top1m_test_rows_dropped_as_seen_domain": int((~clean).sum())}
    imp = pd.Series(model.booster_.feature_importance("gain"), index=fl.FEATURES_26)
    res["top_features_by_gain_share"] = (imp / imp.sum()).sort_values(ascending=False).head(10).round(3).to_dict()
    single = {}
    for f in fl.FEATURES_26:
        a = roc_auc_score(sample.target, sample[f])
        single[f] = round(max(a, 1 - a), 4)                      # direction-free separability (sampled test rows)
    res["single_feature_auc_top10"] = dict(sorted(single.items(), key=lambda kv: -kv[1])[:10])
    json.dump(res, open(OUT, "w"), indent=2)
    print("\n" + json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
