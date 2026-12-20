#!/usr/bin/env python3
"""Phase 2: reproduce each baseline fold ONCE, save the model, and analyse its test predictions.

Original runs saved only aggregate JSONs, so the minimum extra work is one rerun per fold:
  reproduce_fold() = train_eval.run_fold line for line (same helpers, same code), extended only to keep
  per-row test arrays (capture id, qname, host, ts).
Reproduction check (stops the fold on failure, nothing saved):
  - te.run_id() == run_id stored in the saved eval JSON  (same train_eval/fold_loader/campus_cache/splits code,
    same split manifests and data fingerprint)
  - EVERY value of eval_<scheme>_<fold>_seed<S>.json reproduced exactly (thresholds, all recalls incl. per tool,
    campus/top-1M FPR, alarms, hosts alarmed, row counts, PR-AUC, feature-gain shares), ignoring only
    "seconds" and "run_id" (compare_to_saved)
  Passing = the rerun reproduces every reported metric of the original experiment. It is evidence of a faithful
  reproduction, not proof of bit-identical original models (those were never saved).
Saved per fold in data/analysis/seed<S>/ (baseline files never touched):
  model_<scheme>_<fold>.txt (LightGBM booster) + its sha256, params, feature list, versions in the fold JSON
  attack_<..>.parquet   held-out attack test rows: capture_id, tool, qname, score
  top1m_<..>.parquet    top-1M benign test rows: capture_id, reg_domain, clean, score
  campus_hosthour_<..>.parquet  campus benign test rows aggregated per host x clock hour: queries, alarms per rule
  analysis_<..>.json    reproduction result + Phase 2 metrics (per capture, unique names, benign FP breakdown)
Usage: python analyze_frozen.py [seed] [fold ...]   (run alone; needs campus_ts.py sidecar built first)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ONLY = set(sys.argv[2:])
sys.argv = [sys.argv[0], str(SEED)]                 # train_eval reads its seed from argv at import
import train_eval as te                              # noqa: E402
import fold_loader as fl                             # noqa: E402
import campus_ts                                     # noqa: E402
import frozen_metrics as fm                          # noqa: E402
from campus_cache import Campus                      # noqa: E402
import lightgbm                                      # noqa: E402
from lightgbm import LGBMClassifier                  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

F = fl.FEATURES_26
OUT = os.path.join(fl.DATA, "analysis", f"seed{SEED}")


def non_campus_ext(scheme, fold, part):
    """te.non_campus(..., with_domain=True) plus capture_id and qname per row, same order."""
    labs, tools = te.lab_map()
    X, y, lab, tool, dom, cap, qn = [], [], [], [], [], [], []
    for row, df in fl.iter_fold(scheme, fold, SEED, part, cols=F + ["reg_domain", "qname"], skip_campus=True):
        n = len(df)
        X.append(df[F].to_numpy(dtype=np.float32)); y.append(np.full(n, int(row.label), np.int8))
        lab.append(np.full(n, labs[row.capture_id], object)); tool.append(np.full(n, row.tool_group, object))
        dom.append(df.reg_domain.astype(str).to_numpy()); cap.append(np.full(n, row.capture_id, object))
        qn.append(df.qname.astype(str).to_numpy())
    if not X:
        z = np.zeros(0, object)
        return np.zeros((0, len(F)), np.float32), np.zeros(0, np.int8), z, z, z, z, z
    return (np.vstack(X), np.concatenate(y), np.concatenate(lab), np.concatenate(tool), np.concatenate(dom),
            np.concatenate(cap), np.concatenate(qn))


def reproduce_fold(scheme, fold, campus, part_codes, params):
    """train_eval.run_fold, unchanged logic; returns (res, model, arrays)."""
    p = params[(params.scheme == scheme) & (params.fold == fold) & (params.seed == SEED)].iloc[0]
    singh_held = fold == "lab_singh"
    Xn, yn, _, _, dn = te.non_campus(scheme, fold, "train", with_domain=True)
    top_train_domains = set(dn[yn == 0]) if dn is not None else set()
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
    Xv, yv, labv, _, _ = te.non_campus(scheme, fold, "val")
    sv = model.predict_proba(Xv)[:, 1] if len(Xv) else np.zeros(0)
    val_benign = {"top1m": sv[(yv == 0)]}
    if not singh_held:
        val_benign["campus"] = te.predict_rows(model, campus.X, np.flatnonzero(part_codes == 1))
    thr, basis = te.thresholds(val_benign)
    val_attack_recall = {k: round(float((sv[yv == 1] > t).mean()), 4) for k, t in thr.items()} if (yv == 1).any() else {}
    Xt, yt, labt, toolt, dt, capt, qnt = non_campus_ext(scheme, fold, "test")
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
    cidx = np.flatnonzero(part_codes == 2) if not singh_held else np.arange(len(campus.host))
    sc = te.predict_rows(model, campus.X, cidx)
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
    imp = pd.Series(model.booster_.feature_importance("gain"), index=F)
    res["top_features_by_gain_share"] = (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict()
    arrays = dict(st=st, att=att, toolt=toolt, capt=capt, qnt=qnt, dt=dt, top=top, clean=clean, sc=sc, cidx=cidx)
    return res, model, thr, arrays


def campus_capture_of_rows(campus, cidx):
    cap = np.empty(len(cidx), object)
    for cid, a, b in campus.meta["offsets"]:
        lo, hi = np.searchsorted(cidx, [a, b])
        cap[lo:hi] = cid
    return cap


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def analyse_fold(scheme, fold, campus, part_codes, params, ts_all, rid):
    t0 = time.time()
    tag = f"{scheme}_{fold}"
    saved = json.load(open(os.path.join(te.OUT, f"eval_{tag}_seed{SEED}.json")))
    assert saved.get("run_id") == rid, f"{tag}: saved run_id {saved.get('run_id')} != current code/data {rid}"
    res, model, thr, A = reproduce_fold(scheme, fold, campus, part_codes, params)
    near = []
    diffs = fm.compare_to_saved(res, saved, rtol=fm.REPRO_RTOL, near=near)
    if diffs:
        raise SystemExit(f"REPRODUCTION FAIL {tag} seed {SEED}: {len(diffs)} differences, first: " + "; ".join(diffs[:5]))
    os.makedirs(OUT, exist_ok=True)
    mpath = os.path.join(OUT, f"model_{tag}.txt")
    model.booster_.save_model(mpath)
    out = {"scheme": scheme, "fold": fold, "seed": SEED, "run_id": rid,
           "reproduction": ("every value of the saved eval JSON reproduced exactly (except seconds/run_id)" if not near else
                            f"all keys, strings and integers exact; {len(near)} float(s) within relative {fm.REPRO_RTOL:g}, "
                            "all other floats exact (except seconds/run_id)"),
           "reproduction_within_tolerance": near,
           "model_file": os.path.basename(mpath), "model_sha256": sha256(mpath),
           "model_params": model.get_params(), "features": F, "thresholds": thr,
           "versions": {"lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    st, att = A["st"], A["att"]
    # A + B: held-out attacks
    if att.any():
        cap_table, out["per_capture"] = fm.per_capture(st[att], A["capt"][att], thr)
        cap_table.to_csv(os.path.join(OUT, f"per_capture_{tag}.csv"), index=False)
        out["unique_names"] = fm.unique_names(st[att], A["capt"][att], A["qnt"][att], thr)
        pd.DataFrame({"capture_id": A["capt"][att], "tool": A["toolt"][att], "qname": A["qnt"][att],
                      "score": st[att]}).to_parquet(os.path.join(OUT, f"attack_{tag}.parquet"), index=False)
    # C: benign false positives. top-1M (or held-out Gao benign) per capture file
    top = A["top"]
    if top.any():
        out["top1m_fp_by_capture"] = fm.group_fp(st[top], A["capt"][top], thr).to_dict("records")
        pd.DataFrame({"capture_id": A["capt"][top], "reg_domain": A["dt"][top], "clean": A["clean"][top],
                      "score": st[top]}).to_parquet(os.path.join(OUT, f"top1m_{tag}.parquet"), index=False)
    # campus: per host, per host-hour, per capture file
    cidx, sc = A["cidx"], A["sc"]
    hosts = np.asarray(campus.host[cidx]); ts = np.asarray(ts_all[cidx])
    out["campus_fp_hosts"], bins = fm.host_fp(sc, hosts, ts, thr)
    for k in thr:                                                    # must agree with the reproduced fpr_block
        key = [x for x in res if x.startswith("campus_benign")][0]
        assert out["campus_fp_hosts"][k]["alarms"] == res[key][k]["alarms"], "campus alarm totals disagree"
        assert out["campus_fp_hosts"][k]["hosts_alarmed"] == res[key][k]["hosts_alarmed"], "hosts alarmed disagree"
    bins["host"] = campus.hosts[bins.host.to_numpy()]
    bins.to_parquet(os.path.join(OUT, f"campus_hosthour_{tag}.parquet"), index=False)
    out["campus_fp_by_capture"] = fm.group_fp(sc, campus_capture_of_rows(campus, cidx), thr).to_dict("records")
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(os.path.join(OUT, f"analysis_{tag}.json.tmp"), "w"), indent=2, default=str)
    os.replace(os.path.join(OUT, f"analysis_{tag}.json.tmp"), os.path.join(OUT, f"analysis_{tag}.json"))
    return out


def main():
    try:                                                     # fail in seconds, not after 50 minutes of training
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("pyarrow is not importable in this Python: Parquet outputs cannot be written. Stopping "
                         "before any training.")
    params = fl.params()
    rid = te.run_id()
    keys = list(params[params.seed == SEED][["scheme", "fold"]].itertuples(index=False, name=None))
    missing = [f"{s}/{f}" for s, f in keys if not os.path.exists(os.path.join(te.OUT, f"eval_{s}_{f}_seed{SEED}.json"))]
    assert not missing, f"baseline incomplete for seed {SEED}: {missing}"
    campus = Campus()
    part_codes = campus.partition(SEED)
    ts_all = campus_ts.load(campus)
    rows = []
    for scheme, fold in keys:
        if ONLY and fold not in ONLY:
            continue
        print(f"\n=== {scheme}/{fold} seed {SEED} ===", flush=True)
        o = analyse_fold(scheme, fold, campus, part_codes, params, ts_all, rid)
        print(f"  REPRODUCED (all saved metrics match)  model sha256 {o['model_sha256'][:16]}", flush=True)
        for x in o["reproduction_within_tolerance"]:
            print(f"    within tolerance only: {x}", flush=True)
        for k in ("worst_1pct", "worst_0.1pct"):
            pc, un, ch = o.get("per_capture", {}).get(k), o.get("unique_names", {}).get(k), o["campus_fp_hosts"][k]
            row = {"scheme": scheme, "fold": fold, "rule": k}
            if pc:
                row.update(query_recall=pc["query_recall"], macro_capture_recall=pc["macro_capture_recall"],
                           min_capture_recall=pc["min_capture_recall"],
                           captures_detected=f'{pc["captures_detected_any"]}/{pc["captures"]}',
                           unique_name_recall_any=un["unique_name_recall_any"], unique_name_recall_all=un["unique_name_recall_all"])
            row.update(campus_host_fpr_median=ch["host_fpr"]["median"], campus_host_fpr_p95=ch["host_fpr"]["p95"],
                       campus_host_fpr_max=ch["host_fpr"]["max"],
                       alerts_per_active_hour_p95=ch["alerts_per_active_hour_per_host"]["p95"],
                       peak_alarms_one_host_hour=ch["peak_alarms_in_one_host_hour"]["max"],
                       network_alerts_per_hour=ch["network_alerts_per_observed_hour"])
            rows.append(row)
        print(f"  ({o['seconds']}s)", flush=True)
    tab = pd.DataFrame(rows)
    tag = "" if not ONLY else "_" + "_".join(sorted(ONLY))
    tab.to_csv(os.path.join(OUT, f"summary_analysis_seed{SEED}{tag}.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n" + tab.to_string(index=False))


if __name__ == "__main__":
    main()
