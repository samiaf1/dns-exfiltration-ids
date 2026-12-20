#!/usr/bin/env python3
"""Test 2 of the four-test comparison: the v2 ML model alone, on any DNS pcap.

Uses the FROZEN models saved by analyze_frozen.py (data/analysis/seed<S>/model_*.txt) and their own frozen
thresholds (from analysis_*.json). Nothing is retrained, nothing is tuned on the pcap.
Features come from the SAME extractor as training (features.extract_pcap), cast to float32 as in training.

Model choice (fixed rule, stated in the output):
  --tool T   use the LOTO model that NEVER saw tool T  (honest "unseen tool" test for a tunnel pcap)
  (default)  benign pcap: score with ALL 12 frozen models (4 LOLO + 8 LOTO) and report each, so the spread is visible
Self-check (automatic with --tool): the loaded model re-scores the first rows of a held-out training capture of
that tool and must reproduce the scores saved by analyze_frozen.py (relative 1e-9), so the loaded model, the
feature order and the extractor match the evaluated experiment.

Report per model and threshold rule (worst_0.1pct, fixed_0.5):
  queries, alerts, alert rate, seconds from first query to first alert, keys (src, reg_domain) with >= 1 alert,
  top alerted registered domains.
Usage: python score_pcap.py capture.pcap [--tool dnscat2] [--seed 0] [--out result.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("pcap")
ap.add_argument("--tool", default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
args = ap.parse_args()
sys.argv = [sys.argv[0], str(args.seed)]
import features as fx                      # noqa: E402
import fold_loader as fl                   # noqa: E402
import lightgbm as lgb                     # noqa: E402

F = fl.FEATURES_26
A = os.path.join(fl.DATA, "analysis", f"seed{args.seed}")
RULES = ["worst_0.1pct", "fixed_0.5"]


def load(tag):
    meta = json.load(open(os.path.join(A, f"analysis_{tag}.json")))
    booster = lgb.Booster(model_file=os.path.join(A, f"model_{tag}.txt"))
    assert booster.feature_name() == F, f"{tag}: model feature order differs from FEATURES_26"
    return booster, meta["thresholds"]


def selfcheck(tag, booster):
    at = pd.read_parquet(os.path.join(A, f"attack_{tag}.parquet"))
    cap = at.capture_id.iloc[0]
    saved = at[at.capture_id == cap].score.to_numpy()[:2000]
    df = pd.read_csv(os.path.join(fl.FEAT, cap + ".csv.gz"), usecols=F, low_memory=False).head(len(saved))
    got = booster.predict(df[F].to_numpy(np.float32))
    ok = np.allclose(got, saved, rtol=1e-9, atol=0)
    print(f"self-check {tag}: re-scored {len(saved)} saved rows of capture {cap[:8]} -> "
          f"{'MATCH' if ok else 'MISMATCH (max diff %.3g)' % np.abs(got - saved).max()}")
    if not ok:
        raise SystemExit("self-check failed: model/features do not reproduce the evaluated experiment")


def report(tag, booster, thr, df):
    s = booster.predict(df[F].to_numpy(np.float32))
    t0 = df.ts.min()
    out = {"model": tag, "queries": int(len(df)), "thresholds": {k: thr[k] for k in RULES}}
    for k in RULES:
        a = s > thr[k]
        keys = df.loc[a, ["src", "reg_domain"]].drop_duplicates()
        out[k] = {"alerts": int(a.sum()), "alert_rate": round(float(a.mean()), 4) if len(a) else None,
                  "seconds_to_first_alert": round(float(df.ts[a].min() - t0), 1) if a.any() else None,
                  "keys_alerted": int(len(keys)),
                  "top_alerted_domains": df.loc[a, "reg_domain"].value_counts().head(5).to_dict()}
    return out


df = fx.extract_pcap(args.pcap)
skipped = df.attrs.get("skipped", {})
print(f"{args.pcap}: {len(df):,} DNS queries extracted, {df.src.nunique()} source host(s), "
      f"{df.reg_domain.nunique()} registered domains, span {df.ts.max() - df.ts.min():.0f}s, skipped {skipped}")
if not len(df):
    raise SystemExit("no DNS queries in this pcap")
print("top domains:", df.reg_domain.value_counts().head(5).to_dict())

if args.tool:
    tags = [f"LOTO_{args.tool}"]
    assert os.path.exists(os.path.join(A, f"model_{tags[0]}.txt")), f"no frozen model for LOTO/{args.tool}"
    print(f"model rule: LOTO/{args.tool} (this model never saw {args.tool} in training)")
else:
    tags = sorted(os.path.basename(p)[6:-4] for p in glob.glob(os.path.join(A, "model_*.txt")))
    assert len(tags) == 12, f"expected 12 frozen models, found {len(tags)}"
    print(f"model rule: all {len(tags)} frozen models (none excluded), each with its own frozen thresholds")

results = []
for tag in tags:
    booster, thr = load(tag)
    if args.tool:
        selfcheck(tag, booster)
    results.append(report(tag, booster, thr, df))

rows = [{"model": r["model"], "rule": k, "alerts": r[k]["alerts"], "alert_rate": r[k]["alert_rate"],
         "first_alert_s": r[k]["seconds_to_first_alert"], "keys_alerted": r[k]["keys_alerted"]}
        for r in results for k in RULES]
pd.set_option("display.width", 200)
print("\n" + pd.DataFrame(rows).to_string(index=False))
if args.tool:
    for k in RULES:
        print(f"top alerted domains ({k}):", results[0][k]["top_alerted_domains"])
if args.out:
    json.dump({"pcap": args.pcap, "seed": args.seed, "tool_rule": args.tool, "queries": int(len(df)),
               "skipped": skipped, "results": results}, open(args.out, "w"), indent=2, default=str)
    print("saved", args.out)
