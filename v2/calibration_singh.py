"""Local threshold calibration test for the Singh-held-out model (no training).
Uses the saved model; reads existing results; writes only data/calibration/.
Usage: python calibration_singh.py [seed]"""
import json, os, sys, time
import numpy as np, pandas as pd
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.argv = [sys.argv[0], str(SEED)]          # train_eval reads its seed from argv at import
import train_eval as te                       # noqa: E402
import campus_ts                              # noqa: E402
from campus_cache import Campus               # noqa: E402
import lightgbm                               # noqa: E402

A = f"data/analysis/seed{SEED}"
OUT = "data/calibration"; os.makedirs(OUT, exist_ok=True)
saved = json.load(open(f"{A}/analysis_LOLO_lab_singh.json"))
thr0 = saved["thresholds"]
booster = lightgbm.Booster(model_file=f"{A}/model_LOLO_lab_singh.txt")

class M:                                       # same interface te.predict_rows expects
    def predict_proba(self, X):
        p = booster.predict(np.asarray(X)); return np.column_stack([1 - p, p])

campus = Campus()
n = len(campus.host)
assert saved["campus_fp_hosts"]["rows"] == n, ("campus rows differ", n, saved["campus_fp_hosts"]["rows"])
t0 = time.time()
sc = te.predict_rows(M(), campus.X, np.arange(n))
print(f"scored {n:,} campus rows in {time.time() - t0:.0f}s")

print("=== REPRODUCTION CHECK (saved thresholds) ===")
ok = True
for k, t in thr0.items():
    a = int((sc > t).sum()); s = saved["campus_fp_hosts"][k]["alarms"]
    print(f"  {k:13s} rescored alarms {a:>10,}  saved {s:>10,}  {'OK' if a == s else 'MISMATCH'}")
    ok &= (a == s)
if not ok:
    raise SystemExit("STOP: rescoring does not reproduce the saved alarm counts. Nothing else was run.")
np.save(f"{OUT}/campus_scores_LOLO_lab_singh_seed{SEED}.npy", sc)

ts = np.asarray(campus_ts.load(campus)); host = np.asarray(campus.host)
assert len(ts) == n
top = pd.read_parquet(f"{A}/top1m_LOLO_lab_singh.parquet").score.to_numpy()
Xv, yv, _, _, _ = te.non_campus("LOLO", "lab_singh", "val")
yv = np.asarray(yv)
vt = booster.predict(np.asarray(Xv)[yv == 1]) if (yv == 1).any() else np.zeros(0)
print(f"top-1M test rows {len(top):,} | validation tunnel rows {len(vt):,}")

splits = {}
cut = np.quantile(ts, 0.2)
splits["time: first 20% of campus traffic -> later 80%"] = (ts <= cut, ts > cut)
rng = np.random.default_rng(SEED)
uh = np.unique(host)
m = np.isin(host, rng.choice(uh, size=max(1, int(0.2 * len(uh))), replace=False))
splits["hosts: 20% of hosts -> other 80% (disjoint)"] = (m, ~m)

results = {"seed": SEED, "model": f"{A}/model_LOLO_lab_singh.txt", "original_thresholds": thr0, "splits": {}}
for name, (cm, tm) in splits.items():
    cal, test, th = sc[cm], sc[tm], host[tm]
    assert len(cal) and len(test) and not (cm & tm).any()
    new = {"worst_1pct": max(thr0["worst_1pct"], float(np.quantile(cal, 0.99))),
           "worst_0.1pct": max(thr0["worst_0.1pct"], float(np.quantile(cal, 0.999)))}
    print(f"\n=== {name} ===")
    print(f"  calibration rows {len(cal):,} | test rows {len(test):,} | test hosts {len(np.unique(th)):,}")
    if name.startswith("time"):
        print(f"  calibration period: {(cut - ts.min()) / 3600:.1f} h of {(ts.max() - ts.min()) / 3600:.1f} h total")
    r = {}
    for k in new:
        for label, t in (("original", thr0[k]), ("calibrated", new[k])):
            a = test > t
            row = dict(threshold=t, campus_test_fpr=float(a.mean()), campus_test_alarms=int(a.sum()),
                       hosts_alarmed=int(len(np.unique(th[a]))),
                       top1m_test_fpr=float((top > t).mean()),
                       val_tunnel_recall_OPTIMISTIC=float((vt > t).mean()) if len(vt) else None)
            r[f"{k}/{label}"] = row
            print(f"  {k:12s} {label:10s} thr {t:.3e} | campus FPR {100 * row['campus_test_fpr']:8.4f}% "
                  f"({row['hosts_alarmed']:,} hosts) | top-1M FPR {100 * row['top1m_test_fpr']:.4f}% | "
                  f"val-tunnel recall {row['val_tunnel_recall_OPTIMISTIC']}")
    results["splits"][name] = r
json.dump(results, open(f"{OUT}/calibration_LOLO_lab_singh_seed{SEED}.json", "w"), indent=2)
print(f"\nsaved {OUT}/calibration_LOLO_lab_singh_seed{SEED}.json")
print("NOTE: val-tunnel recall uses held-out rows of tools/labs this model saw in training: optimistic.")
