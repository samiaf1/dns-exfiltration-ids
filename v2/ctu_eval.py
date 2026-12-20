"""Score CTU-Normal-4/6 (test only) with frozen conditions A/B/C, seeds 0-4, per data/ctu_eval/PROTOCOL.txt + ADDENDUM_1.txt.
Writes only data/ctu_eval/ctu_results.csv and refuses to overwrite it."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import beta
V2 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V2); sys.path.insert(0, V2)
import features as fx, fold_loader as fl, lightgbm as lgb  # noqa: E402
F = fl.FEATURES_26
OUT = os.path.join(V2, "data/ctu_eval"); RES = os.path.join(OUT, "ctu_results.csv")
if os.path.exists(RES):
    raise SystemExit("STOP: ctu_results.csv already exists - not overwriting an earlier run")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
for doc in ("PROTOCOL", "ADDENDUM_1"):
    t, h = os.path.join(OUT, doc + ".txt"), os.path.join(OUT, doc + ".sha256")
    if not (os.path.exists(t) and os.path.exists(h)):
        raise SystemExit(f"STOP: {doc}.txt or {doc}.sha256 missing - freeze it first")
    if sha(t) != open(h).read().split()[0]:
        raise SystemExit(f"STOP: {doc}.txt changed after it was frozen")
print("protocol + addendum present and unchanged since freezing")
D = os.path.join(ROOT, "four_tests/ext/ext_ctu_normal")
EXP = {"2015-03-24_capture1-only-dns.pcap": ("CTU-4", "7fbefbe1a18867bc683f59890cbc0124e5f6166e5aa13035fcf1ccf2f06f7ae4", 3029),
       "2013-10-21_capture-1-only-dns.pcap": ("CTU-6", "194469ec9915933961214993e3a157972191941423391a5a6d129869a409997e", 860)}
X = {}
for f, (name, h, n) in EXP.items():
    p = os.path.join(D, f)
    if sha(p) != h:
        raise SystemExit(f"STOP: {f} sha256 differs from the protocol")
    df = fx.extract_pcap(p)
    if len(df) != n:
        raise SystemExit(f"STOP: {f} gives {len(df)} queries, protocol says {n}")
    X[name] = np.ascontiguousarray(df[F].to_numpy(np.float32))
print("CTU files: sha256 and query counts match the protocol")
CONDS = ("A_original", "B_calibration_only", "C_training_plus_calibration")

def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return 100 * lo, 100 * hi

rows = []
for s in range(5):
    r = json.load(open(os.path.join(V2, f"data/singh_plus_campus/frac1/seed{s}/result.json")))
    aj = json.load(open(os.path.join(V2, f"data/analysis/seed{s}/analysis_LOLO_lab_singh.json")))
    if set(r.get("thresholds", {})) != set(CONDS) or "new_model_sha256" not in r or "model_sha256" not in aj:
        raise SystemExit(f"STOP: seed {s} JSON schema differs from what this script expects")
    if r["thresholds"]["A_original"] != {k: aj["thresholds"][k] for k in r["thresholds"]["A_original"]}:
        raise SystemExit(f"STOP: seed {s} condition-A thresholds differ from the frozen analysis JSON")
    op = os.path.join(V2, f"data/analysis/seed{s}/model_LOLO_lab_singh.txt")
    npth = os.path.join(V2, f"data/singh_plus_campus/frac1/seed{s}/model.txt")
    if sha(op) != aj["model_sha256"] or sha(npth) != r["new_model_sha256"]:
        raise SystemExit(f"STOP: seed {s} model sha256 mismatch")
    orig, new = lgb.Booster(model_file=op), lgb.Booster(model_file=npth)
    for cond, m in (("A_original", orig), ("B_calibration_only", orig), ("C_training_plus_calibration", new)):
        sc = {k: m.predict(v) for k, v in X.items()}
        for rule in ("worst_1pct", "worst_0.1pct"):
            t = r["thresholds"][cond][rule]
            row = dict(seed=s, condition=cond, rule=rule, threshold=t)
            for k in X:
                row[f"{k}_alarms"] = int((sc[k] > t).sum()); row[f"{k}_n"] = len(sc[k])   # '>' as in te.fpr_block
            k_all = sum(row[f"{k}_alarms"] for k in X); n_all = sum(row[f"{k}_n"] for k in X)
            lo, hi = cp(k_all, n_all)
            row.update(pooled_alarms=k_all, pooled_n=n_all, pooled_fpr=100 * k_all / n_all, ci_lo=lo, ci_hi=hi)
            rows.append(row)
d = pd.DataFrame(rows); d.to_csv(RES, index=False)
for rule in ("worst_0.1pct", "worst_1pct"):
    print(f"\n===== {rule}: alarms / queries | pooled FPR % | query-level binomial 95% CI (assumes independent queries) =====")
    for _, x in d[d.rule == rule].iterrows():
        print(f"  seed {x.seed} {x.condition:28s} CTU-4 {x['CTU-4_alarms']:>4}/{x['CTU-4_n']}  CTU-6 {x['CTU-6_alarms']:>4}/{x['CTU-6_n']}"
              f"  pooled {x.pooled_alarms:>4}/{x.pooled_n} = {x.pooled_fpr:7.3f}%  [{x.ci_lo:.3f}, {x.ci_hi:.3f}]")
c = d[(d.condition == "C_training_plus_calibration") & (d.rule == "worst_0.1pct")]
ok = (c.pooled_fpr <= 0.1).all()
print(f"\nPRE-REGISTERED PRIMARY OUTCOME (C, worst_0.1pct, pooled, all 5 seeds <= 0.1%): {'PASS' if ok else 'FAIL'}")
print("Meaning (Addendum 1): only that frozen C models met the criterion on these 2 single-host CTU captures across 5 seeds;")
print("the interval assumes independent queries from 2 hosts; this is not evidence that B is solved for unseen networks in general.")
