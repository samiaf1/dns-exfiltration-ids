"""UFU scoring per data/ufu_eval/PROTOCOL.txt (frozen). No model is trained or changed.
Usage (from v2): python ufu_score.py --check    verify inputs + self-test scoring code on known saved results; score no UFU data
                 python ufu_score.py            score UFU; writes data/ufu_eval/results/, refuses to overwrite"""
import hashlib, json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import beta
V2 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V2); sys.path.insert(0, V2)
import fold_loader as fl                                   # noqa: E402
U = os.path.join(V2, "data/ufu_eval"); FD = os.path.join(U, "features"); RD = os.path.join(U, "results")
CHECK = "--check" in sys.argv
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
def xhash(X):
    X = np.ascontiguousarray(X); return hashlib.sha256(np.asarray(X.shape, dtype=np.int64).tobytes() + X.tobytes()).hexdigest()
def predict(bst, X):                                       # ONE scoring path, used by self-test and UFU alike
    return np.concatenate([bst.predict(X[i:i + 500_000]) for i in range(0, len(X), 500_000)])
def alarm(scores, th):                                     # ONE alarm rule: score > threshold
    return scores > th
PSHA = sha_file(os.path.join(U, "PROTOCOL.txt"))
if PSHA != open(os.path.join(U, "PROTOCOL.sha256")).read().split()[0]:
    raise SystemExit("STOP: UFU PROTOCOL.txt changed after freezing")
if not CHECK and os.path.exists(RD) and os.listdir(RD):
    raise SystemExit(f"STOP: {RD} not empty - not overwriting")
FILES = {f"File{i:02d}": ("Benign" if i <= 6 else "Exfiltration") for i in range(1, 11)}
CAL, BEN, EXF = "File02", ["File03", "File04", "File05", "File06"], ["File07", "File08", "File09", "File10"]
SERVER = {"File07": "192.168.175.130", "File08": "10.0.20.88", "File09": "192.168.175.130", "File10": "192.168.175.130"}
DISCOVERY_TUNNEL = {"File07": 4361, "File08": 3359489, "File09": 25109, "File10": 58070}
ALPHAS = {"0.1%": (0.001, "worst_0.1pct"), "1%": (0.01, "worst_1pct")}
F = list(fl.FEATURES_26); B, RNG_SEED = 1000, 20261221

def specs(S):
    A = os.path.join(V2, f"data/analysis/seed{S}"); C = os.path.join(V2, f"data/singh_plus_campus/frac1/seed{S}")
    out = {}
    aj = json.load(open(os.path.join(A, "analysis_LOLO_lab_singh.json")))
    ev = json.load(open(os.path.join(V2, f"data/results/eval_LOLO_lab_singh_seed{S}.json")))
    out["M_A"] = (os.path.join(A, "model_LOLO_lab_singh.txt"), aj["model_sha256"], ev["thresholds"])
    r = json.load(open(os.path.join(C, "result.json")))
    out["M_C"] = (os.path.join(C, "model.txt"), r["new_model_sha256"], r["thresholds"]["C_training_plus_calibration"])
    uj = json.load(open(os.path.join(A, "analysis_LOTO_dnscat2.json")))
    eu = json.load(open(os.path.join(V2, f"data/results/eval_LOTO_dnscat2_seed{S}.json")))
    out["M_U"] = (os.path.join(A, "model_LOTO_dnscat2.txt"), uj["model_sha256"], eu["thresholds"])
    for k, (p, h, t) in out.items():
        if sha_file(p) != h:
            raise SystemExit(f"STOP: seed {S} {k} model sha256 mismatch ({p})")
        if not isinstance(t, dict) or any(rule not in t for _, rule in ALPHAS.values()):
            raise SystemExit(f"STOP: seed {S} {k} saved thresholds lack worst_0.1pct/worst_1pct: {t}")
    return out
SPECS = {S: specs(S) for S in range(5)}
print("models verified (sha256) | saved thresholds:")
for S in range(5):
    print(f"  seed {S}: " + " | ".join(f"{k} 0.1%={v[2]['worst_0.1pct']:.3g} 1%={v[2]['worst_1pct']:.3g}" for k, v in SPECS[S].items()))

if CHECK:
    REFH = dict(pd.read_csv(os.path.join(V2, "data/calibration/ext_singh_seed0.csv"))[["capture", "feature_sha256"]].values)
    ext = dict(np.load(os.path.join(V2, "data/singh_plus_campus/ext_features.npz")))
    if len(ext) != 12 or any(xhash(ext[c]) != REFH[c] for c in ext):
        raise SystemExit("STOP: external feature cache differs from its recorded hashes")
    TUN_DM = ["dns2tcp.pcap", "dnscat2.pcap", "dnsextrator.pcap", "iodine.pcap", "sods.pcap"]
    BEN_TJ = ["daily_dns_00001_20210801210619.pcap", "daily_dns_00002_20210802150257.pcap", "daily_dns_00003_20210803112034.pcap"]
    TEST2 = {**{c: f"four_tests/ext/ext_dmachard/{c[:-5]}_test2.json" for c in TUN_DM},
             "det_a_up.pcap": "four_tests/ext/ext_tianjin/det/det_a_up_test2.json",
             "dnsshell_txt_down.pcap": "four_tests/ext/ext_tianjin/dns_shell/dnsshell_txt_down_test2.json",
             "dnsshell_txt_up.pcap": "four_tests/ext/ext_tianjin/dns_shell/dnsshell_txt_up_test2.json",
             **{c: f"four_tests/ext/ext_tianjin/base_benign_dataset/{c[:-5]}_test2.json" for c in BEN_TJ + ["ALEXA.pcap"]}}
    if set(TEST2) != set(ext):
        raise SystemExit("STOP: self-test capture list differs from the cache")
    for mk, saved_name in (("M_A", "LOLO_lab_singh"), ("M_U", "LOTO_dnscat2")):
        mp, _, saved = SPECS[0][mk]; bst = lgb.Booster(model_file=mp)
        for c, rel in TEST2.items():
            ours = int(alarm(predict(bst, ext[c]), saved["worst_0.1pct"]).sum())
            r = [x for x in json.load(open(os.path.join(ROOT, rel)))["results"] if x["model"] == saved_name]
            if len(r) != 1 or r[0]["worst_0.1pct"]["alerts"] != ours:
                raise SystemExit(f"STOP: self-test {mk} on {c}: ours {ours} vs saved {r[0]['worst_0.1pct']['alerts'] if r else 'missing'}")
        print(f"self-test {mk} seed 0: all 12 external captures reproduce saved worst_0.1pct alert counts exactly")
    mp, _, saved = SPECS[0]["M_C"]; bst = lgb.Booster(model_file=mp)
    print("M_C seed 0 worst_0.1pct alerts (manual comparison with singh_plus_campus/frac1/seed0/external_per_capture.csv):")
    print("  " + " | ".join(f"{c[:-5]} {int(alarm(predict(bst, ext[c]), saved['worst_0.1pct']).sum())}" for c in sorted(ext)))

data = {}
for f, lab in FILES.items():
    stem = f"{f}_Do53_{lab}"; jp = os.path.join(FD, stem + ".json")
    if not os.path.exists(jp):
        raise SystemExit(f"STOP: {stem}.json missing - extraction not complete")
    info = json.load(open(jp))
    if info["features"] != F or info["protocol_sha256"] != PSHA:
        raise SystemExit(f"STOP: {stem} feature list or protocol hash differs")
    X = np.ascontiguousarray(np.load(os.path.join(FD, stem + ".npz"))["X"])
    if xhash(X) != info["feature_sha256"]:
        raise SystemExit(f"STOP: feature hash differs for {stem}")
    m = pd.read_parquet(os.path.join(FD, stem + ".meta.parquet"))
    if len(m) != len(X) or len(X) != info["rows"]:
        raise SystemExit(f"STOP: row count mismatch for {stem}")
    d = {"X": X, "hour": np.floor(m["ts"].to_numpy() / 3600).astype(np.int64)}
    if f in EXF:
        first = m["qname"].str.lower().str.split(".", n=1).str[0]
        d["tunnel"] = ((first == "dnscat") & (m["dst"] == SERVER[f])).to_numpy()
        if int(d["tunnel"].sum()) != DISCOVERY_TUNNEL[f]:
            raise SystemExit(f"STOP: {f} tunnel count {int(d['tunnel'].sum())} != discovery {DISCOVERY_TUNNEL[f]}")
    if f in [CAL] + BEN:
        d["qname"] = m["qname"].str.lower()
    data[f] = d
    print(f"verified {stem}: {len(X):,} rows" + (f" | tunnel {int(d['tunnel'].sum()):,}" if f in EXF else ""), flush=True)
cal_names = set(data[CAL]["qname"].unique())
for f in BEN:
    data[f]["unseen"] = (~data[f]["qname"].isin(cal_names)).to_numpy()
ov_u = [len(set(data[f]["qname"].unique()) & cal_names) / data[f]["qname"].nunique() for f in BEN]
ov_q = [1 - data[f]["unseen"].mean() for f in BEN]
print("name overlap with File02 (unique % / query-weighted %):",
      {f: (round(100 * a, 3), round(100 * b, 3)) for f, a, b in zip(BEN, ov_u, ov_q)})
if CHECK:
    raise SystemExit("CHECK PASSED: inputs verified and scoring code reproduced saved results; no UFU data scored")

rng = np.random.default_rng(RNG_SEED)
def clusters(files, mask_key=None):
    out = []
    for f in files:
        h = data[f]["hour"]
        if mask_key:
            h = h[data[f][mask_key]]
        out.append(np.unique(h, return_inverse=True))
    return out
def per_cluster(files, cl, hits):
    al = [np.bincount(inv, weights=hits[f], minlength=len(u)) for (u, inv), f in zip(cl, files)]
    nn = [np.bincount(inv, minlength=len(u)) for (u, inv), f in zip(cl, files)]
    return np.concatenate(al), np.concatenate(nn)
def boot(alarms, n):
    idx = rng.integers(0, len(n), size=(B, len(n)))
    return np.percentile(alarms[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
def cp(x, n):
    return (beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0, beta.ppf(0.975, x + 1, n - x) if x < n else 1.0)
BEN_CL, TUN_CL = clusters(BEN), clusters(EXF, "tunnel")
rows = []; t_all = time.time()
for S in range(5):
    for mk, (mp, _, saved) in SPECS[S].items():
        t0 = time.time(); bst = lgb.Booster(model_file=mp)
        sc = {f: predict(bst, data[f]["X"]) for f in FILES}
        s_cal = np.sort(sc[CAL]); n_cal = len(s_cal)
        for an, (a, rule) in ALPHAS.items():
            k = int(np.floor(a * n_cal)); k2 = int(np.floor(a * (n_cal + 1))) - 1
            ths = {"T_saved": saved[rule], "T_ufu": s_cal[n_cal - k - 1], "T_ufu_sens": s_cal[n_cal - k2 - 1]}
            if int(alarm(sc[CAL], ths["T_ufu"]).sum()) > k:
                raise SystemExit(f"STOP: seed {S} {mk} alpha {an}: File02 alarms exceed k at its own calibrated threshold")
            for tn, th in ths.items():
                bh = {f: alarm(sc[f], th).astype(float) for f in BEN}
                fp = sum(int(bh[f].sum()) for f in BEN); nb = sum(len(bh[f]) for f in BEN); fpr = fp / nb
                th_hits = {f: alarm(sc[f][data[f]["tunnel"]], th).astype(float) for f in EXF}
                tp = sum(int(th_hits[f].sum()) for f in EXF); nt = sum(len(th_hits[f]) for f in EXF)
                bg = {f: alarm(sc[f][~data[f]["tunnel"]], th) for f in EXF}
                fp_bg = sum(int(bg[f].sum()) for f in EXF); n_bg = sum(len(bg[f]) for f in EXF)
                al_b, n_b = per_cluster(BEN, BEN_CL, bh); al_t, n_t = per_cluster(EXF, TUN_CL, th_hits)
                un_fp = sum(int(bh[f][data[f]["unseen"]].sum()) for f in BEN); un_n = sum(int(data[f]["unseen"].sum()) for f in BEN)
                prec = tp / (tp + fp + fp_bg) if (tp + fp + fp_bg) else float("nan"); rec = tp / nt; p = fpr / a
                cb, ct, cpi = boot(al_b, n_b), boot(al_t, n_t), cp(fp, nb)
                r = {"model": mk, "seed": S, "threshold": tn, "alpha": an, "tau": float(th), "n_cal": n_cal, "k": k,
                     "FPR_pct": 100 * fpr, "FP": fp, "N_benign": nb, "p": p, "StrictOK": p <= 1, "BudgetOK_3": p <= 3, "BudgetOK_10": p <= 10,
                     "FPR_CP_lo_pct": 100 * cpi[0], "FPR_CP_hi_pct": 100 * cpi[1],
                     "FPR_clusterboot_lo_pct": 100 * cb[0], "FPR_clusterboot_hi_pct": 100 * cb[1],
                     "recall_pct": 100 * rec, "TP": tp, "N_tunnel": nt,
                     "recall_clusterboot_lo_pct": 100 * ct[0], "recall_clusterboot_hi_pct": 100 * ct[1],
                     "bg_FPR_pct": 100 * fp_bg / n_bg, "filelabel_recall_pct": 100 * (tp + fp_bg) / (nt + n_bg),
                     "precision_pct": 100 * prec, "F1_pct": 100 * (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0,
                     "File01_FPR_pct": 100 * float(alarm(sc["File01"], th).mean()),
                     "unseen_name_FPR_pct": 100 * un_fp / un_n if un_n else float("nan"), "unseen_name_N": un_n}
                for f in BEN:
                    r[f"{f}_FPR_pct"] = 100 * bh[f].mean()
                for f in EXF:
                    r[f"{f}_recall_pct"] = 100 * th_hits[f].mean()
                rows.append(r)
        print(f"seed {S} {mk} scored in {time.time() - t0:.0f}s", flush=True)
d = pd.DataFrame(rows)
os.makedirs(RD, exist_ok=True)
tmp = os.path.join(RD, "results.csv.tmp"); d.to_csv(tmp, index=False)
prim = d[(d.model == "M_C") & (d.threshold == "T_ufu") & (d.alpha == "0.1%")].sort_values("seed")
verdict = "PASS" if (len(prim) == 5 and prim.StrictOK.all() and (prim.recall_pct >= 95).all()) else "FAIL"
summ = {"protocol_sha256": PSHA, "bootstrap_B": B, "rng_seed": RNG_SEED, "primary_verdict": verdict,
        "uncertainty_note": "CP = independent-trials assumption; cluster bootstrap = 1-hour blocks; seed spread = model variation. Reported separately.",
        "primary_rows": prim[["seed", "tau", "FPR_pct", "p", "StrictOK", "recall_pct"]].to_dict("records"),
        "name_overlap_unique_pct": dict(zip(BEN, [100 * x for x in ov_u])), "name_overlap_query_pct": dict(zip(BEN, [100 * x for x in ov_q])),
        "seconds": round(time.time() - t_all)}
tmpj = os.path.join(RD, "summary.json.tmp"); json.dump(summ, open(tmpj, "w"), indent=2, default=float)
os.replace(tmp, os.path.join(RD, "results.csv")); os.replace(tmpj, os.path.join(RD, "summary.json"))
print("\n=== mean +/- std [min-max] over 5 seeds ===")
for (mk, tn, an), x in d.groupby(["model", "threshold", "alpha"]):
    print(f"{mk} {tn:10s} {an:4s} | FPR% {x.FPR_pct.mean():.4f}+/-{x.FPR_pct.std():.4f} [{x.FPR_pct.min():.4f}-{x.FPR_pct.max():.4f}]"
          f" | StrictOK {int(x.StrictOK.sum())}/5 | recall% {x.recall_pct.mean():.2f}+/-{x.recall_pct.std():.2f} [{x.recall_pct.min():.2f}-{x.recall_pct.max():.2f}]")
print("\nPRIMARY (M_C, T_ufu, alpha 0.1%):")
print(prim[["seed", "tau", "FPR_pct", "p", "StrictOK", "recall_pct", "File08_recall_pct"]].to_string(index=False))
print(f"\nPRIMARY VERDICT (frozen criterion): {verdict}\nsaved {RD}/results.csv and summary.json")
