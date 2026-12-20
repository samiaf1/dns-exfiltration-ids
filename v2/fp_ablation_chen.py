"""Feature-removal diagnostic for weakness A (Chen fold). Follows data/fp_ablation/PROTOCOL.txt.
Imports ablation.py UNCHANGED, reuses run_variant_fold, captures the fitted model by recording LGBMClassifier.fit.
Usage (from v2): python fp_ablation_chen.py SEED     Writes only data/fp_ablation/seed<SEED>/ and refuses to overwrite."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
SEED = int(sys.argv[1])
V2 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V2); sys.path.insert(0, V2)
sys.argv = [sys.argv[0], str(SEED)]
import ablation as ab                                      # noqa: E402  (unchanged)
import fold_loader as fl                                   # noqa: E402
import lightgbm as lgb                                     # noqa: E402
from campus_cache import Campus                            # noqa: E402
assert ab.SEED == SEED
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
FPD = os.path.join(V2, "data/fp_ablation"); OUT = os.path.join(FPD, f"seed{SEED}")
if sha(os.path.join(FPD, "PROTOCOL.txt")) != open(os.path.join(FPD, "PROTOCOL.sha256")).read().split()[0]:
    raise SystemExit("STOP: PROTOCOL.txt changed after freezing")
if os.path.exists(OUT) and os.listdir(OUT):
    raise SystemExit(f"STOP: {OUT} not empty - not overwriting")
os.makedirs(OUT, exist_ok=True)
F26 = ab.F26
LEN8 = ["hist_mean_sub_len", "hist_max_sub_len", "sub_len", "max_label", "mean_label", "max_alpha_run", "n_labels", "name_len"]
assert all(f in F26 for f in LEN8)
VARS = {"no_hmsl": ab.DEF["no_hmsl"]["features"], "no_len8": [f for f in F26 if f not in LEN8]}
assert len(VARS["no_hmsl"]) == 25 and len(VARS["no_len8"]) == 18
RULES = ("worst_1pct", "worst_0.1pct")
CAPTURED = []
class Recorded(ab.LGBMClassifier):
    def fit(self, *a, **k):
        r = super().fit(*a, **k); CAPTURED.append(self); return r
ab.LGBMClassifier = Recorded

# ---------- external features: exactly the 12 expected captures, hash-verified ----------
TUN_DM = ["dns2tcp.pcap", "dnscat2.pcap", "dnsextrator.pcap", "iodine.pcap", "sods.pcap"]
TUN_TJ = ["det_a_up.pcap", "dnsshell_txt_down.pcap", "dnsshell_txt_up.pcap"]
BEN_TJ = ["daily_dns_00001_20210801210619.pcap", "daily_dns_00002_20210802150257.pcap", "daily_dns_00003_20210803112034.pcap"]
EXPECTED = set(TUN_DM + TUN_TJ + BEN_TJ + ["ALEXA.pcap"])
REFH = dict(pd.read_csv(os.path.join(V2, "data/calibration/ext_singh_seed0.csv"))[["capture", "feature_sha256"]].values)
feats = dict(np.load(os.path.join(V2, "data/singh_plus_campus/ext_features.npz")))
if set(feats) != EXPECTED or len(EXPECTED) != 12:
    raise SystemExit(f"STOP: cache captures differ from the expected 12: {set(feats) ^ EXPECTED}")
for c in feats:
    feats[c] = np.ascontiguousarray(feats[c])
    if hashlib.sha256(np.asarray(feats[c].shape, dtype=np.int64).tobytes() + feats[c].tobytes()).hexdigest() != REFH[c]:
        raise SystemExit(f"STOP: external feature hash differs for {c}")
print("external cache: exactly the 12 expected captures, all feature hashes verified")
def ext_block(predict, thr):
    out = {}
    for k, t in thr.items():
        a = {c: int((predict(feats[c]) > t).sum()) for c in sorted(feats)}; n = {c: len(feats[c]) for c in feats}
        g = lambda cs: 100 * sum(a[c] for c in cs) / sum(n[c] for c in cs)
        out[k] = {"ext_tunnel_recall_all": g(TUN_DM + TUN_TJ), "dmachard_recall": g(TUN_DM), "DET_recall": g(["det_a_up.pcap"]),
                  "dns_shell_recall": g(TUN_TJ[1:]), "tianjin_daily_FPR": g(BEN_TJ), "ALEXA_FPR": g(["ALEXA.pcap"]),
                  "per_capture_alerts": a, "per_capture_queries": n}
    return out
TEST2 = {**{c: f"four_tests/ext/ext_dmachard/{c[:-5]}_test2.json" for c in TUN_DM},
         "det_a_up.pcap": "four_tests/ext/ext_tianjin/det/det_a_up_test2.json",
         "dnsshell_txt_down.pcap": "four_tests/ext/ext_tianjin/dns_shell/dnsshell_txt_down_test2.json",
         "dnsshell_txt_up.pcap": "four_tests/ext/ext_tianjin/dns_shell/dnsshell_txt_up_test2.json",
         **{c: f"four_tests/ext/ext_tianjin/base_benign_dataset/{c[:-5]}_test2.json" for c in BEN_TJ + ["ALEXA.pcap"]}}

res = {"seed": SEED, "protocol_sha256": sha(os.path.join(FPD, "PROTOCOL.txt")), "conditions": {}}
# ---------- Baseline ----------
A = os.path.join(V2, f"data/analysis/seed{SEED}")
aj = json.load(open(os.path.join(A, "analysis_LOLO_lab_chen.json")))
ev = json.load(open(os.path.join(V2, f"data/results/eval_LOLO_lab_chen_seed{SEED}.json")))
bp = os.path.join(A, "model_LOLO_lab_chen.txt")
if sha(bp) != aj["model_sha256"]:
    raise SystemExit("STOP: baseline model sha256 mismatch")
if any(aj["thresholds"][k] != ev["thresholds"][k] for k in RULES):
    raise SystemExit("STOP: baseline thresholds differ between analysis and eval JSON")
base = lgb.Booster(model_file=bp); thrB = {k: ev["thresholds"][k] for k in RULES}
blk = ext_block(base.predict, thrB)
if SEED == 0:
    for c, rel in TEST2.items():
        r = [x for x in json.load(open(os.path.join(ROOT, rel)))["results"] if x["model"] == "LOLO_lab_chen"]
        if len(r) != 1 or r[0]["worst_0.1pct"]["alerts"] != blk["worst_0.1pct"]["per_capture_alerts"][c]:
            raise SystemExit(f"STOP: baseline Chen worst_0.1pct alerts for {c} differ from saved score_pcap result")
    print("Baseline seed 0 reproduces saved score_pcap LOLO_lab_chen alerts for all 12 captures")
res["conditions"]["Baseline"] = {"features": list(F26), "thresholds": thrB, "model_sha256": aj["model_sha256"],
    "internal_recall": {k: ev["heldout_attack"]["recall"][k] for k in RULES},
    "campus_test_FPR": {k: 100 * ev["campus_benign_heldout_hosts"][k]["fpr"] for k in RULES}, "external": blk}

# ---------- V1, V2 ----------
campus = Campus(); part = campus.partition(SEED); params = fl.params()
for v, fs in VARS.items():
    CAPTURED.clear()
    r = ab.run_variant_fold("LOLO", "lab_chen", campus, part, params, fs, False)
    if len(CAPTURED) != 1:
        raise SystemExit(f"STOP: expected 1 fitted model, got {len(CAPTURED)}")
    m = CAPTURED[0]; mp = os.path.join(OUT, f"model_{v}.txt"); m.booster_.save_model(mp)
    if v == "no_hmsl":
        s = json.load(open(os.path.join(V2, f"data/results_ablation/no_hmsl/eval_LOLO_lab_chen_seed{SEED}.json")))
        problems = []
        for k in s["thresholds"]:
            if abs(s["thresholds"][k] - r["thresholds"][k]) > 1e-12 * max(1.0, abs(s["thresholds"][k])):
                problems.append(f"threshold {k}")
        if s["heldout_attack"] != r["heldout_attack"]:
            problems.append("heldout_attack (rows/recall/per-tool)")
        for blkname in ("campus_benign_heldout_hosts", "top1m_benign_all"):
            for k in s["thresholds"]:
                if s[blkname][k]["alarms"] != r[blkname][k]["alarms"]:
                    problems.append(f"{blkname} {k} alarms")
        if problems:
            raise SystemExit(f"STOP: V1 no_hmsl does not reproduce the saved ablation record: {problems}")
        print("V1 no_hmsl reproduces the saved record: thresholds, held-out recall incl. per-tool, campus + top-1M alarms")
    idx = [F26.index(f) for f in fs]; thr = {k: r["thresholds"][k] for k in RULES}
    res["conditions"][v] = {"features": fs, "thresholds": thr, "model_sha256": sha(mp),
        "internal_recall": {k: r["heldout_attack"]["recall"][k] for k in RULES},
        "per_tool_recall": r["heldout_attack"]["per_tool_recall"],
        "campus_test_FPR": {k: 100 * r["campus_benign_heldout_hosts"][k]["fpr"] for k in RULES},
        "top_features_by_gain_share": r["top_features_by_gain_share"],
        "external": ext_block(lambda X, m=m, idx=idx: m.predict_proba(X[:, idx])[:, 1], thr)}
json.dump(res, open(os.path.join(OUT, "result.json"), "w"), indent=2, default=float)
for k in RULES:
    print(f"\n=== seed {SEED}, {k} ===")
    print(f"{'':10s} {'int.recall%':>11s} {'campusFPR%':>10s} {'TJ FPR%':>8s} {'ext rec%':>9s} {'DET%':>7s} {'dmach%':>7s} {'shell%':>7s}")
    for c, x in res["conditions"].items():
        e = x["external"][k]
        print(f"{c:10s} {100*x['internal_recall'][k]:11.2f} {x['campus_test_FPR'][k]:10.4f} {e['tianjin_daily_FPR']:8.4f} "
              f"{e['ext_tunnel_recall_all']:9.2f} {e['DET_recall']:7.2f} {e['dmachard_recall']:7.2f} {e['dns_shell_recall']:7.2f}")
print(f"\nsaved {OUT}/result.json")
