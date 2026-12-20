"""DET input correction per data/det_correction/PROTOCOL.txt (v2), with stricter checks (v2.1). Frozen models + saved thresholds only.
Writes data/det_correction/{det_official_features.npz, det_correction.csv, audit.json}; audit.json is written LAST = complete set."""
import ast, hashlib, json, os, platform, sys
import numpy as np, pandas as pd, lightgbm as lgb, dpkt
V2 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V2); sys.path.insert(0, V2)
import features as fx, fold_loader as fl                   # noqa: E402  (unchanged)
OUT = os.path.join(V2, "data/det_correction")
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
def xhash(X):
    X = np.ascontiguousarray(X); return hashlib.sha256(np.asarray(X.shape, dtype=np.int64).tobytes() + X.tobytes()).hexdigest()
PSHA = sha_file(os.path.join(OUT, "PROTOCOL.txt"))
if PSHA != open(os.path.join(OUT, "PROTOCOL.sha256")).read().split()[0] or "protocol v2" not in open(os.path.join(OUT, "PROTOCOL.txt")).readline():
    raise SystemExit("STOP: PROTOCOL.txt is not the frozen v2")
for p in ("det_correction.csv", "audit.json", "det_official_features.npz"):
    if os.path.exists(os.path.join(OUT, p)):
        raise SystemExit(f"STOP: {p} exists - not overwriting")
D = os.path.join(ROOT, "four_tests/ext/ext_tianjin/det")
BAD, OFF = os.path.join(D, "det_a_up.pcap"), os.path.join(D, "det_a_up.pcapng")
H_BAD, H_OFF = "7acab9b805deba1ed8c695329018da91af4aa90ab0115da99f5ad909b4e8dee6", "7c050264baab241f28358609aefddaf054ea985226a7d02ba0daddd2c018bcf5"
if sha_file(BAD) != H_BAD or sha_file(OFF) != H_OFF:
    raise SystemExit("STOP: det_a_up file hashes differ from the protocol")
F = list(fl.FEATURES_26); RULES = ("worst_0.1pct", "worst_1pct"); N = 38365
SRC = os.path.join(V2, "fp_ablation_chen.py")
fp_ref = [l.split()[0] for l in open(os.path.join(V2, "data/notes_2026-12-13/FINGERPRINTS_2026-12-13.sha256")) if l.rstrip().endswith("fp_ablation_chen.py")]
if len(fp_ref) != 1 or sha_file(SRC) != fp_ref[0]:
    raise SystemExit("STOP: fp_ablation_chen.py differs from its 2026-12-13 fingerprint")
LEN8 = None
for node in ast.walk(ast.parse(open(SRC).read())):
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LEN8" for t in node.targets):
        LEN8 = ast.literal_eval(node.value)
if not LEN8 or len(LEN8) != 8 or not all(f in F for f in LEN8):
    raise SystemExit("STOP: could not read the 8-feature LEN8 list from fp_ablation_chen.py")
EXPECT_FEATS = {"Baseline": F, "no_hmsl": [f for f in F if f != "hist_mean_sub_len"], "no_len8": [f for f in F if f not in LEN8]}
CACHE = os.path.join(V2, "data/singh_plus_campus/ext_features.npz")
REFH = dict(pd.read_csv(os.path.join(V2, "data/calibration/ext_singh_seed0.csv"))[["capture", "feature_sha256"]].values)
Xbad = np.ascontiguousarray(np.load(CACHE)["det_a_up.pcap"])
if xhash(Xbad) != REFH["det_a_up.pcap"]:
    raise SystemExit("STOP: cached corrupt DET features differ from their recorded hash")
dbad, dok = fx.extract_pcap(BAD), fx.extract_pcap(OFF)
if len(dbad) != N or len(dok) != N:
    raise SystemExit("STOP: DET row counts differ from 38,365")
if not np.array_equal(np.ascontiguousarray(dbad[F].to_numpy().astype(Xbad.dtype)), Xbad):
    raise SystemExit("STOP: cached features are not reproducible from det_a_up.pcap")
for c in ["src", "dst", "qname", "qtype"]:
    if not (dbad[c].to_numpy() == dok[c].to_numpy()).all():
        raise SystemExit(f"STOP: {c} differs between corrupt and official DET")
diff_cols = [c for c in F if not np.array_equal(dbad[c].to_numpy(), dok[c].to_numpy())]
Xok = np.ascontiguousarray(dok[F].to_numpy().astype(Xbad.dtype))
print(f"verified: fp_ablation source fingerprint + LEN8 {LEN8}; cache = features of det_a_up.pcap; official DET re-extracted "
      f"({N:,} rows; names/IPs/types identical); features that differ: {diff_cols}", flush=True)
rows, models_used, thresholds = [], {}, {}
def add(group, model, seed, rule, mp, th, cols=None, saved_old=None, expect_saved=True):
    if expect_saved and saved_old is None:
        raise SystemExit(f"STOP: expected saved old value missing: {group} {model} seed {seed} {rule}")
    if not expect_saved and saved_old is not None:
        raise SystemExit(f"STOP: protocol says never saved, but a saved value exists: {group} {model} seed {seed} {rule}")
    bst = lgb.Booster(model_file=mp); models_used[os.path.relpath(mp, V2)] = sha_file(mp)
    if bst.num_feature() != (len(F) if cols is None else len(cols)):
        raise SystemExit(f"STOP: {mp} expects {bst.num_feature()} features, given {len(F) if cols is None else len(cols)}")
    pa = bst.predict(Xbad if cols is None else Xbad[:, cols]); pb = bst.predict(Xok if cols is None else Xok[:, cols])
    old, new = int((pa > th).sum()), int((pb > th).sum())
    if saved_old is not None and int(saved_old) != old:
        raise SystemExit(f"STOP: {group} {model} seed {seed} {rule}: recomputed old {old} != saved {saved_old}")
    thresholds[f"{group}|{model}|{seed}|{rule}"] = th
    rows.append({"group": group, "model": model, "seed": seed, "rule": rule, "threshold": th, "model_file": os.path.relpath(mp, V2),
                 "model_sha256": models_used[os.path.relpath(mp, V2)], "n_features": len(F) if cols is None else len(cols),
                 "old_alerts_corrupt_input": old, "old_recall_pct": 100 * old / N, "corrected_alerts": new, "corrected_recall_pct": 100 * new / N,
                 "old_check": "matched saved" if saved_old is not None else "never previously saved"})
def one(series, what):
    if len(series) != 1:
        raise SystemExit(f"STOP: expected exactly one saved row for {what}, found {len(series)}")
    return int(series.iloc[0])
TOOLS = ["cobaltstrike", "dns2tcp", "dnscat2", "dnsexfiltrator", "dnspot", "iodine", "ozymandns", "tcp_over_dns"]
FOLDS = [f"LOLO_lab_{l}" for l in ["chen", "daumel", "gao", "singh"]] + [f"LOTO_{t}" for t in TOOLS]
T2P = os.path.join(D, "det_a_up_test2.json"); t2rows = json.load(open(T2P))["results"]
sources = {os.path.relpath(T2P, ROOT): sha_file(T2P), os.path.relpath(CACHE, V2): sha_file(CACHE), os.path.relpath(SRC, V2): sha_file(SRC)}
for S in range(5):
    A = os.path.join(V2, f"data/analysis/seed{S}")
    for fold in FOLDS:
        ajp = os.path.join(A, f"analysis_{fold}.json"); evp = os.path.join(V2, f"data/results/eval_{fold}_seed{S}.json")
        aj, ev = json.load(open(ajp)), json.load(open(evp)); mp = os.path.join(A, f"model_{fold}.txt")
        sources[os.path.relpath(evp, V2)] = sha_file(evp)
        if sha_file(mp) != aj["model_sha256"]:
            raise SystemExit(f"STOP: model sha256 mismatch {mp}")
        for rule in RULES:
            if S == 0:
                m = [r for r in t2rows if r["model"] == fold]
                if len(m) != 1:
                    raise SystemExit(f"STOP: expected one saved seed-0 DET row for {fold}, found {len(m)}")
                st = m[0].get("thresholds", {}).get(rule)
                if rule == "worst_0.1pct" and st is None:
                    raise SystemExit(f"STOP: saved seed-0 threshold missing for {fold} {rule}")
                if st is not None and abs(st - ev["thresholds"][rule]) > 1e-12 * max(1.0, abs(st)):
                    raise SystemExit(f"STOP: saved seed-0 threshold for {fold} {rule} differs from the evaluation file")
                saved = m[0].get(rule, {}).get("alerts") if isinstance(m[0].get(rule), dict) else None
                add("frozen60", fold, S, rule, mp, ev["thresholds"][rule], saved_old=saved, expect_saved=(rule == "worst_0.1pct"))
            else:
                add("frozen60", fold, S, rule, mp, ev["thresholds"][rule], expect_saved=False)
    C = os.path.join(V2, f"data/singh_plus_campus/frac1/seed{S}")
    rjp, pcp = os.path.join(C, "result.json"), os.path.join(C, "external_per_capture.csv")
    r = json.load(open(rjp)); pc = pd.read_csv(pcp); pc = pc[pc.capture == "det_a_up.pcap"]
    sources[os.path.relpath(rjp, V2)] = sha_file(rjp); sources[os.path.relpath(pcp, V2)] = sha_file(pcp)
    for cond, mp in (("A_original", os.path.join(A, "model_LOLO_lab_singh.txt")), ("B_calibration_only", os.path.join(A, "model_LOLO_lab_singh.txt")),
                     ("C_training_plus_calibration", os.path.join(C, "model.txt"))):
        for rule in RULES:
            add("singh_plus_campus", cond, S, rule, mp, r["thresholds"][cond][rule],
                saved_old=one(pc[(pc.condition == cond) & (pc.rule == rule)].alerts, f"{cond} seed {S} {rule}"))
    frp = os.path.join(V2, f"data/fp_ablation/seed{S}/result.json"); fr = json.load(open(frp)); sources[os.path.relpath(frp, V2)] = sha_file(frp)
    if set(fr["conditions"]) != set(EXPECT_FEATS):
        raise SystemExit(f"STOP: fp_ablation seed {S} conditions differ: {list(fr['conditions'])}")
    for cond, x in fr["conditions"].items():
        if list(x["features"]) != EXPECT_FEATS[cond]:
            raise SystemExit(f"STOP: fp_ablation seed {S} {cond} recorded feature list differs from the original definition")
        mp = os.path.join(A, "model_LOLO_lab_chen.txt") if cond == "Baseline" else os.path.join(V2, f"data/fp_ablation/seed{S}/model_{cond}.txt")
        cols = None if cond == "Baseline" else [F.index(f) for f in EXPECT_FEATS[cond]]
        for rule in RULES:
            add("fp_ablation", cond, S, rule, mp, x["thresholds"][rule], cols, saved_old=x["external"][rule]["per_capture_alerts"]["det_a_up.pcap"])
    print(f"seed {S} done", flush=True)
d = pd.DataFrame(rows)
n_match, n_never = int((d.old_check == "matched saved").sum()), int((d.old_check == "never previously saved").sum())
if len(d) != 180 or n_match != 72 or n_never != 108:
    raise SystemExit(f"STOP: counts differ from protocol: rows {len(d)} (180), matched {n_match} (72), never saved {n_never} (108)")
tmpx = os.path.join(OUT, "det_official_features.tmp.npz"); np.savez(tmpx, X=Xok)
tmpc = os.path.join(OUT, "det_correction.csv.tmp"); d.to_csv(tmpc, index=False)
audit = {"protocol_sha256": PSHA, "inputs": {"corrupt_pcap": [os.path.relpath(BAD, ROOT), H_BAD], "official_pcapng": [os.path.relpath(OFF, ROOT), H_OFF],
         "corrupt_cached_features_sha256": xhash(Xbad), "official_features_sha256": xhash(Xok), "features_that_differ": diff_cols},
         "features": F, "fp_ablation_feature_lists": EXPECT_FEATS, "fp_ablation_LEN8_source": [os.path.relpath(SRC, V2), sha_file(SRC)],
         "rules": list(RULES), "models_sha256": models_used, "thresholds": thresholds, "source_result_files_sha256": sources,
         "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__,
                      "dpkt": getattr(dpkt, "__version__", "?"), "platform": platform.platform()},
         "counts": {"rows": len(d), "old_values_matched_saved": n_match, "old_values_never_previously_saved": n_never},
         "dtype_note": "fresh corrupt and official features cast to the cache dtype (float32) so old and corrected inputs differ only by source file", "known_limit": "models store no feature names; feature identity verified via recorded training feature lists + exact old-value reproduction"}
tmpa = os.path.join(OUT, "audit.json.tmp"); json.dump(audit, open(tmpa, "w"), indent=2)
os.replace(tmpx, os.path.join(OUT, "det_official_features.npz")); os.replace(tmpc, os.path.join(OUT, "det_correction.csv")); os.replace(tmpa, os.path.join(OUT, "audit.json"))
print(f"\nrows {len(d)} | old values matched saved: {n_match} | never previously saved: {n_never}  (protocol: 180 / 72 / 108)")
for rule in RULES:
    print(f"\n=== DET recall %, {rule}: old (corrupt input) -> corrected, mean [min-max] over 5 seeds ===")
    for (g, m), x in d[d.rule == rule].groupby(["group", "model"], sort=False):
        print(f"  {g:17s} {m:28s} {x.old_recall_pct.mean():6.2f} [{x.old_recall_pct.min():6.2f}-{x.old_recall_pct.max():6.2f}]  ->  "
              f"{x.corrected_recall_pct.mean():6.2f} [{x.corrected_recall_pct.min():6.2f}-{x.corrected_recall_pct.max():6.2f}]")
print(f"\nsaved {OUT}/det_correction.csv and audit.json (audit.json written last = complete set)")
