"""External captures scored with the saved Singh-held-out model at ORIGINAL and CAMPUS-CALIBRATED thresholds.
No training; nothing is tuned on external data (thresholds come from calibration_singh.py, campus traffic only).
Same scoring path as score_pcap.py: features.extract_pcap -> booster.predict(float32 FEATURES_26), no filtering.
Fail-closed checks:
  all seeds : model file sha256 == model_sha256 in that seed's analysis JSON
  seed 0    : every capture reproduces its saved score_pcap result (query count, threshold, alert count) exactly;
              the sha256 of each capture's float32 feature matrix is recorded as the reference
  seed != 0 : saved score_pcap results exist only for seed 0, so each capture must give the SAME query count AND
              the SAME feature-matrix sha256 as seed 0; the model is proven by its sha256 plus the campus
              reproduction check in calibration_singh.py for the same seed
Writes only data/calibration/.   Usage (from v2): python ext_calibrated_singh.py [seed]"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
V2 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V2)
sys.path.insert(0, V2); sys.argv = [sys.argv[0], str(SEED)]
import features as fx                         # noqa: E402
import fold_loader as fl                      # noqa: E402
import lightgbm as lgb                        # noqa: E402
F = fl.FEATURES_26

A = os.path.join(V2, f"data/analysis/seed{SEED}")
CALD = os.path.join(V2, "data/calibration")
cal = json.load(open(os.path.join(CALD, f"calibration_LOLO_lab_singh_seed{SEED}.json")))
thr0 = cal["original_thresholds"]
THR = {"orig_1pct": thr0["worst_1pct"], "orig_0.1pct": thr0["worst_0.1pct"]}
for split, s in cal["splits"].items():
    short = split.split(":")[0]
    THR[f"cal_{short}_1pct"] = s["worst_1pct/calibrated"]["threshold"]
    THR[f"cal_{short}_0.1pct"] = s["worst_0.1pct/calibrated"]["threshold"]
print("seed", SEED, "thresholds:", {k: f"{v:.6g}" for k, v in THR.items()})

mfile = os.path.join(A, "model_LOLO_lab_singh.txt")
aj = json.load(open(os.path.join(A, "analysis_LOLO_lab_singh.json")))
if abs(aj["thresholds"]["worst_0.1pct"] - thr0["worst_0.1pct"]) >= 1e-15:
    raise SystemExit("STOP: calibration JSON thresholds do not belong to this seed's analysis JSON")
h = hashlib.sha256(open(mfile, "rb").read()).hexdigest()
if h != aj["model_sha256"]:
    raise SystemExit(f"STOP: model sha256 {h} != saved {aj['model_sha256']}")
print("model sha256 OK:", h[:16], "...")
booster = lgb.Booster(model_file=mfile)
assert booster.feature_name() == F, "model feature order differs from FEATURES_26"

E = os.path.join(ROOT, "four_tests/ext")
DMR = os.path.join(ROOT, "four_tests/ext_dmachard_results")
CAPS = [("tunnel", "dmachard", f"ext_dmachard/{t}.pcap") for t in ["dns2tcp", "dnscat2", "dnsextrator", "iodine", "sods"]] + \
       [("tunnel", "tianjin", "ext_tianjin/det/det_a_up.pcap"),
        ("tunnel", "tianjin", "ext_tianjin/dns_shell/dnsshell_txt_down.pcap"),
        ("tunnel", "tianjin", "ext_tianjin/dns_shell/dnsshell_txt_up.pcap")] + \
       [("benign", "tianjin_daily", f"ext_tianjin/base_benign_dataset/{x}.pcap") for x in
        ["daily_dns_00001_20210801210619", "daily_dns_00002_20210802150257", "daily_dns_00003_20210803112034"]] + \
       [("benign", "tianjin_ALEXA", "ext_tianjin/base_benign_dataset/ALEXA.pcap")]
NAMES = {os.path.basename(x[2]) for x in CAPS}
assert len(NAMES) == len(CAPS), "duplicate capture names in CAPS"

def saved_json(p, src):
    """Return the saved score_pcap JSON for this pcap; stop if none, or if two copies differ beyond the pcap path."""
    cands = [p[:-5] + "_test2.json"]
    if src == "dmachard":
        cands.append(os.path.join(DMR, os.path.basename(p)[:-5] + "_test2.json"))
    found = [c for c in cands if os.path.exists(c)]
    if not found:
        raise SystemExit(f"STOP: no saved test2 JSON for {p} (looked in {cands})")
    docs = [json.load(open(c)) for c in found]
    for o in docs[1:]:
        if "pcap" not in o or "pcap" not in docs[0]:
            raise SystemExit(f"STOP: missing pcap field in saved JSON: {found}")
        if os.path.basename(o["pcap"]) != os.path.basename(docs[0]["pcap"]):
            raise SystemExit(f"STOP: saved JSON copies refer to different pcaps: {found}")
        a, b = dict(o), dict(docs[0])
        a["pcap"] = b["pcap"] = "<PCAP_PATH>"   # only the path may differ (made relative in the GitHub copy)
        if a != b:
            raise SystemExit(f"STOP: saved JSON copies differ beyond pcap path: {found}")
    if int(docs[0]["seed"]) != 0:
        raise SystemExit(f"STOP: expected saved score_pcap results to be seed 0, got {docs[0]['seed']}: {found}")
    return docs[0], found

REF = REF_HASH = None
if SEED != 0:
    rp = os.path.join(CALD, "ext_singh_seed0.csv")
    if not os.path.exists(rp):
        raise SystemExit("STOP: run seed 0 first (needs ext_singh_seed0.csv as the extraction reference)")
    ref = pd.read_csv(rp)
    if "feature_sha256" not in ref.columns:
        raise SystemExit("STOP: seed-0 reference has no feature hashes; rerun seed 0 with the updated script")
    if ref.capture.duplicated().any():
        raise SystemExit("STOP: duplicate capture names in seed-0 reference")
    if not (ref.repro == "OK").all():
        raise SystemExit("STOP: seed-0 reference was not fully reproduced against the saved results")
    REF = dict(zip(ref.capture, ref.queries))
    REF_HASH = dict(zip(ref.capture, ref.feature_sha256))
    if len(REF) != len(CAPS) or set(REF) != NAMES:
        raise SystemExit("STOP: seed-0 reference capture list does not match CAPS")
    print("seed != 0: per-capture check = same query count AND same feature-matrix sha256 as seed 0")

for kind, src, rel in CAPS:                    # fail fast: everything present before any scoring
    p = os.path.join(E, rel)
    if not os.path.exists(p):
        raise SystemExit(f"STOP: missing pcap {p}")
    if SEED == 0:
        saved_json(p, src)
print("pre-check OK: all", len(CAPS), "captures ready")

rows = []
for kind, src, rel in CAPS:
    p = os.path.join(E, rel)
    capture = os.path.basename(rel)
    df = fx.extract_pcap(p)
    X = np.ascontiguousarray(df[F].to_numpy(np.float32))
    feature_hash = hashlib.sha256(np.asarray(X.shape, dtype=np.int64).tobytes() + X.tobytes()).hexdigest()
    s = booster.predict(X) if len(X) else np.zeros(0)
    if SEED == 0:
        sj, where = saved_json(p, src)
        r = [x for x in sj["results"] if x["model"] == "LOLO_lab_singh"]
        if len(r) != 1:
            raise SystemExit(f"STOP: {rel}: expected exactly 1 LOLO_lab_singh result in saved JSON, found {len(r)}")
        r = r[0]
        if int(sj["queries"]) != len(df):
            raise SystemExit(f"STOP: {rel}: query count {len(df)} != saved {sj['queries']}")
        if abs(r["thresholds"]["worst_0.1pct"] - thr0["worst_0.1pct"]) >= 1e-15:
            raise SystemExit(f"STOP: {rel}: saved threshold {r['thresholds']['worst_0.1pct']} != {thr0['worst_0.1pct']}")
        got, saved = int((s > thr0["worst_0.1pct"]).sum()), int(r["worst_0.1pct"]["alerts"])
        if got != saved:
            raise SystemExit(f"STOP: {rel}: alerts {got} != saved {saved}")
        repro, note = "OK", f"saved score_pcap result reproduced ({len(where)} copy/copies)"
    else:
        if int(REF[capture]) != len(df):
            raise SystemExit(f"STOP: {rel}: query count {len(df)} differs from seed 0 ({REF[capture]})")
        if REF_HASH[capture] != feature_hash:
            raise SystemExit(f"STOP: {rel}: extracted feature matrix differs from seed 0")
        repro, note = "OK(count+featurehash+modelsha)", "identical feature matrix to seed 0"
    row = dict(kind=kind, source=src, capture=capture, queries=int(len(df)), feature_sha256=feature_hash, repro=repro)
    for k, t in THR.items():
        row[k] = int((s > t).sum())
    rows.append(row)
    print(f"  {kind:6s} {src:13s} {capture:40s} queries {len(df):>8,}  {repro}: {note}  feat {feature_hash[:12]}", flush=True)

d = pd.DataFrame(rows)
d.to_csv(os.path.join(CALD, f"ext_singh_seed{SEED}.csv"), index=False)
pd.set_option("display.width", 250)
rate = d.copy()
for k in THR:
    rate[k] = (100 * d[k] / d.queries).round(3)
print("\n=== per capture: % of queries alerted (tunnel = recall, benign = FPR) ===")
print(rate[["kind", "source", "capture", "queries"] + list(THR)].to_string(index=False))
print("\n=== pooled (% of queries alerted) ===")
for name, m in [("TUNNEL dmachard (env-independent for this model)", (d.kind == "tunnel") & (d.source == "dmachard")),
                ("TUNNEL tianjin (Chen lab network: seen by this model)", (d.kind == "tunnel") & (d.source == "tianjin")),
                ("TUNNEL all external (dominated by tianjin)", d.kind == "tunnel"),
                ("BENIGN tianjin daily (not used for calibration) -> FPR", d.source == "tianjin_daily"),
                ("BENIGN tianjin ALEXA (reported separately)", d.source == "tianjin_ALEXA")]:
    x = d[m]
    print(f"  {name:55s} n={int(x.queries.sum()):>8,} | " +
          " | ".join(f"{k} {100 * x[k].sum() / x.queries.sum():.3f}%" for k in THR))
print(f"\nseed {SEED}: all {len(d)} captures passed the fail-closed checks.")
