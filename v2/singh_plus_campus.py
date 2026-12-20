"""Controlled experiment for weakness B. Three conditions on the SAME rows (campus test hosts, top-1M test, 12 pcaps):
  A original            : original frozen Singh model, original thresholds (top-1M validation only)
  B calibration only    : original frozen Singh model, thresholds = same rule with top-1M val + campus VAL hosts
  C training+calibration: NEW model = Singh fold + capped campus rows from campus TRAIN hosts only (project CampusSampler,
                          cap used by the other folds of this seed), thresholds = same rule, top-1M val + campus VAL hosts
B vs A = what thresholding alone does; C vs B = what training on real-user traffic adds.
Original 60 models untouched; writes only data/singh_plus_campus/.
Usage (from v2): python singh_plus_campus.py SEED [FRAC]    FRAC = share of campus train hosts used (default 1.0)"""
import hashlib, json, os, sys, time
import numpy as np, pandas as pd
SEED = int(sys.argv[1]); FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
assert 0 < FRAC <= 1
V2 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V2); sys.path.insert(0, V2)
sys.argv = [sys.argv[0], str(SEED)]           # train_eval reads its seed from argv at import
import train_eval as te                       # noqa: E402
import fold_loader as fl                      # noqa: E402
import features as fx                         # noqa: E402
from campus_cache import Campus               # noqa: E402
import lightgbm as lgb                        # noqa: E402
from lightgbm import LGBMClassifier           # noqa: E402
F = fl.FEATURES_26
if hasattr(te, "F"):
    assert list(te.F) == F, "train_eval feature list differs"
t0 = time.time()
OUT = os.path.join(V2, f"data/singh_plus_campus/frac{FRAC:g}/seed{SEED}"); os.makedirs(OUT, exist_ok=True)
A_DIR = os.path.join(V2, f"data/analysis/seed{SEED}")

# ---------- original frozen Singh model (conditions A and B) ----------
aj = json.load(open(os.path.join(A_DIR, "analysis_LOLO_lab_singh.json")))
opath = os.path.join(A_DIR, "model_LOLO_lab_singh.txt")
assert hashlib.sha256(open(opath, "rb").read()).hexdigest() == aj["model_sha256"], "original model sha256 mismatch"
orig = lgb.Booster(model_file=opath); assert orig.feature_name() == F
thrA = aj["thresholds"]

# ---------- plan: the cap the other folds of this seed use ----------
params = fl.params()
row = params[(params.scheme == "LOLO") & (params.fold == "lab_singh") & (params.seed == SEED)].iloc[0]
others = params[(params.seed == SEED) & (params.fold != "lab_singh")]
caps = others.campus_host_cap.astype(float)
assert len(others) == 11 and caps.notna().all(), "expected 11 other folds with a campus cap"
cap = int(caps.mode().iloc[0])
print(f"seed {SEED} FRAC {FRAC:g}: caps of the other 11 folds {dict(caps.astype(int).value_counts())} -> using cap {cap}")

campus = Campus(); part = campus.partition(SEED); host = np.asarray(campus.host)
keep = campus.train_keep(SEED, cap, part)
if FRAC < 1:
    uh = np.unique(host[part == 0])
    chosen = np.random.default_rng(SEED).choice(uh, size=max(1, int(round(FRAC * len(uh)))), replace=False)
    keep &= np.isin(host, chosen)
assert not (keep & (part != 0)).any(), "LEAK: campus rows from val/test hosts selected for training"
assert not np.isin(np.unique(host[keep]), np.unique(host[part != 0])).any(), "LEAK: a training host is also a val/test host"
print(f"campus train rows {int(keep.sum()):,} from {len(np.unique(host[keep])):,} train hosts (val/test hosts excluded: verified)")

# ---------- condition C training: original Singh non-campus rows + campus train rows ----------
Xn, yn, _, _, dn = te.non_campus("LOLO", "lab_singh", "train", with_domain=True)
assert int((yn == 0).sum()) == int(row.top1m_train_queries), ("top-1M train rows != plan", int((yn == 0).sum()), row.top1m_train_queries)
assert int((yn == 1).sum()) == int(row.attack_train_queries), ("attack train rows != plan", int((yn == 1).sum()), row.attack_train_queries)
print(f"non-campus train rows identical to the original Singh plan: top-1M {int((yn == 0).sum()):,}, tunnel {int((yn == 1).sum()):,}")
top_train_domains = set(dn[yn == 0]) if dn is not None else set()
X = np.vstack([Xn, np.asarray(campus.X[np.flatnonzero(keep)])]); y = np.concatenate([yn, np.zeros(int(keep.sum()), np.int8)])
w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=SEED, n_jobs=4, verbose=-1)
model.fit(X, y, sample_weight=w, feature_name=F)
n_train = {"benign": int((y == 0).sum()), "attack": int((y == 1).sum()), "campus": int(keep.sum())}
del X, y, w, Xn, yn
mpath = os.path.join(OUT, "model.txt"); model.booster_.save_model(mpath)
new = model.booster_
print(f"trained in {time.time() - t0:.0f}s, rows {n_train}")

# ---------- scores of BOTH models on the same validation and test rows ----------
vidx, cidx = np.flatnonzero(part == 1), np.flatnonzero(part == 2)
Xv, yv, _, _, _ = te.non_campus("LOLO", "lab_singh", "val"); Xv = np.asarray(Xv); yv = np.asarray(yv)
Xt, yt, labt, toolt, dt = te.non_campus("LOLO", "lab_singh", "test", with_domain=True)
top, clean = te.top1m_masks(yt, labt, dt, top_train_domains); Xtop = np.asarray(Xt)[top]
orig_campus = np.load(os.path.join(V2, f"data/calibration/campus_scores_LOLO_lab_singh_seed{SEED}.npy"), mmap_mode="r")
S = {"orig": {"val_top": orig.predict(Xv[yv == 0]), "campus_val": np.asarray(orig_campus[vidx]),
              "campus_test": np.asarray(orig_campus[cidx]), "top_test": orig.predict(Xtop)},
     "new":  {"val_top": new.predict(Xv[yv == 0]), "campus_val": te.predict_rows(model, campus.X, vidx),
              "campus_test": te.predict_rows(model, campus.X, cidx), "top_test": new.predict(Xtop)}}
thrB, basisB = te.thresholds({"top1m": S["orig"]["val_top"], "campus": S["orig"]["campus_val"]})
thrC, basisC = te.thresholds({"top1m": S["new"]["val_top"], "campus": S["new"]["campus_val"]})
COND = {"A_original": ("orig", thrA), "B_calibration_only": ("orig", thrB), "C_training_plus_calibration": ("new", thrC)}
for c, (_, t) in COND.items():
    print(f"  {c:30s} thresholds", {k: f"{v:.6g}" for k, v in t.items()})
print(f"  validation basis rows: B {basisB} | C {basisC}")

# ---------- external captures (features cached once, re-verified against the seed-0 hashes every time) ----------
E = os.path.join(ROOT, "four_tests/ext")
CAPS = [("tunnel", "dmachard", f"ext_dmachard/{t}.pcap") for t in ["dns2tcp", "dnscat2", "dnsextrator", "iodine", "sods"]] + \
       [("tunnel", "tianjin", "ext_tianjin/det/det_a_up.pcap"),
        ("tunnel", "tianjin", "ext_tianjin/dns_shell/dnsshell_txt_down.pcap"),
        ("tunnel", "tianjin", "ext_tianjin/dns_shell/dnsshell_txt_up.pcap")] + \
       [("benign", "tianjin_daily", f"ext_tianjin/base_benign_dataset/{x}.pcap") for x in
        ["daily_dns_00001_20210801210619", "daily_dns_00002_20210802150257", "daily_dns_00003_20210803112034"]] + \
       [("benign", "tianjin_ALEXA", "ext_tianjin/base_benign_dataset/ALEXA.pcap")]
REFH = dict(pd.read_csv(os.path.join(V2, "data/calibration/ext_singh_seed0.csv"))[["capture", "feature_sha256"]].values)
cache = os.path.join(V2, "data/singh_plus_campus/ext_features.npz")
def fhash(X):
    return hashlib.sha256(np.asarray(X.shape, dtype=np.int64).tobytes() + X.tobytes()).hexdigest()
if os.path.exists(cache):
    feats = dict(np.load(cache))
else:
    feats = {}
    for _, _, rel in CAPS:
        df = fx.extract_pcap(os.path.join(E, rel))
        feats[os.path.basename(rel)] = np.ascontiguousarray(df[F].to_numpy(np.float32))
    np.savez(cache, **feats)
for c in feats:
    feats[c] = np.ascontiguousarray(feats[c])
    assert fhash(feats[c]) == REFH[c], ("external feature matrix differs from seed-0 reference", c)
print("external features: all 12 feature hashes match the seed-0 reference")
orig_ext = pd.read_csv(os.path.join(V2, f"data/calibration/ext_singh_seed{SEED}.csv")).set_index("capture")
for m in ("orig", "new"):
    S[m]["ext"] = {os.path.basename(rel): (orig if m == "orig" else new).predict(feats[os.path.basename(rel)]) for _, _, rel in CAPS}
for _, _, rel in CAPS:                          # fail-closed: original model reproduces its saved external counts
    c = os.path.basename(rel)
    for k, col in (("worst_1pct", "orig_1pct"), ("worst_0.1pct", "orig_0.1pct")):
        got = int((S["orig"]["ext"][c] > thrA[k]).sum())
        assert got == int(orig_ext.loc[c, col]), ("original model external count differs from saved", c, k, got, int(orig_ext.loc[c, col]))
print("original Singh model reproduces its saved external alert counts (both rules, all 12 captures)")

# ---------- evaluate the three conditions on identical rows ----------
caps_df = pd.DataFrame(CAPS, columns=["kind", "source", "rel"]); caps_df["capture"] = caps_df.rel.map(os.path.basename)
GROUPS = {"Tianjin daily FPR": caps_df.source == "tianjin_daily", "Tianjin ALEXA FPR": caps_df.source == "tianjin_ALEXA",
          "ext tunnel recall (all, Tianjin-dominated)": caps_df.kind == "tunnel", "dmachard recall (n=553)": caps_df.source == "dmachard",
          "DET recall": caps_df.capture == "det_a_up.pcap", "dns_shell recall": caps_df.capture.str.startswith("dnsshell"),
          "iodine (dmachard, n=12)": caps_df.capture == "iodine.pcap"}
res = {"seed": SEED, "frac": FRAC, "cap": cap, "train_rows": n_train, "new_model_sha256": hashlib.sha256(open(mpath, "rb").read()).hexdigest(),
       "thresholds": {c: t for c, (_, t) in COND.items()}, "validation_basis": {"B": basisB, "C": basisC}, "conditions": {}}
per_capture = []
for cname, (m, t) in COND.items():
    out = {}
    for k in ["worst_1pct", "worst_0.1pct"]:
        o = {"campus TEST hosts FPR": 100 * float((S[m]["campus_test"] > t[k]).mean()),
             "campus TEST hosts alarmed": int(len(np.unique(host[cidx][S[m]["campus_test"] > t[k]]))),
             "top-1M test FPR (diagnostic)": 100 * float((S[m]["top_test"] > t[k]).mean())}
        for g, mask in GROUPS.items():
            cs = caps_df[mask].capture
            n = sum(len(S[m]["ext"][c]) for c in cs); a = sum(int((S[m]["ext"][c] > t[k]).sum()) for c in cs)
            o[g] = 100 * a / n
        for c in caps_df.capture:
            per_capture.append(dict(condition=cname, rule=k, capture=c, queries=len(S[m]["ext"][c]), alerts=int((S[m]["ext"][c] > t[k]).sum())))
        out[k] = o
    res["conditions"][cname] = out
pd.DataFrame(per_capture).to_csv(os.path.join(OUT, "external_per_capture.csv"), index=False)
json.dump(res, open(os.path.join(OUT, "result.json"), "w"), indent=2, default=float)
print(f"\n=== seed {SEED}, FRAC {FRAC:g}: same rows for all three conditions (campus test hosts {len(np.unique(host[cidx])):,}) ===")
for k in ["worst_1pct", "worst_0.1pct"]:
    print(f"--- {k} ---")
    print(f"  {'metric':45s} {'A original':>12s} {'B calib only':>13s} {'C train+calib':>14s}")
    for metric in res["conditions"]["A_original"][k]:
        vals = [res["conditions"][c][k][metric] for c in COND]
        fmt = (lambda v: f"{v:>12,d}") if "alarmed" in metric else (lambda v: f"{v:11.4f}%")
        print(f"  {metric:45s} " + " ".join(fmt(v).rjust(13) for v in vals))
print(f"\nsaved {OUT}/result.json  ({time.time() - t0:.0f}s total)")
