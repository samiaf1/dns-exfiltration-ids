import glob, os, json, numpy as np, pandas as pd, joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)

BASE  = os.path.expanduser("~/Desktop/dns-exfiltration-ids")
FEATS = json.load(open(f"{BASE}/smb_features_v2.json"))
US, MB = 1e6, 1024 * 1024

MAP18 = {
    "Flow Duration": "Flow Duration", "Tot Fwd Pkts": "Total Fwd Packets", "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets", "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean", "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean", "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s", "Flow IAT Mean": "Flow IAT Mean", "Flow IAT Std": "Flow IAT Std",
    "Down/Up Ratio": "Down/Up Ratio", "Pkt Size Avg": "Average Packet Size", "Pkt Len Std": "Packet Length Std",
    "Active Mean": "Active Mean", "Idle Mean": "Idle Mean",
}
def feats(df):
    X = df.replace([np.inf, -np.inf], np.nan).fillna(0).copy()
    X["Bwd_Fwd_Byte_Ratio"] = X["Total Length of Bwd Packets"] / (X["Total Length of Fwd Packets"] + 1)
    return X[FEATS]

d18 = pd.read_csv(f"{BASE}/cicids2018_port445_scored.csv", low_memory=False)
d18 = d18.rename(columns=MAP18)
for c in FEATS[:-1]:
    d18[c] = pd.to_numeric(d18[c], errors="coerce")
b18 = d18[d18["Label"].str.lower() == "benign"].reset_index(drop=True)
inf18 = d18[d18["Label"] != "Benign"].reset_index(drop=True)
X18 = feats(b18)
print(f"2018 benign port-445 flows: {len(b18):,} | other labels: {len(inf18):,}")

parts = []
for f in glob.glob(os.path.expanduser("~/Desktop/**/*ISCX*.csv"), recursive=True):
    df = pd.read_csv(f, low_memory=False); df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    parts.append(df[df["Destination Port"] == 445])
d17 = pd.concat(parts, ignore_index=True); d17["Label"] = d17["Label"].str.strip()
X17 = feats(d17[d17["Label"] == "BENIGN"])
print(f"2017 benign port-445 flows: {len(X17):,}")

prep = lambda X: np.log1p(X.clip(lower=0).values)
def fit(X):
    sc = RobustScaler().fit(prep(X))
    m = IsolationForest(n_estimators=300, contamination=0.01, random_state=42, n_jobs=-1).fit(sc.transform(prep(X)))
    return m, sc
flag = lambda m, sc, X: (m.predict(sc.transform(prep(X))) == -1)

print("\n=== Leave-One-Day-Out on CICIDS-2018 benign ===")
print(f"{'Held-out day':22s} {'train':>8s} {'test':>8s} {'FP rate':>8s}")
fps, w = [], []
for day in sorted(b18["day"].unique()):
    tr, te = b18["day"] != day, b18["day"] == day
    if te.sum() < 500: print(f"{day:22s} {'':8s} {te.sum():8d}   (too few flows, skipped)"); continue
    m, sc = fit(X18[tr]); fp = 100 * flag(m, sc, X18[te]).mean()
    fps.append(fp); w.append(te.sum())
    print(f"{day:22s} {tr.sum():8,} {te.sum():8,} {fp:7.2f}%")
print(f"\nMean FP on unseen 2018 days: {np.mean(fps):.2f}%  (flow-weighted {np.average(fps, weights=w):.2f}%)")

model, scaler = fit(X18)
print(f"\n=== Cross-dataset, reverse direction (train 2018 -> test 2017) ===")
print(f"FP on 2017 benign port-445 : {100*flag(model, scaler, X17).mean():.2f}%")
print(f"Flagged on 2018 non-benign labels ({len(inf18):,} flows): {100*flag(model, scaler, feats(inf18)).mean():.2f}%")

def lab(path):
    r = pd.read_csv(path).replace([np.inf, -np.inf], np.nan).fillna(0)
    X = pd.DataFrame({
        "Flow Duration": r.flow_duration * US, "Total Fwd Packets": r.tot_fwd_pkts,
        "Total Backward Packets": r.tot_bwd_pkts, "Total Length of Fwd Packets": r.totlen_fwd_pkts,
        "Total Length of Bwd Packets": r.totlen_bwd_pkts, "Fwd Packet Length Mean": r.fwd_pkt_len_mean,
        "Bwd Packet Length Max": r.bwd_pkt_len_max, "Bwd Packet Length Mean": r.bwd_pkt_len_mean,
        "Flow Bytes/s": r.flow_byts_s, "Flow Packets/s": r.flow_pkts_s, "Bwd Packets/s": r.bwd_pkts_s,
        "Flow IAT Mean": r.flow_iat_mean * US, "Flow IAT Std": r.flow_iat_std * US,
        "Down/Up Ratio": r.tot_bwd_pkts / r.tot_fwd_pkts.replace(0, 1),
        "Average Packet Size": r.pkt_size_avg, "Packet Length Std": r.pkt_len_std,
        "Active Mean": r.active_mean * US, "Idle Mean": r.idle_mean * US,
    })
    X = feats(X)
    r["if_flag"] = flag(model, scaler, X)
    r["MB_out"]  = X["Total Length of Bwd Packets"] / MB
    r["EXFIL"]   = r.if_flag & (r.MB_out >= 1) & (X["Bwd_Fwd_Byte_Ratio"] >= 10)
    return r

print("\n=== Lab traffic scored by the 2018-trained model ===")
print(f"{'set':32s} {'flows':>6s} {'big (>=1MB out)':>16s} {'L1 flagged':>11s} {'EXFIL':>6s}")
for name, f in [("R1 attack (50MB x 6 tools)", "smb_flows_v3.csv"), ("R2 attack (1-100MB, mget)", "r2_exfil.csv"),
                ("R2 benign Mac (mixed work)", "r2_benign.csv"), ("R3 benign Mac (downloads)", "r3_benign_dl.csv")]:
    r = lab(f"{BASE}/{f}"); big = r.MB_out >= 1
    print(f"{name:32s} {len(r):6d} {big.sum():16d} {r.if_flag.sum():11d} {r.EXFIL.sum():6d}")
r = pd.concat([lab(f"{BASE}/smb_flows_v3.csv"), lab(f"{BASE}/r2_exfil.csv")])
real = r[r.MB_out >= 1]
print(f"\nAttack sessions that moved >=1MB: {len(real)} -> labelled EXFIL: {real.EXFIL.sum()}")
print(f"Attack noise (<1MB): {(r.MB_out < 1).sum()} -> L1 flagged: {r[r.MB_out < 1].if_flag.sum()}")

joblib.dump(model,  f"{BASE}/smb_if_v3_2018.pkl")
joblib.dump(scaler, f"{BASE}/smb_scaler_v3_2018.pkl")
print(f"\nSaved smb_if_v3_2018.pkl / smb_scaler_v3_2018.pkl (v2 models untouched)")
