import glob, os, json, numpy as np, pandas as pd, joblib

BASE   = os.path.expanduser("~/Desktop/dns-exfiltration-ids")
DIR18  = os.path.expanduser("~/Desktop/cicids2018")
model  = joblib.load(f"{BASE}/smb_if_v2.pkl")       # trained on CICIDS-2017 benign only
scaler = joblib.load(f"{BASE}/smb_scaler_v2.pkl")
FEATS  = json.load(open(f"{BASE}/smb_features_v2.json"))
MB     = 1024 * 1024

# CICIDS-2018 column name -> CICIDS-2017 name (both are Java CICFlowMeter, same units)
MAP = {
    "Flow Duration": "Flow Duration", "Tot Fwd Pkts": "Total Fwd Packets", "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets", "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean", "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean", "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s", "Flow IAT Mean": "Flow IAT Mean", "Flow IAT Std": "Flow IAT Std",
    "Down/Up Ratio": "Down/Up Ratio", "Pkt Size Avg": "Average Packet Size", "Pkt Len Std": "Packet Length Std",
    "Active Mean": "Active Mean", "Idle Mean": "Idle Mean",
}
NEED = set(MAP) | {"Dst Port", "Label"}

files = sorted(glob.glob(f"{DIR18}/*.csv"))
print(f"CICIDS-2018 files: {len(files)}\n")
parts, total_rows = [], 0
for f in files:
    hdr = [c.strip() for c in pd.read_csv(f, nrows=0).columns]
    missing = NEED - set(hdr)
    if missing:
        print(f"SKIP {os.path.basename(f)}: missing columns {sorted(missing)}"); continue
    n445, nrows = 0, 0
    for ch in pd.read_csv(f, usecols=lambda c: c.strip() in NEED, chunksize=500_000, low_memory=False):
        ch.columns = ch.columns.str.strip()
        nrows += len(ch)
        ch = ch[ch["Label"] != "Label"]                       # repeated header rows inside some files
        port = pd.to_numeric(ch["Dst Port"], errors="coerce")
        ch = ch[port == 445].copy()
        if len(ch):
            ch["day"] = os.path.basename(f).split("_")[0]
            parts.append(ch); n445 += len(ch)
    total_rows += nrows
    print(f"{os.path.basename(f):45s} rows: {nrows:>9,}  port 445: {n445:>7,}")

d = pd.concat(parts, ignore_index=True)
d["Label"] = d["Label"].astype(str).str.strip()
for c in MAP:
    d[c] = pd.to_numeric(d[c], errors="coerce")
X = d[list(MAP)].rename(columns=MAP).replace([np.inf, -np.inf], np.nan).fillna(0)
X["Bwd_Fwd_Byte_Ratio"] = X["Total Length of Bwd Packets"] / (X["Total Length of Fwd Packets"] + 1)
X = X[FEATS]

Z = scaler.transform(np.log1p(X.clip(lower=0).values))
d["if_flag"] = model.predict(Z) == -1                                              # Layer 1
d["MB_out"]  = X["Total Length of Bwd Packets"].values / MB
d["exfil_shape"] = (d.MB_out >= 1) & (X["Bwd_Fwd_Byte_Ratio"].values >= 10)       # Layer 2
d["EXFIL"]   = d.if_flag & d.exfil_shape

print(f"\nTotal flows in CICIDS-2018: {total_rows:,} | port 445: {len(d):,}")
print("\n=== Port-445 flows by label (model trained on 2017 only, never saw 2018) ===")
summary = d.groupby("Label").agg(flows=("EXFIL", "size"), layer1_flagged=("if_flag", "sum"),
                                 exfil_shaped=("exfil_shape", "sum"), labelled_EXFIL=("EXFIL", "sum"))
summary["layer1_%"] = (100 * summary.layer1_flagged / summary.flows).round(2)
summary["EXFIL_%"]  = (100 * summary.labelled_EXFIL / summary.flows).round(3)
print(summary.sort_values("flows", ascending=False).to_string())

b = d[d.Label.str.lower() == "benign"]
if len(b):
    print(f"\n=== Benign port-445 traffic, cross-dataset (train 2017 -> test 2018) ===")
    print(f"Benign flows                 : {len(b):,}")
    print(f"Layer 1 false positive rate  : {100*b.if_flag.mean():.2f}%   (2017 unseen days: 0.8%)")
    print(f"Layer 1+2 labelled EXFIL     : {b.EXFIL.sum():,} ({100*b.EXFIL.mean():.3f}%)")
    print(f"-> EXFIL alerts per 1M benign SMB flows: {1e6*b.EXFIL.mean():,.0f}  (these go to Layer 3 for triage)")
    print("\nPer day:")
    per = b.groupby("day").agg(flows=("EXFIL", "size"), layer1_pct=("if_flag", "mean"), exfil_pct=("EXFIL", "mean"))
    per[["layer1_pct", "exfil_pct"]] = (per[["layer1_pct", "exfil_pct"]] * 100).round(3)
    print(per.to_string())
    big = b[b.MB_out >= 1]
    print(f"\nBenign flows that moved >=1MB out: {len(big):,} -> labelled EXFIL: {big.EXFIL.sum():,}")

d.to_csv(f"{BASE}/cicids2018_port445_scored.csv", index=False)
print(f"\nSaved {BASE}/cicids2018_port445_scored.csv")
