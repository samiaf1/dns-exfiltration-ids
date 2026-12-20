"""UFU feature extraction per data/ufu_eval/PROTOCOL.txt section 2. One whole pcapng per call; extractor unchanged.
All outputs are written as temporaries first; the .json is renamed LAST and marks a complete extraction.
Usage (from v2): python ufu_extract.py FileNN_Do53_<Label>.pcapng      Refuses to overwrite."""
import glob, hashlib, json, os, resource, sys, time
import numpy as np, pandas as pd
V2 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V2)
import features as fx                                     # noqa: E402  (unchanged)
import fold_loader as fl                                  # noqa: E402
U = os.path.join(V2, "data/ufu_eval"); OUT = os.path.join(U, "features")
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
if sha_file(os.path.join(U, "PROTOCOL.txt")) != open(os.path.join(U, "PROTOCOL.sha256")).read().split()[0]:
    raise SystemExit("STOP: UFU PROTOCOL.txt changed after freezing")
D = os.path.expanduser("~/dns-exfiltration-ids/four_tests/ext/ext_ufu/data/PCAP/UFU-Do53-EXF/unpacked/Do53")
name = sys.argv[1]; path = os.path.join(D, name)
if not os.path.isfile(path):
    raise SystemExit(f"STOP: no such file {name}")
os.makedirs(OUT, exist_ok=True)
stem = name.replace(".pcapng", "")
fx_out, meta_out, info_out = (os.path.join(OUT, stem + s) for s in (".npz", ".meta.parquet", ".json"))
if any(os.path.exists(p) for p in (fx_out, meta_out, info_out)):
    raise SystemExit(f"STOP: outputs for {stem} already exist - not overwriting")
if glob.glob(os.path.join(OUT, stem + "*tmp*")):
    raise SystemExit(f"STOP: leftover temporary files for {stem} from an interrupted run - inspect before retrying")
ref = {}
for line in open(os.path.join(D, "..", "..", "UFU-Do53-EXF_pcapng.sha256")):
    h, p = line.split(maxsplit=1); ref[os.path.basename(p.strip())] = h
if ref.get(name) != sha_file(path):
    raise SystemExit(f"STOP: pcapng sha256 differs from the frozen fingerprint for {name}")
print(f"extracting {name} (pcap sha256 verified) ...", flush=True)
t0 = time.time()
df = fx.extract_pcap(path)
F = list(fl.FEATURES_26)
missing = [f for f in F if f not in df.columns]
if missing:
    raise SystemExit(f"STOP: extractor output lacks features {missing}")
X = np.ascontiguousarray(df[F].to_numpy())
fsha = hashlib.sha256(np.asarray(X.shape, dtype=np.int64).tobytes() + X.tobytes()).hexdigest()
tmp_x = os.path.join(OUT, stem + ".tmp.npz"); tmp_m = meta_out + ".tmp"; tmp_j = info_out + ".tmp"
np.savez(tmp_x, X=X)
df[["ts", "src", "dst", "qname", "qtype"]].to_parquet(tmp_m, index=False)
info = {"file": name, "pcap_sha256": ref[name], "rows": int(len(df)), "features": F, "dtype": str(X.dtype),
        "feature_sha256": fsha, "skipped": df.attrs.get("skipped", {}), "seconds": round(time.time() - t0),
        "peak_ram_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),   # macOS: bytes
        "protocol_sha256": sha_file(os.path.join(U, "PROTOCOL.txt"))}
json.dump(info, open(tmp_j, "w"), indent=2)
os.replace(tmp_x, fx_out); os.replace(tmp_m, meta_out); os.replace(tmp_j, info_out)   # .json last = complete
print(f"done {name}: rows {info['rows']:,} | skipped {info['skipped']} | {info['seconds']}s | peak RAM {info['peak_ram_gb']} GB")
