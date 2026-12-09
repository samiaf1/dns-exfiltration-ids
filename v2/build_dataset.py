#!/usr/bin/env python3
"""
build_dataset.py - version 2, step 2: inventory + feature extraction for every pcap.
Label rule: a path containing "malicious" -> 1 (tool = folder after it), otherwise 0.
Usage (from the v2 folder):  python3 build_dataset.py SOURCE=PATH [SOURCE=PATH ...]
"""
import hashlib, os, sys, time
from collections import Counter
from multiprocessing import Pool
import pandas as pd
from features import extract_pcap

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FEAT_DIR = os.path.join(OUT, "features")
EXT = (".pcap", ".pcapng", ".cap")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(source, root, path):
    rel = os.path.relpath(path, root)
    parts = rel.split(os.sep)
    low = [p.lower() for p in parts]
    mal = [i for i, p in enumerate(low) if "malicious" in p]
    if mal:
        i = mal[0]
        tool = parts[i + 1] if i + 1 < len(parts) - 1 else os.path.splitext(parts[-1])[0]
        return {"source": source, "label": 1, "tool": tool, "rel_path": rel}
    ben = [i for i, p in enumerate(low) if "benign" in p]
    if ben and ben[0] + 1 < len(parts) - 1:
        group = parts[ben[0] + 1]
    else:
        group = parts[-2] if len(parts) > 1 else "normal"
    return {"source": source, "label": 0, "tool": "normal:" + group, "rel_path": rel}


def lab_of(src_counts):
    if not src_counts:
        return "unknown"
    ip = src_counts.most_common(1)[0][0]
    return ".".join(ip.split(".")[:3]) + ".0/24" if ip.count(".") == 3 else ip.split(":")[0] + "::/v6"


def process(job):
    meta, path, digest = job
    out = os.path.join(FEAT_DIR, digest + ".csv.gz")
    t0 = time.time()
    try:
        df = extract_pcap(path)
        df["label"], df["source"], df["tool"], df["md5"] = meta["label"], meta["source"], meta["tool"], digest
        df.drop(columns=["file"]).to_csv(out, index=False, compression="gzip")
        src = Counter(df["src"])
        info = {"queries": len(df), "skipped": sum(df.attrs.get("skipped", {}).values()),
                "skipped_detail": str(df.attrs.get("skipped", {})),
                "lab": lab_of(src), "n_clients": len(src),
                "top_client": src.most_common(1)[0][0] if src else "",
                "first_ts": df["ts"].min() if len(df) else None, "last_ts": df["ts"].max() if len(df) else None,
                "error": ""}
    except Exception as e:
        info = {"queries": 0, "skipped": 0, "skipped_detail": "", "lab": "error", "n_clients": 0,
                "top_client": "", "first_ts": None, "last_ts": None, "error": f"{type(e).__name__}: {e}"}
    info["seconds"] = round(time.time() - t0, 1)
    return digest, info


def main(args):
    if not args:
        sys.exit(__doc__)
    os.makedirs(FEAT_DIR, exist_ok=True)
    rows = []
    for a in args:
        source, root = a.split("=", 1)
        root = os.path.expanduser(root)
        for dp, _, files in os.walk(root):
            for f in sorted(files):
                if f.lower().endswith(EXT):
                    p = os.path.join(dp, f)
                    rows.append({**describe(source, root, p), "path": p, "size_mb": round(os.path.getsize(p) / 1e6, 2)})
    print(f"found {len(rows)} pcaps; hashing ...", flush=True)
    for r in rows:
        r["md5"] = md5(r["path"])
    inv = pd.DataFrame(rows)
    inv["duplicate_of"] = ""
    first = {}
    for i, r in inv.iterrows():
        if r.md5 in first:
            inv.at[i, "duplicate_of"] = inv.at[first[r.md5], "rel_path"]
        else:
            first[r.md5] = i
    uniq = inv[inv.duplicate_of == ""]
    jobs = [(r.to_dict(), r.path, r.md5) for _, r in uniq.iterrows()
            if not os.path.exists(os.path.join(FEAT_DIR, r.md5 + ".csv.gz"))]
    print(f"{len(uniq)} unique files, {len(inv) - len(uniq)} duplicates; extracting {len(jobs)} ...", flush=True)
    done = {}
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for k, (digest, info) in enumerate(pool.imap_unordered(process, jobs), 1):
            done[digest] = info
            print(f"  [{k}/{len(jobs)}] {digest[:8]} queries={info['queries']:,} lab={info['lab']} "
                  f"{info['seconds']}s {info['error']}", flush=True)
    for _, r in uniq.iterrows():
        if r.md5 not in done:
            f = pd.read_csv(os.path.join(FEAT_DIR, r.md5 + ".csv.gz"), usecols=["src", "ts"])
            src = Counter(f["src"].astype(str))
            done[r.md5] = {"queries": len(f), "skipped": None, "skipped_detail": "earlier run",
                           "lab": lab_of(src), "n_clients": len(src),
                           "top_client": src.most_common(1)[0][0] if src else "",
                           "first_ts": f.ts.min(), "last_ts": f.ts.max(), "error": "", "seconds": 0}
    info = pd.DataFrame.from_dict(done, orient="index")
    inv = inv.join(info, on="md5")
    inv.to_csv(os.path.join(OUT, "inventory.csv"), index=False)
    u = inv[inv.duplicate_of == ""]
    print("\n=== INVENTORY SUMMARY (unique files only) ===")
    print(u.groupby(["source", "label", "tool", "lab"]).agg(files=("md5", "size"), queries=("queries", "sum"))
          .reset_index().to_string(index=False))
    print(f"\nduplicates: {len(inv) - len(u)} files (same md5 as another file, not extracted twice)")
    if (inv.duplicate_of != "").any():
        print(inv[inv.duplicate_of != ""][["rel_path", "duplicate_of"]].to_string(index=False))
    bad = u[u.error != ""]
    if len(bad):
        print(f"\nERRORS in {len(bad)} files:")
        print(bad[["rel_path", "error"]].to_string(index=False))
    print(f"\nsaved: {os.path.join(OUT, 'inventory.csv')} and {len(u)} feature files in {FEAT_DIR}")


if __name__ == "__main__":
    main(sys.argv[1:])
