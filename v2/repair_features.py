#!/usr/bin/env python3
"""One-time repair of feature files that contain control characters (e.g. bare CR in DNS names).
Dry run by default; --apply to repair. Originals kept as <md5>.csv.gz.orig."""
import gzip
import os
import re
import sys
from multiprocessing import Pool

import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FEAT = os.path.join(DATA, "features")
CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
RAW_CTRL = re.compile(rb"[\x00-\x09\x0b-\x1f\x7f]|\xc2[\x80-\x9f]")   # same set, as UTF-8 bytes, LF excluded
APPLY = "--apply" in sys.argv


def safe_escape(s):
    return CTRL.sub(lambda m: f"\\x{ord(m.group()):02x}", s.replace("\\", "\\\\"))


def safe_unescape(s):
    return re.sub(r"\\(\\|x[0-9a-f]{2})",
                  lambda m: "\\" if m.group(1) == "\\" else chr(int(m.group(1)[1:], 16)), s)


def scan(path, chunk=64 << 20):
    """Stream the decompressed bytes: count LF, look for control bytes. Never holds the whole file."""
    lines, found, tail = 0, False, b""
    with gzip.open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            lines += block.count(b"\n")
            if not found and RAW_CTRL.search(tail + block):   # 1-byte overlap: \xc2 + next byte across chunks
                found = True
            tail = block[-1:]
    return lines - 1, found                                    # minus header line


def repair(job):
    md5, expected = job
    path = os.path.join(FEAT, md5 + ".csv.gz")
    lines, found = scan(path)
    if not found and lines == expected:
        return md5, "clean", {}
    # control bytes, or a line count that differs (e.g. an LF inside a quoted field): parse properly
    d = pd.read_csv(path, lineterminator="\n", dtype=str, keep_default_na=False)
    dirty = {c: int(d[c].str.contains(CTRL).sum()) for c in d.columns}
    dirty = {c: n for c, n in dirty.items() if n}
    note = f" [raw lines {lines}, parsed {len(d)}: embedded LF]" if lines != len(d) else ""
    if len(d) != expected:
        return md5, f"ROWS MISMATCH parsed {len(d)} != inventory {expected}{note}", dirty
    if not dirty:
        return md5, "clean" + note, {}
    if not APPLY:
        return md5, "needs repair" + note, dirty
    out = d.assign(**{c: d[c].map(safe_escape) for c in dirty})   # only the dirty columns are new
    tmp = path + ".tmp"
    out.to_csv(tmp, index=False, compression="gzip")
    del out
    b = pd.read_csv(tmp, compression="gzip", low_memory=False, usecols=["ts"])
    s = pd.read_csv(tmp, compression="gzip", dtype=str, keep_default_na=False)
    other = [c for c in d.columns if c not in dirty]
    plain = d.qname[d.qname.str.contains(r"[\xa0-\xff]") & ~d.qname.str.contains(CTRL)]
    chk = {
        "rows_lf": len(d) == expected,
        "ts_orig": pd.to_numeric(d.ts, errors="coerce").notna().all(),
        "rows_default": len(b) == expected,
        "ts_repaired": pd.to_numeric(b.ts, errors="coerce").notna().all(),
        "no_ctrl_left": not any(s[c].str.contains(CTRL).any() for c in s.columns),
        "others_identical": list(s.columns) == list(d.columns) and all((d[c] == s[c]).all() for c in other),
        "reversible": all((s[c].map(safe_unescape) == d[c]).all() for c in dirty),
        "non_ascii_kept": bool((s.qname[plain.index] == plain).all()),
    }
    failed = [k for k, v in chk.items() if not v]
    if failed:
        os.remove(tmp)
        return md5, "FAILED " + ",".join(failed) + " (original kept)", dirty
    os.replace(path, path + ".orig")
    os.replace(tmp, path)
    return md5, "repaired (8/8 checks)", dirty


if __name__ == "__main__":
    inv = pd.read_csv(os.path.join(DATA, "inventory.csv"))
    if "duplicate_of" in inv:
        inv = inv[inv.duplicate_of.fillna("") == ""]
    jobs = [(r.md5, int(r.queries)) for r in inv.itertuples()]
    print(f"{len(jobs)} unique captures | mode: {'APPLY' if APPLY else 'DRY RUN'}", flush=True)
    res = []
    with Pool(1) as pool:                      # one file at a time: big university files use a lot of RAM
        for k, (md5, msg, dirty) in enumerate(pool.imap_unordered(repair, jobs), 1):
            res.append((md5, msg, dirty))
            if msg != "clean":
                print(f"  [{k}/{len(jobs)}] {md5[:8]} {msg} {dirty}", flush=True)
    summary = pd.Series([m.split(" (")[0].split(" [")[0].split(" parsed")[0] for _, m, _ in res]).value_counts()
    print("\nSUMMARY:\n" + summary.to_string())
    pd.DataFrame([{"md5": a, "result": b, "dirty_columns": str(c)} for a, b, c in res]) \
      .to_csv(os.path.join(DATA, "repair_log.csv"), index=False)
