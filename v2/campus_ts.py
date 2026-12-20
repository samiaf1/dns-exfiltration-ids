#!/usr/bin/env python3
"""Timestamp sidecar for the campus cache: data/cache/campus/ts.npy (float64), row-aligned with X.npy/host.npy.

Built with the cache's own rules (campus_cache.build): captures in meta["offsets"] order, resolver/upstream rows
dropped, file row order kept. Timestamps parsed with THE shared parser fl.parse_ts.
Alignment proof (stops on failure): for every capture, row count == its cache offsets AND the host code of every
row == host.npy. campus_cache.py is not modified.
Usage: python campus_ts.py            (build once, ~10-20 min, reads every campus feature file)
       python campus_ts.py --check    (verify an existing sidecar against the cache meta)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import fold_loader as fl
from campus_cache import DIR, Campus, _inputs

TS = os.path.join(DIR, "ts.npy")
META = os.path.join(DIR, "ts_meta.json")


def build():
    c = Campus()                                   # asserts cache fingerprint + feature list
    _, infra, fp = _inputs()
    code = {h: i for i, h in enumerate(c.hosts)}
    out = np.lib.format.open_memmap(TS + ".tmp", mode="w+", dtype=np.float64, shape=(int(c.meta["rows"]),))
    for k, (cid, a, b) in enumerate(c.meta["offsets"], 1):
        df = pd.read_csv(os.path.join(fl.FEAT, cid + ".csv.gz"), usecols=["ts", "src"],
                         dtype={"ts": str, "src": str}, low_memory=False)
        src = df.src.astype(str).values
        ok = ~np.isin(src, list(infra))
        assert int(ok.sum()) == b - a, f"{cid}: {int(ok.sum())} rows vs cache {b - a}"
        hc = pd.Series(src[ok]).map(code).to_numpy()
        assert np.array_equal(hc, np.asarray(c.host[a:b])), f"{cid}: host order differs from host.npy"
        out[a:b] = fl.parse_ts(df.ts[ok])
        print(f"  campus ts [{k}/{len(c.meta['offsets'])}] {cid[:8]} rows={b - a:,}", flush=True)
    out.flush(); del out
    os.replace(TS + ".tmp", TS)
    json.dump({"fingerprint": fp, "rows": int(c.meta["rows"]), "offsets": c.meta["offsets"]}, open(META, "w"))
    print(f"campus ts sidecar built: {int(c.meta['rows']):,} rows, aligned (row counts + host order) with the cache")


def load(campus):
    m = json.load(open(META))
    assert m["fingerprint"] == campus.meta["fingerprint"], "ts sidecar is stale: rebuild with campus_ts.py"
    assert m["offsets"] == campus.meta["offsets"] and m["rows"] == campus.meta["rows"], "ts sidecar not aligned"
    ts = np.load(TS, mmap_mode="r")
    assert len(ts) == campus.meta["rows"]
    return ts


if __name__ == "__main__":
    if "--check" in sys.argv:
        load(Campus()); print("campus ts sidecar OK")
    else:
        build()
