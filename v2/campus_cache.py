#!/usr/bin/env python3
"""Campus (lab_singh) endpoint rows as compact on-disk arrays, so 12 folds don't re-read 54M CSV rows each.

Built ONCE from the feature files with the same rules as fold_loader:
  - capture order = sorted capture_id (the order fold_loader/CampusSampler use)
  - resolver/upstream rows dropped (same exclude list as the manifest)
  - per-seed partition = host map file; per-seed training keep-mask = fold_loader.CampusSampler.mask
Every use re-checks: partition row counts == host map query sums, kept rows == planned campus_train_queries.
Files: data/cache/campus/{X.npy (float32, 26 features), host.npy (int32), meta.json}
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

import fold_loader as fl

DIR = os.path.join(fl.DATA, "cache", "campus")
PART_CODE = {"train": 0, "val": 1, "test": 2}


def _inputs():
    cap = pd.read_csv(os.path.join(fl.DATA, "capture_provenance.csv"))
    ids = sorted(cap[cap.lab == "lab_singh"].capture_id)
    infra = set(pd.read_csv(os.path.join(fl.DATA, "campus_hosts.csv"), dtype=str).ip)
    fp = open(os.path.join(fl.SPL, "cache_fingerprint.txt")).read().strip()
    return ids, infra, fp


def build():
    ids, infra, fp = _inputs()
    meta_path = os.path.join(DIR, "meta.json")
    if os.path.exists(meta_path) and json.load(open(meta_path)).get("fingerprint") == fp:
        print("campus cache up to date")
        return
    os.makedirs(DIR, exist_ok=True)
    hc = pd.read_csv(os.path.join(fl.SPL, "host_counts.csv"), dtype={"src": str})
    hc = hc[hc.capture_id.isin(ids) & ~hc.src.isin(infra)]
    hosts = sorted(hc.src.unique())
    code = {h: i for i, h in enumerate(hosts)}
    total = int(hc.queries.sum())
    X = open_memmap(os.path.join(DIR, "X.npy.tmp"), mode="w+", dtype=np.float32, shape=(total, len(fl.FEATURES_26)))
    H = open_memmap(os.path.join(DIR, "host.npy.tmp"), mode="w+", dtype=np.int32, shape=(total,))
    pos, offsets = 0, []
    for k, cid in enumerate(ids, 1):
        df = pd.read_csv(os.path.join(fl.FEAT, cid + ".csv.gz"), usecols=fl.FEATURES_26 + ["src"],
                         dtype={"src": str}, low_memory=False)
        src = df.src.astype(str).values
        ok = ~np.isin(src, list(infra))
        n = int(ok.sum())
        X[pos:pos + n] = df.loc[ok, fl.FEATURES_26].to_numpy(dtype=np.float32)
        H[pos:pos + n] = pd.Series(src[ok]).map(code).to_numpy(dtype=np.int32)   # KeyError-free: NaN -> fails below
        assert not pd.Series(src[ok]).map(code).isna().any(), f"{cid}: host missing from host_counts"
        offsets.append([cid, pos, pos + n])
        pos += n
        print(f"  campus cache [{k}/{len(ids)}] {cid[:8]} rows={n:,}", flush=True)
    assert pos == total, f"cache rows {pos} != host_counts {total}"
    X.flush(); H.flush(); del X, H
    os.replace(os.path.join(DIR, "X.npy.tmp"), os.path.join(DIR, "X.npy"))
    os.replace(os.path.join(DIR, "host.npy.tmp"), os.path.join(DIR, "host.npy"))
    json.dump({"fingerprint": fp, "features": fl.FEATURES_26, "hosts": hosts, "offsets": offsets, "rows": total},
              open(meta_path, "w"))
    print(f"campus cache built: {total:,} rows, {len(hosts):,} hosts")


class Campus:
    def __init__(self):
        _, _, fp = _inputs()
        self.meta = json.load(open(os.path.join(DIR, "meta.json")))
        assert self.meta["fingerprint"] == fp, "campus cache is stale: run campus_cache.py"
        assert self.meta["features"] == fl.FEATURES_26, "campus cache has a different feature list"
        self.X = np.load(os.path.join(DIR, "X.npy"), mmap_mode="r")
        self.host = np.load(os.path.join(DIR, "host.npy"), mmap_mode="r")
        self.hosts = np.array(self.meta["hosts"])

    def partition(self, seed):
        """int8 per row: 0 train / 1 val / 2 test, checked against the host map's query sums."""
        h = pd.read_csv(os.path.join(fl.SPL, f"campus_hosts_seed{seed}.csv"), dtype={"src": str})
        hp = dict(zip(h.src, h.partition))
        per_host = np.array([PART_CODE[hp[x]] for x in self.hosts], dtype=np.int8)
        part = per_host[self.host]
        for name, c in PART_CODE.items():
            assert int((part == c).sum()) == int(h[h.partition == name].queries.sum()), f"seed{seed}: {name} rows differ"
        return part

    def train_keep(self, seed, cap, part):
        """Exact CampusSampler selection, capture by capture in the loader's order."""
        sampler = fl.CampusSampler(seed, cap)
        keep = np.zeros(len(part), bool)
        for cid, a, b in self.meta["offsets"]:
            keep[a:b] = sampler.mask(self.hosts[self.host[a:b]], part[a:b] == 0)
        assert int(keep.sum()) == sampler.expected, "sampler kept a different number of rows"
        return keep


def check(scheme="LOLO", fold="lab_chen", seed=0):
    """Prove cache == verified loader: campus train/val/test rows of one fold, exact values, same order."""
    c = Campus()
    part = c.partition(seed)
    p = fl.params()
    p = p[(p.scheme == scheme) & (p.fold == fold) & (p.seed == seed)].iloc[0]
    sel = {"train": np.flatnonzero(c.train_keep(seed, p.campus_host_cap, part)),
           "val": np.flatnonzero(part == 1), "test": np.flatnonzero(part == 2)}
    for name, idx in sel.items():
        rows = [d[fl.FEATURES_26].to_numpy(np.float32)
                for r, d in fl.iter_fold(scheme, fold, seed, name, cols=fl.FEATURES_26) if r.lab == "lab_singh"]
        lr = np.vstack(rows)
        cr = np.asarray(c.X[idx])
        same = cr.shape == lr.shape and np.array_equal(cr, lr, equal_nan=True)
        print(f"{scheme}/{fold} seed{seed} campus {name}: cache {cr.shape[0]:,} rows, loader {lr.shape[0]:,} rows, identical={same}",
              flush=True)
        assert same, f"campus cache differs from the verified loader ({name})"
    print("CAMPUS CACHE == VERIFIED LOADER")


if __name__ == "__main__":
    sys.exit(check() if "--check" in sys.argv else build())
