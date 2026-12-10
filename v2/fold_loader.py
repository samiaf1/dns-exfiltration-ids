#!/usr/bin/env python3
"""The ONLY way training/evaluation code gets rows: applies data/splits manifests at row level.

    from fold_loader import iter_fold, load_partition, FEATURES_26
    X = load_partition("LOLO", "lab_chen", 0, "train")          # sampled training rows
    for row, df in iter_fold("LOLO", "lab_chen", 0, "test"):     # test streamed per capture, never sampled
        ...

route() decides the partition of every row; verify (python fold_loader.py) runs the SAME route() and
the SAME campus sampler over every capture once and checks the result against the manifests.
"""
import os
import sys

import numpy as np
import pandas as pd

V2 = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(V2, "data")
FEAT = os.path.join(DATA, "features")
SPL = os.path.join(DATA, "splits")
EXCLUDED_FROM_MODEL = {"answered", "resp_time", "n_a_answers"}      # capture-dependent (answer-rate audit)
FEATURES_29 = ["name_len", "sub_len", "n_labels", "max_label", "mean_label", "std_label", "frac_long_labels",
               "sub_entropy", "digit_ratio", "hex_ratio", "pure_hex", "b32_ratio", "upper_ratio",
               "nonascii_ratio", "vowel_consonant_ratio", "max_alpha_run", "max_consonant_run", "max_digit_run",
               "max_same_run", "resp_time", "n_a_answers", "answered", "win_queries", "win_unique_subs",
               "win_unique_ratio", "hist_mean_entropy", "hist_mean_sub_len", "hist_max_sub_len",
               "hist_unique_ratio"]
FEATURES_26 = [f for f in FEATURES_29 if f not in EXCLUDED_FROM_MODEL]
META = ["ts", "src", "dst", "qname", "reg_domain", "qtype", "label", "md5"]
PARTS = ("train", "val", "test")

_folds = _params = None


def parse_ts(series):
    """THE one timestamp parser for splits, loader and verification: Python float() of the stored text
    (correctly rounded, identical everywhere). Never pd.to_numeric: on some pandas versions its fast
    parser can differ from float() in the last bit, which moves a row across an exact cutoff."""
    return np.array([float(x) for x in series.astype(str)], dtype=np.float64)
_hosts = {}


def folds():
    global _folds
    if _folds is None:
        _folds = pd.read_csv(os.path.join(SPL, "folds.csv"), dtype={"cutoff_ts": str, "exclude_src": str},
                             keep_default_na=False, na_values={"n_train": [""], "n_val": [""]})
    return _folds


def params():
    global _params
    if _params is None:
        _params = pd.read_csv(os.path.join(SPL, "fold_params.csv"))
    return _params


def host_map(seed):
    if seed not in _hosts:
        h = pd.read_csv(os.path.join(SPL, f"campus_hosts_seed{seed}.csv"), dtype={"src": str})
        _hosts[seed] = dict(zip(h.src, h.partition))
    return _hosts[seed]


def fold_rows(scheme, fold, seed):
    f = folds()
    f = f[(f.scheme == scheme) & (f.fold == fold) & (f.seed == seed)].sort_values("capture_id")
    assert len(f), f"no manifest rows for {scheme}/{fold}/seed{seed}"
    return f


def route(row, df):
    """Partition label for every row of one capture: train / val / test / excluded."""
    src = df["src"].astype(str).values
    out = np.full(len(df), "excluded", dtype=object)
    infra = [x for x in str(row.exclude_src).split(";") if x]
    ok = ~np.isin(src, infra) if infra else np.ones(len(df), bool)
    if row.role == "test":
        out[ok] = "test"
    elif row.rule == "time_cutoff":
        ts = parse_ts(df["ts"])
        cut = float(row.cutoff_ts)
        out[ok & (ts < cut)] = "train"
        out[ok & (ts >= cut)] = "val"
    elif row.role == "by_host":
        part = pd.Series(src).map(host_map(int(row.seed))).values
        miss = ok & pd.isna(part)
        assert not miss.any(), f"{row.capture_id}: campus hosts missing from host map: {set(src[miss][:5])}"
        out[ok] = part[ok]
    elif row.role in PARTS:
        out[ok] = row.role                       # top-1M whole-capture split
    else:
        raise ValueError(f"unknown role/rule {row.role}/{row.rule}")
    return out


class CampusSampler:
    """Exact, deterministic per-host cap for campus TRAIN rows.
    For each train host: choose min(cap, total) positions out of its total train rows (rng(seed), hosts sorted).
    Rows are numbered per host in manifest capture order, then file order."""

    def __init__(self, seed, cap):
        hc = pd.read_csv(os.path.join(SPL, "host_counts.csv"), dtype={"src": str})
        hc = hc[hc.lab == "lab_singh"]
        hm = host_map(seed)
        tot = hc[hc.src.isin([h for h, p in hm.items() if p == "train"])].groupby("src").queries.sum()
        rng = np.random.default_rng(seed)
        self.keep = {}
        for h in sorted(tot.index):
            n = int(tot[h])
            self.keep[h] = np.sort(rng.choice(n, size=min(int(cap), n), replace=False))
        self.offset = {h: 0 for h in self.keep}
        self.expected = sum(len(v) for v in self.keep.values())

    def mask(self, src, is_train):
        """src/is_train for one capture's rows; returns which train rows are kept. Must be called per capture in order."""
        keep = np.zeros(len(src), bool)
        s = pd.Series(src[is_train])
        idx = np.flatnonzero(is_train)
        for h, pos in s.groupby(s).groups.items():
            local = np.arange(len(pos)) + self.offset[h]
            keep[idx[np.asarray(pos)]] = np.isin(local, self.keep[h], assume_unique=True)
            self.offset[h] += len(pos)
        return keep


def _cap(scheme, fold, seed):
    p = params()
    p = p[(p.scheme == scheme) & (p.fold == fold) & (p.seed == seed)].iloc[0]
    return p


def iter_fold(scheme, fold, seed, part, cols=None, sample=True, skip_campus=False):
    """Yield (manifest_row, rows_of_this_partition) per capture. Training campus rows are capped per host
    (sample=True); test and val are never sampled. skip_campus=True leaves out lab_singh captures
    (train_eval takes campus rows from campus_cache, which is built with the same route() + sampler)."""
    assert part in PARTS
    cols = cols or META + FEATURES_26
    f = fold_rows(scheme, fold, seed)
    p = _cap(scheme, fold, seed)
    sampler = CampusSampler(seed, p.campus_host_cap) if (part == "train" and sample
                                                        and not pd.isna(p.campus_host_cap)) else None
    for row in f.itertuples():
        if skip_campus and row.lab == "lab_singh":
            continue
        if row.role == "test" and part != "test":
            continue
        if row.role in PARTS and row.role != part and row.rule == "whole":
            continue
        need = set(cols) | {"src", "ts"}                   # routing always needs src and ts
        df = pd.read_csv(os.path.join(FEAT, row.capture_id + ".csv.gz"), usecols=lambda c: c in need,
                         dtype={"src": str, "ts": str}, low_memory=False)
        parts = route(row, df)
        sel = parts == part
        if sampler is not None and row.role == "by_host":
            sel = sampler.mask(df["src"].astype(str).values, sel)       # subset of the train rows
        if sel.any():
            yield row, df.loc[sel, [c for c in cols if c in df.columns]]


def load_partition(scheme, fold, seed, part, cols=None, sample=True):
    return pd.concat([d for _, d in iter_fold(scheme, fold, seed, part, cols, sample)], ignore_index=True)


def verify():
    """Read every capture ONCE (src + ts) and push it through route() + CampusSampler for every
    (scheme, fold, seed); check row-level results against the manifests."""
    f = folds()
    keys = list(f[["scheme", "fold", "seed"]].drop_duplicates().itertuples(index=False, name=None))
    samplers = {}                                   # one sampler per (seed, cap): same object for all folds using it
    for k in keys:
        c = _cap(*k).campus_host_cap
        if not pd.isna(c):
            samplers.setdefault((k[2], int(c)), CampusSampler(k[2], c))
    stats = {k: {"train": 0, "val": 0, "test": 0, "excluded": 0, "campus_train_kept": 0} for k in keys}
    caps = sorted(f.capture_id.unique())
    for i, cid in enumerate(caps, 1):
        df = pd.read_csv(os.path.join(FEAT, cid + ".csv.gz"), usecols=["src", "ts"], dtype=str,
                         keep_default_na=False)
        src = df.src.astype(str).values
        memo, kept_memo = {}, {}
        for row in f[f.capture_id == cid].sort_values(["scheme", "fold", "seed"]).itertuples():
            k = (row.scheme, row.fold, row.seed)
            mk = (row.role, row.rule, row.cutoff_ts, row.exclude_src, row.seed if row.role == "by_host" else None)
            if mk not in memo:
                parts = route(row, df)
                memo[mk] = parts
                if row.role == "by_host":            # campus: each host exactly one partition, on the real rows
                    t = pd.DataFrame({"h": src, "p": parts})
                    t = t[t.p != "excluded"]
                    n = t.groupby("h").p.nunique()
                    assert (n <= 1).all(), f"{cid}: campus host in several partitions: {list(n[n > 1].index[:3])}"
                    hm = host_map(int(row.seed))
                    assert (t.p.values == t.h.map(hm).values).all(), f"{cid}: rows disagree with host map"
            parts = memo[mk]
            st = stats[k]
            for name in ("train", "val", "test", "excluded"):
                st[name] += int((parts == name).sum())
            if row.rule == "time_cutoff":
                ts = parse_ts(df.ts)
                tr, va = ts[parts == "train"], ts[parts == "val"]
                cut = float(row.cutoff_ts)
                assert len(tr) == row.n_train and len(va) == row.n_val, f"{k} {cid}: attack counts differ from manifest"
                assert tr.max() < cut <= va.min(), f"{k} {cid}: train/val timestamps overlap the cutoff"
            if row.role == "test":
                assert set(parts) <= {"test", "excluded"}, f"{k} {cid}: held-out capture has non-test rows"
            c = _cap(*k).campus_host_cap
            if row.role == "by_host" and not pd.isna(c):
                sk = (row.seed, int(c))
                if sk not in kept_memo:
                    kept_memo[sk] = int(samplers[sk].mask(src, parts == "train").sum())
                st["campus_train_kept"] += kept_memo[sk]
        print(f"  verify [{i}/{len(caps)}] {cid[:8]}", flush=True)
    for k in keys:
        exp = _cap(*k)
        if not pd.isna(exp.campus_host_cap):
            sk = (k[2], int(exp.campus_host_cap))
            assert stats[k]["campus_train_kept"] == samplers[sk].expected == exp.campus_train_queries, \
                f"{k}: campus train kept {stats[k]['campus_train_kept']} != planned {exp.campus_train_queries}"
    out = pd.DataFrame([{"scheme": k[0], "fold": k[1], "seed": k[2], **v} for k, v in stats.items()])
    out.to_csv(os.path.join(SPL, "verify_rows.csv"), index=False)
    print("\nROW-LEVEL VERIFICATION PASSED (route + sampler = what training will use)\n")
    print(out[out.seed == 0].drop(columns="seed").to_string(index=False))


if __name__ == "__main__":
    sys.exit(verify())
