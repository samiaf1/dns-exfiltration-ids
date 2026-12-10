#!/usr/bin/env python3
"""Independent, NON-DESTRUCTIVE leakage audit of the v2 pipeline: changes no data file, manifest or cache.
It only ADDS files, each with a unique timestamped name, opened in create-only mode:
data/audit/leakage_audit_<time>.{md,json} and, with --cache-check, data/audit/cache_check_stamp_<time>.json.

Each check prints PASS / WARN / FAIL / INFO / ERROR with its evidence, its COVERAGE (exactly what was tested)
and the code location it relies on. FAIL = a check ran and found a problem. ERROR = a check could not run
(the audit is then INCOMPLETE, which is not the same as leakage found).

Sections
  A  manifest isolation        held-out labs/tools/captures never in train/val; provenance consistent
  B  duplicates                byte duplicates (md5), content duplicates (same queries under another file),
                               cross-capture identical observations, campus file time overlap
  C  top-1M overlap            shared domains / (src, domain) pairs; what the clean subset removes
  D  causality                 re-extract pcaps whole vs truncated at a time T: rows <= T must be identical;
                               stored features == current extractor; first query of every key starts fresh
  E  target / feature leakage  no label, id, tool, lab, address, name or answer-side column among the 26;
                               extractor never reads labels; shuffled-label control (AUC must fall to ~0.5)
  F  sampling / thresholds     sampling only in train, class weights from train labels, thresholds from val
  G  cache / reproducibility   fingerprints current, cache == loader check recorded, run_id guard present
  0  identifiers               capture_id == inventory md5 (32-hex), feature file + pcap for every capture
Exit code: 0 = no FAIL/ERROR, 1 = at least one FAIL, 2 = at least one ERROR (audit incomplete).
Usage: python leakage_audit.py [--quick] [--cache-check]
  --quick        representative pcaps only, no shuffled-label control, no threshold execution trace
  --cache-check  re-run the campus cache == loader comparison now (30-45 min) and stamp it with the current
                 code + data fingerprints; without it, a stamp is accepted only if it matches the current fingerprints
"""
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import fold_loader as fl

V2 = fl.V2
AUD = os.path.join(fl.DATA, "audit")
QUICK = "--quick" in sys.argv
CACHE_CHECK = "--cache-check" in sys.argv
STAMP = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1e6) % 1_000_000:06d}_{os.getpid()}"
RESULTS = []
FORBIDDEN = {"label", "md5", "source", "tool", "tool_group", "lab", "file", "ts", "src", "dst", "qname",
             "reg_domain", "qtype", "answered", "resp_time", "n_a_answers", "capture_id"}


def where(fname, pattern):
    """'file:line' of the first line matching pattern (evidence pointer)."""
    try:
        for i, line in enumerate(open(os.path.join(V2, fname)), 1):
            if re.search(pattern, line):
                return f"{fname}:{i}"
    except FileNotFoundError:
        pass
    return f"{fname}:?"


def rec(section, check, status, evidence, severity="-", at="", coverage=""):
    RESULTS.append({"section": section, "check": check, "status": status, "evidence": evidence,
                    "severity": severity, "coverage": coverage, "where": at})
    print(f"[{status:4s}] {section} {check}: {evidence}" + (f"   [coverage: {coverage}]" if coverage else "")
          + (f"   ({at})" if at else ""), flush=True)


def sha_files(*names):
    h = hashlib.sha256()
    for n in names:
        h.update(open(n if os.path.isabs(n) else os.path.join(V2, n), "rb").read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- 0 identifiers
def section_0(cap, inv):
    hexid = re.compile(r"^[0-9a-f]{32}$")
    bad_fmt = [c for c in cap.capture_id if not hexid.match(str(c))] + \
              [m for m in inv.md5 if not hexid.match(str(m))]
    missing_inv = sorted(set(cap.capture_id) - set(inv.md5))
    missing_feat = [c for c in cap.capture_id if not os.path.exists(os.path.join(fl.FEAT, c + ".csv.gz"))]
    inv_u = inv[inv.md5.isin(cap.capture_id)].drop_duplicates("md5")
    if "rel_path" not in cap or "rel_path" not in inv:
        rec("0", "capture <-> inventory path consistency", "ERROR",
            "rel_path column missing, so path consistency could NOT be verified", "high", "capture_provenance.csv")
        rel_bad = []
    else:
        m = cap.merge(inv_u[["md5", "rel_path"]], left_on="capture_id", right_on="md5", how="left",
                      suffixes=("", "_inv"))
        rel_bad = list(m[m.rel_path != m.rel_path_inv].capture_id)
    ok = not (bad_fmt or missing_inv or missing_feat or rel_bad)
    rec("0", "capture_id == inventory md5 (both 32-hex), same file path, feature file present",
        "PASS" if ok else "FAIL",
        f"bad format {len(bad_fmt)}, not in inventory {len(missing_inv)}, no feature file {len(missing_feat)}, "
        f"path mismatch {len(rel_bad)}" + (f"; e.g. {(bad_fmt + missing_inv + missing_feat)[:3]}" if not ok else ""),
        "-" if ok else "critical", "capture_provenance.csv / inventory.csv", f"all {len(cap)} captures")
    path_of = dict(zip(inv_u.md5, inv_u.path))
    no_pcap = [c for c in cap.capture_id if not (isinstance(path_of.get(c), str) and os.path.exists(path_of[c]))]
    rec("0", "original pcap reachable for every capture (needed by the causality checks)",
        "PASS" if not no_pcap else "WARN",
        f"missing pcaps: {len(no_pcap)}" + (f" e.g. {[(c[:8], path_of.get(c)) for c in no_pcap[:3]]}" if no_pcap else ""),
        "-" if not no_pcap else "medium", "inventory.csv path", f"all {len(cap)} captures")
    return path_of, set(no_pcap)


# ---------------------------------------------------------------- A manifest isolation
def section_a(cap, f):
    bad = []
    for (scheme, fold, seed), g in f.groupby(["scheme", "fold", "seed"]):
        held = g.lab == fold if scheme == "LOLO" else (g.label == 1) & (g.tool_group == fold)
        expect = cap.lab == fold if scheme == "LOLO" else (cap.label == 1) & (cap.tool_group == fold)
        if held.sum() == 0 or set(g[held].capture_id) != set(cap[expect].capture_id):
            bad.append(f"{scheme}/{fold}/s{seed}: held-out set is empty or differs from provenance "
                       f"({int(held.sum())} in manifest vs {int(expect.sum())} expected)")
        if not (g[held].role == "test").all():
            bad.append(f"{scheme}/{fold}/s{seed}: held-out capture not test")
        nh_test = g[~held & (g.role == "test")]
        if len(nh_test) and not (nh_test.tool == "normal:top_1_million_domains").all():
            bad.append(f"{scheme}/{fold}/s{seed}: non-held capture other than top-1M marked test")
        tr = g[g.role.isin(["train", "val", "train+val", "by_host"])]
        if scheme == "LOLO" and (tr.lab == fold).any():
            bad.append(f"{scheme}/{fold}/s{seed}: held-out lab in train/val")
        if scheme == "LOTO" and ((tr.label == 1) & (tr.tool_group == fold)).any():
            bad.append(f"{scheme}/{fold}/s{seed}: held-out tool in train/val")
        if g.capture_id.duplicated().any():
            bad.append(f"{scheme}/{fold}/s{seed}: capture listed twice")
    rec("A", "held-out labs/tools/captures never in train or val (all folds, all seeds)",
        "FAIL" if bad else "PASS", "; ".join(bad[:5]) or f"{f.groupby(['scheme','fold','seed']).ngroups} fold-seeds checked",
        "critical" if bad else "-", where("splits.py", r'role, rule = "test", "whole"'),
        f"all {f.groupby(['scheme', 'fold', 'seed']).ngroups} fold x seed manifests, every capture")
    # provenance: one tool_group / lab per tool, both dnsexfiltrator variants together
    per_tool = cap.groupby("tool").agg(groups=("tool_group", "nunique"), labs=("lab", "nunique"))
    mixed = per_tool[(per_tool.groups > 1) | (per_tool.labs > 1)]
    variants = cap[cap.tool.str.startswith("dnsexfiltrator")].tool_group.unique()
    ok = mixed.empty and len(variants) == 1
    rec("A", "provenance consistent (each tool one group + one lab; dnsexfiltrator variants share a group)",
        "PASS" if ok else "FAIL", f"tools={len(per_tool)}, dnsexfiltrator groups={list(variants)}",
        "-" if ok else "high", "data/provenance_groups.csv", f"all {len(per_tool)} tools")
    hosts = defaultdict(set)
    hc = pd.read_csv(os.path.join(fl.SPL, "host_counts.csv"), dtype={"src": str})
    for r in hc.merge(cap[["capture_id", "tool_group", "label"]], on="capture_id").query("label == 1").itertuples():
        hosts[(r.lab, r.src)].add(r.tool_group)
    shared = {k: v for k, v in hosts.items() if len(v) > 1}
    rec("A", "no attack source host shared by two tool groups within a lab", "FAIL" if shared else "PASS",
        str(list(shared.items())[:3]) if shared else f"{len(hosts)} attack (lab, host) keys", "high" if shared else "-",
        where("splits.py", r"shared = ah.groupby"), "every attack capture's source hosts")


# ---------------------------------------------------------------- B duplicates
def content_fp(cid):
    d = pd.read_csv(os.path.join(fl.FEAT, cid + ".csv.gz"), usecols=["ts", "src", "qname"], dtype=str,
                    keep_default_na=False)
    names = hashlib.sha256("\n".join(sorted(d.qname)).encode()).hexdigest()[:16]
    return d, names


def section_b(cap, inv, f):
    used = set(cap.capture_id)
    # Correct rule: every used md5 appears ONCE among the captures, and in the inventory every md5 group has
    # exactly one unmarked file; all extra byte-identical copies must be marked duplicate_of (= excluded).
    cap_dup = int(cap.capture_id.duplicated().sum())
    g = inv[inv.md5.isin(used)].assign(marked=lambda d: d.duplicate_of.fillna("").astype(str) != "")
    per = g.groupby("md5").marked.agg(files="size", kept=lambda m: int((~m).sum()))
    bad = per[per.kept != 1]
    excluded = g[g.marked]
    ok = cap_dup == 0 and bad.empty
    rec("B", "byte-identical pcaps: each capture used once; every extra identical copy marked duplicate_of (excluded)",
        "PASS" if ok else "FAIL",
        f"captures listed twice: {cap_dup}; md5 groups without exactly one kept file: {len(bad)}; "
        f"identical copies correctly excluded: {len(excluded)} ("
        + ", ".join(excluded.rel_path.astype(str).tolist()[:3]) + ")", "-" if ok else "critical",
        "inventory.csv duplicate_of", coverage=f"all {len(used)} captures, all {len(g)} inventory rows for them")
    small = cap[cap.lab != "lab_singh"]
    fps, rows = {}, {}
    for r in small.itertuples():
        d, fp = content_fp(r.capture_id)
        fps[r.capture_id] = fp
        rows[r.capture_id] = set(zip(d.ts, d.src, d.qname))
    by_fp = defaultdict(list)
    for c, fp in fps.items():
        by_fp[fp].append(c)
    renamed = [v for v in by_fp.values() if len(v) > 1]
    rec("B", "content duplicates: two captures with the same multiset of query names (renamed copies)",
        "WARN" if renamed else "PASS", str(renamed[:3]) if renamed else f"{len(fps)} attack/top-1M captures compared",
        "high" if renamed else "-", coverage=f"all {len(fps)} attack + top-1M captures")
    # identical observations (ts, src, qname) shared by two captures, and whether any pair crosses train/test
    owners = defaultdict(set)                     # EVERY capture that contains each observation
    for c, s_ in rows.items():
        for obs in s_:
            owners[obs].add(c)
    cross = defaultdict(int)
    for obs, cs in owners.items():
        if len(cs) > 1:
            cs = sorted(cs)
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    cross[(cs[i], cs[j])] += 1
    crossing = 0
    for (a, b), n in cross.items():
        ra = f[(f.capture_id == a)][["scheme", "fold", "seed", "role"]]
        rb = f[(f.capture_id == b)][["scheme", "fold", "seed", "role"]]
        m = ra.merge(rb, on=["scheme", "fold", "seed"])
        bad = m[((m.role_x == "test") & (m.role_y != "test")) | ((m.role_y == "test") & (m.role_x != "test"))]
        crossing += int(len(bad) > 0) * n
    rec("B", "identical observations (ts, src, qname) in two different captures",
        "FAIL" if crossing else ("WARN" if cross else "PASS"),
        f"{sum(cross.values())} shared observation-pairs in {len(cross)} capture pairs (all owners per observation); "
        f"crossing train/test in any fold/seed: {crossing}",
        "critical" if crossing else "-", coverage=f"all {len(rows)} attack + top-1M captures, all folds x seeds; "
        "campus not included here (host split keeps every host in one partition)")
    camp = inv[inv.md5.isin(cap[cap.lab == "lab_singh"].capture_id)].sort_values("first_ts")
    starts, ends = camp.first_ts.to_numpy(float), camp.last_ts.to_numpy(float)
    ov = 0
    for i in range(len(starts)):                  # every later file that starts before this one ends (nested too)
        k = i + 1
        while k < len(starts) and starts[k] < ends[i]:
            ov += 1
            k += 1
    rec("B", "campus hourly files overlapping in time (same packet could sit in two files)",
        "WARN" if ov else "PASS",
        f"{ov} overlapping file pairs (all pairs, nested included) of {len(camp)} files; "
        "host split keeps a host in ONE partition anyway",
        "low" if ov else "-", "inventory.csv first_ts/last_ts", f"all {len(camp)} campus files")


# ---------------------------------------------------------------- C top-1M overlap
def section_c(cap):
    top = list(cap[cap.tool == "normal:top_1_million_domains"].capture_id)
    doms = {c: pd.read_csv(os.path.join(fl.FEAT, c + ".csv.gz"), usecols=["src", "reg_domain"], dtype=str,
                           keep_default_na=False).drop_duplicates() for c in top}
    seeds = sorted(int(x) for x in fl.folds().seed.unique())
    lines = []
    for seed in seeds:
        sp = pd.read_csv(os.path.join(fl.SPL, f"top1m_seed{seed}.csv"))
        part = dict(zip(sp.capture_id, sp.partition))
        by = {p: pd.concat([doms[c] for c in top if part[c] == p]) for p in ("train", "test")}
        tr, te = set(by["train"].reg_domain), set(by["test"].reg_domain)
        shared = tr & te
        pairs = len(set(zip(by["train"].src, by["train"].reg_domain)) & set(zip(by["test"].src, by["test"].reg_domain)))
        lines.append((seed, len(shared), pairs, len(te), sorted(shared)[:3]))
    worst = max(lines, key=lambda x: x[1])
    rec("C", "top-1M: registered domains in both train and test files", "WARN" if worst[1] else "PASS",
        "; ".join(f"seed {a}: {b:,} shared domains / {c:,} (src, domain) pairs of {d:,} test domains"
                  for a, b, c, d, _ in lines) + f"; examples: {worst[4]}",
        "medium" if worst[1] else "-", "splits.py top_cross", f"all {len(seeds)} seeds, all {len(top)} top-1M files")
    rec("C", "clean subset definition", "INFO",
        "intended: drop every top-1M TEST row whose registered domain occurs ANYWHERE in top-1M training (any source "
        "host). Verified on the rows actually selected in the executed fold of section F", "-",
        where("train_eval.py", r"def top1m_masks"), "definition; execution check in section F")


# ---------------------------------------------------------------- D causality
def extract_with(fx, path, T, only_upto):
    """Run the real extractor on the ORIGINAL file (no re-written pcap: timestamps keep their exact values).
    only_upto=False: all packets, counting how many have ts <= T. only_upto=True: feed only packets with ts <= T.
    Returns (df, packets_with_ts_le_T_seen_or_fed)."""
    orig = fx.read_packets
    n = {"le": 0}

    def wrapped(p):
        for item in orig(p):
            if item[0] <= T:
                n["le"] += 1
            elif only_upto:
                continue
            yield item
        wrapped.skipped = getattr(orig, "skipped", {})
    fx.read_packets = wrapped
    try:
        df = fx.extract_pcap(path)
    finally:
        fx.read_packets = orig
    return df, n["le"]


def section_d(cap, inv, path_of, no_pcap):
    import features as fx
    from repair_features import safe_escape
    names = fl.FEATURES_26
    non_campus = list(cap[cap.lab != "lab_singh"].capture_id)
    if QUICK:
        pick = [g.capture_id.iloc[0] for _, g in cap[cap.label == 1].groupby("tool_group")] + \
               list(cap[cap.tool == "normal:top_1_million_domains"].capture_id.iloc[:2])
        cov = "QUICK: one capture per attack tool group + 2 top-1M files (representative)"
    else:
        camp = inv[inv.md5.isin(cap[cap.lab == "lab_singh"].capture_id)].sort_values("size_mb")
        pick = non_campus + [camp.md5.iloc[0]]
        cov = (f"ALL {len(non_campus)} attack + top-1M captures (exhaustive) + 1 campus file (smallest; "
               f"representative of {len(camp)})")
    untested = [c for c in pick if c in no_pcap]
    pick = [c for c in pick if c not in no_pcap]
    trunc_bad, stored_bad, fresh_bad, pkt_bad, checked = [], [], [], [], 0
    for cid in pick:
        p = path_of[cid]
        stored_ts = fl.parse_ts(pd.read_csv(os.path.join(fl.FEAT, cid + ".csv.gz"), usecols=["ts"], dtype=str).ts)
        T = float(np.median(stored_ts))                # cut-off chosen before extraction (from the stored file)
        full, n_expect = extract_with(fx, p, T, only_upto=False)
        part, n_used = extract_with(fx, p, T, only_upto=True)
        if n_used != n_expect:
            pkt_bad.append(f"{cid[:8]} ({n_used} vs {n_expect} packets)")
        a = full[full.ts <= T].reset_index(drop=True)
        b = part.reset_index(drop=True)
        same = len(a) == len(b) and (a[["ts", "src", "qname"]].values == b[["ts", "src", "qname"]].values).all() \
            and np.array_equal(a[names].to_numpy(float), b[names].to_numpy(float), equal_nan=True)
        if not same:
            trunc_bad.append(f"{cid[:8]} ({len(a)} vs {len(b)} rows)")
        st = pd.read_csv(os.path.join(fl.FEAT, cid + ".csv.gz"), usecols=["ts", "src", "qname"] + names,
                         dtype={"ts": str, "src": str, "qname": str}, keep_default_na=False,
                         na_values={n: [""] for n in names}, low_memory=False)
        ok = len(st) == len(full)
        if ok:
            fresh_q = full.qname.astype(str).values
            ok = bool(np.array_equal(fl.parse_ts(st.ts), full.ts.to_numpy(float))
                      and (st.src.values == full.src.astype(str).values).all()
                      and ((st.qname.values == fresh_q)
                           | (st.qname.values == np.array([safe_escape(q) for q in fresh_q]))).all()
                      and np.allclose(st[names].to_numpy(float), full[names].to_numpy(float), rtol=1e-9, atol=1e-12,
                                      equal_nan=True))
        if not ok:
            stored_bad.append(cid[:8])
        first = ~full.duplicated(["src", "reg_domain"])
        if not ((full.loc[first, "win_queries"] == 1) & (full.loc[first, "hist_unique_ratio"] == 1)).all():
            fresh_bad.append(cid[:8])
        checked += 1
        print(f"   causality checked [{checked}/{len(pick)}] {cid[:8]}: rows {len(full):,}, identical={same}", flush=True)
    cov_txt = f"{cov}; tested {checked}" + (f"; NOT tested (pcap missing): {[c[:8] for c in untested]}" if untested else "")
    rec("D", "future packets cannot change earlier features (packets <= median ts vs all packets, same reader, "
        "exact timestamps)", "FAIL" if trunc_bad or pkt_bad else "PASS",
        "row mismatches: " + (", ".join(trunc_bad[:5]) or "none") + " | packet-count mismatches: "
        + (", ".join(pkt_bad[:5]) or "none"),
        "critical" if trunc_bad or pkt_bad else "-", where("features.py", r"def behaviour"), cov_txt)
    rec("D", "stored feature files == current extractor (row order, ts, src, qname and all 26 features)",
        "FAIL" if stored_bad else "PASS", "mismatch: " + (", ".join(stored_bad[:5]) or "none")
        + " (qname compared raw or with the documented control-character escaping)",
        "high" if stored_bad else "-", where("features.py", r"def extract_pcap"), cov_txt)
    rec("D", "state starts fresh per (src, domain) and per capture file", "FAIL" if fresh_bad else "PASS",
        "first query of every key has win_queries == 1 and hist_unique_ratio == 1; bad: " + (", ".join(fresh_bad) or "none"),
        "high" if fresh_bad else "-", where("features.py", r"st = states\[key\] = KeyState"), cov_txt)
    cutoff_check()
    rec("D", "known limitation: campus state resets at each hourly file boundary", "INFO",
        "features are causal but restart every file; affects realism of the first minute per file, not leakage", "low",
        where("features.py", r"resets per capture file"))


def cutoff_check():
    """Executed now: route every training-side attack capture of every fold and seed with fold_loader.route()
    (the function training uses) and check counts and the strict time boundary against the manifest."""
    f = fl.folds()
    tc = f[f.rule == "time_cutoff"]
    bad, n_rows = [], 0
    for cid, g in tc.groupby("capture_id"):
        df = pd.read_csv(os.path.join(fl.FEAT, cid + ".csv.gz"), usecols=["src", "ts"], dtype=str, keep_default_na=False)
        ts = fl.parse_ts(df.ts)
        for row in g.itertuples():
            parts = fl.route(row, df)
            tr, va = ts[parts == "train"], ts[parts == "val"]
            cut = float(row.cutoff_ts)
            if not (len(tr) == row.n_train and len(va) == row.n_val and len(tr) + len(va) == len(ts)
                    and len(tr) and len(va) and tr.max() < cut <= va.min()):
                bad.append(f"{row.scheme}/{row.fold}/s{row.seed} {cid[:8]}")
            n_rows += 1
    rec("D", "attack train/val temporal cutoff respected (executed with fold_loader.route)", "FAIL" if bad else "PASS",
        f"bad: {bad[:5]}" if bad else f"{n_rows} (capture, fold, seed) routings: counts == manifest and "
        "train max ts < cutoff <= val min ts", "critical" if bad else "-", where("fold_loader.py", r"def route"),
        f"all {tc.capture_id.nunique()} training-side attack captures x every fold and seed")


# ---------------------------------------------------------------- E target / feature leakage
def section_e():
    leak = sorted(set(fl.FEATURES_26) & FORBIDDEN)
    rec("E", "no label / id / tool / lab / address / name / answer-side column among the 26 model features",
        "FAIL" if leak else "PASS", f"26 features: {', '.join(fl.FEATURES_26)}" if not leak else f"forbidden: {leak}",
        "critical" if leak else "-", where("fold_loader.py", r"FEATURES_26 ="), "the full model feature list")
    src = open(os.path.join(V2, "features.py")).read()
    code = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
    body = code.split('"""', 2)[-1]
    hits = [w for w in ("label", "malicious", "benign", "tool") if re.search(rf"\b{w}\b", body)]
    rec("E", "feature extractor never reads labels or folder names", "FAIL" if hits else "PASS",
        "tokens found: " + ", ".join(hits) if hits else "extract_pcap(path) takes only the pcap; no label/tool token in code",
        "critical" if hits else "-", where("features.py", r"def extract_pcap\(path\)"), "whole features.py source")
    te = open(os.path.join(V2, "train_eval.py")).read()
    ok = "model.fit(X, y, sample_weight=w, feature_name=F)" in te and "X.append(df[F]" in te
    rec("E", "model input is exactly the 26 features (train, val, test, campus cache)", "PASS" if ok else "WARN",
        "train_eval builds X from F = FEATURES_26 only; campus cache stores exactly FEATURES_26 (asserted at load)",
        "-" if ok else "medium", where("train_eval.py", r"model.fit\(X, y"), "train_eval.py source")
    if QUICK:
        rec("E", "shuffled-label control", "INFO", "skipped (--quick)", "-")
        return
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from campus_cache import Campus
    rng = np.random.default_rng(0)
    X, y = [], []
    for row, df in fl.iter_fold("LOTO", "iodine", 0, "train", cols=fl.FEATURES_26, skip_campus=True):
        X.append(df[fl.FEATURES_26].to_numpy(np.float32)); y.append(np.full(len(df), int(row.label)))
    c = Campus(); part = c.partition(0)
    pool = np.flatnonzero(part == 0)
    ci = rng.choice(pool, min(len(pool), 300_000), replace=False)
    X.append(np.asarray(c.X[np.sort(ci)])); y.append(np.zeros(len(ci)))
    X = np.vstack(X); y = np.concatenate(y)
    sub = rng.choice(len(y), min(len(y), 600_000), replace=False)
    Xs, ys = X[sub], y[sub]
    Xt, yt = [], []
    for row, df in fl.iter_fold("LOTO", "iodine", 0, "test", cols=fl.FEATURES_26, skip_campus=True):
        Xt.append(df[fl.FEATURES_26].to_numpy(np.float32)); yt.append(np.full(len(df), int(row.label)))
    pool = np.flatnonzero(part == 2)
    ti = rng.choice(pool, min(len(pool), 300_000), replace=False)
    Xt.append(np.asarray(c.X[np.sort(ti)])); yt.append(np.zeros(len(ti)))
    Xt = np.vstack(Xt); yt = np.concatenate(yt)
    real = LGBMClassifier(n_estimators=150, num_leaves=63, learning_rate=0.05, verbose=-1, random_state=0).fit(Xs, ys)
    shuf = LGBMClassifier(n_estimators=150, num_leaves=63, learning_rate=0.05, verbose=-1, random_state=0).fit(
        Xs, rng.permutation(ys))
    a_real = roc_auc_score(yt, real.predict_proba(Xt)[:, 1])
    a_shuf = roc_auc_score(yt, shuf.predict_proba(Xt)[:, 1])
    ok = abs(a_shuf - 0.5) < 0.05
    rec("E", "shuffled-label control (LOTO/iodine, 600k train sample, held-out iodine + campus test sample)",
        "PASS" if ok else "FAIL", f"test AUC with real labels {a_real:.4f} | with SHUFFLED labels {a_shuf:.4f} (must be ~0.5)",
        "-" if ok else "critical", coverage="one fold executed (LOTO/iodine, seed 0), 600k training sample")


# ---------------------------------------------------------------- F sampling / thresholds
def section_f():
    te = open(os.path.join(V2, "train_eval.py")).read()
    lo = open(os.path.join(V2, "fold_loader.py")).read()
    checks = [
        ("benign undersampling only in the training partition",
         'part == "train" and sample' in lo, where("fold_loader.py", r'part == "train" and sample')),
        ("class weights computed from training labels only",
         "w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))" in te, where("train_eval.py", r"w = np.where")),
        ("hyperparameters fixed in code (no tuning loop over test results)",
         "n_estimators=300, learning_rate=0.05, num_leaves=63" in te and "GridSearch" not in te,
         where("train_eval.py", r"LGBMClassifier\(n_estimators=300")),
        ("no scaler / feature selection fitted on data (tree model on raw features)",
         not re.search(r"StandardScaler|SelectKBest|fit_transform", te), "train_eval.py"),
    ]
    for name, ok, at in checks:
        rec("F", name, "PASS" if ok else "FAIL", "code inspection", "-" if ok else "high", at, "source code")
    from campus_cache import Campus
    c = Campus()
    seeds = sorted(int(x) for x in fl.folds().seed.unique())
    for seed in seeds:
        c.partition(seed)                         # asserts train/val/test row counts == host map query sums
    rec("F", "campus validation/test rows are complete (never sampled): row counts == host map totals (executed)",
        "PASS", "Campus.partition() asserted every partition's row count for every seed", "-",
        where("campus_cache.py", r"def partition"), f"all {len(seeds)} seeds")
    threshold_trace()
    rec("F", "human model selection after seeing test results", "INFO",
        "cannot be checked by code: protocol = every run is kept (run_id), the config is fixed before the run, "
        "and any later change is reported as a new run, never as a replacement", "medium")


def threshold_trace(scheme="LOTO", fold="dnspot", seed=0):
    """Run one real fold end to end with data loads, model, campus predictions, threshold call and FPR blocks
    instrumented. Checks: (1) call order: thresholds before any test load/prediction; (2) the campus rows
    predicted for the threshold are EXACTLY the validation indices; (3) the threshold inputs are IDENTICAL to
    the model's scores on validation benign rows (top-1M and campus); (4) the top-1M clean subset actually used
    contains no domain from top-1M training and drops every row whose domain is in training."""
    if QUICK:
        rec("F", "threshold execution trace", "INFO", "skipped (--quick)", "-")
        return
    argv = sys.argv
    sys.argv = ["train_eval.py", str(seed)]
    try:
        import train_eval as te
    finally:
        sys.argv = argv
    from campus_cache import Campus
    log, keep = [], {}
    o_nc, o_thr, o_pred, o_fpr, o_lgbm = te.non_campus, te.thresholds, te.predict_rows, te.fpr_block, te.LGBMClassifier
    o_masks = te.top1m_masks

    def masks(*a, **k):
        top_m, clean_m = o_masks(*a, **k)
        keep["masks"] = (np.array(top_m, copy=True), np.array(clean_m, copy=True))   # row identities used
        return top_m, clean_m

    class Rec(o_lgbm):
        def fit(self, *a, **k):
            keep["model"] = self
            return super().fit(*a, **k)

    def nc(sch, fo, part, with_domain=False):
        r = o_nc(sch, fo, part, with_domain)
        log.append(("load", part))
        keep[part] = r
        return r

    def thr(val_scores):
        log.append(("thresholds",))
        keep["thr_in"] = {k: np.array(v, copy=True) for k, v in val_scores.items()}
        return o_thr(val_scores)

    def pred(model, X, idx=None):
        out = o_pred(model, X, idx)
        log.append(("predict_campus",))
        keep.setdefault("preds", []).append((np.array(idx, copy=True), out))
        return out

    def fpr(scores, thr_, hosts=None):
        keep.setdefault("fpr_in", []).append(np.array(scores, copy=True))   # the exact scores used, in order
        return o_fpr(scores, thr_, hosts)
    te.non_campus, te.thresholds, te.predict_rows, te.fpr_block, te.LGBMClassifier = nc, thr, pred, fpr, Rec
    te.top1m_masks = masks
    try:
        c = Campus()
        part = c.partition(seed)
        te.SEED = seed
        te.run_fold(scheme, fold, c, part, fl.params())
    finally:
        te.non_campus, te.thresholds, te.predict_rows, te.fpr_block, te.LGBMClassifier = o_nc, o_thr, o_pred, o_fpr, o_lgbm
        te.top1m_masks = o_masks
    steps = [":".join(e) for e in log]
    ti = steps.index("thresholds")
    order_ok = "load:test" not in steps[:ti] and steps[:ti].count("load:val") == 1
    val_idx = np.flatnonzero(part == 1)
    before = [p for p in keep["preds"][:sum(1 for x in steps[:ti] if x == "predict_campus")]]
    idx_ok = len(before) == 1 and np.array_equal(before[0][0], val_idx)
    Xv, yv = keep["val"][0], keep["val"][1]
    exp_top = keep["model"].predict_proba(Xv)[:, 1][yv == 0] if len(Xv) else np.zeros(0)
    ti_in = keep["thr_in"]
    input_ok = (np.array_equal(ti_in.get("top1m", np.zeros(0)), exp_top)
                and idx_ok and np.array_equal(ti_in.get("campus", np.zeros(0)), before[0][1]))
    rec("F", "thresholds use exactly the validation benign scores and run before any test data (executed)",
        "PASS" if order_ok and idx_ok and input_ok else "FAIL",
        f"call order: {' -> '.join(steps)} | campus rows predicted for the threshold == validation indices "
        f"({len(val_idx):,}): {idx_ok} | threshold inputs identical to the model's validation-benign scores "
        f"(top1m {len(exp_top):,}, campus {len(ti_in.get('campus', [])):,}): {input_ok}",
        "-" if order_ok and idx_ok and input_ok else "critical", where("train_eval.py", r"thr, basis = thresholds"),
        f"one fold executed end to end ({scheme}/{fold}, seed {seed}); every fold runs this same function")
    # clean subset actually used: the 3 fpr blocks are campus, top1m all, top1m clean. Rebuild the expected rows
    # independently (test rows + recorded model) and require the EXACT score sequence train_eval used.
    _, ytr, labtr, _, dtr = keep["train"]
    Xt, yt, labt, _, dt = keep["test"]
    train_dom = set(dtr[(ytr == 0) & (labtr == "lab_gao")])
    top = (yt == 0) & (labt == "lab_gao")
    clean = top & ~np.array([d in train_dom for d in dt], dtype=bool)   # independent set lookup
    st_exp = keep["model"].predict_proba(Xt)[:, 1] if len(Xt) else np.zeros(0)
    used = keep.get("fpr_in", [])
    got_top, got_clean = keep.get("masks", (None, None))
    ids_ok = (got_top is not None and np.array_equal(got_top, top) and np.array_equal(got_clean, clean))  # same rows
    rows_ok = (ids_ok and len(used) >= 3 and np.array_equal(used[1], st_exp[got_top])
               and np.array_equal(used[2], st_exp[got_clean]))   # and exactly those rows' scores, in order
    leak = set(dt[clean]) & train_dom
    dropped_ok = set(dt[top & ~clean]) <= train_dom
    ok = rows_ok and not leak and dropped_ok
    rec("C", "top-1M clean subset actually used is domain-disjoint from top-1M training (executed)",
        "PASS" if ok else "FAIL",
        f"top-1M test rows {int(top.sum()):,}, clean {int(clean.sum()):,}; row identities selected by train_eval "
        f"(positions in the test array) == independently rebuilt all/clean subsets: {ids_ok}; scores passed to the "
        f"FPR blocks == exactly those rows' scores in order: {rows_ok}; clean domains also in "
        f"training: {len(leak)}; every dropped row's domain is in training: {dropped_ok}", "-" if ok else "high",
        where("train_eval.py", r"def top1m_masks"), f"one fold executed ({scheme}/{fold}, seed {seed})")


# ---------------------------------------------------------------- G cache / reproducibility
def section_g(cap):
    sys.path.insert(0, V2)
    import splits
    from campus_cache import Campus
    fp_now = splits.fingerprint(cap)
    fp_saved = open(os.path.join(fl.SPL, "cache_fingerprint.txt")).read().strip()
    rec("G", "split caches built from the current feature files", "PASS" if fp_now == fp_saved else "FAIL",
        f"fingerprint now {fp_now[:12]} vs saved {fp_saved[:12]}", "-" if fp_now == fp_saved else "high",
        where("splits.py", r"def fingerprint"), "all feature files + provenance")
    try:
        Campus()
        rec("G", "campus cache current and feature list identical", "PASS", "Campus() load asserts both", "-",
            where("campus_cache.py", r"campus cache is stale"), "whole cache")
    except AssertionError as e:
        rec("G", "campus cache current", "FAIL", str(e), "high")
    import campus_cache
    meta = json.load(open(os.path.join(campus_cache.DIR, "meta.json")))
    ident = {"data_fingerprint_now": fp_now, "cache_fingerprint": meta["fingerprint"],
             "code": sha_files("campus_cache.py", "fold_loader.py", "splits.py"),
             "folds": sha_files(os.path.join(fl.SPL, "folds.csv")), "fold": "LOLO/lab_chen", "seed": 0}
    cov = "LOLO/lab_chen seed 0 (one fold-seed; not exhaustive)"
    if fp_now != fp_saved or meta["fingerprint"] != fp_now:
        rec("G", "campus cache == verified loader", "FAIL",
            "the cache was not built from the current feature files (fingerprints differ): no stamp can be accepted",
            "high", where("campus_cache.py", r"def check"), cov)
    elif CACHE_CHECK:
        print("   running campus cache == loader comparison (30-45 min) ...", flush=True)
        try:
            campus_cache.check("LOLO", "lab_chen", 0)
            json.dump({**ident, "result": "identical", "when": STAMP},
                      open(os.path.join(AUD, f"cache_check_stamp_{STAMP}.json"), "x"), indent=2)
            rec("G", "campus cache == verified loader (values, order, partitions)", "PASS",
                "executed now: train / val / test rows identical in value and order", "-",
                where("campus_cache.py", r"def check"), cov)
        except AssertionError as e:
            rec("G", "campus cache == verified loader", "FAIL", str(e), "critical", where("campus_cache.py", r"def check"), cov)
    else:
        import glob
        stamps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(AUD, "cache_check_stamp_*.json")))]
        match = [x for x in stamps if all(x.get(k) == v for k, v in ident.items()) and x.get("result") == "identical"]
        st = match[-1] if match else None
        if st:
            rec("G", "campus cache == verified loader (values, order, partitions)", "PASS",
                f"stamped result from {st['when']} matches the CURRENT cache, code and fold fingerprints", "-",
                where("campus_cache.py", r"def check"), cov)
        else:
            rec("G", "campus cache == verified loader", "WARN",
                "no stamped check for the current code + data (an earlier run passed, but that is historical "
                "evidence only): run 'python leakage_audit.py --cache-check'", "high",
                where("campus_cache.py", r"def check"), cov)
    te = open(os.path.join(V2, "train_eval.py")).read()
    ok = 'old.get("run_id") == rid' in te and ".stale_" in te
    rec("G", "results reused only from an identical run (code + data + split fingerprint)", "PASS" if ok else "FAIL",
        "run_id = sha256(data fingerprint + train_eval/fold_loader/campus_cache/splits code + folds.csv)",
        "-" if ok else "high", where("train_eval.py", r"def run_id"), "code check of the reuse rule")


def main():
    t0 = time.time()
    os.makedirs(AUD, exist_ok=True)
    cap = pd.read_csv(os.path.join(fl.DATA, "capture_provenance.csv"))
    inv = pd.read_csv(os.path.join(fl.DATA, "inventory.csv"))
    f = fl.folds().merge(cap[["capture_id", "tool"]], on="capture_id", how="left")
    print("===== section 0 =====", flush=True)
    path_of, no_pcap = section_0(cap, inv)
    for name, fn, args in [("A", section_a, (cap, f)), ("B", section_b, (cap, inv, f)), ("C", section_c, (cap,)),
                           ("D", section_d, (cap, inv, path_of, no_pcap)), ("E", section_e, ()), ("F", section_f, ()),
                           ("G", section_g, (cap,))]:
        print(f"\n===== section {name} =====", flush=True)
        try:
            fn(*args)
        except Exception as e:                     # could not run != leakage found: ERROR, audit INCOMPLETE
            rec(name, "section could not run", "ERROR", f"{type(e).__name__}: {e}", "high")
    df = pd.DataFrame(RESULTS)
    base = os.path.join(AUD, f"leakage_audit_{STAMP}")
    json.dump({"mode": {"quick": QUICK, "cache_check": CACHE_CHECK}, "results": RESULTS}, open(base + ".json", "x"),
              indent=2)
    with open(base + ".md", "x") as fh:                 # "x" = create only: an earlier report is never overwritten
        fh.write(f"Leakage audit {STAMP} (quick={QUICK}, cache_check={CACHE_CHECK})\n\n"
                 "| sec | check | status | severity | evidence | coverage | where |\n|---|---|---|---|---|---|---|\n")
        for r in RESULTS:
            fh.write(f"| {r['section']} | {r['check']} | {r['status']} | {r['severity']} | "
                     f"{str(r['evidence']).replace('|', '/')} | {r['coverage']} | {r['where']} |\n")
    print(f"\nSUMMARY ({round(time.time() - t0)} s): " + ", ".join(f"{k} {v}" for k, v in df.status.value_counts().items()))
    if (df.status == "ERROR").any():
        print("AUDIT INCOMPLETE: at least one check could not run (ERROR); fix that before reading the rest")
    for r in RESULTS:
        if r["status"] in ("FAIL", "WARN", "ERROR"):
            print(f"  {r['status']} [{r['section']}] {r['check']}: {r['evidence']}")
    print(f"report: {base}.md")
    code = 2 if (df.status == "ERROR").any() else (1 if (df.status == "FAIL").any() else 0)
    print(f"exit code {code} (0 = no FAIL/ERROR, 1 = at least one FAIL, 2 = at least one ERROR / audit incomplete)")
    return code


if __name__ == "__main__":
    sys.exit(main())
