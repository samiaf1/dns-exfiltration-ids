#!/usr/bin/env python3
"""Build leakage-safe evaluation folds (manifests only; feature files are never copied or changed).
LOLO: one lab held out (test, whole). LOTO: one tool_group held out (test, whole).
Campus benign split by HOST 70/10/20 per seed (resolver + upstream excluded as source).
Top-1M split by CAPTURE 70/10/20 per seed. Training-side attack captures: ts < cutoff_ts -> train,
ts >= cutoff_ts -> val (cutoff = 80th percentile of that capture's timestamps; saved per capture).
Training benign sampled later with the per-host cap chosen here (~2M campus). Test never sampled."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold_loader import parse_ts  # noqa: E402  (one shared timestamp parser)

V2 = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(V2, "data")
FEAT = os.path.join(DATA, "features")
OUT = os.path.join(DATA, "splits")
SEEDS = [0, 1, 2, 3, 4]
CAMPUS_TRAIN_TARGET = 2_000_000
FRAC = (0.70, 0.10, 0.20)


def fingerprint(cap):
    """Identity of every input the caches depend on: feature files (size + mtime) and provenance."""
    import hashlib
    h = hashlib.sha256()
    for c in sorted(cap.capture_id):
        st = os.stat(os.path.join(FEAT, c + ".csv.gz"))
        h.update(f"{c}:{st.st_size}:{st.st_mtime_ns};".encode())
    h.update(open(os.path.join(DATA, "capture_provenance.csv"), "rb").read())
    return h.hexdigest()


def invalidate_stale_caches(cap):
    """Delete caches unless the saved fingerprint matches the current inputs. Returns the fingerprint,
    which main() writes only AFTER all caches were rebuilt successfully."""
    fp_path = os.path.join(OUT, "cache_fingerprint.txt")
    now = fingerprint(cap)
    old = open(fp_path).read().strip() if os.path.exists(fp_path) else None
    if old != now:
        if os.path.exists(fp_path):
            os.remove(fp_path)
        for name in ("host_counts.csv", "attack_pairs.csv", "attack_cutoffs.csv"):
            p = os.path.join(OUT, name)
            if os.path.exists(p):
                os.remove(p)
                print(f"  cache {name} removed: inputs changed or no fingerprint")
    return now


def save_atomic(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def feat(md5, cols):
    return pd.read_csv(os.path.join(FEAT, md5 + ".csv.gz"), usecols=cols, dtype=str, keep_default_na=False)


def host_counts(cap):
    path = os.path.join(OUT, "host_counts.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"src": str})
    rows = []
    for k, r in enumerate(cap.itertuples(), 1):
        vc = feat(r.capture_id, ["src"]).src.value_counts()
        rows += [{"capture_id": r.capture_id, "lab": r.lab, "src": s, "queries": int(n)} for s, n in vc.items()]
        print(f"  host scan [{k}/{len(cap)}] {r.capture_id[:8]} hosts={len(vc)}", flush=True)
    hc = pd.DataFrame(rows)
    save_atomic(hc, path)
    return hc


def attack_pairs(cap):
    path = os.path.join(OUT, "attack_pairs.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    small = cap[(cap.label == 1) | (cap.tool == "normal:top_1_million_domains")]
    parts = []
    for r in small.itertuples():
        d = feat(r.capture_id, ["src", "reg_domain"]).drop_duplicates()
        d.insert(0, "capture_id", r.capture_id)
        parts.append(d)
    ap = pd.concat(parts, ignore_index=True)
    save_atomic(ap, path)
    return ap


def attack_cutoffs(cap):
    """Per attack capture: real ts cutoff. ts < cutoff -> train, ts >= cutoff -> val (training-side tools only)."""
    path = os.path.join(OUT, "attack_cutoffs.csv")
    if os.path.exists(path):
        ac = pd.read_csv(path, dtype={"cutoff_ts": str})
        if "parser" in ac and (ac.parser == "float_v2").all():
            return ac
        print("  cache attack_cutoffs.csv rebuilt: made with the old timestamp parser")
    rows = []
    for r in cap[cap.label == 1].itertuples():
        try:
            ts = pd.Series(parse_ts(feat(r.capture_id, ["ts"]).ts))
        except ValueError as e:
            raise AssertionError(f"{r.capture_id}: non-numeric timestamp ({e})")
        assert np.isfinite(ts).all(), f"{r.capture_id}: non-finite timestamps"
        cutoff = float(np.sort(ts.values)[int(len(ts) * 0.8)])
        n_train = int((ts < cutoff).sum())
        rows.append({"capture_id": r.capture_id, "n": len(ts), "cutoff_ts": repr(cutoff), "parser": "float_v2",
                     "n_train": n_train, "n_val": len(ts) - n_train,
                     "val_frac": round((len(ts) - n_train) / len(ts), 4),
                     "ts_in_order": bool(ts.is_monotonic_increasing)})
    ac = pd.DataFrame(rows)
    save_atomic(ac, path)
    return ac


def check_attack_cutoffs(ac):
    bad = ac[(ac.n_train <= 0) | (ac.n_val <= 0) | (ac.n_train + ac.n_val != ac.n)]
    assert bad.empty, f"attack train/val boundary invalid (empty side or count mismatch):\n{bad}"


def check_campus(hc_campus, hosts, infra_ips):
    """Every campus endpoint source is covered by exactly one partition; infrastructure never assigned.
    (src, reg_domain) pairs then cannot cross partitions, because every pair contains its src."""
    srcs = set(hc_campus.src) - infra_ips
    missing = srcs - set(hosts)
    assert not missing, f"campus hosts with no partition: {sorted(missing)[:5]}"
    assert set(hosts.values()) <= {"train", "val", "test"}, "unknown campus partition"
    assert not (infra_ips & set(hosts)), "resolver/upstream got a partition"
    extra = set(hosts) - srcs
    assert not extra, f"partition for hosts not in campus data: {sorted(extra)[:5]}"


def three_way(items, seed):
    items = sorted(items)
    rng = np.random.default_rng(seed)
    rng.shuffle(items)
    n = len(items)
    a, b = int(round(n * FRAC[0])), int(round(n * (FRAC[0] + FRAC[1])))
    return {x: ("train" if i < a else "val" if i < b else "test") for i, x in enumerate(items)}


def cap_for_target(counts, target):
    counts = np.sort(np.asarray(counts))
    if counts.sum() <= target:
        return int(counts.max()), int(counts.sum())
    lo, hi = 1, int(counts.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(counts, mid).sum() <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo, int(np.minimum(counts, lo).sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    cap = pd.read_csv(os.path.join(DATA, "capture_provenance.csv"))
    infra = pd.read_csv(os.path.join(DATA, "campus_hosts.csv"), dtype=str)
    infra_ips = set(infra.ip)
    infra_labs = set(infra.lab)
    print(f"{len(cap)} captures; infrastructure excluded as source: {sorted(infra_ips)}")

    fp_now = invalidate_stale_caches(cap)
    hc = host_counts(cap)
    ap = attack_pairs(cap)
    ac = attack_cutoffs(cap)
    check_attack_cutoffs(ac)
    open(os.path.join(OUT, "cache_fingerprint.txt"), "w").write(fp_now)   # only after all caches exist
    print(f"attack captures: {len(ac)}, timestamps already in order: {int(ac.ts_in_order.sum())}/{len(ac)} "
          f"(cutoff uses sorted ts values, so order is not required)")
    print(f"attack validation share per capture (target 0.20, ties at the cutoff move rows to val): "
          f"min {ac.val_frac.min():.3f}  max {ac.val_frac.max():.3f}")
    campus = cap[cap.lab == "lab_singh"].capture_id
    top1m = cap[cap.tool == "normal:top_1_million_domains"].capture_id
    attacks = cap[cap.label == 1]

    ch = hc[hc.capture_id.isin(campus) & ~hc.src.isin(infra_ips)].groupby("src").queries.sum()
    print(f"campus endpoint hosts: {len(ch):,}  queries: {ch.sum():,}  "
          f"(resolver/upstream rows excluded: {hc[hc.capture_id.isin(campus) & hc.src.isin(infra_ips)].queries.sum():,})")
    print("largest campus hosts (check none is another resolver):")
    print(ch.sort_values(ascending=False).head(8).to_string())

    # attack hosts must not be shared across tool groups / labs (else captures must be grouped)
    ah = hc[hc.capture_id.isin(attacks.capture_id)].merge(cap[["capture_id", "tool_group"]], on="capture_id")
    shared = ah.groupby(["lab", "src"]).tool_group.nunique()
    shared = shared[shared > 1]
    assert shared.empty, f"attack source host shared by several tool groups -> group them first: {shared.to_dict()}"

    folds, params = [], []
    for seed in SEEDS:
        hosts = three_way(ch.index.tolist(), seed)
        pd.DataFrame({"src": list(hosts), "partition": list(hosts.values())}) \
          .merge(ch.rename("queries"), left_on="src", right_index=True) \
          .to_csv(os.path.join(OUT, f"campus_hosts_seed{seed}.csv"), index=False)
        check_campus(hc[hc.capture_id.isin(campus)], hosts, infra_ips)
        tsplit = three_way(top1m.tolist(), seed)
        pd.DataFrame({"capture_id": list(tsplit), "partition": list(tsplit.values())}) \
          .to_csv(os.path.join(OUT, f"top1m_seed{seed}.csv"), index=False)
        train_hosts = [h for h, p in hosts.items() if p == "train"]
        campus_cap, campus_n = cap_for_target(ch[train_hosts].values, CAMPUS_TRAIN_TARGET)

        schemes = [("LOLO", lab, cap.lab == lab) for lab in sorted(cap.lab.unique())] + \
                  [("LOTO", tg, (cap.label == 1) & (cap.tool_group == tg))
                   for tg in sorted(attacks.tool_group.unique())]
        for scheme, fold, held in schemes:
            rows = []
            for r, h in zip(cap.itertuples(), held):
                if h:
                    role, rule = "test", "whole"
                elif r.lab == "lab_singh":
                    role, rule = "by_host", f"campus_hosts_seed{seed}"
                elif r.tool == "normal:top_1_million_domains":
                    role, rule = tsplit[r.capture_id], "whole"
                else:
                    role, rule = "train+val", "time_cutoff"
                rows.append({"scheme": scheme, "fold": fold, "seed": seed, "capture_id": r.capture_id,
                             "lab": r.lab, "label": r.label, "tool_group": r.tool_group,
                             "role": role, "rule": rule,
                             "exclude_src": ";".join(sorted(infra_ips)) if r.lab in infra_labs else ""})
            f = pd.DataFrame(rows).merge(ac[["capture_id", "cutoff_ts", "n_train", "n_val"]], on="capture_id", how="left")
            f.loc[f.rule != "time_cutoff", ["cutoff_ts", "n_train", "n_val"]] = np.nan

            # ---------- leakage assertions ----------
            test_caps = set(f[f.role == "test"].capture_id)
            TR = ["train", "val", "train+val"]
            train_caps = set(f[f.role.isin(TR)].capture_id)
            assert not test_caps & train_caps, "capture in both train/val and test"
            # host side: whole-capture test vs whole-capture train (attack + top-1M)
            side = f[f.rule.isin(["whole", "time_cutoff"])]
            src_of = ap.groupby("capture_id").src.apply(set)
            lab_of = dict(zip(cap.capture_id, cap.lab))
            # top-1M is ONE crawler machine split by capture: its host necessarily appears on both sides,
            # so it is exempt from the host check (reported, not asserted); every attack host is asserted.
            is_top = set(top1m)
            tr_key = {(lab_of[c], s) for c in side[side.role.isin(TR)].capture_id if c not in is_top
                      for s in src_of.get(c, set())}
            te_key = {(lab_of[c], s) for c in side[side.role == "test"].capture_id if c not in is_top
                      for s in src_of.get(c, set())}
            assert not tr_key & te_key, f"source host crosses train/test: {sorted(tr_key & te_key)[:5]}"
            pairs = ap.assign(lab=ap.capture_id.map(lab_of), top=ap.capture_id.isin(is_top))
            tr_p = pairs[pairs.capture_id.isin(side[side.role.isin(TR)].capture_id)]
            te_p = pairs[pairs.capture_id.isin(side[side.role == 'test'].capture_id)]
            both = tr_p.merge(te_p, on=["lab", "src", "reg_domain"], suffixes=("_tr", "_te"))
            att_both = both[~both.top_tr | ~both.top_te]
            assert att_both.empty, f"(host, reg_domain) pair crosses train/test: {att_both.head().to_dict('records')}"
            top_cross = len(both[both.top_tr & both.top_te][["lab", "src", "reg_domain"]].drop_duplicates())        # same crawler + same domain in train and test top-1M files
            # campus: a host has exactly one partition by construction; check it anyway
            assert len(hosts) == len(set(hosts)) and not (infra_ips & set(hosts)), "campus host assignment broken"
            # duplicates: inventory duplicates were removed upstream; every capture id appears once per fold
            assert not f.capture_id.duplicated().any(), "duplicate capture in fold"

            # ---------- what this fold can measure ----------
            held_labels = set(cap[held].label)
            if held_labels == {1}:
                valid = "attack recall only (+ separately reported benign controls)"
            elif held_labels == {0}:
                valid = "false-positive rate / alarms per host per day only"
            else:
                valid = "recall, FPR, precision, PR-AUC"
            n_att_train = int(f[f.rule == "time_cutoff"].n_train.sum())
            n_att_val = int(f[f.rule == "time_cutoff"].n_val.sum())
            n_top_train = int(hc[hc.capture_id.isin(f[(f.role == "train") & (f.label == 0)].capture_id)].queries.sum())
            singh_held = fold == "lab_singh"
            n_campus = 0 if singh_held else campus_n
            params.append({"scheme": scheme, "fold": fold, "seed": seed, "test_classes": sorted(held_labels),
                           "top1m_domain_pairs_crossing": top_cross,
                           "valid_metrics": valid, "campus_host_cap": None if singh_held else campus_cap,
                           "campus_train_queries": n_campus, "top1m_train_queries": n_top_train,
                           "attack_train_queries": n_att_train, "attack_val_queries": n_att_val,
                           "benign_to_attack": round((n_campus + n_top_train) / max(n_att_train, 1), 2)})
            folds.append(f)
        print(f"seed {seed}: campus hosts train/val/test = "
              f"{sum(p == 'train' for p in hosts.values())}/{sum(p == 'val' for p in hosts.values())}/"
              f"{sum(p == 'test' for p in hosts.values())}, per-host cap {campus_cap} -> {campus_n:,} queries")

    pd.concat(folds).to_csv(os.path.join(OUT, "folds.csv"), index=False)
    fp = pd.DataFrame(params)
    fp.to_csv(os.path.join(OUT, "fold_params.csv"), index=False)
    print("\nALL LEAKAGE ASSERTIONS PASSED\n")
    pd.set_option("display.width", 220)
    print(fp[fp.seed == 0].drop(columns="seed").to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
