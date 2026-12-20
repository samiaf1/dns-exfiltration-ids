#!/usr/bin/env python3
"""Tests for ablation.py variant definitions (no data, no training).  -> PASS lines, ALL PASS, exit 1 on failure."""
import sys

import numpy as np

sys.argv = [sys.argv[0], "0"]
import ablation as ab  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    fails += 0 if ok else 1


LEX = ["name_len", "sub_len", "n_labels", "max_label", "mean_label", "std_label", "frac_long_labels", "sub_entropy",
       "digit_ratio", "hex_ratio", "pure_hex", "b32_ratio", "upper_ratio", "nonascii_ratio", "vowel_consonant_ratio",
       "max_alpha_run", "max_consonant_run", "max_digit_run", "max_same_run"]          # hand-written, 19
check("A1 baseline has 26 features", len(ab.F26) == 26, len(ab.F26))
check("A2 lexical = exactly the 19 hand-listed per-query name features, same order",
      ab.DEF["lexical"]["features"] == LEX, ab.DEF["lexical"]["features"])
check("A3 lexical has no window/history feature",
      not any(f.startswith(("win_", "hist_")) for f in ab.DEF["lexical"]["features"]))
nh = ab.DEF["no_hmsl"]["features"]
check("A4 no_hmsl = 26 minus hist_mean_sub_len only (25, order kept)",
      len(nh) == 25 and "hist_mean_sub_len" not in nh and nh == [f for f in ab.F26 if f != "hist_mean_sub_len"], nh)
check("A5 shuffled uses all 26 features and is the only variant with shuffle=True",
      ab.DEF["shuffled"]["features"] == ab.F26 and [v for v, d in ab.DEF.items() if d["shuffle"]] == ["shuffled"])
check("A6 no variant uses a feature outside the baseline 26",
      all(set(d["features"]) <= set(ab.F26) for d in ab.DEF.values()))
y = np.r_[np.zeros(900, np.int8), np.ones(100, np.int8)]
p1, p2 = np.random.default_rng(0).permutation(y), np.random.default_rng(0).permutation(y)
check("A7 label shuffle keeps class counts and is reproducible for a seed",
      p1.sum() == 100 and np.array_equal(p1, p2) and not np.array_equal(p1, y))
check("A8 default variants are lexical + no_hmsl (shuffled only when named)",
      ab.VARIANTS == ["lexical", "no_hmsl"], ab.VARIANTS)

check("A9 harness covers the ordinary LOTO, held-out-lab (Gao) and campus-held-out (Singh) branches",
      ab.HARNESS_FOLDS == [("LOTO", "dnspot"), ("LOLO", "lab_gao"), ("LOLO", "lab_singh")], ab.HARNESS_FOLDS)
good = {"ablation_id": "x", "variant": "lexical", "seed": 0, "scheme": "LOTO", "fold": "iodine",
        "features": ab.DEF["lexical"]["features"]}
F = ab.DEF["lexical"]["features"]
check("A10 reuse accepted only for an exact match",
      ab.reusable(good, "x", "lexical", "LOTO", "iodine", F)
      and not ab.reusable({**good, "ablation_id": "y"}, "x", "lexical", "LOTO", "iodine", F)
      and not ab.reusable({**good, "variant": "no_hmsl"}, "x", "lexical", "LOTO", "iodine", F)
      and not ab.reusable({**good, "seed": 1}, "x", "lexical", "LOTO", "iodine", F)
      and not ab.reusable({**good, "scheme": "LOLO"}, "x", "lexical", "LOTO", "iodine", F)
      and not ab.reusable({**good, "fold": "dnspot"}, "x", "lexical", "LOTO", "iodine", F)
      and not ab.reusable({**good, "features": F[:-1]}, "x", "lexical", "LOTO", "iodine", F)
      and not ab.reusable({}, "x", "lexical", "LOTO", "iodine", F))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
