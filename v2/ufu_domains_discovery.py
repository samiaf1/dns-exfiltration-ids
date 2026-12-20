"""READ-ONLY discovery for UFU-Do53-EXF. Does NOT define the tunnel label rule; it shows what the names look like
so the rule can be decided, checked against the dataset documentation, and frozen BEFORE any scoring."""
import os, sys, time, collections
import pandas as pd
sys.path.insert(0, ".")
import features as fx
D = os.path.expanduser("~/dns-exfiltration-ids/four_tests/ext/ext_ufu/data/PCAP/UFU-Do53-EXF/unpacked/Do53")
OUT, LOG = "data/ufu_eval/domains_discovery.csv", "logs/ufu_domains_discovery.log"
for p in (OUT,):
    if os.path.exists(p):
        raise SystemExit("STOP: " + p + " exists - not overwriting")
files = sorted(f for f in os.listdir(D) if f.endswith(".pcapng"))
assert len(files) == 10, files
C = collections.Counter
cal_names, rows = None, []
for f in files:
    print(f"reading {f} ...", flush=True)
    t0 = time.time(); benign = "Benign" in f
    reg, first, last, nlab, dst_all = C(), C(), C(), C(), C()
    reg_dst, reg_qt, ex = collections.defaultdict(C), collections.defaultdict(C), collections.defaultdict(list)
    names = set(); nq = q_in_cal = 0
    for ts, src, dst, p in fx.read_packets(os.path.join(D, f)):
        try:
            did, qr, name, qtype = fx.raw_question(p)
        except Exception:
            continue
        if qr:
            continue
        name = name.lower().rstrip("."); labels = name.split(".") if name else [""]
        r = fx.reg_domain(name); nq += 1
        reg[r] += 1; reg_dst[r][dst] += 1; reg_qt[r][qtype] += 1
        first[labels[0] if len(labels) > 1 else "(single-label)"] += 1; last[labels[-1]] += 1; nlab[len(labels)] += 1; dst_all[dst] += 1
        if benign:
            names.add(name)
            if cal_names is not None and name in cal_names:
                q_in_cal += 1
        elif len(ex[r]) < 3:
            ex[r].append(name[:90])
    row = {"file": f, "queries": nq, "unique_reg_domains": len(reg), "top5_reg": dict(reg.most_common(5)),
           "top5_first_label": dict(first.most_common(5)), "top5_last_label": dict(last.most_common(5)),
           "label_count_dist": dict(nlab.most_common(6)), "top3_dst": dict(dst_all.most_common(3)), "seconds": None}
    print(f"### {f}: queries {nq:,} | unique reg domains {len(reg):,}")
    print(f"  top reg domains   {row['top5_reg']}")
    print(f"  top first labels  {row['top5_first_label']}")
    print(f"  top last labels   {row['top5_last_label']}")
    print(f"  labels per name   {row['label_count_dist']} | DNS servers {row['top3_dst']}")
    if benign:
        row["unique_names"] = len(names)
        if cal_names is not None:
            shared = len(names & cal_names)
            row["pct_queries_name_in_File01"] = round(100 * q_in_cal / nq, 3)
            row["pct_unique_names_in_File01"] = round(100 * shared / len(names), 3)
            print(f"  unique names {len(names):,} | in File01: {row['pct_unique_names_in_File01']}% of unique names, "
                  f"{row['pct_queries_name_in_File01']}% of queries")
        else:
            print(f"  unique names {len(names):,} (calibration file)")
    else:
        for r, c in reg.most_common(5):
            print(f"  [{r}] {c:,} ({100*c/nq:.2f}%) servers {dict(reg_dst[r].most_common(2))} qtypes {dict(reg_qt[r].most_common(4))}")
            print(f"      examples {ex[r]}")
        row["top5_detail"] = {r: {"n": c, "dst": dict(reg_dst[r].most_common(2)), "qtypes": dict(reg_qt[r].most_common(4)),
                                  "examples": ex[r]} for r, c in reg.most_common(5)}
    row["seconds"] = round(time.time() - t0); rows.append(row)
    if f.startswith("File01"):
        cal_names = names
    print(f"  {row['seconds']}s\n", flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
print("saved " + OUT)
