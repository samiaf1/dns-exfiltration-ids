#!/usr/bin/env python3
"""
features.py - ONE feature extractor for DNS tunnel detection (version 2).
Training, evaluation and live detection all call extract_pcap().
Rules: features computed from PCAP only; no TTL; no packet/byte sizes;
behaviour features are CAUSAL (past + current query only); state resets per
file and is bounded (idle keys expire).
Usage:  python3 features.py capture.pcap [out.csv]
"""
import math, re, sys, socket
from collections import Counter, deque
import dpkt
import numpy as np
import pandas as pd

WINDOW_S = 60
HIST_N = 10
IDLE_EXPIRE_S = 86400
LONG_LABEL = 50
HEX = set("0123456789abcdef")
B32 = set("abcdefghijklmnopqrstuvwxyz234567")
VOWELS = set("aeiou")
TWO_LEVEL = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "co.jp", "ne.jp",
    "or.jp", "com.br", "com.cn", "net.cn", "org.cn", "com.tw", "com.hk", "co.kr", "co.in",
    "co.th", "in.th", "com.tr", "com.mx", "com.ar", "co.za", "com.sg", "com.my", "co.id",
    "com.sa", "com.eg", "com.sy", "co.il", "com.ua", "com.pl", "co.nz",
}
FEATURES = [
    "name_len", "sub_len", "n_labels", "max_label", "mean_label", "std_label",
    "frac_long_labels", "sub_entropy", "digit_ratio", "hex_ratio", "pure_hex",
    "b32_ratio", "upper_ratio", "nonascii_ratio", "vowel_consonant_ratio",
    "max_alpha_run", "max_consonant_run", "max_digit_run", "max_same_run",
    "resp_time", "n_a_answers", "answered",
    "win_queries", "win_unique_subs", "win_unique_ratio",
    "hist_mean_entropy", "hist_mean_sub_len", "hist_max_sub_len", "hist_unique_ratio",
]
META = ["file", "ts", "src", "dst", "qname", "reg_domain", "qtype"]


def dns_ok(p):
    if len(p) < 17 or ((p[2] >> 3) & 0xF) != 0 or int.from_bytes(p[4:6], "big") != 1:
        return False
    off, total = 12, 0
    while off < len(p):
        n = p[off]
        if n == 0:
            break
        if n > 63:
            return False
        off += 1 + n
        total += n + 1
        if total > 255:
            return False
    else:
        return False
    return off + 5 <= len(p) and int.from_bytes(p[off + 3:off + 5], "big") in (1, 3, 4, 255)


def raw_question(p):
    did, qr = int.from_bytes(p[0:2], "big"), p[2] >> 7
    off, labels = 12, []
    while True:
        n = p[off]
        if n == 0:
            off += 1
            break
        labels.append(p[off + 1:off + 1 + n].decode("latin-1"))
        off += 1 + n
    return did, qr, ".".join(labels), int.from_bytes(p[off:off + 2], "big")


def count_a_answers(p):
    try:
        return sum(1 for rr in dpkt.dns.DNS(p).an if rr.type == dpkt.dns.DNS_A)
    except Exception:
        return 0


def read_packets(path):
    skipped = Counter()
    with open(path, "rb") as fh:
        magic = fh.read(4)
        fh.seek(0)
        rdr = dpkt.pcapng.Reader(fh) if magic == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(fh)
        link = rdr.datalink()
        for ts, buf in rdr:
            try:
                if link == dpkt.pcap.DLT_EN10MB:
                    ip = dpkt.ethernet.Ethernet(buf).data
                elif link == dpkt.pcap.DLT_LINUX_SLL:
                    ip = dpkt.sll.SLL(buf).data
                else:
                    ip = dpkt.ip.IP(buf)
                if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
                    continue
                tr = ip.data
                if not isinstance(tr, (dpkt.udp.UDP, dpkt.tcp.TCP)):
                    continue
                if tr.dport != 53 and tr.sport != 53:
                    continue
                p = bytes(tr.data)
                if isinstance(tr, dpkt.tcp.TCP):
                    if len(p) <= 2:
                        continue
                    p = p[2:]
                if not dns_ok(p):
                    skipped["non-DNS payload on port 53"] += 1
                    continue
                if isinstance(ip, dpkt.ip.IP):
                    src, dst = ".".join(map(str, ip.src)), ".".join(map(str, ip.dst))
                else:
                    src = socket.inet_ntop(socket.AF_INET6, ip.src)
                    dst = socket.inet_ntop(socket.AF_INET6, ip.dst)
                yield ts, src, dst, p
            except Exception as e:
                skipped[type(e).__name__] += 1
    read_packets.skipped = dict(skipped)


def reg_domain(name):
    parts = name.lower().rstrip(".").split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in TWO_LEVEL:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else name.lower()


def entropy(s):
    if not s:
        return 0.0
    c, t = Counter(s), len(s)
    return -sum((v / t) * math.log2(v / t) for v in c.values())


def max_run(s, pattern):
    return max((len(m) for m in re.findall(pattern, s)), default=0)


def max_same_run(s):
    best = cur = 0
    prev = None
    for ch in s:
        cur = cur + 1 if ch == prev else 1
        best, prev = max(best, cur), ch
    return best


def static_features(name, reg):
    reg_labels = reg.count(".") + 1
    labels = [l for l in name.split(".") if l]
    sub_labels = labels[:-reg_labels] if len(labels) > reg_labels else []
    sub = "".join(sub_labels)
    low = sub.lower()
    n = len(sub) or 1
    L = np.array([len(l) for l in sub_labels] or [0])
    letters = [c for c in low if c.isalpha() and c.isascii()]
    vow = sum(c in VOWELS for c in letters)
    cons = len(letters) - vow
    return {
        "name_len": len(name), "sub_len": len(sub), "n_labels": len(sub_labels),
        "max_label": int(L.max()), "mean_label": float(L.mean()), "std_label": float(L.std()),
        "frac_long_labels": float((L >= LONG_LABEL).mean()) if sub_labels else 0.0,
        "sub_entropy": entropy(sub),
        "digit_ratio": sum(c.isdigit() for c in sub) / n,
        "hex_ratio": sum(c in HEX for c in low) / n,
        "pure_hex": float(len(sub) >= 8 and all(c in HEX for c in low)),
        "b32_ratio": sum(c in B32 for c in low) / n,
        "upper_ratio": sum(c.isupper() for c in sub) / n,
        "nonascii_ratio": sum(ord(c) > 127 for c in sub) / n,
        "vowel_consonant_ratio": vow / cons if cons else 0.0,
        "max_alpha_run": max_run(low, r"[a-z]+"),
        "max_consonant_run": max_run(low, r"[bcdfghjklmnpqrstvwxyz]+"),
        "max_digit_run": max_run(low, r"[0-9]+"),
        "max_same_run": max_same_run(low),
    }, low


class KeyState:
    __slots__ = ("win", "win_subs", "hist", "last")

    def __init__(self):
        self.win = deque()
        self.win_subs = Counter()
        self.hist = deque(maxlen=HIST_N)
        self.last = 0.0


def behaviour(state, ts, sub, ent, sub_len):
    w = state.win
    while w and ts - w[0][0] > WINDOW_S:
        _, old = w.popleft()
        state.win_subs[old] -= 1
        if state.win_subs[old] <= 0:
            del state.win_subs[old]
    w.append((ts, sub))
    state.win_subs[sub] += 1
    state.hist.append((ent, sub_len, sub))
    state.last = ts
    nq, nu, h = len(w), len(state.win_subs), state.hist
    return {
        "win_queries": nq, "win_unique_subs": nu, "win_unique_ratio": nu / nq,
        "hist_mean_entropy": sum(x[0] for x in h) / len(h),
        "hist_mean_sub_len": sum(x[1] for x in h) / len(h),
        "hist_max_sub_len": max(x[1] for x in h),
        "hist_unique_ratio": len({x[2] for x in h}) / len(h),
    }


def extract_pcap(path):
    queries, pending = [], {}
    for ts, src, dst, p in read_packets(path):
        did, qr, name, qtype = raw_question(p)
        if qr == 0:
            pending[(src, dst, did)] = len(queries)
            queries.append({"ts": float(ts), "src": src, "dst": dst, "qname": name, "qtype": qtype,
                            "resp_time": 0.0, "n_a_answers": 0, "answered": 0})
        else:
            i = pending.pop((dst, src, did), None)
            if i is not None:
                q = queries[i]
                q["resp_time"] = max(float(ts) - q["ts"], 0.0)
                q["n_a_answers"] = count_a_answers(p)
                q["answered"] = 1
    skipped = getattr(read_packets, "skipped", {})
    queries.sort(key=lambda q: q["ts"])
    states, rows, last_sweep = {}, [], None
    for q in queries:
        name = q["qname"].rstrip(".") or "."
        reg = reg_domain(name)
        stat, low_sub = static_features(name, reg)
        key = (q["src"], reg)
        st = states.get(key)
        if st is None:
            st = states[key] = KeyState()
        beh = behaviour(st, q["ts"], low_sub, stat["sub_entropy"], stat["sub_len"])
        rows.append({"file": path, "ts": q["ts"], "src": q["src"], "dst": q["dst"],
                     "qname": name, "reg_domain": reg, "qtype": q["qtype"], **stat,
                     "resp_time": q["resp_time"], "n_a_answers": q["n_a_answers"],
                     "answered": q["answered"], **beh})
        if last_sweep is None or q["ts"] - last_sweep > 3600:
            states = {k: v for k, v in states.items() if q["ts"] - v.last <= IDLE_EXPIRE_S}
            last_sweep = q["ts"]
    df = pd.DataFrame(rows, columns=META + FEATURES)
    df.attrs["skipped"] = skipped
    return df


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 features.py capture.pcap [out.csv]")
    out = extract_pcap(sys.argv[1])
    print(f"queries: {len(out):,} | skipped: {out.attrs['skipped']}")
    if len(sys.argv) > 2:
        out.to_csv(sys.argv[2], index=False)
        print(f"saved -> {sys.argv[2]}")
    else:
        print(out[["qname"] + FEATURES[:6] + ["win_queries", "win_unique_subs"]].head(10).to_string())
