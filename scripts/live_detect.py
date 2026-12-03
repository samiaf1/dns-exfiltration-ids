#!/usr/bin/env python3
import os, sys, math, re, json
from collections import Counter
import numpy as np, pandas as pd, dpkt, joblib

PCAP = sys.argv[1]
MDIR = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/c2_model")
meta = json.load(open(os.path.join(MDIR, "c2_meta.json")))
model = joblib.load(os.path.join(MDIR, "c2_model.pkl"))
FEATS, THR = meta["features"], float(__import__("os").environ.get("THR", meta["threshold"]))
HEX, B32 = set("0123456789abcdef"), set("abcdefghijklmnopqrstuvwxyz234567")

def entropy(s):
    if not s: return 0.0
    c = Counter(s); t = len(s); return -sum((v/t)*math.log2(v/t) for v in c.values())
def mrun(s, k):
    p = {'numeric':r'\d+','alpha':r'[a-zA-Z]+','cons':r'[bcdfghjklmnpqrstvwxyz]+','same':r'(.)\1+'}
    return max((len(m) for m in re.findall(p[k], s.lower())), default=0)
def vc(s):
    v = sum(c in 'aeiou' for c in s.lower()); c = sum(ch.isalpha() and ch not in 'aeiou' for ch in s.lower())
    return v/c if c else 0.0
def reg(d):
    p = d.rstrip('.').split('.'); return '.'.join(p[-2:]) if len(p) >= 2 else d
def sub(d, s):
    d, s = d.rstrip('.'), s.rstrip('.'); return d[:-len(s)].rstrip('.') if s and d.endswith(s) else d

def dns_ok(p):
    # structural check: rejects non-DNS payloads on port 53, accepts raw 8-bit names (iodine)
    if len(p) < 17 or ((p[2] >> 3) & 0xF) != 0 or int.from_bytes(p[4:6], 'big') != 1: return False
    off, total = 12, 0
    while off < len(p):
        n = p[off]
        if n == 0: break
        if n > 63: return False
        off += 1 + n; total += n + 1
        if total > 255: return False
    else:
        return False
    return off + 5 <= len(p) and int.from_bytes(p[off+3:off+5], 'big') in (1, 3, 4, 255)

def raw_dns(p, ts, src, dst):
    # fallback when dpkt fails on non-UTF-8 names (e.g. iodine raw encoding)
    if len(p) < 12: return
    did = int.from_bytes(p[0:2], 'big'); qr = p[2] >> 7; qd = int.from_bytes(p[4:6], 'big')
    if qr == 0:
        if qd == 0: return
        off, labels = 12, []
        while off < len(p):
            n = p[off]
            if n == 0 or n >= 0xC0: break
            labels.append(p[off+1:off+1+n].decode('latin-1')); off += 1 + n
        nm = '.'.join(labels)
        if not nm: return
        i = len(rows)
        rows.append({"ts": ts, "src": src, "domain": nm, "sld": reg(nm), "dur": 0.0, "arec": 0})
        pend[(src, dst, did)] = (i, ts)
    else:
        key = (dst, src, did)
        if key in pend:
            i, qts = pend.pop(key); rows[i]["dur"] = max(ts - qts, 0.0)

rows, pend = [], {}
with open(PCAP, "rb") as fh:
    magic = fh.read(4); fh.seek(0)
    rdr = dpkt.pcapng.Reader(fh) if magic == b'\x0a\x0d\x0d\x0a' else dpkt.pcap.Reader(fh)
    for ts, buf in rdr:
        try:
            ip = dpkt.ethernet.Ethernet(buf).data
            if not isinstance(ip, dpkt.ip.IP): continue
            tr = ip.data
            if not isinstance(tr, (dpkt.udp.UDP, dpkt.tcp.TCP)): continue
            if tr.dport != 53 and tr.sport != 53: continue
            payload = tr.data
            if isinstance(tr, dpkt.tcp.TCP) and len(payload) > 2: payload = payload[2:]
            if not dns_ok(payload): raise ValueError('non-DNS payload on port 53')
            src, dst = '.'.join(map(str, ip.src)), '.'.join(map(str, ip.dst))
            try:
                dns = dpkt.dns.DNS(payload)
            except (UnicodeDecodeError, dpkt.UnpackError):
                raw_dns(payload, ts, src, dst); continue
            if dns.qr == dpkt.dns.DNS_Q and dns.qd:
                nm = dns.qd[0].name; nm = nm.decode('latin-1') if isinstance(nm, bytes) else nm
                i = len(rows)
                rows.append({"ts": ts, "src": src, "domain": nm, "sld": reg(nm), "dur": 0.0, "arec": 0})
                pend[(src, dst, dns.id)] = (i, ts)
            elif dns.qr == dpkt.dns.DNS_R:
                key = (dst, src, dns.id)
                if key in pend:
                    i, qts = pend.pop(key)
                    rows[i]["dur"] = max(ts - qts, 0.0)
                    rows[i]["arec"] = sum(1 for rr in dns.an if rr.type == dpkt.dns.DNS_A)
        except Exception as _e:
            import collections as _c; ERR=globals().setdefault('ERR',_c.Counter())
            ERR[type(_e).__name__+': '+str(_e)[:60]]+=1
            continue

print("SKIPPED:",dict(globals().get("ERR",{})))
if not rows:
    sys.exit("No DNS queries found in the capture.")
df = pd.DataFrame(rows)
df["b"] = (df["ts"] // 60).astype(np.int64)
g = df.groupby(["src", "sld", "b"])["domain"]; df["nq"], df["nu"] = g.transform("size"), g.transform("nunique")

def feats(r):
    dom = r.domain.lower(); s = sub(dom, r.sld.lower()); ch = [c for c in s if c != '.']; n = len(ch) or 1
    L = np.array([len(l) for l in s.split('.') if l] or [0])
    return {
        "character_entropy": entropy(dom),
        "conv_freq_vowels_consonants": sum(c.isalpha() for c in dom)/len(dom) if dom else 0,
        "distinct_A_records": r.arec, "dns_domain_name_length": len(dom),
        "dns_subdomain_name_length": len(s), "duration": r.dur,
        "max_continuous_alphabet_len": mrun(dom,'alpha'), "max_continuous_consonants_len": mrun(dom,'cons'),
        "max_continuous_numeric_len": mrun(dom,'numeric'), "max_continuous_same_alphabet_len": mrun(dom,'same'),
        "numerical_percentage": sum(c.isdigit() for c in dom)/len(dom) if dom else 0, "vowels_consonant_ratio": vc(dom),
        "sub_hex_ratio": sum(c in HEX for c in ch)/n, "sub_pure_hex": float(len(ch)>=8 and all(c in HEX for c in ch)),
        "sub_b32_ratio": sum(c in B32 for c in ch)/n, "sub_digit_ratio": sum(c.isdigit() for c in ch)/n,
        "sub_n_labels": len(L), "sub_max_label": L.max(), "sub_mean_label": L.mean(),
        "sub_std_label": L.std(), "sub_frac_long_labels": (L>=50).mean(),
        "sld_queries_per_min": r.nq, "sld_unique_subs_per_min": r.nu,
        "sld_unique_ratio": r.nu/r.nq if r.nq else 0}
F = pd.DataFrame([feats(r) for r in df.itertuples()])[FEATS].astype("float32")
df["score"] = model.predict_proba(F)[:, 1]
df["alert"] = df["score"] > THR

n, a = len(df), int(df.alert.sum())
print(f"\nDNS queries analyzed : {n:,}")
print(f"Flagged as tunneling : {a:,}  ({100*a/n:.1f}%)   [threshold {THR}]")
print("\nTop registered domains by alerts:")
s = df[df.alert].groupby("sld").agg(alerts=("alert","size"), mean_score=("score","mean")).sort_values("alerts", ascending=False)
print(s.head(8).to_string() if len(s) else "   (none)")
print("\nVERDICT:", "TUNNELING DETECTED" if a else "no tunneling detected")
if a:
    worst = df[df.alert].nlargest(1, "score").iloc[0]
    print(f"Example flagged query (score {worst.score:.3f}): {worst.domain[:90]}")
