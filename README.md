# DNS Exfiltration Detection using Machine Learning

Detecting data exfiltration over DNS tunnels, validated with Leave-One-Tool-Out so results
reflect real generalization to unseen tools — not memorization of the training set.

## Dataset
9 DNS-tunnel tools + benign traffic (~797k benign, ~785k malicious flows).
Sources: Daumel/dns-exfiltration-dataset and ggyggy666/DNS-Tunnel-Datasets.

## Key results (Leave-One-Tool-Out, mean +/- std over 5 seeds)
| Model | Recall (unseen tools) | Worst tool | False-positive rate |
|---|---|---|---|
| A - original 29 features | 73.2% | 50.7% | 0.49% |
| B - drop TTL | 86.3% | 60.0% | 1.02% |
| C - domain-shape + query rate | 99.98% | 99.93% | 0.76% |
| C2 - final model | 99.98% | 99.94% | 0.47% |

Random splits gave a misleading ~100% due to train/test leakage. Under strict LOTO the naive
model fails on unseen tools; the final model (C2) detects 99.98% of attacks from tools never
seen in training, at 0.47% false positives.

## Live deployment
The trained model was deployed on the IDS and flagged a live DNS tunnel it never trained on
(new domain, random subdomains): 280/300 queries detected at max confidence.

## Files
- scripts/loto_final.py - LOTO validation with full metrics
- scripts/live_detect.py - deployment detector (scores a captured pcap)
- results/ - metric tables
- models/c2_model/ - saved model + metadata

## Next steps
- Cross-dataset test (CIC-Bell-DNS-EXF-2021, independent source)
- Throttled-tunnel robustness test
- Per-tool comparison vs DNSSEC
