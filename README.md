# DNS Tunnel Exfiltration Detection (v2)

Machine-learning detection of data exfiltration through DNS tunnels, tested on tools, labs and networks
that were held out of training. Graduation project by Sami Al Fahel and Mohamad Al Faham.

**Main finding.** Detectors that look near-perfect in their own lab can fail on new networks. Training with
real benign campus traffic removed most false alarms on the networks we tested, but one configuration of a
common tool (dnscat2 in direct mode) still evades the detector almost completely.

## Method in short

- LightGBM on 26 features per DNS query (name structure, entropy, 60-second window, 10-query history).
- 12 folds x 5 seeds = 60 frozen models: leave-one-lab-out (LOLO) and leave-one-tool-out (LOTO).
- Each attack tool appears in only one lab, so LOLO holds out a lab **together with its tools**. It cannot
  separate "new network" from "new tool". The Singh fold holds only benign traffic and measures false alarms.
- Condition C = the Singh-fold model retrained with host-disjoint campus traffic, then re-thresholded. It was
  evaluated on this fold only.
- External protocols were written and hashed before scoring (`PROTOCOL.txt`, `PROTOCOL.sha256`).

## Results (threshold rule: 0.1% false-positive target, 5 seeds)

| Test | Recall | False-positive rate | Note |
|---|---|---|---|
| Held-out labs / tools (55 models with tunnel tests) | 99.6-99.9% pooled per seed; weakest tool iodine 98.9% +/- 1.4 (lowest seed 97.4%) | campus 0.063%, top-1M 0.0005% | FPR excludes the Singh and Gao folds, reported separately |
| External tunnels, Condition C (113,947 queries) | 99.78-99.82% | - | dmachard, DET, dns_shell |
| Tianjin campus-lab DNS, Condition C | - | 0.039% +/- 0.027, seed 0: 0.082% (original model 36.8%) | benign only |
| ALEXA list, Condition C | - | 0.57% +/- 0.72, seed 0: 1.84% (original model 91.1%) | **above target**; pooled with Tianjin, seed 0 is 0.221% |
| CTU normal captures, Condition C (3,889 queries) | - | 0% in 4 seeds, 0.26% in 1 | **pre-registered criterion not met** |
| UFU-Do53-EXF, Condition C, locally calibrated | **0.0015%** (53 of 3,447,029) | 0.046% (original model 81.8%) | **pre-registered criterion not met** |

DNSSEC does not stop this kind of exfiltration. In our lab, 369 of 369 dnscat2 tunnel answers passed through a
validating resolver, because DNSSEC authenticates answers and does not inspect the query name. The lab tunnel domain
was exempt from validation (`domain-insecure`), so this does not show a tunnel passing validation itself.

### Known blind spot
dnscat2 in direct mode sends names such as `dnscat.<hex>` with no real domain. Our parser treats the whole name
as the registered domain, so every subdomain feature is zero. In a diagnostic that only appended an artificial
domain to those names, the same frozen models flagged 98.7-99.2% of them. That is an explanation of the failure,
not a detection result.

### Correction made on 2026-12-21
Our local copy of the DET capture had lost its nanosecond timestamp setting, so its times were 1000x too large.
DET was re-scored from the official file with the same frozen models and thresholds: recall is 99.6-100% for all
60 models. Older DET numbers in this repository are kept unchanged as a record and are superseded by
`v2/data/det_correction/`.

### Limits
- The Tianjin tunnel captures use the same capture network (198.41.0.x) as the Chen training captures. Only the
  LOLO Chen models never saw that network (corrected DET recall 99.9%).
- UFU benign traffic is scripted; it does not represent real users.
- The 60 models were scored on the same external captures, so they are not 60 independent tests.
- Some dmachard files hold only 12-22 queries (iodine: 5 of 12 detected).
- Five seeds measure training variation, not variation between networks.

## Datasets

Raw third-party captures are **not** redistributed here. Download them from their authors.

| Data | Used for | Source | Licence |
|---|---|---|---|
| Collection of the training captures | index of sources | [Daumel/dns-exfiltration-dataset](https://github.com/Daumel/dns-exfiltration-dataset) | Kaggle CSV: CC BY 4.0; GitHub: none stated |
| TI-2016 campus DNS | benign training and test | Singh, Singh & Kaur 2019, [doi:10.1016/j.diin.2018.12.005](https://doi.org/10.1016/j.diin.2018.12.005); data [doi:10.21227/9ync-vv09](https://doi.org/10.21227/9ync-vv09) | CC BY 4.0 |
| cobaltstrike, dns2tcp, dnscat2, iodine, ozymandns | attack training and test | Chen et al. 2021, [doi:10.1016/j.cose.2020.102095](https://doi.org/10.1016/j.cose.2020.102095) | see source |
| top-1M benign, tcp-over-dns, dnspot | training and test | Gao et al. 2024, [doi:10.1109/TIFS.2024.3443596](https://doi.org/10.1109/TIFS.2024.3443596) | see source |
| Tianjin (DET, dns_shell, benign) | external test | Tu, Liu & Sun 2023, [doi:10.1016/j.cose.2023.103357](https://doi.org/10.1016/j.cose.2023.103357) | see source |
| dmachard samples | external test | [dmachard/datasets-malicious-dns](https://github.com/dmachard/datasets-malicious-dns) | none stated |
| CTU-Normal-4 and 6 (DNS only) | external test | [Stratosphere Laboratory, CTU Prague](https://www.stratosphereips.org/datasets-normal) | none stated on that page |
| UFU-Do53-EXF | external test | Borges & Miani 2026, [doi:10.5753/sbseg.2026.26992](https://doi.org/10.5753/sbseg.2026.26992) | CC BY-NC 4.0 |

The files in `v2/data/splits/` and `v2/data/campus_hosts.csv` are derived from the TI-2016 dataset (CC BY 4.0).

## Repository layout

- `v2/*.py`: feature extraction, splits, training, analysis and external tests.
- `v2/data/results`, `results_ablation`, `analysis`: outputs and models of the frozen runs.
- `v2/data/singh_plus_campus`, `ctu_eval`, `ufu_eval`, `fp_ablation`, `det_correction`: later experiments.
- `v2/data/*.sha256`: fingerprints. Some list files that are not published here (raw data, large features).
- `v2/logs`: run logs, including runs that stopped or failed.
- Repository root, `scripts/`, `results/`, `models/`: version 1 and the SMB work, kept for history. The v1
  numbers are superseded by v2.

## Reproducing

1. Download the captures from the sources above. `v2/data/inventory.csv` lists the MD5 of every training capture, so
   you can check that you have the same files. TI-2016 needs an IEEE DataPort subscription. We have not tested a full
   rebuild from freshly downloaded data.
2. Extract features with `v2/features.py` and `v2/build_dataset.py`.
3. Run `v2/splits.py`. It rebuilds the per-seed campus host lists, which are not published here.
4. Run `v2/train_eval.py`, then the scripts of each experiment.

Some paths in scripts and logs refer to the authors' machine.
