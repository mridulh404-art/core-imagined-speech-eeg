# CORE: imagined-speech EEG decoding under pre-specified eye and muscle controls

Code, analysis plans, and per-participant results for the paper
*"Imagined-Speech Decoding from EEG Under Pre-Specified Eye and Muscle Controls: A Closed-Form Multi-View Ensemble Evaluated on Unseen Data"* (under review).

**Anonymised review copy.** Author names and user-folder paths were replaced by `<author>` / `<user>` in three files; see `REDACTIONS.txt`, which lists each file's original SHA-256.

## What CORE is
Seven feature "buildings" (θ, α, low-β, high-β multitaper log-power; 4–30 Hz covariance in Riemannian tangent space; db4 wavelet D3–D5 energies; Hjorth parameters), each z-scored on training trials, optionally cleaned of virtual eye (vEOG) and muscle (vEMG) signals by fold-wise regression, and classified by its own Ledoit–Wolf shrinkage LDA. The seven class-probability vectors are averaged with equal weights. Closed-form, no deep layers, no pre-training. Model code: `core/dev_v2.py` (frozen; see hashes below).

## Frozen files (verify before anything else)
| File | SHA-256 (first 16) | Role |
|---|---|---|
| `core/dev_v2.py` | `96717ff748daa4c8` | CORE model code, frozen after development |
| `core/core_v2_freeze.txt` | `016d95e3fb2cc238` | Freeze record |
| `confirmation_bci2020/analysis_plan_v4.txt` | `edae2faf7de1f13e` | Confirmatory analysis plan, written before data download |
| `confirmation_bci2020/analysis_plan_v4_erratum_E4-1.txt` | `4b714d048268e677` | Erratum (download URL only) |
| `confirmation_bci2020/v4_run.py` | `35605a795d666b9a` | Confirmatory run; checks package versions and the CORE hash |
| `improvement_test_Dv3/dev_protocol_D-v3.txt` | `1e3c46010fe0cf16` | Improvement-test protocol |
| `improvement_test_Dv3/dev_v3.py` | `72834ec1d5ffc3a0` | Improvement-test code |

Full hashes of every file: `SHA256SUMS.txt` (check with `sha256sum -c SHA256SUMS.txt`, or `Get-FileHash` on Windows).

The pre-registered plan also compared CORE with its development predecessor (hypothesis H2, not supported); that comparison therefore appears inside the frozen plan, run code and their outputs, which are kept unedited.

## Folder map
| Folder | Contents |
|---|---|
| `core/` | CORE code, freeze record, development selection protocol (D-v2) and its results |
| `confirmation_bci2020/` | Plan v4 + erratum, run code, run log, per-participant results (`results/`), post-hoc diagnosis (`diagnosis_X2/`, `x_diag.py`), BIDS file manifest (`data_manifest/`) |
| `external_check/` | Exploratory check on Aguilera, FEIS, KaraOne: plan v3 + errata E1–E6, preprocessing/run code, results (`results_core/`), dataset integrity records |
| `improvement_test_Dv3/` | Protocol, code and per-recording results of the three-modification test on six datasets |
| `figures/` | Scripts and outputs for all figures |

## Where each paper number comes from
| Paper item | Source |
|---|---|
| H1 (0.258, p = 0.001), H2, H3, prevalence | `confirmation_bci2020/results/v4_stage3_output.txt` (full statistics printout), `results/v4_descriptive.csv`, `results/v4_H2.csv`, `results/v4_H3.csv` |
| Results figures, Table I | `figures/fig_results_split.py` reading `confirmation_bci2020/results/*.npz` (values in `figures/results_values.csv`) |
| External datasets table | `external_check/results_core/v3_descriptive.csv` |
| Improvement-test table | `improvement_test_Dv3/dev_v3_log.txt` and per-recording `.json` files |
| Diagnosis (overfitting, learning curve, single buildings) | `confirmation_bci2020/diagnosis_X2/X2_per_participant.csv` |

## Re-running
Python 3.12.10. Exact versions in `requirements.txt` (raw readout: `versions_raw.txt`); `v4_run.py` stops if mne, pyprep, mne-icalabel, autoreject, torch, braindecode or skorch differ from the plan.

Scripts locate folders through environment variables (defaults are the authors' paths):
* `DEV_DIR`: folder containing `dev_v2.py` (here: `core`)
* `V4_DIR`: folder containing `data/` and `results/` for BCI2020 (here: `confirmation_bci2020`)
* `T2_DIR`: external-check folder with downloaded data and `prep/`
* `FIG_DIR`: output folder for figures

Regenerating the results figures needs only this repository:
```
set V4_DIR=confirmation_bci2020
set FIG_DIR=figures_out
python figures/fig_results_split.py
```
Re-running preprocessing, the confirmatory analysis, the diagnosis or the improvement test requires the raw datasets (below). Cleaned epochs are not redistributed because they are derived from third-party data.

## Datasets (not included; all public)
| Dataset | Role | Source |
|---|---|---|
| BCI Competition 2020 Track 3 | Confirmation | NEMAR `nm000113` (BIDS), commit fixed in plan v4; every file is checked against the SHA-256 manifest in plan v4, Appendix A |
| Robot-maze imagined speech | Development | Zenodo record 14645653 |
| Thinking out loud | Development | OpenNeuro `ds003626` (Nieto et al., *Sci. Data* 2022) |
| Aguilera et al. | External check | *Sci. Data* 2025, doi:10.1038/s41597-025-05926-5 |
| FEIS | External check | FEIS v1.1 (Wellington & Clayton); provenance in `external_check/data_manifest/` |
| KaraOne | External check | Zhao & Rudzicz, ICASSP 2015; SHA-256 records in `external_check/data_manifest/` |

## Known gaps (stated, not hidden)
* The earliest development scripts (preprocessing of the Robot and Thinking-out-loud data before the CORE freeze) were run interactively and were not archived as files. Everything from the freeze onward is included.
* vEOG/vEMG are derived from EEG channels; no recorded EOG/EMG exists for the confirmation dataset.

## Note on the statistics printout
Stage 3 of `v4_run.py` (statistics only) printed its result to the screen during the confirmatory run. It is deterministic (it reads the saved per-participant results and stored permutation nulls), and was re-run on 2026-11-08 with identical code and package versions to save the printout as `v4_stage3_output.txt`. Its numbers are identical to those reported.

## Licence
Code: MIT (`LICENSE`). Results, plans, figures and documentation: CC BY 4.0 (`LICENSE-results`).
