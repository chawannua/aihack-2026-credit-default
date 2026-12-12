<div align="center">

# Predicting 12-Month Loan Default under a Weak Signal

**Pre-Registered Validation, Peer-Deviation Features, and Tabular In-Context Learning**

*Technical Report — aihack Thailand 2026 · AIFUL 12-Month Default Prediction Track (November 2026)*

[![Report PDF](https://img.shields.io/badge/Technical_Report-PDF_(8_pages)-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](./technical-report.pdf)
![Python 3.12](https://img.shields.io/badge/Python-3.12.16-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-02569B?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189FDD?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-FFCC00?style=for-the-badge&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-2C4B8A?style=for-the-badge)

</div>

> **Data & Scope Notice:** Raw competition data were deleted after the event as required by competition rules. This repository contains only the [technical report](./technical-report.pdf) (aggregate statistics only) and documentation—no competition datasets, row-level records, or code touching competition data are included.

---

## Problem & Signal Regime

* **Task:** Predict whether a newly approved consumer-loan applicant defaults within 12 months, evaluated by **ROC-AUC**.
* **Dataset:** `68,546` training rows (`9.68%` default rate, `6,633` positives) and `137,091` test rows across `25` `int64` application-form features (demographics, residence, employment, declared finances, household, and contact flags).
* **Why Standard Iteration Overfits Here:**
  * **Low ceiling:** The strongest single feature reaches `AUC ≈ 0.56`, and GBDTs on raw columns plateau around `0.650–0.652`.
  * **High evaluation noise:** The full-train 95% confidence interval of an early blend is `0.6467–0.6615` (`±0.007`), wider than typical differences between candidate files.
  * **Selection optimism:** Greedy weight search, hyperparameter tuning, and feature selection on the same OOF predictions inflate CV without transferring out-of-sample.

---

## Methodology (Three Pillars)

### 1. Pre-Registered Validation Protocol
* **Shared stratified 5-fold CV:** One shared split (`common.folds(y, 5, 2026)`) across every model family so any two candidates can be compared fold by fold.
* **Leakage & integrity controls:** Early stopping uses an inner `10%` hold-out inside each training fold (the scored fold is never touched); encoders fit in-fold; global statistics are label-free with code-level assertions rejecting `label` and `ID`. Every worker (local GPU + Colab T4) must match `fold hash 072d38e5da463550` and `ID hash ebcd4c786a72bc64` before merging.
* **Pre-registered decision rule (`S5`):** Criteria are logged *before* viewing results; a candidate passes only if $W = 5 \lor (t \ge 2 \land W \ge 4)$ on paired per-fold differences ($df = 4$), with Holm-style multiple-testing correction on one-sided paired $t$.

### 2. Label-Free Peer-Deviation Features (`F3`, `F5`, `F3b`)
* Measure how far an applicant sits from comparable applicants sharing a composite categorical key (e.g., `occupation × company size`, `industry × 5-year age band`, `residence type × ownership`), without reading the target or ID:
  * **`F3`:** Within-group median deviation ($\Delta$), ratio ($\rho$), percentile rank ($\pi$), and group size ($n$).
  * **`F5` (`f5_resid.py`):** `20` group $z$-scores (`4` groups × `5` money columns), `4` tuple counts, and `3+3` expected/residual features predicted by label-free LightGBM regressors (`deterministic=True`, MD5-verified frame).
  * **`F3b`:** Additional variables (`age`, `rent`, `#lenders`, `borrowing per loan`, `income per head`) across `5` new composite keys using rank, MAD-$z$, and size.
* **Stage-2 blend ablation:** All three accepted stages pass `S5` winning `5/5` folds (`S_f3`: `+0.00042`, $t = 4.14$; `S_f5`: `+0.00041`, $t = 4.61$; `S_f3b`: `+0.00033`, $t = 3.49$), lifting the blend by **`+0.00116` CV AUC** (`0.65451 → 0.65567`).

### 3. Tabular In-Context Learning + Fixed-Weight Rank Ensemble
* Pretrained **`TabICLv2`** (`BSD-3-Clause`, up to `48,000` context rows across `29` seeds) provides an inductive bias distinct from trees and MLPs, blended via fixed-weight rank averaging with `LightGBM` (Optuna trial 738), `CatBoost`, `XGBoost`, `RealMLP`, `TabM`, and `TabR`.
* Adding `tabicl_all` at weight `0.25` to `S_f3b` lifted public AUC by **`+0.00082`** (`0.65321 → 0.65403`).

---

## Key Results & Honest Reporting

| Milestone | CV AUC | Public AUC | Notes |
|---|---|---|---|
| Raw `LightGBM` baseline | `0.64844` | — | Numeric raw baseline (`0.64863` native cat.; `XGBoost` `0.64741`) |
| `F_ord_add` (ordinal stability encoding) | `0.65451` | `0.65311` | Pre-peer-deviation fixed family blend |
| `S_f3` → `S_f5` → `S_f3b` | `0.65567` | `0.65321` | `+0.00116` CV AUC across 3 peer-deviation stages (`5/5` folds each) |
| `final_1` (`0.75 × S + 0.25 × tabicl_allc`) | **`0.65602`** | **`0.65403`** | Passes `S5` (`+0.00009`, $t = 3.18$, `5/5` folds vs predecessor) |
| `final_2` (7-member hedge) | **`0.65674`** | `0.65380` | Passes `S5` (`+0.00010`, $t = 2.12$, `4/5` folds vs predecessor) |

* **Final result:** 40th on the private leaderboard (top 30 advanced), up from 57th of 102 scored teams on the public leaderboard at close. The technical report was written before the private results, so it only covers the public ranking.
* **Rejected ideas reported with evidence:** Credit-ratio transforms alone, pair counts, target-encoded kNN/Bayesian features, OpenFE search (`F4`, rejected because gain matched selection optimism), monotone constraints, and stacking meta-learners all failed validation checks and were excluded.
* **Nested weight-selection audit (`N1`, `N2`):** Found no further gain (`+0.00006`, $t = 0.60$, `3/5` for `N1`; `+0.00000` for `N2`), confirming late-stage gains honestly at the $10^{-4}$ scale.

---

## Engineering & Reproducibility

* **Deterministic rebuilds:** Finals rebuild from frozen prediction pools with matching MD5 checksums (`final_1` `b7c2e099...`, `final_2` `2d34b25d...`).
* **Test suite:** `877` synthetic-data unit tests pass (`8` skipped).
* **Operational guards:** Automated thermal guard (pauses at `≥ 90 °C`, stops at `95 °C`, resumes at `≤ 85 °C`) and memory guard (`≥ 5–6.6 GB` free commit to start, stops newest job below `3 GB`).
* **Environment:** `Python 3.12.16` · `lightgbm 4.7.0` · `catboost 1.2.10` · `xgboost 3.4.1` · `scikit-learn 1.9.1` · `torch 2.11.0+cu128` · `pytabkit 1.8.0` · `tabicl 2.2.0`

---

## Author

**Chawan Thephasdin Na Ayuthaya** (Lead Author) — designed and built the end-to-end pipeline, feature engineering (including peer-deviation families), pre-registered validation protocol, model training and ensembling, reproducibility and monitoring tooling, and wrote the technical report.
