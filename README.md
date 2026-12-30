# EXPIRY: Does Recourse Expire?

Code for the paper *EXPIRY: Does Recourse Expire? Measuring and Certifying the
Temporal Validity of Algorithmic Recourse under Model Retraining*.

A denied applicant acts on recourse over months, while the lender keeps
retraining its model. This repository

1. **measures** how fast recourse stops being valid under rolling retraining,
2. **certifies** "valid through the next *k* periods" with a risk-controlled
   margin threshold calibrated on realized model transitions, and
3. **generates** recourse that satisfies the certificate.

## Layout

```
expiry/                 library
  retrain.py            rolling retraining regimes and model sequences
  generators.py         DiCE, Feature-Tweaking-style, NICE-style, ROAR-style,
                        BetaRCE-style generators
  metrics.py            validity, lifetime, conformal quantile, reason codes
  harness.py            sampling of denied applicants, paired generator runs
  lc.py acs.py freddie.py   dataset loaders
scripts/                one script per experiment
data/                   datasets go here (not included)
results/ figures/       created by the scripts
```

## Setup

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

LightGBM needs an OpenMP runtime. On macOS, install it with `brew install libomp`.

## Data

No dataset is redistributed here.

**Lending Club** (main experiments). Download the CSV from Zenodo record
[11295916](https://zenodo.org/records/11295916) (CC-BY-4.0) and save it as
`data/lc_granting.csv` (original name `LC_loans_granting_model_dataset.csv`). MD5: `b019384d6bc65bf2a3e839362e4ff502`, 1,347,681 rows.

**ACS PUMS** (generality check). Run `python download_acs.py` from `scripts/`.
It fetches California and Texas, 2014-2023 without 2020, through folktables.

**Freddie Mac** (crisis stress test). Register for the
[Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset),
download the *Standard* files `historical_data_YYYYQn.zip` for 2004Q1-2013Q4 and
2018Q1-2022Q4, and place the zips, unextracted, in `data/freddie/raw/`.
`python e8_freddie.py --selftest` checks this pipeline on synthetic files
without the real data.

## Running

Run scripts from `scripts/`, in the order below. Later scripts read the results
of earlier ones.

```bash
cd scripts
python e1_lc.py
```

| Step | Script | Needs | Produces in the paper |
|---|---|---|---|
| 1 | `e1_lc.py` | LC data | Table 1, invalidation by generator |
| 2 | `e1b_analysis.py` | 1 | Q1 text: cutoff-policy share, cluster CIs, margin deciles and AUC |
| 3 | `e2_lc.py` | LC data | Table 2, regime lifetime map |
| 4 | `e3_lc.py`, then `e3b_lc.py` | 1 | certificate thresholds |
| 5 | `e3d_cluster_ci.py` | 1 | Table 3, coverage with cluster CIs |
| 6 | `e7_stress_lc.py` | 1 | 2016 governance-shock window |
| 7 | `u1_break_lc.py` | 1 | model-class swap and cutoff switch |
| 8 | `u1b_cadence_break.py` | 1, 3 | cadence switch |
| 9 | `e3c_online.py` | 1, 6, 7 | walk-forward recalibration |
| 10 | `e4_lc.py`, then `e4b_lc.py` | 4 | cost-longevity frontier, ROAR and BetaRCE arms |
| 11 | `u6_certifiable.py` | 4 | attainability and cost of certified recourse |
| 12 | `e4c_margin_ablation.py`, `e9_at_threshold.py` | 4, 11 | tuned-buffer ablation, at-threshold recalibration |
| 13 | `s2_roar_sanity.py` | 10 | ROAR on a logistic scorer |
| 14 | `e5_lc.py` | LC data | reason-code expiry |
| 15 | `u7_refit_placebo.py` | 1, 14 | same-data refit placebo |
| 16 | `a1a2_robustness.py`, `b1b2_robustness.py` | LC data | seeds, denial threshold, logistic scorer, re-tuning |
| 17 | `fig1_overview.py`, `paper_figures.py` | 4, 6, 7, 10, 14 | figures |
| 18 | `e6_acs.py`, then `u8_group_expiry.py` | ACS data | ACS generality, group gaps |
| 19 | `e8_freddie.py`, `e8b_covid_n1000.py`, `e8c_calm_calibrated.py` | Freddie data | crisis stress test |

Each script writes JSON, CSV or parquet files to `results/`. Trained model
sequences are cached in `results/cache/`, and long scripts save one part file per
issuance quarter, so an interrupted run resumes. Delete `results/` after changing
code or data, because cached parts are reused as they are.

DiCE dominates the runtime of `e1_lc.py`, at several minutes per issuance quarter
on a laptop.

## Reproducibility

Data sampling, model training and every generator are seeded. dice-ml draws from
the global random state, so `dice_generate` seeds that state per applicant from
(seed, issuance quarter, row). It does not use dice-ml's own `random_seed`
argument, which re-seeds numpy before every continuous feature and thereby
correlates the sampled features.

Results that pool all four generators depend on the DiCE draw. Over three
independent draws, with everything else fixed:

| Quantity | Range |
|---|---|
| DiCE invalidation at 8 quarters | 19.8-20.1% |
| Through-8 coverage, risk-controlled | 93.2-93.7% |
| Through-8 coverage, per-horizon conformal | 78.7-79.5% |
| Lowest 95% CI bound over horizons, risk-controlled | 90.3-92.1% |

Validity is always judged by the deployed model sequence, never by loan outcomes.
Quarters are indexed as `year * 4 + (quarter - 1)`.
