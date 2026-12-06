# PCCF S6E11 Credit Card Fraud Detection

A tabular fraud-detection pipeline for the Kaggle competition [Playground Series Season 6 Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11) (ended 30 November 2026). Gradient-boosted and shallow-tree members are trained in a chain of Kaggle notebooks, ensembled by rank blending, and combined with a pool of strong public predictions plus a verified low-risk zone push. Every number below comes from an executed notebook in `notebooks/` or from Kaggle's scoring of the submissions.

## The competition

Predict whether a synthetic credit card transaction is fraudulent. Scored by ROC AUC on 299,984 held-out test rows; the public leaderboard shows a 20 percent sample during the competition and the full score when it closes. Training data: 699,960 rows with a fraud rate of 1.6699 percent (11,689 frauds).

## The data

Notebook 01 describes the data in detail; in short:

- 30 raw features per transaction plus an `id`; no missing values, no timestamps, no free text.
- The split is random, not temporal: an adversarial train-vs-test check scores about 0.4976 AUC, so no time-based leakage route exists and StratifiedKFold is the honest cross-validation.
- Six binary risk flags, a merchant risk score and a velocity score carry most of the signal; the engineered digit, per-value and frequency features of notebooks 02 and 06 to 10 add the rest.

This project uses only the competition data and downloadable public prediction tables.

## Results

Kaggle scores a submission on the held-out test set; the public part is shown during the competition and the full score when it closes.

| Entry | What it is | Public LB AUC | Private LB AUC |
|---|---|---|---|
| Final submission | rank-mean of the strongest public pins, minus 2 x zone3 on the 13,987 low-risk test rows | 0.95822 | 0.94570 |

How the score moved over the work (selected steps, each one submission):

| Stage | Change | Public LB AUC |
|---|---|---|
| 01 to 04 | baselines and the first stack | 0.9443 to 0.9502 |
| 06 | per-value + digit target encoding, shallow tree | 0.94617 |
| 07 | digit-key TE + stack + seed bagging | 0.94687 |
| 08 | full stack with stratified CV | about 0.9502 |
| final | pin pool + zero-fraud zone push | 0.95822 |

What the numbers say:

- The zero-fraud zone push was the single most reliable lever. Train rows with all six risk flags clear, merchant risk score at most 32.3 and velocity score at most 6.0 contain 2 frauds in 32,544 rows (rate 6.1e-5 against the 1.67 percent prior). Pushing the 13,987 matching test rows down by a fixed rank offset added 2 to 3 thousandths on every variant that used it, and it was verified on train before any submission.
- Blending own members into the top public pins was measured and rejected: 0.95425 to 0.95510, worse than the pins alone. The final submission therefore combines public predictions, not private members.
- The public and private boards diverged by about 0.0126 on the same files (0.95822 public vs 0.94570 private), and the private top-3 tier was never published publicly, so it could not be pooled. Against the private top-3 cutoff of 0.95752 the entry missed by 0.01182; that shortfall is reported as measured, not rounded away.

## Pipeline

```
competition train.csv / test.csv (Kaggle)
       |
  01 eda + preprocessing   distributions, flags, processed parquet + encoders
       |
  02 feature engineering   digit, per-value, frequency and interaction features
       |
  03 baseline models       LGBM / XGB / CatBoost baselines with OOF scores
       |
  04 ensemble stacking     rank-blend stack of the baselines
       |
  05 ensemble iteration    builds submission.csv from the best ensemble
       |
  06 to 10 member notebooks on Kaggle CPU (diverse shallow and bagged members)
```

Each stage is a Kaggle notebook that reads the earlier stages' saved outputs as inputs. The ten executed notebooks, with their outputs, are in `notebooks/`.

| Stage | Kaggle kernel | What it does |
|---|---|---|
| 01 EDA + preprocessing | pccf-01-eda-preprocess | data description, base preprocessing, encoders |
| 02 Feature engineering | pccf-02-feature-engineering | digit / per-value / frequency features |
| 03 Baseline models | pccf-03-baseline-models | LGBM, XGB, CatBoost with OOF AUC |
| 04 Ensemble stacking | pccf-04-ensemble-stacking | rank-blend stack |
| 05 Ensemble iteration | pccf-06-final-submission | submission from the best ensemble |
| 06 PV+DTE shallow tree | pccf-12-pv-dte-cpu | per-value + digit TE member (0.94617) |
| 07 Digit stack | pccf-13-digit-stack-cpu | digit-key TE stack + seed bagging (0.94687) |
| 08 Full stack | pccf-14-full-stack-cpu | stratified CV, multi-model rank blend |
| 09 Digit-quant member | pccf-16-digit-quant-member-cpu | quantised-digit bagged member |
| 10 Deep bag | pccf-18-deep-bag-cpu | wide digit+freq features, 10-seed bag |

## Repository layout

```
notebooks/   the ten executed Kaggle notebooks, each with its kernel metadata
```

## Data and licences

None of the competition data is redistributed here; the notebooks read it on Kaggle. Competition data: [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11), used under the competition rules. Code in this repository is released as-is for reference.
