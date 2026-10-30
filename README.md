# Home Credit Default Risk — End-to-End ML Project

Predict the **probability that a loan applicant will have payment difficulties**, using the 7 relational tables of the Home Credit Default Risk dataset. The project runs end to end: EDA, multi-table feature engineering, model comparison and tuning, threshold and cost analysis, a fairness check, a FastAPI service, pytest and Docker.

> **Disclaimer.** The model gives a statistical risk estimate built for learning purposes. It is **not** a lending decision and isn't suitable for approving or rejecting real credit applications.

---

## 1. Problem statement

| | |
|---|---|
| Target | `TARGET` in `application_train.csv` |
| `TARGET = 1` | The client had **payment difficulties**: a late payment of more than X days on at least one of the first Y instalments |
| `TARGET = 0` | No recorded payment difficulties |
| Task | Binary classification that outputs `default_probability` |
| Class balance | 282,686 zeros and 24,825 ones, so **8.07% positive** (imbalanced) |

The label is **not** loan approval. Every applicant in the data already received a loan, and the question is whether they then struggled to repay it.

**Error costs in this context:**
* **False negative:** the model says "low risk" for a client who will struggle. The lender extends credit that isn't repaid, so the cost is a credit loss.
* **False positive:** the model flags a client who would have repaid. A good customer is rejected or gets worse terms, so the costs are lost revenue and unfair treatment.

Missing a defaulter usually costs more than a lost sale. That is why the project reports recall, precision, PR-AUC and a cost curve instead of relying on accuracy. Predicting "0" for everyone already scores 91.9% accuracy.

## 2. Dataset: tables and relationships

`data/raw/` holds the original files, which are not modified.

| File | Rows | Cols | Grain / key |
|---|---:|---:|---|
| application_train.csv | 307,511 | 122 | 1 row per `SK_ID_CURR` (has TARGET) |
| application_test.csv | 48,744 | 121 | 1 row per `SK_ID_CURR` (**no** TARGET, unlabelled) |
| bureau.csv | 1,716,428 | 17 | credits at other lenders; `SK_ID_BUREAU` → `SK_ID_CURR` |
| bureau_balance.csv | 27,299,925 | 3 | monthly status per `SK_ID_BUREAU` |
| previous_application.csv | 1,670,214 | 37 | earlier Home Credit applications; `SK_ID_PREV` → `SK_ID_CURR` |
| POS_CASH_balance.csv | 10,001,358 | 8 | monthly snapshots per `SK_ID_PREV` |
| installments_payments.csv | 13,605,401 | 8 | one row per instalment paid |
| credit_card_balance.csv | 3,840,312 | 23 | monthly card balances per `SK_ID_PREV` |
| HomeCredit_columns_description.csv | 219 | 5 | data dictionary |
| sample_submission.csv | 48,744 | 2 | Kaggle submission format (not used) |

**7 tables, 10 files.** The dataset has **7 logical relational tables** spread over **10 files**:
* `application_train.csv` and `application_test.csv` are two parts of one table, `application`. Train is labelled and test is not.
* The other 6 tables (bureau, bureau_balance, previous_application, POS_CASH_balance, installments_payments, credit_card_balance) are one file each. So the 7 tables take up 8 data files.
* The remaining 2 files are auxiliary: the data dictionary and the Kaggle submission template. Neither is used as model input.

```
application_{train|test}  (SK_ID_CURR)
 ├── bureau (SK_ID_CURR, SK_ID_BUREAU) ── bureau_balance (SK_ID_BUREAU)
 ├── previous_application (SK_ID_CURR, SK_ID_PREV)
 ├── POS_CASH_balance (SK_ID_PREV, SK_ID_CURR)
 ├── installments_payments (SK_ID_PREV, SK_ID_CURR)
 └── credit_card_balance (SK_ID_PREV, SK_ID_CURR)
```

All history tables are **one-to-many**. Each one is aggregated to **one row per `SK_ID_CURR`** before joining. Every join uses `validate="one_to_one"` and asserts that the row count is unchanged. The final table has 307,511 rows and 202 columns, so every applicant appears exactly once. No aggregation touches `TARGET`.

## 3. Technologies and why

| Tool | Purpose |
|---|---|
| **Pandas / NumPy** | Loading with `usecols` and compact dtypes, chunked CSV reading, group-by aggregation, ratios |
| **scikit-learn** | `Pipeline`, `ColumnTransformer`, imputers, encoders, scalers, models, CV, `RandomizedSearchCV`, `permutation_importance` |
| **PyArrow (Parquet)** | Caching the aggregated feature tables, so a rebuild takes seconds instead of about 3 minutes |
| **Matplotlib / Seaborn** | EDA and evaluation plots |
| **Jupyter** | The EDA and results notebook |
| **FastAPI + Pydantic** | REST API with validation generated from the model metadata |
| **joblib** | Saving and loading the fitted pipeline |
| **pytest + TestClient** | API, model and feature tests |
| **Docker** | A reproducible, slim runtime image for the API |

SQL and databases aren't used. The whole data workflow is Pandas, NumPy and scikit-learn.

## 4. Project structure

```
├── data/raw/                  original CSVs (git-ignored)
├── data/processed/            cached Parquet aggregates + feature tables (generated)
├── notebooks/01_eda_and_modeling.ipynb
├── src/
│   ├── config.py              paths, seeds, thresholds
│   ├── data_processing.py     loading, row cleaning, 5 aggregators, join -> feature table
│   ├── features.py            column-selection rules + in-pipeline feature engineering
│   ├── pipeline.py            ColumnTransformer + model factory -> sklearn Pipeline
│   ├── evaluate.py            metrics, threshold, cost curve, fairness, plots
│   ├── train.py               the full experiment + training script
│   ├── predict.py             load once, validate input, score (CLI + library)
│   ├── train_application_model.py  application-only fallback model (training + evaluation)
│   ├── stress_test.py         read-only missing-history evaluation of the saved model
│   └── calibration_report.py  read-only per-group calibration of the served models
├── app/main.py                FastAPI service
├── tests/                     pytest suite
├── models/                    model.joblib + metadata.json (served), application_model.joblib + application_metadata.json (fallback), full_model.joblib (generated, git-ignored)
├── reports/                   experiments.csv, test_metrics.json, fairness_*.csv, figures/
├── examples/                  sample API request/response
├── Dockerfile, .dockerignore, requirements.txt, requirements-api.txt, run_all.ps1
```

## 5. EDA findings

These come from `notebooks/01_eda_and_modeling.ipynb`, which uses actual outputs only.

* **Keys and relationships.** All IDs are unique and there is no train/test overlap.
  * Applicants have on average 5.6 bureau credits and 4.9 previous applications.
  * 85.7% have at least one bureau record and 94.7% have at least one previous application.
  * Only 45.1% of bureau credits have monthly `bureau_balance` rows.
* **Imbalance.** Only 8.07% of applicants are positive, so the project uses ROC-AUC and PR-AUC, stratified splits and a tuned threshold.
* **Missing values.** 67 of 122 application columns have gaps, and 17 are more than 60% missing. Section 6 explains why only 6 of those 17 are removed by the missing-value rule. Missingness is *informative*: without `EXT_SOURCE_3` the default rate is 9.3%, against 7.8% with it.
* **Anomalies.**
  * `DAYS_EMPLOYED = 365243` appears in 55,374 rows (18%), almost all pensioners. That group's default rate is 5.4% vs 8.7%, so the value becomes NaN plus a flag.
  * `CODE_GENDER = 'XNA'` appears in 4 rows, which are dropped.
  * The maximum income is 117M while the 99.9th percentile is 900k. The row is kept, since trees are insensitive to scale.
* **Signals.**
  * The external scores are strongest. The default rate falls from 18.4% in the lowest `EXT_SOURCE_2` decile to 3.0% in the highest.
  * Age matters too: 11.6% for the youngest decile vs 4.9% for the oldest.
  * Occupation spans 4.8% (accountants) to 17.2% (low-skill laborers).
  * No single feature has a Spearman |ρ| above 0.17 with the target, so risk comes from many weak signals.
* **History tables.**
  * Credit-card utilisation (Spearman 0.127) is almost as predictive as the external scores.
  * Applicants with no bureau record default more often (10.1% vs 7.7%).
  * Applicants with no previous application default *less* often (6.0% vs 8.2%).

## 6. Data preparation and feature engineering

| Step | Decision and reason | Effect (training split) |
|---|---|---|
| Rows | Drop only invalid `CODE_GENDER='XNA'` | 4 of 307,511 rows dropped |
| Split | Stratified 80/20 train/test (seed 42). Each applicant appears once and there are no absolute dates, so no group or time split is needed. | 246,005 train / 61,502 test |
| Duplicates | `_MODE`/`_MEDI` building columns duplicate `_AVG` | 28 columns dropped |
| Sparse columns | Drop application columns >60% missing, except `EXT_SOURCE_1` and `OWN_CAR_AGE` | 6 columns dropped (see below) |
| Structural missingness | History aggregates (`CC_*`, `BUREAU_BB_*`) are NaN when the applicant has no card or record. They are **kept** because a CV experiment showed +0.0023 AUC (0.7799 → 0.7823). | 16 columns kept |
| Near-constant | `FLAG_MOBIL`, `FLAG_DOCUMENT_2/4/7/10/12/17/19/20/21` (>99.9% one value) | 10 columns dropped |
| Protected attribute | `CODE_GENDER` is excluded as an input and used only for the fairness check | 1 column |
| Aggregation | 5 aggregators produce 80 history features (counts, sums, means, DPD shares, late days, payment ratio, utilisation, refusal rate). Counts are filled with 0 when there's no history, and ratios stay NaN. | 307,511 × 202 table |
| Engineered (in pipeline) | Credit/income, annuity/income, payment rate, credit/goods, income per family member, age and employment years, employed/age, `DAYS_EMPLOYED_ANOMALY`, `EXT_SOURCE` mean/min/#missing | Same code at training and in the API |
| Preprocessing | `ColumnTransformer`. Numeric: passthrough for HistGradientBoosting (native NaN), median imputation for the other trees, median + missing indicators + scaler for LR. Categorical: constant imputation + `OneHotEncoder(min_frequency=0.005, handle_unknown="infrequent_if_exist")`. | Fitted on training folds only |

**From 17 sparse columns to 6 removed.** The 17 application columns that are more than 60% missing break down as follows. The source is `reports/data_cleaning.json`, and the rates are the same on the full file and on the training split.
* **15 building-information columns:** `COMMONAREA`, `NONLIVINGAPARTMENTS`, `LIVINGAPARTMENTS`, `FLOORSMIN` and `YEARS_BUILD`, each in `_AVG`, `_MODE` and `_MEDI` versions, 66–70% missing.
  * The 10 `_MODE`/`_MEDI` versions are removed first by the duplicate rule, so they are counted in the 28 duplicates.
  * The 5 `_AVG` versions are then removed by the missing-value rule.
* **`FONDKAPREMONT_MODE`** (68% missing) has no `_AVG` twin, so the missing-value rule removes it. That makes **6** removals by this rule.
* **`OWN_CAR_AGE`** (66% missing) is **kept** on purpose. It is NaN when the applicant has no car, so the gap carries information.
* `EXT_SOURCE_1` is on the keep list too, but at 56% missing it is below the threshold anyway.

The final full model uses **155 raw inputs**: 75 from the application table and 80 from history.

## 7. Model comparison

All rows are 3-fold stratified CV on the 246,005 training rows, in `reports/experiments.csv`. The OOF columns use each model's own F1-optimal threshold, chosen on its out-of-fold predictions.

| Experiment | Inputs | CV ROC-AUC | CV PR-AUC | OOF precision | OOF recall | OOF F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: Logistic Regression (balanced, quantile scaler) | 139 | 0.7647 ± 0.0015 | 0.2474 | 0.253 | 0.411 | 0.313 |
| Baseline: Decision Tree (depth 8) | 139 | 0.7192 ± 0.0015 | 0.1983 | 0.215 | 0.370 | 0.272 |
| Baseline: Random Forest (200 trees) | 139 | 0.7597 ± 0.0022 | 0.2410 | 0.239 | 0.427 | 0.307 |
| Baseline: HistGradientBoosting | 139 | 0.7776 ± 0.0029 | 0.2670 | 0.253 | 0.461 | 0.327 |
| Experiment: LR with StandardScaler | 139 | 0.7670 ± 0.0012 | 0.2466 | 0.246 | 0.433 | 0.314 |
| Experiment: HGB, **application table only** | 75 | 0.7596 ± 0.0016 | 0.2422 | 0.241 | 0.426 | 0.308 |
| Tuned HGB (RandomizedSearchCV, 12 configs × 3 folds) | 139 | 0.7799 ± 0.0031 | 0.2684 | 0.275 | 0.409 | 0.329 |
| **Tuned HGB + sparse history kept (final full model)** | 155 | **0.7823 ± 0.0030** | **0.2733** | 0.275 | 0.419 | 0.332 |
| **Compact HGB, top 25 raw inputs (served by the API)** | 25 | 0.7761 ± 0.0024 | 0.2610 | 0.262 | 0.427 | 0.325 |

**Takeaways:**
* **Gradient boosting won.** It handles NaN natively, captures non-linear effects and interactions, and needs no scaling.
* **Joining the six history tables is worth +0.018 AUC** (0.7596 → 0.7776).
* **Tuning gave only a small gain of +0.0023.** The defaults were already good. The best settings were `learning_rate=0.03`, `max_leaf_nodes=63`, `min_samples_leaf=400`, `max_features=0.8` and `class_weight=None`.
* LR's `C` grid barely moves the score (0.7647–0.7648).
* `class_weight="balanced"` didn't beat the unweighted model for HGB. The unweighted model keeps probabilities calibrated, and the threshold handles the imbalance instead.
* **Compact vs full:** the compact model scores 0.0062 lower CV ROC-AUC (0.7761 vs 0.7823) and 0.0123 lower CV PR-AUC (0.2610 vs 0.2733). In exchange it needs 25 inputs instead of 155. It still scores 0.0165 ROC-AUC above the 75-input application-only HGB (0.7596).

The compact features were chosen by **permutation importance on a validation split carved out of the training data**, so the test set was never used:

`EXT_SOURCE_2, EXT_SOURCE_3, AMT_ANNUITY, EXT_SOURCE_1, AMT_CREDIT, AMT_GOODS_PRICE, POS_CNT_INSTALMENT_FUTURE_MEAN, INST_LATE_SHARE, DAYS_EMPLOYED, DAYS_BIRTH, OCCUPATION_TYPE, NAME_FAMILY_STATUS, PREV_CREDIT_TO_APPLICATION_MEAN, OWN_CAR_AGE, NAME_EDUCATION_TYPE, BUREAU_AMT_CREDIT_MAX_OVERDUE_MAX, CC_CNT_DRAWINGS_CURRENT_MEAN, DAYS_ID_PUBLISH, BUREAU_DAYS_CREDIT_MAX, INST_DAYS_LATE_MEAN, PREV_AMT_ANNUITY_MEAN, INST_AMT_PAYMENT_SUM, BUREAU_DAYS_CREDIT_ENDDATE_MAX, PREV_REFUSAL_RATE, INST_PAYMENT_SHORTFALL_MAX`

**The compact model is not an application-only model.** 13 of its 25 inputs come from the application form. The other **12 are historical aggregates** from the history tables:
* 3 from bureau: `BUREAU_*`
* 3 from previous applications: `PREV_*`
* 1 from POS/cash: `POS_*`
* 4 from instalments: `INST_*`
* 1 from credit cards: `CC_*`

These features need the applicant's credit history to compute, which a new applicant typing values into an API usually can't supply. Section 11 explains how the API handles them when they're absent, and Section 8 measures what happens to predictions.

## 8. Final test-set evaluation

The 61,502-row test set was used **once**, after every decision had been made. The numbers come from `reports/test_metrics.json`.

| Model | Threshold (from OOF) | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR baseline | 0.684 | 0.7691 | 0.2558 | 0.855 | 0.254 | 0.410 | 0.313 | 2,035 | 5,984 | 2,930 | 50,553 |
| Full HGB (155 inputs) | 0.167 | **0.7864** | **0.2879** | 0.866 | 0.282 | 0.431 | 0.341 | 2,141 | 5,439 | 2,824 | 51,098 |
| **Compact HGB (25 inputs, API)** | **0.162** | 0.7796 | 0.2693 | 0.859 | 0.271 | 0.441 | 0.335 | 2,188 | 5,900 | 2,777 | 50,637 |
| Compact HGB, cost-optimal threshold | 0.170 | 0.7796 | 0.2693 | 0.864 | 0.276 | 0.418 | 0.333 | 2,077 | 5,449 | 2,888 | 51,088 |

**Selected model: the compact HistGradientBoosting.**
* Its test ROC-AUC is **0.0068 lower** than the full model's (0.7796 vs 0.7864), and its PR-AUC is **0.0186 lower** (0.2693 vs 0.2879). In return it needs 25 inputs instead of 155. Note that ROC-AUC differences are measured on a scale where 0.5 is random, so they shouldn't be read as percentages.
* It beats the LR baseline on every metric. Its ROC-AUC is 0.0105 higher and its PR-AUC 0.0135 higher.
* Overall, its probabilities track the observed rates. The calibration curve in `reports/figures/calibration.png` lies close to the diagonal, and the mean predicted probability on test is 8.01% against an observed rate of 8.07%.

Test scores are slightly above the CV scores. A likely reason is that the final models train on all 246k training rows, while each CV fold trains on about 164k. The gap is small and points in the expected direction. It is not evidence of overfitting to the validation folds.

**What this means in practice.** At the served threshold, the model flags 13.1% of applicants and catches **44% of the clients who later had payment difficulties**. About 1 in 3.7 flagged applicants actually defaults. With 2,777 false negatives against 5,900 false positives, a lender would use this as a *screening signal* for extra review, not as an automatic decision.

**Thresholds.**
* The served threshold maximises F1 on out-of-fold predictions.
* With an *illustrative* cost ratio of FN:FP = 5:1, the cost-optimal threshold is 0.17. That is close to the theoretical 1/(1+5) ≈ 0.167 for calibrated probabilities, and both are stored in `metadata.json`.
* The class-weighted LR needs a threshold of about 0.68 because class weights inflate its probabilities.

**Figures** in `reports/figures/`:
* `roc_pr_curves.png`
* `calibration.png`
* `confusion_matrix_compact.png` and `confusion_matrix_full.png`
* `cost_curve.png`
* `permutation_importance.png`

### Fairness check (test set, compact model)

| Group | n | Actual default rate | Mean predicted | Flagged | Recall (TPR) | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Women | 40,544 | 7.0% | 7.2% | 10.9% | 40.4% | 8.7% | 0.777 |
| Men | 20,958 | 10.2% | 9.5% | 17.4% | 48.9% | 13.9% | 0.774 |
| Age < 30 | 8,953 | 11.2% | 11.6% | 24.2% | 54.2% | 20.4% | 0.748 |
| Age 60+ | 7,152 | 5.0% | 4.9% | 4.0% | 20.7% | 3.1% | 0.744 |

`CODE_GENDER` is not a model input, but outcomes still differ by group because base rates differ and correlated features act as proxies:
* **Ranking quality (ROC-AUC).**
  * By gender it is similar: 0.777 for women and 0.774 for men.
  * By age it is **not** uniform. Across all five bands in `reports/fairness_age_band.csv` it runs from 0.744 to 0.789. The youngest band (<30, 0.748) and the oldest (60+, 0.744) are ranked worst, against 0.765–0.789 for ages 30–59.
* **Calibration** is measured per group in `reports/calibration_by_group.csv`, with the method and per-bin values in `calibration_by_group.json`. Both are written by `python -m src.calibration_report`, which rebuilds the test split from the saved models and confirms they reproduce the saved test predictions.

  | Compact model, test set | Predicted − observed rate | ECE (10 bins) | Calibration slope | Calibration intercept |
  |---|---:|---:|---:|---:|
  | Overall | −0.06 pp | 0.0019 | 0.996 | 0.002 |
  | Women / men | +0.25 / −0.68 pp | 0.0032 / 0.0068 | 0.992 / 0.983 | −0.059 / 0.053 |
  | Age <30 / 30–39 / 40–49 / 50–59 / 60+ | +0.39 / −0.21 / +0.02 / −0.23 / −0.14 pp | 0.0039–0.0088 | 0.946–1.042 | −0.136 to 0.083 |

  * Every group's mean prediction is within 0.7 percentage points of its observed rate. The largest gap is a slight under-prediction for men.
  * All slopes are within about 0.05 of 1. The under-30 slope of 0.946 is the lowest, meaning its predictions are slightly too spread out.
  * The application-only fallback model shows the same pattern: ECE 0.0029 overall and 0.0041–0.0091 by group, slopes 0.976–1.041.
  * Groups are smaller than the whole test set, so their estimates are noisier. These numbers show close calibration in every group, but they are not a formal test that calibration is equal.
* **Flag rates and false-positive rates differ a lot**, especially by age, from 24.2% / 20.4% for under-30s to 4.0% / 3.1% for 60+. This is the expected consequence of different base rates under a single threshold. When base rates differ, a model can't be both calibrated and have equal error rates across groups.

Age (`DAYS_BIRTH`) and `NAME_FAMILY_STATUS` are inputs, and their use in credit decisions is restricted in many jurisdictions. A real system would need legal review and mitigation, for example removing those features or using group-aware thresholds. All age bands are in `reports/fairness_age_band.csv`.

### Compact model without history inputs (stress test, no retraining)

This test uses the saved `models/model.joblib` unchanged. I rebuilt the same 61,502-row test split with seed 42, confirmed that the model reproduces the saved test probabilities exactly, and scored it twice:
* **As trained:** with each applicant's real history values.
* **History blanked:** with all 12 history inputs set to missing, as an API caller who omits them would send.

The 13 application inputs were left unchanged. Every number in this subsection comes from `reports/stress_test_missing_history.json`. That file is written by `python -m src.stress_test`, a read-only script that never overwrites an existing result unless you pass `--overwrite`. The file records the method, the blanked features for each condition, the full metrics, risk-band transitions and calibration by decile.

| Test set (n = 61,502), threshold 0.162 | ROC-AUC | PR-AUC | Precision | Recall | F1 | Flagged | Mean predicted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact model, real history (reported result) | 0.7796 | 0.2693 | 0.271 | 0.441 | 0.335 | 13.1% | 8.0% |
| Compact model, 12 history inputs blanked | 0.7523 | 0.2451 | 0.235 | 0.435 | 0.305 | 15.0% | 8.9% |

How the predictions changed for individual applicants:
* The median absolute change in `default_probability` is 0.019, and 10% of applicants move by more than 0.074.
* 18.9% of applicants move by more than 0.05.
* 64% get a *higher* probability.
* **8.0% switch predicted class** at the served threshold. Of the 8,088 applicants originally flagged high, 1,905 drop to medium or low, and 3,010 others move up to high.
* Calibration by decile becomes slightly pessimistic: mean predicted 8.9% against an observed 8.1%.
* One example: `examples/predict_request.json` scores 0.033 with its history values and 0.062 with the 12 history fields removed.

The report also covers **partial history**, with one source table blanked at a time, and a **required-only** request:

| Inputs blanked (test set) | ROC-AUC | PR-AUC | F1 | Flagged |
|---|---:|---:|---:|---:|
| Bureau only (3) | 0.7731 | 0.2614 | 0.320 | 16.1% |
| Previous applications only (3) | 0.7744 | 0.2669 | 0.329 | 11.8% |
| POS/cash only (1) | 0.7752 | 0.2638 | 0.324 | 13.0% |
| Instalments only (4) | 0.7708 | 0.2576 | 0.320 | 15.3% |
| Credit card only (1) | 0.7762 | 0.2657 | 0.332 | 12.1% |
| All 17 optional fields (only the 8 required sent) | 0.6654 | 0.1602 | 0.191 | 5.9% |

A request with only the required fields loses most of the model's ranking ability, so it should be treated as a weak estimate. The 17 optional fields include the external scores.

**What this shows.** The stress test measures how the compact model behaves when history is missing. Blanking all 12 inputs together is rare in training: only 432 test applicants (0.7%) genuinely have none of them. So the compact model sees an unusual input pattern and treats every omitted field as "no record". That motivated a separately trained fallback model, described next.

### Application-only fallback model

`python -m src.train_application_model` trains a HistGradientBoosting model on **application inputs only**. It adds new files and changes no existing model or result:
* `models/application_model.joblib` and `models/application_metadata.json`
* `reports/application_model_experiments.csv` and `reports/application_model_evaluation.json`

It reuses the compact model's tuned settings (no new search), the same cleaning and CV folds, and the same test split. Feature choices use training data only.
* **Served fallback:** the 13 application inputs the API schema already accepts. This was fixed before any test evaluation, because the API doesn't collect other fields.
* **Comparison variants:** the top 25 of the 75 application columns, chosen by permutation importance on a training-only validation split, and all 75 columns with the tuned settings.

| Application-only experiment (3-fold CV) | Inputs | CV ROC-AUC | CV PR-AUC |
|---|---:|---:|---:|
| **13 API application inputs (served fallback)** | 13 | **0.7586 ± 0.0023** | 0.2397 |
| Top 25 of 75 application inputs | 25 | 0.7613 ± 0.0027 | 0.2448 |
| All 75 application inputs, tuned settings | 75 | 0.7615 ± 0.0021 | 0.2443 |

The extra 12–62 application columns add less than 0.003 CV AUC. The 13 fields the API already collects capture almost all of the application-only signal.

**Test set (n = 61,502), same inputs given to both models:**

| Input condition | Compact model | Application-only fallback | Difference |
|---|---:|---:|---:|
| No history, 13 application inputs given | 0.7523 | **0.7657** | +0.0134 |
| No history, no external scores | 0.6675 | **0.6929** | +0.0254 |
| Only the 8 required fields | 0.6654 | **0.6905** | +0.0251 |
| *Reference:* full inputs, compact model | 0.7796 | — | |
| *Reference:* history given, no external scores, compact model | 0.7251 | — | |
| *Reference:* top-25 application-only variant (needs fields the API lacks) | — | 0.7662 | |

The table shows ROC-AUC. In the main condition, the fallback's PR-AUC is 0.2567 against 0.2451, and its F1 at its own out-of-fold threshold (0.153) is 0.316 against 0.305. It is well calibrated: mean predicted 8.02% against 8.07% observed.

**Caveat.** On the 432 test applicants who genuinely have no history, the compact model ranks slightly better (ROC-AUC 0.789 vs 0.775). The fallback's PR-AUC there is higher (0.315 vs 0.293). With only 32 defaulters in that group, the difference is within noise. Still, the API can't tell "no history" apart from "history not sent", and the fallback doesn't assume "no record", so it is the safer choice when no history field arrives.

## 9. Limitations

* The label covers payment difficulties on the *first instalments*. It isn't full default or loss amount, and the exact X/Y definition isn't published.
* **Selection bias.** Only approved loans have outcomes, so rejected applicants are missing from the data.
* `EXT_SOURCE_*` are opaque external scores, and they are also the strongest inputs.
* Permutation importance splits credit between correlated features, so the top-25 list is approximate.
* Hyper-parameters were tuned on the 139-feature set and reused for the 155-feature set rather than re-tuned. That is a little conservative.
* The 5:1 cost ratio is illustrative only.
* The API requires 8 application fields that were (almost) never missing in training. In the unlabelled `application_test`, 24 rows lack one of them. The batch scorer imputes those and adds a warning, while the API returns 422.
* **Scores are less reliable when inputs are missing.**
  * Requests without any history field go to the application-only fallback (test ROC-AUC 0.7657 instead of 0.7796 with full inputs).
  * Requests without external scores reach only 0.69–0.73.
  * The API reports a `reliability` level and the measured ROC-AUC for each case, but it still returns a score. A production system would need a policy for low-reliability scores, for example manual review.
* **The API can't tell "no history" from "history not sent".** Partial history is scored by the compact model as "no record in that table". Blanking one table at a time costs at most 0.009 test AUC.
* **The fallback reuses the compact model's tuned settings** rather than being tuned on its own.
* The reliability levels are based on test ROC-AUC for whole input patterns, not on per-applicant uncertainty.
* **The model isn't suitable for real lending decisions.**

## 10. Setup (Windows PowerShell)

Requirements: Python 3.12 and about 3 GB of free disk. Docker Desktop is optional.

```powershell
cd "<path-to>\Home credit predicted"   # the project folder
py -3.12 -m venv .venv            # or: uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # or: uv pip install -r requirements.txt
```

Download the 10 files of the Kaggle competition [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) into `data/raw/`. They are git-ignored, so a fresh clone doesn't include them. The trained compact model (`models/model.joblib` + `metadata.json`) *is* committed, so the API, Docker image and most tests work without the data or retraining. The tests that need the processed feature tables are skipped when those tables are absent.

| Task | Command | Time on this laptop |
|---|---|---|
| Build cached feature tables | `python -m src.data_processing` | about 3 min, peak RAM about 0.5 GB |
| Smoke-test training on a 20k sample | `python -m src.train --quick` | about 8 min |
| Full training (comparison, tuning, compact model, test, artifacts) | `python -m src.train` | about 3–4 h from scratch, minutes when resuming from checkpoints |
| Same, detached and keeping the PC awake | `powershell -ExecutionPolicy Bypass -File scripts\train_detached.ps1` | |
| EDA + results notebook (execute in place) | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_modeling.ipynb` | a few minutes |
| Open the notebook interactively | `jupyter notebook notebooks/01_eda_and_modeling.ipynb` | |
| Batch-score unlabelled `application_test` | `python -m src.predict` → `reports/application_test_predictions.csv` | |
| Missing-history stress test (read-only, saved model) | `python -m src.stress_test` → `reports/stress_test_missing_history.json` (add `--overwrite` to replace) | |
| Application-only fallback model (after `src.train`) | `python -m src.train_application_model` → `models/application_*`, `reports/application_model_*` (refuses to overwrite) | about 19 min from scratch, about 2 min from checkpoints |
| Per-group calibration report (read-only) | `python -m src.calibration_report` → `reports/calibration_by_group.{csv,json}` (add `--overwrite` to replace) | |
| Tests | `pytest -q` | about 10 s |
| Run everything | `powershell -ExecutionPolicy Bypass -File .\run_all.ps1 [-SkipTrain] [-SkipDocker]` | |

**Reproducibility.**
* The seed is 42 everywhere.
* Finished CV experiments and searches are checkpointed in `reports/checkpoints/`. Delete that folder to recompute everything.
* Re-running reproduced every CV score exactly, for example LR 0.7647 ± 0.0015 and HGB 0.7776 ± 0.0029.

**Training on an 8 GB machine.**
* Close memory-hungry apps first.
* Training uses about 2.5 GB. When Windows paged it out, the run slowed 10× or more.
* Logistic Regression with `C=1.0` is the slowest step, at about 40 minutes per fit under memory pressure.

## 11. API (FastAPI)

```powershell
uvicorn app.main:app --reload        # http://127.0.0.1:8000  ·  Swagger UI: http://127.0.0.1:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Service information and disclaimer |
| `GET /health` | `model_loaded`, model name, training time, threshold, plus `fallback_model_loaded` and `fallback_model_name`. Reports `"status": "degraded"` if the compact artifact can't be loaded. |
| `POST /predict` | Validate one applicant and return `default_probability`, `predicted_class`, `risk_band`, `threshold`, `model_name` and `reliability` |

**Should incomplete-history requests be rejected? No. They are routed and flagged.**
* **Why not reject.** Missing history is normal, not an input error. Among training applicants, 72% have no credit-card record and 14% no bureau record. Rejecting would turn away genuine first-time customers. A partly missing history is something the compact model saw constantly in training, and blanking one table costs at most 0.009 test AUC.
* **Why not only warn.** A warning alone still leaves a caller with a weaker score and no measure of how much weaker. So the API also routes and flags:

| Request contains | Scored by | `reliability` | Test ROC-AUC for this input pattern |
|---|---|---|---:|
| At least one history field and at least one external score | compact model | `standard` | 0.7796 with full inputs (0.771–0.776 with one history table missing) |
| No history field, at least one external score | **application-only fallback** | `reduced` | 0.7657 |
| No external score (`EXT_SOURCE_1/2/3`), with history | compact model | `low` | 0.7251 |
| No external score, no history | application-only fallback | `low` | 0.6929 |

* Every non-standard response explains itself in `warnings`, quoting the measured ROC-AUC from `models/application_metadata.json`.
* `model_name` and `threshold` show the model that actually produced the score. The fallback uses its own out-of-fold F1 threshold (0.153).
* If the fallback artifact is missing, the API still works: no-history requests go to the compact model, still flagged `reduced`, with the missing-history warning.

**How it works.**
* The request schema is **generated from `models/metadata.json`**, so it always matches the trained pipeline.
* The **8 application fields** that were (almost) never missing in training (<0.1%) are **required**: `AMT_ANNUITY`, `AMT_CREDIT`, `AMT_GOODS_PRICE`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_ID_PUBLISH`, `NAME_EDUCATION_TYPE` and `NAME_FAMILY_STATUS`.
* The other **17 fields are optional**: 5 application fields (`EXT_SOURCE_1/2/3`, `OCCUPATION_TYPE`, `OWN_CAR_AGE`) and all **12 history aggregates**.
* **How missing history is handled.** An omitted field becomes NaN.
  * Numeric NaN goes straight to HistGradientBoosting, which sends it down the "missing" branch it learned in training. Nothing is median-imputed.
  * A missing categorical becomes the constant category `"missing"`.
  * In training, NaN in a history aggregate meant "no record in that table". So when the compact model scores a request with some history fields omitted, each omitted field counts as **no such history**, not as an average applicant.
  * **Missing-history warning.** If *some* of the 12 history fields are omitted or sent as `null`, the response's `warnings` list gets one entry naming exactly those fields, for example `credit-history fields not provided (3 of 12): …`.
    * If *none* is sent, the request goes to the fallback model, and the warning says so instead.
  * Batch scoring (`python -m src.predict`) always uses the compact model and adds none of these serving fields or warnings. There, NaN history in the data file means the applicant genuinely has no record.
* Bounds are enforced:
  * `EXT_SOURCE_*` ∈ [0, 1]
  * `AMT_*` and `CNT_*` ≥ 0
  * `DAYS_*` ≤ 0, except `DAYS_EMPLOYED`, which also accepts the dataset's 365243 "not employed" code
* Unknown fields are rejected.
* Unseen categories are accepted and mapped to "infrequent", with a warning in the response.
* Both models are loaded once at start-up.
* Validation errors return 422 *without* echoing the submitted data. If the model is unavailable, the API returns 503.
* The logs record only method, path, status and latency, never applicant values.
* `risk_band` is `low` below threshold/2, `medium` up to the threshold, and `high` at or above it.

**Example request** (`examples/predict_request.json`, typical values from the training medians and modes):

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict -ContentType "application/json" `
  -Body (Get-Content examples\predict_request.json -Raw)
```
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/predict_request.json
```

Response, as actually returned:
```json
{
  "default_probability": 0.033027,
  "predicted_class": 0,
  "predicted_label": "no_payment_difficulties",
  "risk_band": "low",
  "threshold": 0.162257,
  "model_name": "compact_hist_gradient_boosting",
  "reliability": "standard",
  "warnings": [],
  "disclaimer": "This is a statistical estimate of the probability of payment difficulties, built for learning purposes. It is not a lending decision and must not be used as the sole basis for approving or rejecting credit."
}
```

The same applicant scores differently depending on which optional fields are sent:

| Request | Fields sent | Scored by | `default_probability` | `risk_band` | `reliability` |
|---|---:|---|---:|---|---|
| `examples/predict_request.json` | 25 | compact | 0.033027 | low | standard |
| Same request with the 12 history fields removed | 13 | fallback | 0.060870 | low | reduced |
| Same request with the 3 external scores removed | 22 | compact | 0.069168 | low | low |
| `examples/predict_request_required_only.json` (no history, no external scores, no occupation or car age) | 8 | fallback | 0.202664 | high | low |

Before the fallback existed, the compact model alone gave 0.062108 for the no-history request and 0.151131 (medium) for the required-only request.

The required-only request is a good example of why the flag matters. It crosses the threshold (`predicted_class` 1), but its response says `reliability: "low"` and carries two warnings:

```json
"warnings": [
  "no credit-history field provided: scored with the application-only fallback model (test ROC-AUC 0.7657, against 0.7796 for the compact model with history). Supply the history fields if the applicant has a credit history.",
  "no external credit score (EXT_SOURCE_2, EXT_SOURCE_3, EXT_SOURCE_1) provided: reliability is low (test ROC-AUC 0.6929 for this input pattern, against 0.7796 with full inputs). Treat this score as a rough indication only."
]
```

Invalid input (`{"AMT_CREDIT": "abc"}`) returns **HTTP 422**:
```json
{"detail": [{"field": "AMT_ANNUITY", "message": "Field required", "type": "missing"},
            {"field": "AMT_CREDIT", "message": "Input should be a valid number, unable to parse string as a number", "type": "float_parsing"}, ...]}
```

## 12. Docker

```powershell
# models/model.joblib, metadata.json, application_model.joblib and application_metadata.json must exist.
# They are committed; run python -m src.train / src.train_application_model only to regenerate them.
docker build -t home-credit-api .
docker run --rm -p 8000:8000 home-credit-api
# http://127.0.0.1:8000/health   ·   http://127.0.0.1:8000/docs
```

**What the image contains.**
* It's based on `python:3.12-slim`, with only the runtime dependencies (`requirements-api.txt`).
* It copies `src/`, `app/`, the compact model and the application-only fallback.
* It runs as a non-root user and includes a `HEALTHCHECK`.
* The image is 682 MB.

**Verified on this machine** (Docker 29.7.2):
* *Initial build:* the image builds, `/docs` returns 200, and invalid input returns 422.
* *After the fallback was added:*
  * The rebuilt container reaches `healthy` and runs as `appuser`.
  * `/health` reports both models loaded.
  * Both example requests return 200, with probabilities that **match local inference exactly**: 0.033027 (compact, `standard`) and 0.202664 (fallback, `low`).

**Troubleshooting `CERTIFICATE_VERIFY_FAILED` during `pip install`.** Antivirus HTTPS scanning, such as Avast Web Shield, or a corporate proxy re-signs TLS traffic, and the container doesn't trust that certificate. Export the product's public root certificate into `docker-certs/` (see `docker-certs/README.txt`) and rebuild. This was needed on the development machine.

## 13. Tests

```powershell
pytest -q        # 31 passed
```

| File | What it checks |
|---|---|
| `tests/test_api.py` | Root and health endpoints; a valid prediction (types, range, class = p ≥ threshold, band); required-only payload; missing required field, wrong type, out-of-range, unknown field and empty body → 422; validation errors don't echo applicant data; unseen category → 200 + warning; complete history → compact, `standard`, no warning; partially missing history → compact, exact fields listed (explicit `null` included), prediction unchanged; no history → fallback model, its own threshold, `reduced`, probability == direct fallback `predict_proba`; no external score → `low`, with and without history; fallback missing → compact model with `(all 12)` warning; `/health` reports the fallback; model unavailable → 503 |
| `tests/test_model.py` | Artifact loads; metadata features == `pipeline.feature_names_in_`; label mapping; **API output == direct `pipeline.predict_proba`**; batch of 200 real `application_test` rows matches; batch mode never routes to the fallback; fallback metadata matches its pipeline, has no history inputs and defines all reliability levels; missing required field raises |
| `tests/test_features.py` | Engineered features (sentinel → NaN + flag, ratios, divide-by-zero → NaN, input not mutated); column-selection rules; feature table has one row per applicant (307,511 unique IDs) |

## 14. Interview notes: key decisions

1. **Problem framing.** This is risk estimation of payment difficulties, not loan approval, so the outputs are calibrated probabilities plus a tuned threshold.
2. **Multi-table data.** Each history table is aggregated to one row per applicant *before* joining, with cardinality asserts and no target leakage. It adds +0.018 AUC.
3. **Leakage control.** All preprocessing lives inside a `Pipeline` fitted per fold. Column rules, permutation importance and thresholds use training data only. The test set is used once.
4. **Imbalance.** I relied on ROC-AUC and PR-AUC, stratification and OOF threshold tuning, and tested class weights. Weights didn't help HGB and they hurt calibration.
5. **Validation-driven changes.** I kept a structural-missingness feature set only after it improved CV (+0.0023). I reported the quantile-vs-standard scaler comparison honestly, even though the default I chose didn't win.
6. **Serving trade-off.** The compact model costs 0.0068 test ROC-AUC and 0.0186 PR-AUC, and in return needs 25 inputs instead of 155. The schema is generated from metadata, so the API and the model can't drift apart. 12 of the 25 inputs are history aggregates, and blanking them drops test ROC-AUC to 0.7523. So I trained an application-only fallback (0.7657 on the same inputs). Requests with no history field are routed to it, and every response states a measured reliability level. I chose routing and flagging over rejecting, because missing history is normal for real applicants.
7. **Responsible ML.** Gender is excluded from the inputs, there is a fairness slice by gender and age, the logs carry no PII, and the disclaimers are explicit.
