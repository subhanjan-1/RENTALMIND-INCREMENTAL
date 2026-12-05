# Day 4 — Feature Engineering & Ensembles

## Objective
Improve the Telco churn model with domain-driven feature engineering, feature selection, PCA, and ensemble learning. Compare the Day 4 candidates with the Day 3 champion and save the selected preprocessing + model pipeline.

## Dataset
Use the existing dataset only:

`Day1/data/churn.csv`

Target: `Churn` (`Yes` = 1, `No` = 0).

## Day 4 techniques
- Domain feature engineering: tenure buckets, charge ratios, service count, internet flag, contract flags, and support-bundle flag.
- Preprocessing: median/mode imputation, scaling, and one-hot encoding.
- Feature selection: `SelectKBest` with mutual information (`mutual_info_classif`), retaining the top 25 features.
- Dimensionality reduction: PCA retaining 95% explained variance.
- Feature-processing experiments: engineered features only, SelectKBest, PCA, and SelectKBest + PCA.
- Bagging: Random Forest.
- Boosting: XGBoost.
- Evaluation: stratified 5-fold cross-validation and a fixed 20% stratified holdout set.
- Day 3 comparison: evaluate `Day3/models/churn_v3.joblib` when available.

## Folder structure

```text
RetailMind/
├── predict.py
├── Day1/
│   └── data/
│       └── churn.csv
├── Day3/
│   └── models/
│       └── churn_v3.joblib
└── Day4/
    ├── src/
    │   └── train.py
    ├── notebooks/
    │   └── day4_feature_engineering_ensembles.ipynb
    ├── models/
    │   └── churn_v4_production.joblib
    └── artifacts/
        ├── day4_model_comparison.csv
        └── production_model_details.json
```

## Environment setup

Activate the same project environment used in earlier increments, then install the Day 4 dependencies:

```bash
pip install scikit-learn xgboost pandas numpy joblib matplotlib jupyter
```

`pandas`, `numpy`, `joblib`, and `matplotlib` support data handling and notebook analysis; the Day 4 modelling techniques use scikit-learn and XGBoost.

## Run the notebook (step-by-step analysis)

Open:

`Day4/notebooks/day4_feature_engineering_ensembles.ipynb`

Run cells from top to bottom. The notebook independently performs data inspection, feature engineering, feature selection, PCA inspection, ensemble training, Day 3 comparison, champion selection, and artifact saving. It does **not** import `train.py`.

## Run the standalone training script

From the repository root:

```bash
python Day4/src/train.py
```

The script independently executes the complete workflow. It does **not** import or execute the notebook.

## Saved outputs

- `Day4/models/churn_v4_production.joblib` — complete fitted pipeline, including feature engineering, imputation, scaling, encoding, optional feature selection/PCA, and classifier.
- `Day4/artifacts/day4_model_comparison.csv` — cross-validation and holdout comparison.
- `Day4/artifacts/production_model_details.json` — selected model and metrics.

The production pipeline accepts the original raw Telco columns. Do not manually one-hot encode or engineer the input before passing it to the saved pipeline.

## Baseline comparison

The following are the measured holdout results. Day 3's CV recall is shown separately because it was the model-selection metric used in that increment.

| Increment / model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Day 1 — Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.15% |
| Day 2 — Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.15% |
| Day 2 — Decision Tree | 74.31% | 51.12% | 73.53% | 60.31% | 80.72% |
| Day 2 — Random Forest | 78.42% | 58.45% | 64.71% | 61.42% | 83.47% |
| Day 2 — SVM (RBF) | 74.38% | 51.15% | 77.27% | 61.55% | 82.11% |
| Day 3 — Tuned Decision Tree | 73.46% | 50.00% | 82.09% | 62.15% | 83.46% |
| Day 4 — Selected production model (Day 3 Decision Tree) | 73.46% | 50.00% | 82.09% | 62.15% | 83.46% |

**Day 3 champion configuration:** `max_depth=4`, `min_samples_leaf=5`; 5-fold CV train recall 81.94%, validation recall 79.20% (2.74 percentage-point gap).

## Day 4 model comparison

The table below contains the actual Day 4 results. `CV recall` is the mean recall across the five cross-validation validation folds. `Test` metrics are measured on the fixed 20% holdout set.

| Model | CV recall | CV train recall | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Day 3 Champion — Decision Tree | 79.20% | — | 73.46% | 50.00% | 82.09% | 62.15% | 83.46% |
| Random Forest — SelectKBest (top 25) | 63.41% | 96.09% | 77.57% | 57.14% | 62.03% | 59.49% | 82.73% |
| Random Forest — Engineered features | 63.28% | 96.74% | 78.00% | 58.00% | 62.03% | 59.95% | 83.35% |
| Random Forest — SelectKBest + PCA | 55.38% | 99.15% | 77.08% | 57.61% | 51.60% | 54.44% | 81.49% |
| Random Forest — PCA (95% variance) | 53.04% | 99.53% | 78.78% | 61.68% | 52.94% | 56.98% | 81.96% |
| XGBoost — Engineered features | 52.31% | 59.31% | 80.13% | 66.10% | 51.60% | 57.96% | 84.47% |
| XGBoost — SelectKBest (top 25) | 52.31% | 58.90% | 80.70% | 67.59% | 52.41% | 59.04% | 84.26% |
| XGBoost — SelectKBest + PCA | 51.04% | 61.54% | 78.92% | 63.41% | 48.66% | 55.07% | 83.82% |
| XGBoost — PCA (95% variance) | 50.70% | 62.46% | 79.91% | 65.32% | 51.87% | 57.82% | 84.27% |

## Production model and interpretation

The saved `production_model_details.json` identifies **Day 3 Champion — Decision Tree** as the production model. Its selection was based on the highest 5-fold CV recall (79.20%). It also achieved 82.09% holdout recall, 50.00% precision, and 83.46% ROC-AUC.

Among the Day 4 Random Forest candidates, **Random Forest — Engineered features** is the strongest by holdout recall (62.03%, tied with the SelectKBest-only Random Forest) and has the higher precision of those tied candidates (58.00%). Its 5-fold CV recall is 63.28%. However, it does not outperform the Day 3 champion on recall, so the recorded production artifact remains the Day 3 Decision Tree.

The XGBoost — SelectKBest model achieved the highest holdout accuracy (80.70%) and precision (67.59%) among the listed Day 4 candidates, but its holdout recall was 52.41%. Accuracy or precision alone therefore does not make it the best choice when identifying churners is the main objective.

## Selection and interpretation notes

- CV recall is the average recall across the five validation folds; it estimates how consistently the model identifies churners on unseen folds.
- Holdout precision, recall, F1, accuracy, and ROC-AUC are reported for final evaluation. Avoid repeatedly changing model choices based on the holdout set.
- The results show a substantial train-validation recall gap for the Random Forest variants, suggesting overfitting in these configurations.
- PCA and SelectKBest are experiments, not automatic improvements. The measured comparison indicates that neither improved recall over the Day 3 champion in this run.
- The script compares Day 3 when the Day 3 model artifact exists. If it is absent or incompatible, the script warns and continues with Day 4 candidates.
- Keep the saved production model details and comparison CSV aligned with the model actually saved in `Day4/models/churn_v4_production.joblib`.
