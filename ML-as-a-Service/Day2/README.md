# RetailMind AI — Day 2
### Decision Tree, Random Forest & SVM

**Objective:** Extend the Day 1 churn baseline by comparing non-linear and margin-based classifiers, prioritizing recall so retention teams can identify more at-risk customers.

## Dataset
Reuse the **same Telco Customer Churn CSV from Day 1**. No duplicate dataset is required.

Expected location:
`Day1/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The training script also checks `Day1/data/Churn.csv` and `Day1/data/raw/Churn.csv`.

## Models
- Decision Tree — class-balanced, controlled depth.
- Random Forest — 300 trees, class-balanced.
- SVM (RBF) — scaled features, class-balanced.

All models use the same stratified 80:20 split (`random_state=42`) and preprocessing approach for a fair comparison. Day 1 Logistic Regression metrics are included when `Day1/artifacts/evaluation_metrics.csv` exists.

## Setup
Day 1 already uses pandas and joblib. Install the Day 2 algorithm dependency if needed:

```bash
pip install scikit-learn
```

## Run
Run from the directory containing `Day1/` and `Day2/`:

```bash
python -m Day2.src.train
```

Or open and run:

`Day2/notebooks/day2_model_comparison.ipynb`

## Outputs
- `models/decision_tree.joblib`
- `models/random_forest.joblib`
- `models/svm_rbf.joblib`
- `models/best_day2_churn_model.joblib`
- `artifacts/model_comparison.csv`

The selected Day 2 model is chosen by **highest recall**, with ROC-AUC as the tie-breaker. Compare its results with Day 1 before deciding whether it should replace the baseline.

## Input / Output
**Input:** Telco customer feature columns; `customerID` and `Churn` are excluded from model features.

**Output:** Accuracy, precision, recall, F1-score and ROC-AUC for each Day 2 model, plus the Day 1 baseline when available.

**Day 2 deliverable:** Three persisted classifiers and a reproducible model-comparison report integrated with the Day 1 dataset and baseline metrics.
