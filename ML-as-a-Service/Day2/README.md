# RetailMind AI — Day 2
### Decision Tree, Random Forest & SVM

**Objective:** Extend the Day 1 churn prediction baseline by comparing non-linear and margin-based classifiers, prioritizing recall so retention teams can identify more at-risk customers.

## Dataset

Reuse the **same Telco Customer Churn CSV from Day 1**. No duplicate dataset is required.

Expected location:

`Day1/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The training script also checks:
- `Day1/data/Churn.csv`
- `Day1/data/raw/Churn.csv`

## Models Implemented

- **Decision Tree:** Class-balanced classifier with controlled depth.
- **Random Forest:** Ensemble classifier with 300 trees and class balancing.
- **SVM (RBF):** RBF-kernel Support Vector Machine with scaled features and class balancing.

All models use the same stratified 80:20 train-test split (`random_state=42`) and preprocessing approach for a fair comparison.

The Day 1 Logistic Regression baseline is included when `Day1/artifacts/evaluation_metrics.csv` is available.

## Model Performance — Day 2

The following results were obtained on the Telco Customer Churn test set:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Day 1 Logistic Regression | 73.81% | 50.43% | **78.34%** | 61.36% | **84.15%** |
| Decision Tree | 74.31% | 51.12% | 73.53% | 60.31% | 80.72% |
| Random Forest | **78.42%** | **58.45%** | 64.71% | 61.42% | 83.47% |
| SVM (RBF) | 74.38% | 51.15% | 77.27% | **61.55%** | 82.11% |

### Key Findings

1. **Random Forest achieved the highest accuracy (78.42%)** and precision (58.45%) among the evaluated models.
2. **Day 1 Logistic Regression achieved the highest recall (78.34%)**, making it the strongest model for identifying potential churners in this comparison.
3. **SVM achieved 77.27% recall**, coming close to the Day 1 baseline while improving slightly on its F1-score (61.55% vs. 61.36%).
4. Decision Tree achieved 74.31% accuracy and 73.53% recall.

### Interpretation

Since the primary objective is to identify as many potential churners as possible, recall remains an important selection metric. Although Random Forest improved accuracy, its recall was lower. SVM offered a competitive balance between recall and F1-score.

**Conclusion:** The Day 1 Logistic Regression remains the recall leader in this experiment. The Day 2 models provide useful alternatives, particularly Random Forest when accuracy and precision are prioritized. Model selection should depend on the business cost of missed churners versus unnecessary retention interventions.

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

The selected Day 2 model is chosen by **highest recall**, with ROC-AUC as the tie-breaker.

## Universal Prediction Service

A shared `predict.py` is maintained in the repository root, outside the Day 1 and Day 2 folders. It allows the same prediction interface to load models from different project increments.

Example:

```python
from predict import ChurnPredictionService

service = ChurnPredictionService(
    "Day2/models/best_day2_churn_model.joblib"
)

predictions = service.predict_with_input(new_customers)
```

## Input / Output

**Input:** Telco customer feature columns. `customerID` and `Churn` are excluded from model features.

**Output:** Accuracy, precision, recall, F1-score and ROC-AUC for each Day 2 model, along with the Day 1 baseline when available.

**Day 2 Deliverable:** Three persisted classifiers, a reproducible model-comparison report, and a universal prediction service integrated with the Day 1 dataset and baseline metrics.

---

*All performance values above are from the reported experiment. Percentages are rounded to two decimal places.*