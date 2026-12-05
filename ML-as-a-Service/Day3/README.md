# RetailMind AI — Day 3
### Multi-Model Comparison, Hyperparameter Tuning & Bias-Variance

**Objective:** Compare Decision Tree, Random Forest and SVM (RBF), tune their hyperparameters using GridSearchCV, diagnose model generalisation, and select the best churn prediction model.

## 1. Implementation

- **Dataset:** Reused Day 1 Telco Customer Churn dataset (`Day1/data/Churn.csv`).
- **Models:** Decision Tree, Random Forest and SVM (RBF).
- **Tuning:** GridSearchCV with 5-fold Stratified Cross-Validation.
- **Evaluation:** Accuracy, Precision, Recall, F1-score and ROC-AUC.
- **Bias-Variance:** Compared training and validation recall and generated learning curves.
- **Model Selection:** Highest cross-validation recall.

## 2. Champion Model — Decision Tree

**Selected model:** Decision Tree

| Metric | Result |
|---|---:|
| Best CV Recall | 79.20% |
| Training Recall | 81.94% |
| Validation Recall | 79.20% |
| Train-Validation Gap | 2.74 percentage points |

**Best Hyperparameters:**
- `max_depth = 4`
- `min_samples_leaf = 5`

The small training-validation gap indicates a relatively consistent cross-validation performance, with no strong indication of overfitting based on recall alone.

**Conclusion:** Decision Tree was selected as the Day 3 champion based on its highest 5-fold cross-validation recall among the three candidates.

## Outputs

- `models/churn_v3.joblib` — tuned champion model.
- `artifacts/tuned_model_comparison.csv` — model comparison.
- `artifacts/champion_details.json` — best parameters and CV scores.
- `artifacts/learning_curve.csv` — bias-variance analysis.
- `artifacts/champion_holdout_metrics.csv` — holdout evaluation.
- `artifacts/*_grid_search.csv` — hyperparameter search results.

## Execution

From the repository root:

```bash
pip install scikit-learn
python -m Day3.src.train
```

Notebook: `Day3/notebooks/day3_model_tuning.ipynb`

## Universal Prediction Service

Reuse the root-level `predict.py`:

```python
from predict import ChurnPredictionService

service = ChurnPredictionService("Day3/models/churn_v3.joblib")
predictions = service.predict_with_input(new_customers)
```

**Day 3 Deliverable:** Three-model comparison, hyperparameter optimization, cross-validation, bias-variance diagnostics, and a versioned champion model (`churn_v3.joblib`) integrated into RetailMind AI.