# RetailMind AI — Day 1
### End-to-End ML Pipeline & ML-as-a-Service

**Objective:** Build a baseline customer churn prediction system using Logistic Regression, with a persisted ML pipeline for reusable predictions.

## 1. Dataset
- **Source:** [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Input:** Customer demographic, service, contract and billing information.
- **Target:** `Churn` (Yes/No)
- **Dataset size:** 7,043 records.

Place the CSV at:
`day1/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## 2. Tech Stack
- Python
- Pandas
- Scikit-learn
- Joblib

## 3. ML Pipeline
1. Data loading and preprocessing.
2. Missing-value imputation.
3. Numerical feature scaling.
4. Categorical feature encoding using OneHotEncoder.
5. Stratified 80:20 train-test split.
6. Logistic Regression with balanced class weights.
7. Model evaluation and Joblib persistence.

## 4. Model Performance

**Logistic Regression (Baseline)**

| Metric | Score |
|---|---:|
| Accuracy | 73.81% |
| Precision | 50.43% |
| Recall | 78.34% |
| F1-Score | 61.36% |
| ROC-AUC | 84.15% |

- Training samples: 5,634
- Testing samples: 1,409
- Random state: 42

**Key observation:** The model achieves 78.34% recall, helping identify a substantial proportion of customers likely to churn.

## 5. Input & Output

**Input:**
Customer records containing the original Telco dataset features, excluding `customerID` and `Churn` during inference.

**Generated outputs:**

- `models/churn_pipeline.joblib` — Persisted preprocessing and trained model.
- `artifacts/evaluation_metrics.csv` — Model evaluation results.
- `artifacts/test_predictions.csv` — Actual churn, predicted churn and churn probability.

**Prediction output:**
- Predicted churn class (0/1).
- Churn probability.
- Risk segment (Low / Medium / High).

## 6. Setup & Execution

Install dependencies:

```bash
pip install pandas scikit-learn joblib
```

Place the dataset in `day1/data/raw/`.

Run the training pipeline from the repository root:

```bash
python -m day1.src.train
```

Alternatively, open and execute:

```text
day1/notebooks/day1_churn_pipeline.ipynb
```

## 7. ML Service Usage

Load the persisted model and generate predictions:

```python
import pandas as pd
from day1.src.predict import ChurnPredictionService

service = ChurnPredictionService()

customer_data = pd.read_csv("new_customers.csv")

predictions = service.predict(customer_data)

print(predictions)
```

**Day 1 Deliverable:** A working, evaluated and persisted customer churn prediction pipeline establishing the ML foundation for RetailMind AI.