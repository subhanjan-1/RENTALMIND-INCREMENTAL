# RetailMind AI — Day 5: Neural Networks & ANN

## 1. Objective

Build a Feed-Forward Artificial Neural Network (ANN) using TensorFlow/Keras for customer churn prediction and benchmark it against the Day 4 classical ML champion.

## 2. Dataset & Preprocessing

**Dataset:** Telco Customer Churn

- Target: `Churn` (No = 0, Yes = 1)
- Train-Test Split: 80:20
- Random State: 42
- Removed `customerID`
- Converted `TotalCharges` to numeric
- Numerical features: Median Imputation + StandardScaler
- Categorical features: Mode Imputation + OneHotEncoder
- Class imbalance handled using balanced class weights.

## 3. ANN Architecture

```text
Input Layer
    ↓
Dense (64, ReLU)
    ↓
Dropout (25%)
    ↓
Dense (32, ReLU)
    ↓
Dropout (15%)
    ↓
Dense (1, Sigmoid)
    ↓
Churn Probability
```

**Training Configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss | Binary Crossentropy |
| Batch Size | 32 |
| Maximum Epochs | 100 |
| EarlyStopping | Validation Loss |
| Validation Split | 20% |

## 4. Model Performance

### Day 5 — Keras ANN

| Metric | Score |
|---|---:|
| Accuracy | 75.80% |
| Precision | 53.14% |
| Recall | 74.60% |
| F1 Score | 62.07% |
| ROC-AUC | 83.95% |

## 5. Benchmark: Day 4 vs Day 5

| Metric | Day 4 Champion | Day 5 ANN |
|---|---:|---:|
| Accuracy | 73.46% | **75.80%** |
| Precision | 50.00% | **53.14%** |
| Recall | **82.09%** | 74.60% |
| F1 Score | **62.15%** | 62.07% |
| ROC-AUC | 83.46% | **83.95%** |

### Key Findings

- ANN improved accuracy, precision, and ROC-AUC.
- Day 4 classical model achieved higher churn recall.
- Both models achieved nearly identical F1 scores.
- Higher model complexity did not guarantee better churn detection.

**Decision:** Retain the Day 4 classical champion because recall is the priority for identifying customers likely to churn.

## 6. Technologies Used

Python, TensorFlow, Keras, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib.

## 7. Project Structure

```text
Day5/
├── data/
│   └── Churn.csv
├── notebooks/
│   └── day5_ann.ipynb
├── src/
│   └── train.py
├── models/
│   ├── churn_day5_ann.keras
│   └── churn_day5_preprocessor.joblib
└── reports/
    ├── day5_ann_loss_curve.png
    └── day5_ann_metrics.csv
```

## 8. Key Learnings

- Implemented ANN using TensorFlow/Keras.
- Understood Dense layers, ReLU and Sigmoid activations.
- Applied Dropout and EarlyStopping.
- Handled class imbalance using class weights.
- Compared deep learning against classical ML.
- Evaluated models using classification metrics.

## 9. Conclusion

Day 5 introduced deep learning into RetailMind AI through a Keras-based customer churn prediction model.

The ANN achieved **75.80% accuracy and 83.95% ROC-AUC**, but the Day 4 champion retained higher recall at **82.09%**.

**Key takeaway:** The best model is not necessarily the most complex one; it is the model that best meets the business objective.