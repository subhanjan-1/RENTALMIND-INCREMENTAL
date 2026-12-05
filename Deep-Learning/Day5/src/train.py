
# ==========================================
# RETAILMIND AI — DAY 5
# ANN CUSTOMER CHURN TRAINING
# ==========================================

import os
import random
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

CURRENT_DIR = Path(__file__).resolve().parent

# Expected location: Deep-Learning/Day5/src/train.py
DAY5_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = DAY5_ROOT.parent

DATA_PATH = DAY5_ROOT / "data" / "Churn.csv"

MODEL_DIR = DAY5_ROOT / "models"
REPORT_DIR = DAY5_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ANN_PATH = MODEL_DIR / "churn_day5_ann.keras"
PREPROCESSOR_PATH = MODEL_DIR / "churn_day5_preprocessor.joblib"
LOSS_PLOT_PATH = REPORT_DIR / "day5_ann_loss_curve.png"
METRICS_PATH = REPORT_DIR / "day5_ann_metrics.csv"

TARGET = "Churn"

print("Project root:", PROJECT_ROOT)
print("Dataset path:", DATA_PATH)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")


# 3. LOAD DATASET


df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df.drop(columns=["customerID"], inplace=True, errors="ignore")

df[TARGET] = df[TARGET].map({
    "No": 0,
    "Yes": 1
})

if df[TARGET].isna().any():
    raise ValueError("Unexpected values in Churn target column.")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

print("\nDataset shape:", df.shape)
print("Churn distribution:")
print(y.value_counts())


# 4. TRAIN TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", X_train.shape)
print("Testing samples:", X_test.shape)


# 5. DATA PREPROCESSING


numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32
)

y_train_array = y_train.to_numpy(dtype=np.float32)
y_test_array = y_test.to_numpy(dtype=np.int32)

print("\nProcessed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)



classes = np.unique(y_train_array.astype(int))

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train_array.astype(int)
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("\nClass weights:", class_weights)


input_features = X_train_processed.shape[1]

model = keras.Sequential([
    keras.Input(shape=(input_features,)),

    layers.Dense(64, activation="relu"),
    layers.Dropout(0.25),

    layers.Dense(32, activation="relu"),
    layers.Dropout(0.15),

    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=[
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc")
    ]
)

model.summary()



early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    min_delta=0.0005,
    restore_best_weights=True,
    verbose=1
)

# ==========================================
# 9. TRAIN ANN
# ==========================================

print("\nStarting ANN training...\n")

history = model.fit(
    X_train_processed,
    y_train_array,
    validation_split=0.20,
    epochs=100,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[early_stopping],
    verbose=1
)


# 10. TRAINING LOSS VISUALIZATION


plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Binary Crossentropy Loss")
plt.title("Day 5 — ANN Training and Validation Loss")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(LOSS_PLOT_PATH, dpi=150)
plt.show()

print("Best epoch:", np.argmin(history.history["val_loss"]) + 1)



probabilities = model.predict(
    X_test_processed,
    verbose=0
).ravel()

predictions = (probabilities >= 0.5).astype(int)

accuracy = accuracy_score(y_test_array, predictions)
precision = precision_score(y_test_array, predictions, zero_division=0)
recall = recall_score(y_test_array, predictions, zero_division=0)
f1 = f1_score(y_test_array, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test_array, probabilities)

print("\n========== DAY 5 ANN RESULTS ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_array, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test_array,
    predictions,
    target_names=["No Churn", "Churn"],
    zero_division=0
))

# ==========================================
# 12. SAVE METRICS
# ==========================================

metrics_df = pd.DataFrame([{
    "Model": "Day 5 - Keras ANN",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC_AUC": roc_auc,
    "Best_Epoch": int(np.argmin(history.history["val_loss"]) + 1)
}])

metrics_df.to_csv(METRICS_PATH, index=False)

print("\nMetrics saved:", METRICS_PATH)



model.save(ANN_PATH)

joblib.dump(
    preprocessor,
    PREPROCESSOR_PATH
)

print("\n========== DAY 5 TRAINING COMPLETE ==========")
print("ANN model saved:", ANN_PATH)
print("Preprocessor saved:", PREPROCESSOR_PATH)
print("Loss plot saved:", LOSS_PLOT_PATH)
