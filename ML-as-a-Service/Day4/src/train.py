"""
RetailMind AI — Day 4: Feature Engineering & Ensembles
Standalone training entry point.

Run from the repository root:
    python Day4/src/train.py

Expected dataset:
    Day1/data/churn.csv

The saved production artifact is a complete sklearn Pipeline, including
feature engineering, preprocessing, optional PCA, and the selected model.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "Day 4 requires XGBoost. Install it in your active environment with: pip install xgboost"
    ) from exc

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "Day1" / "data" / "churn.csv"
DAY3_MODEL_PATH = ROOT / "Day3" / "models" / "churn_v3.joblib"
OUTPUT_MODEL_PATH = ROOT / "Day4" / "models" / "churn_v4_production.joblib"
ARTIFACTS_DIR = ROOT / "Day4" / "artifacts"
RANDOM_STATE = 42
TEST_SIZE = 0.20


class RetailFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create stable, domain-driven customer features from raw Telco columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy()
        frame.columns = [str(c).strip() for c in frame.columns]

        tenure = pd.to_numeric(frame.get("tenure", 0), errors="coerce").fillna(0)
        monthly = pd.to_numeric(frame.get("MonthlyCharges", 0), errors="coerce").fillna(0)
        total = pd.to_numeric(frame.get("TotalCharges", 0), errors="coerce").fillna(0)

        frame["tenure_group"] = pd.cut(
            tenure, bins=[-1, 12, 24, 48, np.inf],
            labels=["0-12m", "13-24m", "25-48m", "49m+"]
        ).astype("object")
        frame["monthly_to_total_ratio"] = monthly / (total.abs() + 1.0)
        frame["total_charge_per_tenure"] = total / (tenure + 1.0)
        frame["service_count"] = self._service_count(frame)
        frame["has_internet"] = (frame.get("InternetService", "No").astype(str) != "No").astype(int)

        contract = frame.get("Contract", pd.Series("Unknown", index=frame.index)).astype(str)
        frame["is_month_to_month"] = (contract == "Month-to-month").astype(int)
        frame["is_long_contract"] = contract.isin(["One year", "Two year"]).astype(int)

        internet_security = frame.get("OnlineSecurity", pd.Series("No", index=frame.index)).astype(str)
        internet_backup = frame.get("OnlineBackup", pd.Series("No", index=frame.index)).astype(str)
        tech_support = frame.get("TechSupport", pd.Series("No", index=frame.index)).astype(str)
        frame["has_support_bundle"] = (
            (internet_security == "Yes") | (internet_backup == "Yes") | (tech_support == "Yes")
        ).astype(int)

        # Customer identifier is not a predictive feature.
        frame = frame.drop(columns=["customerID"], errors="ignore")
        return frame

    @staticmethod
    def _service_count(frame):
        service_columns = [
            "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        count = pd.Series(0, index=frame.index, dtype="int64")
        for col in service_columns:
            if col in frame.columns:
                values = frame[col].astype(str)
                count += values.isin(["Yes"]).astype(int)
        return count


def make_one_hot_encoder():
    # Compatibility with both newer and older scikit-learn versions.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_pipeline(model, use_pca=False):
    numeric_columns = [
        "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
        "monthly_to_total_ratio", "total_charge_per_tenure", "service_count",
        "has_internet", "is_month_to_month", "is_long_contract", "has_support_bundle"
    ]
    categorical_columns = [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod", "tenure_group"
    ]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder())
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_columns),
        ("categorical", categorical_pipe, categorical_columns)
    ], remainder="drop")

    steps = [
        ("feature_engineering", RetailFeatureEngineer()),
        ("preprocessing", preprocess),
        ("remove_constant_features", VarianceThreshold())
    ]
    if use_pca:
        steps.extend([
            ("pca", PCA(n_components=0.95, svd_solver="full", random_state=RANDOM_STATE))
        ])
    steps.append(("classifier", model))
    return Pipeline(steps)


def metrics_for(model, X, y):
    pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X)[:, 1]
    else:
        score = model.decision_function(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score)
    }


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place the Kaggle Telco Customer Churn CSV at Day1/data/churn.csv."
        )
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    if "Churn" not in data.columns:
        raise ValueError("Expected target column 'Churn' in Day1/data/churn.csv.")
    y = data["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn target must contain only 'Yes' and 'No'.")
    X = data.drop(columns=["Churn"]).copy()
    if "TotalCharges" in X:
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    return X, y.astype(int)


def load_day3_champion(X_train, y_train, X_test, y_test):
    if not DAY3_MODEL_PATH.exists():
        return None
    try:
        model = joblib.load(DAY3_MODEL_PATH)
        # Day 3 artifact is expected to be a fitted sklearn pipeline using raw columns.
        result = metrics_for(model, X_test, y_test)
        cv = cross_validate(
            clone(model), X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            scoring="recall", n_jobs=-1, error_score="raise"
        )
        return {
            "model_name": "Day 3 Champion — Decision Tree",
            "model_family": "Day3",
            "uses_pca": False,
            "cv_recall": float(np.mean(cv["test_score"])),
            "cv_train_recall": np.nan,
            **{f"test_{k}": v for k, v in result.items()},
            "_fitted_model": model
        }
    except Exception as exc:
        warnings.warn(f"Could not evaluate Day 3 model ({exc}); continuing with Day 4 candidates.")
        return None


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = [
        ("Random Forest — engineered features", RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ), False),
        ("XGBoost — engineered features", XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, min_child_weight=2,
            reg_lambda=1.0, eval_metric="logloss", random_state=RANDOM_STATE,
            n_jobs=-1
        ), False),
        ("Random Forest — PCA 95%", RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ), True),
        ("XGBoost — PCA 95%", XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, min_child_weight=2,
            reg_lambda=1.0, eval_metric="logloss", random_state=RANDOM_STATE,
            n_jobs=-1
        ), True)
    ]

    rows = []
    fitted = {}
    for name, estimator, use_pca in candidates:
        print(f"\nTraining: {name}")
        pipeline = build_pipeline(estimator, use_pca=use_pca)
        cv_result = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring="recall",
            return_train_score=True, n_jobs=1, error_score="raise"
        )
        pipeline.fit(X_train, y_train)
        test_metrics = metrics_for(pipeline, X_test, y_test)
        row = {
            "model_name": name,
            "model_family": "Random Forest" if "Random Forest" in name else "XGBoost",
            "uses_pca": use_pca,
            "cv_recall": float(np.mean(cv_result["test_score"])),
            "cv_train_recall": float(np.mean(cv_result["train_score"])),
            **{f"test_{k}": v for k, v in test_metrics.items()}
        }
        rows.append(row)
        fitted[name] = pipeline
        print(
            f"CV recall={row['cv_recall']:.4f} | "
            f"Test recall={test_metrics['recall']:.4f} | "
            f"Test ROC-AUC={test_metrics['roc_auc']:.4f}"
        )

    day3 = load_day3_champion(X_train, y_train, X_test, y_test)
    if day3:
        rows.append({k: v for k, v in day3.items() if not k.startswith("_")})
        fitted[day3["model_name"]] = day3["_fitted_model"]

    comparison = pd.DataFrame(rows).sort_values(
        ["cv_recall", "test_roc_auc"], ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(ARTIFACTS_DIR / "day4_model_comparison.csv", index=False)

    champion_name = comparison.iloc[0]["model_name"]
    champion = fitted[champion_name]
    joblib.dump(champion, OUTPUT_MODEL_PATH)

    details = {
        "production_model": champion_name,
        "selection_metric": "5-fold cross-validation recall",
        "cv_recall": float(comparison.iloc[0]["cv_recall"]),
        "test_metrics": {
            key.replace("test_", ""): float(comparison.iloc[0][key])
            for key in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
        },
        "dataset": "Day1/data/churn.csv",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "cv_folds": 5,
        "model_path": "Day4/models/churn_v4_production.joblib",
        "features": [
            "tenure_group", "monthly_to_total_ratio", "total_charge_per_tenure",
            "service_count", "has_internet", "is_month_to_month",
            "is_long_contract", "has_support_bundle"
        ],
        "pca": bool(comparison.iloc[0]["uses_pca"])
    }
    with open(ARTIFACTS_DIR / "production_model_details.json", "w", encoding="utf-8") as file:
        json.dump(details, file, indent=4)

    print("\n=== Day 4 Champion ===")
    print(comparison[["model_name", "cv_recall", "test_recall", "test_roc_auc"]].to_string(index=False))
    print(f"\nSaved production pipeline: {OUTPUT_MODEL_PATH}")
    print(f"Saved comparison: {ARTIFACTS_DIR / 'day4_model_comparison.csv'}")


if __name__ == "__main__":
    main()
