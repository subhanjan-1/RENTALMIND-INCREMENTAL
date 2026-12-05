"""
RetailMind AI — Day 3
Multi-model comparison, GridSearchCV tuning, bias-variance diagnosis,
learning-curve analysis, and champion model versioning.

Run from the repository root (the directory containing Day1/, Day2/, Day3/):
    python -m Day3.src.train
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parents[2]
DAY3_DIR = REPO_ROOT / "Day3"
MODEL_DIR = DAY3_DIR / "models"
ARTIFACT_DIR = DAY3_DIR / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

DATA_CANDIDATES = [
    REPO_ROOT / "Day1/data/Churn.csv",
]

def find_dataset():
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    searched = "\n".join(str(p) for p in DATA_CANDIDATES)
    raise FileNotFoundError(
        "Telco Customer Churn CSV was not found. Checked:\n" + searched
    )

def load_data():
    data_path = find_dataset()
    df = pd.read_csv(data_path)

    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a 'Churn' target column.")

    y = df["Churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        y = pd.to_numeric(df["Churn"], errors="coerce")
    if y.isna().any():
        raise ValueError("Could not convert Churn values to 0/1.")

    X = df.drop(columns=["Churn", "customerID"], errors="ignore").copy()

    # Telco dataset stores TotalCharges as text; blank values become NaN.
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

    return X, y.astype(int), data_path

def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

def build_candidates(preprocessor):
    # Recall is the primary selection metric because the project aims to catch
    # as many customers at risk of churn as possible.
    return {
        "Decision Tree": (
            Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", DecisionTreeClassifier(
                    class_weight="balanced", random_state=42
                )),
            ]),
            {
                "classifier__max_depth": [4, 8, None],
                "classifier__min_samples_leaf": [5, 10, 20],
            },
        ),
        "Random Forest": (
            Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(
                    class_weight="balanced", random_state=42, n_jobs=-1
                )),
            ]),
            {
                "classifier__n_estimators": [200, 300],
                "classifier__max_depth": [None, 12],
                "classifier__min_samples_leaf": [2, 5],
            },
        ),
        "SVM (RBF)": (
            Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", SVC(
                    kernel="rbf", class_weight="balanced", probability=True,
                    random_state=42
                )),
            ]),
            {
                "classifier__C": [0.5, 1.0, 2.0],
                "classifier__gamma": ["scale"],
            },
        ),
    }

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

def main():
    X, y, data_path = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preprocessor = build_preprocessor(X_train)
    candidates = build_candidates(preprocessor)

    comparison_rows = []
    fitted_searches = {}

    print(f"Dataset: {data_path}")
    print(f"Rows: {len(X)} | Train: {len(X_train)} | Test: {len(X_test)}")
    print("\nStarting GridSearchCV for each candidate (scoring=recall, cv=5)...")

    for name, (pipeline, param_grid) in candidates.items():
        print(f"\nTuning {name}...")
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="recall",
            cv=cv,
            refit=True,
            return_train_score=True,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        fitted_searches[name] = search

        best_index = search.best_index_
        mean_train = float(search.cv_results_["mean_train_score"][best_index])
        mean_validation = float(search.cv_results_["mean_test_score"][best_index])
        holdout = evaluate_model(search.best_estimator_, X_test, y_test)

        comparison_rows.append({
            "model": name,
            "cv_train_recall": mean_train,
            "cv_validation_recall": mean_validation,
            "cv_recall_gap": mean_train - mean_validation,
            "holdout_accuracy": holdout["accuracy"],
            "holdout_precision": holdout["precision"],
            "holdout_recall": holdout["recall"],
            "holdout_f1_score": holdout["f1_score"],
            "holdout_roc_auc": holdout["roc_auc"],
            "best_params": json.dumps(search.best_params_, sort_keys=True),
        })

        # Keep every model's complete tuning results for reproducibility.
        pd.DataFrame(search.cv_results_).to_csv(
            ARTIFACT_DIR / f"{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_grid_search.csv",
            index=False,
        )

    comparison = pd.DataFrame(comparison_rows).sort_values(
        by=["cv_validation_recall", "holdout_roc_auc"],
        ascending=False,
    )
    comparison.to_csv(ARTIFACT_DIR / "tuned_model_comparison.csv", index=False)

    champion_name = comparison.iloc[0]["model"]
    champion_search = fitted_searches[champion_name]
    champion = champion_search.best_estimator_

    model_path = MODEL_DIR / "churn_v3.joblib"
    joblib.dump(champion, model_path)

    best_details = {
        "model": champion_name,
        "selection_metric": "5-fold cross-validation recall",
        "cv_best_recall": float(champion_search.best_score_),
        "cv_train_recall_at_best_params": float(
            champion_search.cv_results_["mean_train_score"][champion_search.best_index_]
        ),
        "cv_validation_recall_at_best_params": float(
            champion_search.cv_results_["mean_test_score"][champion_search.best_index_]
        ),
        "best_params": champion_search.best_params_,
        "model_path": str(model_path.relative_to(REPO_ROOT)),
        "dataset": str(data_path.relative_to(REPO_ROOT)),
        "test_size": 0.20,
        "random_state": 42,
        "cv_folds": 5,
    }
    with open(ARTIFACT_DIR / "champion_details.json", "w", encoding="utf-8") as f:
        json.dump(best_details, f, indent=4)

    # Learning curve on the training set, using recall as the score.
    train_sizes, train_scores, validation_scores = learning_curve(
        champion,
        X_train,
        y_train,
        cv=cv,
        scoring="recall",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
        shuffle=True,
        random_state=42,
    )
    learning_curve_df = pd.DataFrame({
        "training_rows": train_sizes,
        "train_recall_mean": train_scores.mean(axis=1),
        "train_recall_std": train_scores.std(axis=1),
        "validation_recall_mean": validation_scores.mean(axis=1),
        "validation_recall_std": validation_scores.std(axis=1),
    })
    learning_curve_df.to_csv(ARTIFACT_DIR / "learning_curve.csv", index=False)

    holdout = evaluate_model(champion, X_test, y_test)
    pd.DataFrame([{"model": champion_name, **holdout}]).to_csv(
        ARTIFACT_DIR / "champion_holdout_metrics.csv", index=False
    )

    print("\n=== Tuned model comparison ===")
    print(comparison.drop(columns=["best_params"]).to_string(index=False))
    print("\n=== Champion ===")
    print(json.dumps(best_details, indent=4))
    print("\n=== Champion holdout metrics ===")
    print(pd.Series(holdout).to_string())
    print(f"\nSaved champion model: {model_path}")
    print(f"Saved reports in: {ARTIFACT_DIR}")

if __name__ == "__main__":
    main()
