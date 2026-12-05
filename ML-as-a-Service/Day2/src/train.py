"""
RetailMind AI - Day 2
Compare Decision Tree, Random Forest and SVM against the Day 1 baseline.

Run from the repository directory containing Day1/ and Day2/:
    python -m Day2.src.train

If your folder names use lowercase, adjust the import/run path accordingly.
"""
from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

DAY2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = DAY2_DIR.parent
DAY1_DIR = REPO_DIR / "Day1"

DATA_PATH = DAY1_DIR / "data"/"Churn.csv"

MODEL_DIR = DAY2_DIR / "models"
ARTIFACT_DIR = DAY2_DIR / "artifacts"


def load_data():
 
    return pd.read_csv(DATA_PATH)


def prepare_data(df):
    df = df.copy()
    if "TotalCharges" not in df or "Churn" not in df:
        raise ValueError("Expected Telco columns 'TotalCharges' and 'Churn'.")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected or missing values found in Churn target.")

    drop_columns = ["Churn"]
    if "customerID" in df.columns:
        drop_columns.append("customerID")
    X = df.drop(columns=drop_columns)
    return X, y.astype("int64")


def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def build_models(X):
    # Scaling is included in the shared preprocessing pipeline.
    return {
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42, max_depth=8,
            min_samples_leaf=10
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=42, n_jobs=-1, min_samples_leaf=2
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, gamma="scale",
            class_weight="balanced", probability=True,
            random_state=42
        ),
    }


def evaluate_model(name, model, X_test, y_test):
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1_score": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
    }


def load_day1_baseline():
    baseline_path = DAY1_DIR / "artifacts" / "evaluation_metrics.csv"
    if not baseline_path.exists():
        print("Day 1 metrics not found; continuing without baseline comparison.")
        return None
    baseline = pd.read_csv(baseline_path)
    if baseline.empty:
        return None
    row = baseline.iloc[0].to_dict()
    row["model"] = row.get("model", "Day 1 Logistic Regression")
    return row


def main():
    from sklearn.model_selection import train_test_split

    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    results = []
    fitted_models = {}
    for name, classifier in build_models(X_train).items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", classifier),
        ])
        print(f"Training {name}...")
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        results.append(evaluate_model(name, pipeline, X_test, y_test))

    baseline = load_day1_baseline()
    if baseline is not None:
        results.insert(0, {
            "model": baseline.get("model", "Day 1 Logistic Regression"),
            "accuracy": baseline.get("accuracy"),
            "precision": baseline.get("precision"),
            "recall": baseline.get("recall"),
            "f1_score": baseline.get("f1_score"),
            "roc_auc": baseline.get("roc_auc"),
        })

    comparison = pd.DataFrame(results)
    # Select the best Day 2 model by recall, using ROC-AUC as tie-breaker.
    day2_results = comparison[comparison["model"].isin(fitted_models)]
    best_name = (
        day2_results.sort_values(
            ["recall", "roc_auc"], ascending=False
        ).iloc[0]["model"]
    )
    best_model = fitted_models[best_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    for name, fitted in fitted_models.items():
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(fitted, MODEL_DIR / f"{safe_name}.joblib")

    joblib.dump(best_model, MODEL_DIR / "best_day2_churn_model.joblib")
    comparison.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)

    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print(f"\nSelected Day 2 model (recall, then ROC-AUC): {best_name}")
    print(f"Saved models to: {MODEL_DIR}")
    print(f"Saved comparison to: {ARTIFACT_DIR / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
