
from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_selector

DAY1_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = DAY1_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = DAY1_DIR / "models"
ARTIFACT_DIR = DAY1_DIR / "artifacts"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
METRICS_PATH = ARTIFACT_DIR / "evaluation_metrics.csv"
PREDICTIONS_PATH = ARTIFACT_DIR / "test_predictions.csv"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco churn dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download the Kaggle Telco Customer Churn CSV and place it in day1/data/raw/."
        )
    return pd.read_csv(path)


def prepare_features(data: pd.DataFrame):
    """Separate features and target; clean known dataset-specific fields."""
    required = {"Churn", "customerID", "TotalCharges"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")

    frame = data.copy()
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    y = frame["Churn"].map({"No": 0, "Yes": 1})

    if y.isna().any():
        raise ValueError("Target column 'Churn' contains unexpected values.")

    X = frame.drop(columns=["Churn", "customerID"])
    return X, y.astype("int64")


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Build preprocessing + Logistic Regression as one deployable pipeline."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate(data: pd.DataFrame):
    """Train, evaluate, save model, and export row-level test predictions."""
    X, y = prepare_features(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = build_pipeline(X_train)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": "LogisticRegression (balanced)",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "random_state": 42,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)

    predictions = X_test.copy()
    predictions["actual_churn"] = y_test.to_numpy()
    predictions["predicted_churn"] = y_pred
    predictions["churn_probability"] = y_prob
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")

    return model, metrics


def main():
    data = load_data()
    train_and_evaluate(data)


if __name__ == "__main__":
    main()
