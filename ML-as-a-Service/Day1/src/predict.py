from pathlib import Path
import joblib
import pandas as pd

DAY1_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = DAY1_DIR / "models" / "churn_pipeline.joblib"


class ChurnPredictionService:
    """Loads the persisted pipeline once and predicts churn for new customers."""

    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run the Day 1 training notebook first."
            )
        self.model = joblib.load(model_path)

    def predict(self, customer_records: pd.DataFrame) -> pd.DataFrame:
        """Return churn class and churn probability for each input customer."""
        if not isinstance(customer_records, pd.DataFrame):
            raise TypeError("customer_records must be a pandas DataFrame.")

        probabilities = self.model.predict_proba(customer_records)[:, 1]
        predictions = self.model.predict(customer_records)

        result = pd.DataFrame(index=customer_records.index)
        result["predicted_churn"] = predictions
        result["churn_probability"] = probabilities
        result["risk_segment"] = pd.cut(
            probabilities,
            bins=[-0.001, 0.30, 0.60, 1.0],
            labels=["Low", "Medium", "High"],
        )
        return result.reset_index(drop=True)


if __name__ == "__main__":
    print("Import ChurnPredictionService and call predict() with customer feature rows.")
