"""
Universal churn prediction service for RetailMind AI.

Place this file in the repository root, alongside Day1/, Day2/, etc.

Example:
    from predict import ChurnPredictionService

    service = ChurnPredictionService("Day1/models/churn_pipeline.joblib")
    predictions = service.predict(customer_df)
"""

from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd


class ChurnPredictionService:
    """Load and use any compatible scikit-learn churn model saved with joblib."""

    def __init__(
        self,
        model_path: Union[str, Path],
        threshold: Optional[float] = None,
    ):
        # Relative model paths are resolved from this file's directory (repo root),
        # not from the notebook's current working directory.
        self.project_root = Path(__file__).resolve().parent
        supplied_path = Path(model_path).expanduser()

        if supplied_path.is_absolute():
            resolved_path = supplied_path
        else:
            resolved_path = self.project_root / supplied_path

        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {resolved_path}\n"
                "Pass a path relative to the repository root, for example "
                "'Day1/models/churn_pipeline.joblib'."
            )

        self.model_path = resolved_path.resolve()
        self.model = joblib.load(self.model_path)
        self.threshold = threshold

    @staticmethod
    def _positive_class_index(model) -> int:
        """Find the probability column corresponding to churn class 1."""
        classes = getattr(model, "classes_", None)

        # For a Pipeline, the final estimator usually exposes classes_.
        if classes is None and hasattr(model, "steps") and model.steps:
            classes = getattr(model.steps[-1][1], "classes_", None)

        if classes is not None:
            matches = np.where(np.asarray(classes) == 1)[0]
            if len(matches):
                return int(matches[0])
            # If class 1 is not present, use the final class as the positive class.
            return len(classes) - 1

        return 1

    def _get_churn_probability(self, customer_data: pd.DataFrame) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(customer_data)
            positive_index = self._positive_class_index(self.model)
            return np.asarray(probabilities)[:, positive_index]

        if hasattr(self.model, "decision_function"):
            # Convert decision scores to sigmoid scores. These are useful ranking
            # scores, but are not necessarily calibrated probabilities.
            scores = np.asarray(self.model.decision_function(customer_data))
            if scores.ndim == 2:
                scores = scores[:, self._positive_class_index(self.model)]
            scores = np.clip(scores, -700, 700)
            return 1.0 / (1.0 + np.exp(-scores))

        raise TypeError(
            "The loaded model must support predict_proba() or decision_function()."
        )

    def predict(self, customer_data: pd.DataFrame) -> pd.DataFrame:
        """Return predictions, churn scores, and Low/Medium/High risk segments."""
        if not isinstance(customer_data, pd.DataFrame):
            raise TypeError("customer_data must be a pandas DataFrame.")

        if customer_data.empty:
            raise ValueError("customer_data is empty.")

        probabilities = self._get_churn_probability(customer_data)

        if self.threshold is None:
            predictions = np.asarray(self.model.predict(customer_data))
        else:
            predictions = (probabilities >= self.threshold).astype(int)

        results = pd.DataFrame(index=customer_data.index)
        results["predicted_churn"] = predictions
        results["churn_probability"] = probabilities
        results["risk_segment"] = pd.cut(
            probabilities,
            bins=[-0.001, 0.30, 0.60, 1.001],
            labels=["Low", "Medium", "High"],
            include_lowest=True,
        )

        return results.reset_index(drop=True)

    def predict_with_input(self, customer_data: pd.DataFrame) -> pd.DataFrame:
        """Return the original customer columns together with prediction results."""
        predictions = self.predict(customer_data)
        return pd.concat(
            [customer_data.reset_index(drop=True), predictions],
            axis=1,
        )
