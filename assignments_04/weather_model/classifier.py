"""Load an existing weather model and predict running conditions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


@dataclass
class Prediction:
    """A running recommendation and the probability of good conditions."""

    label: str
    probability: float


class WeatherClassifier:
    """Use a fitted scikit-learn pipeline for weather predictions."""

    FEATURES = (
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
    )

    def __init__(self, model_path: str | Path) -> None:
        """Load a fitted pipeline.

        Raises:
            FileNotFoundError: If the saved model does not exist.
        """
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Weather model file not found: {path}")
        self.model = joblib.load(path)

    def predict(self, days: list[dict[str, Any]]) -> list[Prediction]:
        """Predict good/skip for each day, preserving caller order.

        Args:
            days: Weather records containing all four required features.

        Returns:
            A Prediction object for every input day; [] for no days.

        Raises:
            ValueError: If a record is missing one or more required features.
        """
        if not days:
            return []
        for index, day in enumerate(days, start=1):
            missing = [name for name in self.FEATURES if name not in day]
            if missing:
                raise ValueError(f"Day {index} missing required features: {', '.join(missing)}")

        # Explicit ordering prevents mismatched model input columns.
        X = pd.DataFrame(days).loc[:, list(self.FEATURES)]
        labels = self.model.predict(X)
        classes = list(self.model.classes_)
        good_index = classes.index(1)
        probabilities = self.model.predict_proba(X)[:, good_index]
        return [
            Prediction("good" if int(label) == 1 else "skip", float(probability))
            for label, probability in zip(labels, probabilities)
        ]
