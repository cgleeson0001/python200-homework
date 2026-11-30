"""Isolated component tests: no dependency on the real Week 3 .pkl file."""

import joblib
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from weather_model import Prediction, WeatherClassifier


@pytest.fixture
def classifier(tmp_path):
    """Train a tiny, deterministic classifier for each test."""
    features = list(WeatherClassifier.FEATURES)
    rows = [
        [20, 10, 0, 10],
        [21, 11, 0, 11],
        [19, 9, 0.5, 12],
        [2, -5, 12, 45],
        [3, -4, 11, 43],
        [1, -6, 14, 48],
    ]
    labels = [1, 1, 1, 0, 0, 0]
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=1)),
    ])
    model.fit(pd.DataFrame(rows, columns=features), labels)
    model_path = tmp_path / "tiny_classifier.pkl"
    joblib.dump(model, model_path)
    return WeatherClassifier(model_path)


GOOD = {"temperature_2m_max": 20, "temperature_2m_min": 10,
        "precipitation_sum": 0, "wind_speed_10m_max": 10}
BAD = {"temperature_2m_max": 2, "temperature_2m_min": -5,
       "precipitation_sum": 12, "wind_speed_10m_max": 45}


@pytest.mark.parametrize("day,expected", [(GOOD, "good"), (BAD, "skip")])
def test_labels_for_clear_days(classifier, day, expected):
    """Tests behaviors 1 and 2: clear good and bad weather."""
    assert classifier.predict([day])[0].label == expected


def test_probability_is_between_zero_and_one(classifier):
    """Behavior 3."""
    probability = classifier.predict([GOOD])[0].probability
    assert 0.0 <= probability <= 1.0


def test_three_predictions_preserve_order_and_type(classifier):
    """Behavior 4."""
    results = classifier.predict([GOOD, BAD, GOOD])
    assert len(results) == 3
    assert all(isinstance(result, Prediction) for result in results)
    assert [result.label for result in results] == ["good", "skip", "good"]


def test_empty_days_returns_empty_list(classifier):
    """Behavior 5."""
    assert classifier.predict([]) == []


def test_missing_required_feature_is_named(classifier):
    """Behavior 6."""
    incomplete = {name: value for name, value in GOOD.items() if name != "precipitation_sum"}
    with pytest.raises(ValueError, match="precipitation_sum"):
        classifier.predict([incomplete])


def test_missing_model_path_raises_helpful_error(tmp_path):
    """Behavior 7."""
    with pytest.raises(FileNotFoundError, match="Weather model file not found"):
        WeatherClassifier(tmp_path / "absent.pkl")


# Mutation check: test_labels_for_clear_days catches a change that always
# returns "skip" because its GOOD case then fails. The original code is restored.
