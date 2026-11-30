"""Demonstration of the Week 4 reusable weather model component."""

from pathlib import Path

from weather_model import WeatherClassifier


def main() -> None:
    """Load the real model and display four example predictions."""
    model_path = Path(__file__).resolve().parent / "models" / "weather_classifier.pkl"
    classifier = WeatherClassifier(model_path)
    days = [
        {"temperature_2m_max": 19, "temperature_2m_min": 10,
         "precipitation_sum": 0, "wind_speed_10m_max": 12},
        {"temperature_2m_max": 33, "temperature_2m_min": 25,
         "precipitation_sum": 12, "wind_speed_10m_max": 42},
        {"temperature_2m_max": 26, "temperature_2m_min": 8,
         "precipitation_sum": 2.9, "wind_speed_10m_max": 29},
        {"temperature_2m_max": 5, "temperature_2m_min": -2,
         "precipitation_sum": 0, "wind_speed_10m_max": 8},
    ]
    for number, (day, prediction) in enumerate(zip(days, classifier.predict(days)), 1):
        print(f"Day {number}: {day} -> {prediction.label} "
              f"(probability good: {prediction.probability:.2f})")


# With no __main__ guard, importing this file would immediately execute the
# example predictions, even if another program only wanted to reuse a helper.
if __name__ == "__main__":
    main()


# --- Task 6: Reflection ---
# 1. Fixed column order prevents a caller's dict with precipitation before
#    temperature from sending rain amounts into the model's temperature slot.
# 2. Tests using a tiny fixture remain fast, deterministic, self-contained,
#    and independent of a missing or replaced real model file.
# 3. The class accepts a batch of dicts and exposes a small, typed interface;
#    before production, I would add input type/range validation and monitoring.
