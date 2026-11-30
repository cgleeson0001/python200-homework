"""Week 4 warmups: classes, dataclasses, and pytest."""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest


# --- Q1: Class that loads JSON once ---
class ModelInfo:
    """Load metadata once so repeated queries do not reread the file."""

    def __init__(self, path: str | Path) -> None:
        with open(path, encoding="utf-8") as file:
            self.data = json.load(file)

    def feature_count(self) -> int:
        """Return the number of features stored in metadata."""
        return len(self.data["features"])


example_path = Path("models/warmup_info.json")
example_path.parent.mkdir(exist_ok=True)
example_path.write_text(json.dumps({"features": ["temperature", "rain", "wind"]}), encoding="utf-8")
info = ModelInfo(example_path)
print("Q1 feature count:", info.feature_count())
# Loading in __init__ reads the disk only once, so repeated method calls are faster.


# --- Q2: Dataclass ---
@dataclass
class DayForecast:
    date: str
    high_c: float
    will_rain: bool

    def summary(self) -> str:
        """Describe the forecast in a single readable sentence."""
        rain_text = "rain expected" if self.will_rain else "no rain expected"
        return f"{self.date}: high {self.high_c:.1f}C, {rain_text}"


print("Q2:", DayForecast("2023-06-15", 24.1, True).summary())
print("Q2:", DayForecast("2023-06-16", 26.3, False).summary())
# @dataclass automatically creates __init__ and a useful __repr__ for us.


# --- Q3: Validate input with tests ---
def parse_temperature(text: str) -> float:
    """Parse a numeric temperature or raise a helpful ValueError."""
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid temperature: {text!r}") from exc


def test_parse_temperature_valid() -> None:
    assert parse_temperature("24.1") == pytest.approx(24.1)


def test_parse_temperature_bad_input_raises() -> None:
    with pytest.raises(ValueError, match="temperature"):
        parse_temperature("hot")


# Without match, pytest would accept an unrelated ValueError with an
# unhelpful message, so it would not protect our error-message requirement.
