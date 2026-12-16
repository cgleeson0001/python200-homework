"""Week 11: full Prefect weather ETL, Louisville 2023.

Video: https://drive.google.com/file/d/1WUcVkjErhPxFo2aVmTGGPq2DFf-SVaYk/view?usp=sharing
"""

import os
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from prefect import flow, get_run_logger, task
from supabase import Client, create_client

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from weather_model.classifier import WeatherClassifier  # noqa: E402

API_URL = "https://archive-api.open-meteo.com/v1/archive"
COLUMNS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


def get_client() -> Client:
    # Reuse the verified Week 9 environment file; keep it out of Git.
    load_dotenv(ROOT / "assignments_09" / ".env")
    load_dotenv(HERE / ".env")
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise ValueError("Set SUPABASE_URL and SUPABASE_KEY in assignments_09/.env")
    return create_client(url, key)


def get_all_rows(client: Client, table: str, fields: str = "*") -> list[dict[str, Any]]:
    # Supabase API defaults to a 1,000-row result limit; paginate for scaling.
    rows: list[dict[str, Any]] = []
    page_size = 500
    while True:
        part = client.table(table).select(fields).range(len(rows), len(rows) + page_size - 1).execute().data
        rows.extend(part)
        if len(part) < page_size:
            return rows


@task(name="extract", retries=2, retry_delay_seconds=10)
def extract() -> list[dict[str, Any]]:
    logger = get_run_logger()
    response = requests.get(API_URL, params={
        "latitude": 38.27768,
        "longitude": -85.743225,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": ",".join(COLUMNS),
        "timezone": "America/New_York",
    }, timeout=90)
    response.raise_for_status()
    daily = response.json()["daily"]
    rows = [
        {"date": day, **{field: daily[field][i] for field in COLUMNS}}
        for i, day in enumerate(daily["time"])
    ]
    logger.info("Extracted %d Louisville weather records (%s to %s)", len(rows), rows[0]["date"], rows[-1]["date"])
    return rows


@task(name="load-raw", retries=2, retry_delay_seconds=5)
def load_raw(rows: list[dict[str, Any]]) -> int:
    logger = get_run_logger()
    if not rows:
        logger.info("No raw data to upsert.")
        return 0
    client = get_client()
    for start in range(0, len(rows), 100):
        batch = rows[start:start + 100]
        client.table("weather_raw").upsert(batch, on_conflict="date").execute()
        logger.info("Raw upsert progress %d/%d", min(start + len(batch), len(rows)), len(rows))
    return len(rows)


def fallback_summary(row: dict[str, Any], good: bool) -> str:
    lead = "A run looks reasonable" if good else "Consider skipping an outdoor run"
    return (f"{lead} with a high of {row['temperature_2m_max']}°C, "
            f"{row['precipitation_sum']} mm of rain, and wind up to "
            f"{row['wind_speed_10m_max']} km/h.")


def summary_for(row: dict[str, Any], good: bool, openai_client: Any) -> str:
    if openai_client is None:
        return fallback_summary(row, good)
    label = "good" if good else "skip"
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Write exactly one practical sentence about outdoor running. Respect the provided ML label; never reverse it."},
                {"role": "user", "content": (
                    f"ML recommendation: {label}. High {row['temperature_2m_max']}°C, "
                    f"low {row['temperature_2m_min']}°C, precipitation "
                    f"{row['precipitation_sum']} mm, wind {row['wind_speed_10m_max']} km/h."
                )},
            ],
            max_tokens=80,
            temperature=0.2,
        )
        result = completion.choices[0].message.content
        return result.strip() if result else fallback_summary(row, good)
    except Exception as exc:
        get_run_logger().warning("OpenAI unavailable for %s: %s; using fallback.", row["date"], exc)
        return fallback_summary(row, good)


@task(name="transform", retries=1, retry_delay_seconds=5)
def transform(_raw_count: int) -> list[dict[str, Any]]:
    # _raw_count is a dependency on load_raw: transform starts after raw loading.
    logger = get_run_logger()
    client = get_client()
    raw = get_all_rows(client, "weather_raw")
    enriched_dates = {r["date"] for r in get_all_rows(client, "weather_enriched", "date")}
    pending = [r for r in raw if r["date"] not in enriched_dates]
    logger.info("Raw=%d, enriched=%d, pending=%d", len(raw), len(enriched_dates), len(pending))
    if not pending:
        logger.info("All rows already enriched; incremental transform is a no-op.")
        return []

    model = WeatherClassifier(HERE / "models" / "weather_classifier.pkl")
    predictions = model.predict(pending)
    openai_client = None
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        except Exception as exc:
            logger.warning("Could not initialize OpenAI: %s; using fallback.", exc)
    else:
        logger.warning("OPENAI_API_KEY not set: using deterministic fallback summaries.")

    output: list[dict[str, Any]] = []
    for i, (row, prediction) in enumerate(zip(pending, predictions), start=1):
        good = prediction.label == "good"
        output.append({
            "date": row["date"],
            "good_for_running": good,
            "confidence": prediction.probability,
            "llm_summary": summary_for(row, good, openai_client),
        })
        if i % 50 == 0 or i == len(pending):
            logger.info("Enriched %d/%d new records", i, len(pending))
    return output


@task(name="load-enriched", retries=2, retry_delay_seconds=5)
def load_enriched(rows: list[dict[str, Any]]) -> int:
    logger = get_run_logger()
    if not rows:
        logger.info("Nothing to upsert into weather_enriched.")
        return 0
    client = get_client()
    for start in range(0, len(rows), 100):
        client.table("weather_enriched").upsert(rows[start:start + 100], on_conflict="date").execute()
        logger.info("Enriched upsert progress %d/%d", min(start + 100, len(rows)), len(rows))
    return len(rows)


@flow(name="week-11-full-weather-etl", log_prints=True)
def weather_etl() -> None:
    logger = get_run_logger()
    extracted = extract()
    raw_loaded = load_raw(extracted)
    enriched = transform(raw_loaded)
    saved = load_enriched(enriched)
    logger.info("PIPELINE COMPLETE: extracted=%d raw_upserts=%d new_enriched=%d", len(extracted), raw_loaded, saved)


if __name__ == "__main__":
    weather_etl()
