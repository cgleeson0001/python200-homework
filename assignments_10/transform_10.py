"""Week 10: incrementally enrich Supabase weather records with ML and LLM.

Video: https://drive.google.com/file/d/1_BcJGK8atk7nLBY6RGCtXJ3as5tLB0uK/view?usp=sharing
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from prefect import flow, get_run_logger, task
from supabase import Client, create_client

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from weather_model.classifier import WeatherClassifier  # noqa: E402

FIELDS = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "wind_speed_10m_max"]
BATCH = 100


def get_client() -> Client:
    # Reuse the existing Week 9 .env. Never commit credentials.
    load_dotenv(ROOT.parent / "assignments_09" / ".env")
    load_dotenv(ROOT / ".env", override=True)
    url, key = os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("Missing SUPABASE_URL / SUPABASE_KEY in assignments_09/.env")
    return create_client(url, key)


def all_rows(client: Client, table: str, columns: str = "*") -> list[dict]:
    """Page through Supabase; the default API limit can truncate large tables."""
    found = []
    offset = 0
    while True:
        batch = client.table(table).select(columns).order("date").range(offset, offset + BATCH - 1).execute().data
        found.extend(batch)
        if len(batch) < BATCH:
            break
        offset += BATCH
    return found

def print_prediction_summary(predictions):
    if not predictions:
        print("Prediction summary: no new dates to classify.")
        return

    good_count = sum(p.label == "good" for p in predictions)
    skip_count = len(predictions) - good_count
    confidences = [p.probability for p in predictions]

    print(f"Predicted good running days: {good_count}")
    print(f"Predicted skip days: {skip_count}")
    print(
        f"Good-class probability range: "
        f"{min(confidences):.3f} to {max(confidences):.3f}"
    )
@task(name="read-unprocessed-weather")
def read_unprocessed() -> tuple[list[dict], int, int]:
    client = get_client()
    raw = all_rows(client, "weather_raw")
    already = {row["date"] for row in all_rows(client, "weather_enriched", "date")}
    missing = [row for row in raw if row["date"] not in already]
    print(f"Raw records: {len(raw)} | Already enriched: {len(already)} | New: {len(missing)}")
    return missing, len(raw), len(already)


def fallback_sentence(row: dict, label: str) -> str:
    action = "A run looks reasonable" if label == "good" else "Consider skipping an outdoor run"
    return (f"{action} with a high of {row['temperature_2m_max']}°C, "
            f"{row['precipitation_sum']} mm of rain, and wind up to "
            f"{row['wind_speed_10m_max']} km/h.")


def llm_summary(client, row: dict, label: str) -> str | None:
    from warmup_10 import call_with_retry
    prompt = (
        "Write exactly one concise sentence about outdoor running conditions. "
        "Do not change or override the ML classifier's label. "
        f"Classifier: {label}. Weather (Celsius/mm/kmh): "
        f"high={row['temperature_2m_max']}, low={row['temperature_2m_min']}, "
        f"rain={row['precipitation_sum']}, wind={row['wind_speed_10m_max']}."
    )
    return call_with_retry(client, [
        {"role": "system", "content": "You provide brief, grounded weather advice."},
        {"role": "user", "content": prompt},
    ], max_retries=2)



@task(name="classify-weather")
def classify_weather(rows: list[dict]) -> list[dict]:
    """Use the trained ML model to classify new weather records."""
    if not rows:
        print("No new dates to classify.")
        return []

    classifier = WeatherClassifier(
        ROOT / "models" / "weather_classifier.pkl"
    )
    predictions = classifier.predict(rows)

    good_count = sum(p.label == "good" for p in predictions)
    skip_count = len(predictions) - good_count
    confidences = [p.probability for p in predictions]

    print(f"Predicted good running days: {good_count}")
    print(f"Predicted skip days: {skip_count}")
    print(
        f"Good-class probability range: "
        f"{min(confidences):.3f} to {max(confidences):.3f}"
    )

    return [
        {
            **row,
            "ml_label": prediction.label,
            "ml_probability": prediction.probability,
        }
        for row, prediction in zip(rows, predictions)
    ]


@task(name="enrich-weather")
def enrich_weather(rows: list[dict]) -> list[dict]:
    """Generate a weather explanation for each ML prediction."""
    if not rows:
        print("No new dates to enrich.")
        return []

    openai_client = None

    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            openai_client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                timeout=15,
            )
        except Exception as exc:
            print(f"OpenAI unavailable: {exc}")
    else:
        print("No OpenAI key; using fallback summaries.")

    output = []

    for index, row in enumerate(rows, start=1):
        label = row["ml_label"]

        summary = None
        if openai_client is not None:
            summary = llm_summary(openai_client, row, label)

        summary = (
            summary or fallback_sentence(row, label)
        ).strip()

        output.append({
            "date": row["date"],
            "good_for_running": label == "good",
            "confidence": round(row["ml_probability"], 6),
            "llm_summary": summary,
        })

        if index % 50 == 0 or index == len(rows):
            print(f"Enriched {index}/{len(rows)}")

    return output



@task(name="upsert-enriched-weather")
def write_enriched(rows: list[dict]) -> int:
    if not rows:
        print("Nothing to upsert.")
        return 0
    client = get_client()
    for index in range(0, len(rows), BATCH):
        client.table("weather_enriched").upsert(rows[index:index+BATCH], on_conflict="date").execute()
    print(f"Upserted {len(rows)} enriched rows")
    return len(rows)

# Step 5 Reflection:
# A strong example is the January 3, 2023 recommendation:
# "Consider skipping an outdoor run with a high of 17.7°C,
# 29.9 mm of rain, and wind up to 28.8 km/h."
# This is useful because it provides specific weather conditions
# that support the decision to skip running outdoors.
#
# A weaker example is January 2, 2023:
# "A run looks reasonable with a high of 17.9°C,
# 2.6 mm of rain, and wind up to 11.5 km/h."
# Although the recommendation includes useful measurements,
# it does not explain how the rainfall might affect the run.
# This could happen because the summary prompt is too basic
# and does not require the model to explain weather tradeoffs.
#
# These examples came from the stored weather summaries.
# The pipeline may use fallback templates when the LLM is
# unavailable, so I cannot confirm that both were LLM-generated.

@task(name="verify-enriched-weather")
def verify() -> None:
    rows = all_rows(get_client(), "weather_enriched")
    print(f"Total weather_enriched rows: {len(rows)}")
    print(f"Good running days: {sum(r['good_for_running'] is True for r in rows)}")
    for row in rows[:5]:
        print(row["date"], "good=" + str(row["good_for_running"]),
              "confidence=" + str(row["confidence"]), row["llm_summary"])



@flow(name="week-10-weather-enrichment", log_prints=True)
def main():
    load_dotenv(ROOT.parent / "assignments_09" / ".env")
    load_dotenv(ROOT / ".env", override=True)

    missing, total_raw, already = read_unprocessed()

    classified = classify_weather(missing)
    enriched = enrich_weather(classified)
    written = write_enriched(enriched)

    verify()

    print(
        f"FINAL: raw={total_raw}, "
        f"previously_enriched={already}, "
        f"new_upserts={written}"
    )


# Step 8 Reflection:
#
# 1. Would this classifier work for a different city?
# The classifier was trained on Louisville weather data.
# It might not perform as well in a city with a different
# climate, so I would test its accuracy on the new city's
# data before using it there.
#
# 2. Can the LLM override the classifier?
# No. The ML model determines whether a day is good for
# running, while the LLM only explains the prediction.
# Allowing the LLM to override the label could introduce
# inconsistent decisions.
#
# 3. What is the main concern at 50,000 records?
# My biggest concern would be the cost and time of making
# thousands of LLM API calls. I would use batching, rate
# limits, retries, and incremental processing to control
# costs and make the pipeline more reliable.


if __name__ == "__main__":
    main()

