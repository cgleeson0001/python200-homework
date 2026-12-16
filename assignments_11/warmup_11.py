"""Week 11 Prefect and reliable ETL warmup."""
from prefect import task, get_run_logger
# Prefect Q1:
# @task marks an individual unit of work that Prefect can track,
# retry, and log separately. @flow coordinates multiple tasks
# into a complete pipeline.
#
# I would NOT decorate a simple Celsius-to-Fahrenheit conversion
# helper with @task because it is a fast, deterministic, in-memory
# calculation that does not need separate retries or monitoring.
# Creating a Prefect task for every temperature conversion would
# add unnecessary orchestration overhead.


# Prefect Q2:
# Retry a failing API task up to 3 times, waiting 30 seconds
# between retries.

@task(name="call_api", retries=3, retry_delay_seconds=30)
def call_api():
    """Example API task with retry configuration."""
    pass

# Q3: Prefect's logs and UI show task states, durations, retries, and errors.
# Q4: raise_for_status() raises an HTTP exception for Prefect to retry;
# printing an error and proceeding could silently create incomplete data.
# Q5: Upsert on date makes reruns idempotent, avoiding duplicate rows.
# Q6: Incremental processing reads existing enriched dates and skips completed
# ones; for large datasets this cuts API calls, runtime, and costs.

from prefect import flow, get_run_logger, task


@task
def log_one_day() -> None:
    logger = get_run_logger()
    logger.info("Week 11 warmup task ran successfully.")


# Production Q3:
# This task stub demonstrates how to log the number of records
# upserted during an enrichment load.

@task
def load_enrichment_records(enrichment_records: list[dict]) -> int:
    logger = get_run_logger()

    # Placeholder for the actual Supabase upsert operation.
    upserted_count = len(enrichment_records)

    logger.info("Upserted %d enrichment records", upserted_count)
    return upserted_count


@flow(name="week-11-warmup", log_prints=True)
def warmup_flow() -> None:
    log_one_day()


if __name__ == "__main__":
    warmup_flow()



from prefect import task, get_run_logger


# Production Q3:
# A Prefect task stub for loading enrichment records.
@task(name="load-enrichment-records")
def load_enrichment_records(enrichment_records: list[dict]) -> int:
    """Stub demonstrating production task logging."""
    logger = get_run_logger()

    # In production, upsert enrichment_records into Supabase here.
    upserted_count = len(enrichment_records)

    logger.info("Upserted %d enrichment records", upserted_count)
    return upserted_count
