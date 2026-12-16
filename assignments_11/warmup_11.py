"""Week 11 Prefect and reliable ETL warmup."""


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

# Q2: @task(retries=3, retry_delay_seconds=30) retries intermittent failures
# three times, waiting 30 seconds between retries.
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


@flow(name="week-11-warmup", log_prints=True)
def warmup_flow() -> None:
    log_one_day()


if __name__ == "__main__":
    warmup_flow()
