
-- Week 11: Full ETL Pipeline Verification

-- Query 1: Raw weather records and latest load timestamp
SELECT
    COUNT(*) AS total_rows,
    MAX(loaded_at) AS latest_loaded_at
FROM public.weather_raw;

-- Actual results:
-- total_rows: 366
-- latest_loaded_at: 2026-12-16 03:53:56.582511+00


-- Query 2: Enriched weather records and running conditions
SELECT
    COUNT(*) AS total_rows,
    MAX(enriched_at) AS latest_enriched_at,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE good_for_running = TRUE)
        / NULLIF(COUNT(*), 0),
        1
    ) AS good_day_percentage
FROM public.weather_enriched;

-- Actual results:
-- total_rows: 366
-- latest_enriched_at: 2026-12-16 04:30:36.257208+00
-- good_day_percentage: 37.7


-- Verification observations:
-- All 366 raw records have corresponding enriched records.
-- The total includes 365 days from 2023 and one warmup record.
-- The pipeline successfully extracted and upserted 365 records.
-- No new dates required enrichment during this run.
--
-- The loaded_at and enriched_at columns use database defaults.
-- An upsert that does not explicitly change these columns
-- does not necessarily update their timestamps.
