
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


-- Running-day percentage reflection:
-- The classifier labeled 37.7% of the 366 records as
-- good running days. This seems plausible for Louisville
-- because the city experiences seasonal temperature changes,
-- summer heat, winter cold, and rainy days.
-- However, this percentage reflects the classifier's rules
-- and predictions, not a verified measure of ideal running
-- conditions. I would compare predictions with actual
-- weather conditions before deciding how accurate they are.


-- Good-running-day percentage reflection:
-- The classifier labeled 37.7% of days as good for running.
-- This seems reasonable for Louisville because seasonal temperature
-- changes, summer heat, winter cold, and rainfall can make outdoor
-- running less comfortable on many days.
-- However, this percentage reflects the model's predictions,
-- not an independently verified measure of running conditions.
