-- Query 1: Row count and date range
SELECT COUNT(*) AS total_rows,
       MIN(date) AS earliest_date,
       MAX(date) AS latest_date
FROM public.weather_raw;


-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-15

-- Query 2: Missing values in the four weather columns
SELECT COUNT(*) AS rows_with_missing_values
FROM public.weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;


-- rows_with_missing_values
-- 0

-- The SQL results should match the Python verification.
-- The database contains 366 rows instead of 365 because
-- I inserted a separate test record during the warmup.
-- Upsert makes the pipeline idempotent by preventing
-- duplicate dates when the script runs again.