
-- Week 10 SQL verification
-- Run in Supabase SQL Editor.


-- Query 1: Find dates in weather_raw
-- that have not been enriched yet.

SELECT r.date
FROM public.weather_raw AS r
LEFT JOIN public.weather_enriched AS e
    ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- BEFORE:
-- The initial transform had already been run before I
-- recorded SQL verification results, so I do not have
-- an observed before-run count.
-- If weather_enriched was empty initially, the expected
-- before result would have been 366 unenriched dates:
-- 365 historical dates plus one warmup test date.
--
-- AFTER (actual result):
-- 0 rows returned.
--
-- The pipeline later detected 366 previously enriched
-- records and processed 0 new dates.
-- This demonstrates incremental processing because
-- previously enriched records are skipped on reruns.



-- All enriched records grouped by the ML label.
SELECT good_for_running, COUNT(*) AS day_count
FROM public.weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running DESC;

-- Actual results:
-- TRUE:  138 days
-- FALSE: 228 days
-- TOTAL: 366 days


-- Check for missing summaries.
SELECT COUNT(*) AS missing_summaries
FROM public.weather_enriched
WHERE llm_summary IS NULL OR llm_summary = '';

-- Actual result: 0


-- Five examples with ML confidence and generated/fallback summaries.
SELECT date, good_for_running, confidence, llm_summary
FROM public.weather_enriched
ORDER BY date
LIMIT 5;

-- Observed examples:
-- 2023-01-01: TRUE,  confidence 1.0
-- 2023-01-02: TRUE,  confidence 1.0
-- 2023-01-03: FALSE, confidence 0.0
-- 2023-01-04: TRUE,  confidence 1.0
-- 2023-01-05: TRUE,  confidence 1.0
-- All five records have weather recommendations.


-- Pipeline verification:
-- Raw records: 366
-- Previously enriched: 366
-- New records processed: 0
-- Total enriched records: 366
-- Missing summaries: 0
--
-- The pipeline completed successfully.
-- Since all records were already enriched, it skipped
-- processing them again, demonstrating incremental processing.


-- Reflection:
-- I used my existing weather classifier to identify good
-- and bad running days and stored the results in Supabase.
-- Out of 366 records, 138 were good running days and
-- 228 were days to skip. There were no missing summaries.
--
-- I noticed that the recommendations were more useful
-- when they included specific details like temperature,
-- precipitation, and wind speed. However, some summaries
-- were basic and could provide more context.
--
-- The ML model determines whether a day is good for running,
-- while an LLM can explain the prediction but should not
-- override it. The classifier was trained using Louisville
-- weather data, so I would evaluate its performance before
-- using it for other cities.
--
-- If I scaled this pipeline to 50,000 records, I would
-- use batching, rate limits, cost controls, and checkpoints.
-- Incremental processing would also prevent unnecessary
-- repeated predictions and API calls.
