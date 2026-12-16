
-- Week 10 SQL verification
-- Run in Supabase SQL Editor.

-- Before and after: number of raw records still needing enrichment.
SELECT COUNT(*) AS missing_enrichment
FROM public.weather_raw AS r
LEFT JOIN public.weather_enriched AS e ON e.date = r.date
WHERE e.date IS NULL;

-- Actual result: 0
-- All 366 raw records have been enriched.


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
