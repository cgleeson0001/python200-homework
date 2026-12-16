# Week 11 Pipeline Run Reflection

**Actual date/time:** [Fill in]
**Prefect flow state:** [Fill in after running]
**Extracted rows:** [Fill in]
**Raw upserts:** [Fill in]
**Newly enriched rows:** [Fill in]
**Raw table count:** [Fill in from SQL]
**Enriched table count:** [Fill in from SQL]
**Good-day percentage:** [Fill in from SQL]

## Reflection

I successfully ran my full Prefect ETL pipeline using Python, Supabase, and historical Louisville weather data from 2023. The pipeline extracted 365 weather records and upserted all 365 into weather_raw without creating duplicates. All four Prefect tasks completed successfully with no errors.

During the transform step, the pipeline found 366 raw records and 366 previously enriched records, so there were 0 new records to process. This demonstrated incremental processing because the pipeline skipped unnecessary ML predictions and LLM API calls instead of repeating work.

I used the Prefect logs to monitor each task and confirm that the pipeline completed successfully. My SQL verification showed 366 records in both tables, with 37.7% classified as good running days. I also noticed that the latest loaded_at timestamp remained December 16, 2026, at 03:53 UTC, even after rerunning the pipeline. This helped me understand that database default timestamps do not automatically refresh during an upsert.

If I scaled this pipeline to thousands of records, I would improve batching, API rate limiting, retries, and checkpointing to make it more efficient and reliable.

I also reviewed the existing weather recommendations in `weather_enriched`. One record that stood out was January 3, 2023, which recommended skipping an outdoor run because of 29.9 mm of rain and winds reaching 28.8 km/h. I thought this was a useful recommendation because it explained the decision using specific weather measurements. The January 2 recommendation was less detailed because it suggested running despite some rain without explaining the potential impact. These summaries appear to follow a standard template, so I would improve the explanation logic or LLM prompt to provide more useful context. Since the Week 11 run found zero new dates to enrich, I evaluated the previously stored summaries rather than claiming this run generated new ones.

## Video

https://drive.google.com/file/d/1WUcVkjErhPxFo2aVmTGGPq2DFf-SVaYk/view?usp=sharing

### LLM Summary Evaluation

I reviewed the summaries already stored in `weather_enriched`. One that stood out was January 3, 2023: "Consider skipping an outdoor run with a high of 17.7°C, 29.9 mm of rain, and wind up to 28.8 km/h." This recommendation was useful because it explained the decision with specific weather conditions, especially the heavy rainfall and wind. I also noticed that some summaries were generic and could explain the tradeoffs better. Since the Week 11 pipeline found zero new records to enrich, these were previously stored summaries rather than new LLM responses generated during this run.

If I deployed this pipeline to run every morning, I would use a Prefect schedule to trigger it automatically. I would also update the extract task to pull the previous day's weather data instead of the fixed 2023 date range. The incremental processing logic would check whether that date was already enriched and only process new records. This would keep the pipeline updated daily without creating duplicates or making unnecessary API calls.