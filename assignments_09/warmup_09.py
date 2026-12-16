"""Week 9 warmup: Supabase connection, CRUD, and idempotency."""
from datetime import date
from pathlib import Path
import os
from dotenv import load_dotenv
from supabase import Client, create_client

# --- Supabase Connection ---
# Q1: supabase-py needs the project URL and a publishable/anon API key.
# These are found in the Supabase project's settings (Data API / API Keys).
# Keep them in .env, not code, to avoid exposing credentials in GitHub.

def get_client() -> Client:
    """Load credentials from this assignment's .env and create a Supabase client."""
    load_dotenv(Path(__file__).resolve().parent / '.env')
    url = os.getenv('SUPABASE_URL')
    key = os.getenv('SUPABASE_KEY')
    if not url or not key:
        raise RuntimeError('Missing SUPABASE_URL or SUPABASE_KEY in assignments_09/.env')
    return create_client(url, key)

# Q3: Row Level Security (RLS) controls which rows each role/user can access.
# It was disabled for this course's non-sensitive practice tables to simplify
# client access. A real multi-user app should enable RLS so users only access
# their own authorized records. RLS and GRANT permissions are separate controls.

# --- supabase-py CRUD ---
# Q1: This is a test record for the current day, not a historical 2023 row.
def insert_test_record(supabase: Client):
    record = {
        'date': date.today().isoformat(),
        'temperature_2m_max': 20.0,
        'temperature_2m_min': 10.0,
        'precipitation_sum': 0.0,
        'wind_speed_10m_max': 15.0,
    }
    return supabase.table('weather_raw').insert(record).execute().data

# Q1 reflection: Inserting the same date twice causes a primary-key conflict.
# Upsert with on_conflict='date' makes repeated writes safe.

def get_records_by_date_range(supabase: Client, start: str, end: str):
    """Get all weather_raw rows with dates between start and end, inclusive."""
    return (supabase.table('weather_raw').select('*')
            .gte('date', start).lte('date', end).order('date').execute().data)

# Q3: insert requires a new primary key; upsert inserts new dates and updates
# existing ones. Use insert for immutable new events and upsert for daily
# weather snapshots that could be loaded again after a failed job.
def safe_upsert(supabase: Client, records: list[dict]) -> int:
    """Upsert rows using date as conflict key and print rows affected."""
    if not records:
        print('Upserted rows: 0')
        return 0
    updated = supabase.table('weather_raw').upsert(records, on_conflict='date').execute().data
    count = len(updated)
    print('Upserted rows:', count)
    return count

# --- Idempotency ---
# Q1: A pipeline may be retried after a partial crash. If it used plain insert,
# rerunning could create duplicates or fail on conflicting dates. Upsert keyed
# by date ensures that each date has one current row even after a retry.

if __name__ == '__main__':
    client = get_client()
    print('Supabase connection successful!')
    print('Test insert:', insert_test_record(client))
    today = date.today().isoformat()
    print('Date-range query:', get_records_by_date_range(client, today, today))
    safe_upsert(client, [{
        'date': today,
        'temperature_2m_max': 20.0,
        'temperature_2m_min': 10.0,
        'precipitation_sum': 0.0,
        'wind_speed_10m_max': 15.0,
    }])
