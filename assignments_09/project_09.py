"""Week 9: extract 2023 Louisville weather from Open-Meteo and upsert Supabase.

Video link: https://drive.google.com/file/d/1EOVip8Jb1vJ6Z1-WhydImz-2x59cUyC2/view?usp=sharing
import os
from pathlib import Path
import requests
from dotenv import load_dotenv
from supabase import Client, create_client

API_URL = 'https://archive-api.open-meteo.com/v1/archive'
DAILY_COLUMNS = [
    'temperature_2m_max', 'temperature_2m_min',
    'precipitation_sum', 'wind_speed_10m_max',
]


def get_client() -> Client:
    load_dotenv(Path(__file__).resolve().parent / '.env')
    url, key = os.getenv('SUPABASE_URL'), os.getenv('SUPABASE_KEY')
    if not url or not key:
        raise RuntimeError('SUPABASE_URL and SUPABASE_KEY must be set in assignments_09/.env')
    return create_client(url, key)


def extract() -> dict:
    """Get full-year historical daily weather for Louisville, Kentucky."""
    params = {
        'latitude': 38.2527,
        'longitude': -85.7585,
        'start_date': '2023-01-01',
        'end_date': '2023-12-31',
        'daily': ','.join(DAILY_COLUMNS),
        'timezone': 'America/New_York',
    }
    response = requests.get(API_URL, params=params, timeout=90)
    response.raise_for_status()
    payload = response.json()
    if 'daily' not in payload:
        raise ValueError(f'Unexpected Open-Meteo response: {payload}')
    print('Extracted weather for:', payload.get('latitude'), payload.get('longitude'))
    print('Daily dates returned:', len(payload['daily'].get('time', [])))
    return payload


def transform(payload: dict) -> list[dict]:
    """Convert Open-Meteo column arrays into row-oriented weather dictionaries."""
    daily = payload['daily']
    dates = daily['time']
    for name in DAILY_COLUMNS:
        if name not in daily or len(daily[name]) != len(dates):
            raise ValueError(f'Missing or misaligned daily column: {name}')
    records = [
        {'date': day, **{column: daily[column][i] for column in DAILY_COLUMNS}}
        for i, day in enumerate(dates)
    ]
    print('Transformed record count:', len(records))
    print('First record:', records[0] if records else None)
    print('Last record:', records[-1] if records else None)
    # Reflection: 2023 was not a leap year, so 365 daily records are expected.
    # Confirm the actual count from the run; missing days or API errors could
    # create a discrepancy, though this is usually a complete daily series.
    return records


def load(client: Client, records: list[dict], batch_size: int = 100) -> None:
    """Upsert in batches to avoid large API requests and allow safe reruns."""
    total = 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        result = client.table('weather_raw').upsert(batch, on_conflict='date').execute()
        total += len(result.data)
        print(f'Loaded {total}/{len(records)} records')
    print('Upserted rows this run:', total)
    # Reflection: Running this pipeline twice should not increase the number
    # of unique dates, because upsert updates rows on primary-key conflict.


def fetch_all(client: Client, table: str) -> list[dict]:
    """Page through Supabase results rather than relying on the default row cap."""
    all_rows = []
    start, page_size = 0, 500
    while True:
        rows = (client.table(table).select('*').order('date')
                .range(start, start + page_size - 1).execute().data)
        all_rows.extend(rows)
        if len(rows) < page_size:
            return all_rows
        start += page_size


def verify(client: Client) -> None:
    records = fetch_all(client, 'weather_raw')
    print('Total weather_raw rows:', len(records))
    print('Earliest date:', records[0]['date'] if records else None)
    print('Latest date:', records[-1]['date'] if records else None)
    july4 = next((row for row in records if row['date'] == '2023-07-04'), None)
    print('2023-07-04:', july4)
    # The warmup inserts today's date, so the overall table may contain 366
    # rows even though the 2023 extract correctly contains 365 days.


def main() -> None:
    client = get_client()
    records = transform(extract())
    if len(records) != 365:
        print('WARNING: Expected 365 daily records for 2023; received', len(records))
    load(client, records)
    verify(client)


if __name__ == '__main__':
    main()
