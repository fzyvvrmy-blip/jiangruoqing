"""Run after 00_download_bts.py. Requires duckdb (tested with 2.0.1)."""
import csv
import tempfile
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "clean"

import duckdb
from carrier_types import register_carriers, TYPE_COLUMNS


def projection(fields):
    # Keep airport identifiers, flight numbers and local HHMM times as text.
    numeric = set("Year Quarter Month DayofMonth DayOfWeek DepDelay DepDelayMinutes DepDel15 "
                  "DepartureDelayGroups TaxiOut TaxiIn ArrDelay ArrDelayMinutes ArrDel15 "
                  "ArrivalDelayGroups Cancelled Diverted CRSElapsedTime ActualElapsedTime "
                  "AirTime Flights Distance DistanceGroup CarrierDelay WeatherDelay NASDelay "
                  "SecurityDelay LateAircraftDelay TotalAddGTime LongestAddGTime "
                  "DivAirportLandings DivReachedDest DivActualElapsedTime DivArrDelay DivDistance".split())
    expressions = []
    for field in fields:
        value = f'"{field}"'
        if field == 'FlightDate':
            value += '::DATE'
        elif field in numeric or field.endswith(('TotalGTime', 'LongestGTime')):
            value += '::DOUBLE'
        expressions.append(f'{value} AS "{field}"')
    return ', '.join(expressions)


def load_month(db, period, fields, from_zip=False):
    path = DATA / 'csv' / f'bts_marketing_{period}.csv'
    if path.exists() and not from_zip:
        return load_csv(db, path, fields)
    with tempfile.TemporaryDirectory() as temp:
        with zipfile.ZipFile(DATA / 'raw' / path.with_suffix('.zip').name) as archive:
            member, = [m for m in archive.namelist() if m.lower().endswith('.csv')]
            path = Path(temp) / path.name
            with archive.open(member) as src, path.open('wb') as dst:
                shutil.copyfileobj(src, dst)
        load_csv(db, path, fields)


def load_csv(db, path, fields):
    raw = db.read_csv(str(path), all_varchar=True, header=True)
    if [s.strip() for s in raw.columns[:-1]] != fields:
        raise ValueError(f'Unexpected schema in {path}')
    raw = raw.set_alias('input_rows')
    raw.create_view('source_rows', replace=True)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE flights AS
        SELECT {projection(fields)}, "{raw.columns[-1]}" AS extra
        FROM source_rows
    """)


MARKETS = """
    CREATE OR REPLACE TEMP TABLE current_markets AS
    WITH counts AS (
        SELECT OriginAirportID, DestAirportID, Marketing_Airline_Network, count(*) AS n
        FROM flights GROUP BY ALL
    )
    SELECT OriginAirportID, DestAirportID,
           sum(n)::INTEGER AS MarketFlightsLag1,
           count(*)::INTEGER AS NumAirlinesLag1,
           max(n) / sum(n) AS LargestShareLag1,
           sum(n*n) / (sum(n)*sum(n)) AS HHILag1
    FROM counts GROUP BY ALL
"""

ENRICH = f"""
    SELECT f.* EXCLUDE(extra),
           (ArrDelay >= 60)::INTEGER AS Delay60,
           (DayOfWeek >= 6)::INTEGER AS Weekend,
           (left(CRSDepTime, 2)::INTEGER % 24) AS ScheduledHour,
           (ArrDelay IS NOT NULL AND Cancelled=0 AND Diverted=0) AS HasArrival,
           p.MarketFlightsLag1, p.NumAirlinesLag1, p.LargestShareLag1, p.HHILag1, {TYPE_COLUMNS}
    FROM flights f LEFT JOIN carrier_types c USING (Marketing_Airline_Network)
    LEFT JOIN prior_markets p USING (OriginAirportID, DestAirportID)
"""


def process(db, period, fields, expected):
    load_month(db, period, fields)
    year, month = map(int, period.split('_'))
    checks = db.execute(f"""
        SELECT count(*), count(extra), count(*) - count(DISTINCT hash(f)),
               countif(Duplicate='Y'),
               countif(OriginAirportID IS NULL OR DestAirportID IS NULL
                   OR Marketing_Airline_Network IS NULL OR FlightDate IS NULL
                   OR year(FlightDate) <> {year} OR month(FlightDate) <> {month}
                   OR Flights IS DISTINCT FROM 1 OR Cancelled IS NULL OR Diverted IS NULL),
               countif(ArrDel15 IS DISTINCT FROM (ArrDelay >= 15)::INT),
               countif(DepDel15 IS DISTINCT FROM (DepDelay >= 15)::INT),
               countif(CRSDepTime IS NULL OR NOT regexp_full_match(CRSDepTime,'([01][0-9]|2[0-3])[0-5][0-9]|2400'))
        FROM flights f
    """).fetchone()
    print(period, 'checks', checks, flush=True)
    if checks[0] != expected or checks[1] or any(checks[4:]):
        raise ValueError(f'Unexpected data in {period}: {checks}')
    db.execute(MARKETS)
    routes = db.execute('SELECT count(*) FROM current_markets').fetchone()[0]
    result = [period, expected, routes, checks[2], checks[3]]
    if year == 2024:
        target = OUT / f'flights_{period}.parquet'
        temp = target.with_suffix('.part')
        db.execute(f"COPY ({ENRICH}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(temp)])
        clean = db.read_parquet(str(temp))
        clean.create_view('verified', replace=True)
        stats = db.execute("""
            SELECT count(*), countif(HHILag1 IS NULL),
                   countif(HHILag1 <= 0 OR HHILag1 > 1),
                   countif(Delay60 IS DISTINCT FROM (ArrDelay>=60)::INT),
                   countif(NOT HasArrival AND Cancelled=0 AND Diverted=0)
            FROM verified
        """).fetchone()
        if stats[0] != expected or any(stats[2:4]) or clean.columns[:119] != fields:
            raise ValueError(f'Output check failed for {period}: {stats}')
        result.extend([stats[1], stats[4]])
        if month == 1:
            db.execute("COPY (SELECT * FROM verified LIMIT 500) TO ? (HEADER, FORMAT CSV)",
                       [str(OUT / 'preview_2024_01.csv')])
        db.execute('DROP VIEW verified')
        temp.replace(target)
    else:
        result.extend(['',''])
    db.execute('CREATE OR REPLACE TEMP TABLE prior_markets AS FROM current_markets')
    db.execute('DROP TABLE flights')
    return result


def main():
    OUT.mkdir(exist_ok=True)
    with (DATA / 'bts_fields.csv').open(encoding='utf-8-sig') as file:
        fields = [row['field'] for row in csv.DictReader(file)]
    with (DATA / 'manifest.csv').open(encoding='utf-8-sig') as file:
        counts = {Path(r['file']).stem[-7:]: int(r['rows']) for r in csv.DictReader(file)}
    periods = ['2023_12'] + [f'2024_{month:02}' for month in range(1, 13)]
    with duckdb.connect(config={'threads': 3, 'memory_limit': '1500MB'}) as db:
        register_carriers(db)
        audit = [process(db, period, fields, counts[period]) for period in periods]
    with (OUT / 'quality.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['period', 'rows', 'routes', 'repeated_row_hashes', 'swap_flags',
                         'missing_previous_market', 'unexplained_missing_arrival'])
        writer.writerows(audit)


if __name__ == '__main__':
    main()
