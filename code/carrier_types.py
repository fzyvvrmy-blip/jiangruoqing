"""GAO-26-107740, Appendix I, footnote 13. Upgrade existing 2024 tables."""
from pathlib import Path
import duckdb

DATA = Path(__file__).resolve().parents[1] / "data"
TYPE_COLUMNS = """coalesce(c.CarrierType,error('Unmapped marketing carrier')) AS CarrierType,
                  c.LCC::TINYINT AS LCC"""


def register_carriers(db):
    db.read_csv(str(DATA / 'carrier_types_2024.csv'), header=True).create_view('carrier_types')
    codes = db.execute("SELECT Marketing_Airline_Network, CarrierType, LCC FROM carrier_types").fetchall()
    if len(codes) != 10 or len({r[0] for r in codes}) != 10 or any(
        kind not in ('Network','LCC','ULCC') or flag != int(kind != 'Network')
        for _, kind, flag in codes
    ):
        raise ValueError('Check carrier_types_2024.csv')


def upgrade(db, path):
    source = db.read_parquet(str(path))
    source.create_view('old_data', replace=True)
    keep = [col for col in source.columns if col not in ('CarrierType','LCC')]
    fields = ','.join(f'"{col}"' for col in keep)
    temp = path.with_suffix('.part')
    db.execute(f"""COPY (SELECT {fields.replace('"Marketing_Airline_Network"', 'f.Marketing_Airline_Network')},
                        {TYPE_COLUMNS} FROM old_data f
                        LEFT JOIN carrier_types c USING (Marketing_Airline_Network))
                   TO ? (FORMAT PARQUET, COMPRESSION ZSTD)""", [str(temp)])
    db.read_parquet(str(temp)).create_view('updated', replace=True)
    errors = db.execute(f"""
        WITH orig AS (SELECT row_number() OVER () AS i, hash({fields}) AS h FROM old_data),
             dest AS (SELECT row_number() OVER () AS i, hash({fields}) AS h FROM updated)
        SELECT count(*) FROM orig FULL JOIN dest USING(i) WHERE orig.h IS DISTINCT FROM dest.h
    """).fetchone()[0]
    if errors:
        raise ValueError(f'{path}: {errors} original rows changed')
    db.execute('DROP VIEW updated')
    db.execute('DROP VIEW old_data')
    temp.replace(path)
    print(path.name, 'verified', flush=True)


if __name__ == '__main__':
    folder = DATA / 'clean'
    with duckdb.connect(config={'threads': 1, 'memory_limit': '1500MB'}) as db:
        register_carriers(db)
        for month in range(1, 13):
            upgrade(db, folder / f'flights_2024_{month:02}.parquet')
        db.execute("COPY (SELECT * FROM read_parquet(?) LIMIT 500) TO ? (HEADER, FORMAT CSV)",
                   [str(folder/'flights_2024_01.parquet'), str(folder/'preview_2024_01.csv')])
