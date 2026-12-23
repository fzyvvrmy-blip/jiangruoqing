"""Compare market definitions before looking at delay outcomes."""
from pathlib import Path
import duckdb

root = Path(__file__).resolve().parents[1]
out = root / "output/tables/hhi_comparison.csv"
out.parent.mkdir(exist_ok=True, parents=True)
db = duckdb.connect()
db.read_parquet(str(root / "data/clean/flights_2024_*.parquet")).create_view("flights")
db.execute("""
CREATE TEMP TABLE comparison AS
WITH counts AS (
    SELECT Month + 1 AS m, least(OriginAirportID, DestAirportID) AS a,
           greatest(OriginAirportID, DestAirportID) AS b,
           Marketing_Airline_Network, count(*) AS n
    FROM flights WHERE Month BETWEEN 1 AND 9 GROUP BY ALL
), pooled AS (
    SELECT m,a,b,sum(n*n)/sum(n)^2 AS pooled_hhi FROM counts GROUP BY ALL
), markets AS (
    SELECT Month AS m, OriginAirportID AS orig, DestAirportID AS dest,
           HHILag1, count(*) AS flights_n
    FROM flights WHERE Month BETWEEN 2 AND 10 AND HHILag1 IS NOT NULL GROUP BY ALL
)
SELECT markets.*, pooled_hhi, abs(HHILag1-pooled_hhi) AS gap
FROM markets JOIN pooled ON markets.m=pooled.m
    AND least(orig,dest)=a AND greatest(orig,dest)=b
""")
table = db.sql("""
SELECT coalesce(m::INT::VARCHAR,'All') AS month_2024, count(*) AS directed_markets,
       sum(flights_n) AS flights, round(avg(gap),6) AS mean_abs_diff,
       round(quantile_cont(gap,0.95),6) AS p95_abs_diff,
       round(100*avg((gap<0.01)::INT),2) AS pct_markets_diff_lt_001,
       round(100*sum(if(gap<0.01,flights_n,0))/sum(flights_n),2) AS pct_flights_diff_lt_001
FROM comparison GROUP BY ROLLUP(m) ORDER BY m NULLS LAST
""")
table.write_csv(str(out),header=True)
print(out.read_text().splitlines()[-1])
