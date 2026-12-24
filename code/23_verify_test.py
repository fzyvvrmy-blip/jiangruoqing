"""Verify lag construction, row counts and risk groups independently in DuckDB."""
from pathlib import Path
import duckdb
import os
os.chdir(Path(__file__).resolve().parents[1])
db=duckdb.connect(config={'threads':3})
d='output/final_test'
for m in (11,12):
    n,y,errors=db.execute(f"""with counts as (
    select OriginAirportID,DestAirportID,Marketing_Airline_Network,count(*) k
    from 'data/clean/flights_2024_{m-1}.parquet' group by all),
    markets as (select OriginAirportID,DestAirportID,sum(k) s,sum(k*k)/sum(k)^2 h from counts group by all)
    select count(*) filter(HasArrival and ArrDel15 is not null and h is not null),
    sum(ArrDel15) filter(HasArrival and h is not null),
    count(*) filter((h is null)<>(HHILag1 is null) or abs(h-HHILag1)>1e-8 or s is distinct from MarketFlightsLag1)
    from 'data/clean/flights_2024_{m}.parquet' left join markets using(OriginAirportID,DestAirportID)""").fetchone()
    print(m,n,y,errors)
    assert errors==0
    assert (n,y)==db.execute(f"select count(*),sum(y) from '{d}/predictions_{m}.parquet'").fetchone()
db.execute(f"""copy (with q as (select month(FlightDate) mo, y, m4q_with_hhi p,
    ntile(10) over(partition by month(FlightDate) order by m4q_with_hhi,FlightDate,orig,dest,brand,flight,CRSDepTime) risk_group
    from '{d}/predictions_*.parquet')
    select mo,risk_group,count(*) flights,avg(p) predicted,avg(y) actual from q group by all order by 1,2)
    to '{d}/risk.csv' (header)""")
