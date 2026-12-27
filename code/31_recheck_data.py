"""Build compact M1-M4 design inputs. Run from CourseProject."""
from pathlib import Path
import duckdb,csv
out=Path('output/reduced_checks')
out.mkdir(exist_ok=True)
cache=Path('../tmp/recheck')
cache.mkdir(exist_ok=True,parents=True)
db=duckdb.connect(config={'threads':2,'memory_limit':'550MB','preserve_insertion_order':False})
q=db.execute
q(f"set temp_directory='{cache.as_posix()}/spill'")
q("""create temp table dec as select FlightDate,Origin,Dest,Marketing_Airline_Network,CRSDepTime,CRSArrTime,
CRSElapsedTime,ArrDel15,ArrDelay,Cancelled,Diverted from read_csv_auto('data/csv/bts_marketing_2023_12.csv',header=true)""")
def file(i):
    if i==13:return "(select * from dec where false)"
    return 'dec' if i==0 else f"'data/clean/flights_2024_{i:02}.parquet'"
def times(i,extra=''):
    return f"""select FlightDate::date dt,Origin o,Dest d,CRSDepTime::int dep,CRSArrTime::int arr,
    CRSElapsedTime::int dur {extra} from {file(i)}"""
q("create macro mins(t) as (t//100*60+t%100)")
# Choose the local arrival date whose implied UTC offset difference is closest to zero.
q("create macro aday(dt,dep,arr,dur) as (dt+case when abs(mins(dep)+dur-mins(arr%2400)-1440*round((mins(dep)+dur-mins(arr%2400))/1440))>360 then (arr%2400<dep)::int else round((mins(dep)+dur-mins(arr%2400))/1440)::int end)")
rows=[]
for i in range(1,13):
    q(f"""create or replace temp table prev as select Origin o,Dest d,Marketing_Airline_Network c,
    case when Cancelled=0 and Diverted=0 and ArrDelay is not null then ArrDel15::int end y from {file(i-1)}""")
    q(f"""create or replace temp table cur as {times(i,',Marketing_Airline_Network c, DayOfWeek::int dow,ScheduledHour::int hr,Delay60::int severe,LCC::int lcc,Flight_Number_Marketing_Airline flight,Distance/1000 miles,HHILag1 hhi,MarketFlightsLag1 size_n,case when HasArrival then ArrDel15::int end y')}""")
    q(f"""create or replace temp table arrivals as select d,aday(dt,dep,arr,dur) ad,arr%2400//100 ah,count(*) ta
    from (select dt,o,d,dep,arr,dur from cur union all {times(i-1)} where FlightDate>=date '2024-{i:02}-01'-2
    union all {times(i+1)} where FlightDate<date '2024-{i+1:02}-01'+2) group by all""")
    q("""create or replace temp table result as
    with p as (select o,d,c,count(*) k from prev group by all),
    v as (select least(o,d) lo,greatest(o,d) hi,c,sum(k) k2 from p group by all),
    pooled as (select lo,hi,sum(k2*k2)/sum(k2)^2 both_hhi from v group by all),
    r as (select o,d,sum(k)::int n,count(*)::int brands,sum(k*k)/sum(k)^2 hh from p group by all),
    t as (select o,dt,hr,count(*) td from cur group by all),
    a as (select o,avg(y) ao from prev group by all),
    b as (select d,avg(y) bd from prev group by all),
    e as (select c,avg(y) cc from prev group by all),
    f as (select o,d,avg(y) rr from prev group by all)
    select month(dt)::int mo,dt,dep,flight,severe,lcc,both_hhi,brands,dow,hr,o,d,c,miles,y,ln(td) ot,ln(ta) dtf,ao,bd,cc,rr,
    coalesce(k,0)/n sh,ln(size_n) sz,hhi,abs(hh-hhi) gap,n-size_n diff,
    abs(mins(dep)+dur-mins(arr%2400)-1440*(ad-dt)) tz
    from (select *,aday(dt,dep,arr,dur) ad,arr%2400//100 ah from cur where y is not null and hhi is not null)
    left join pooled on least(o,d)=lo and greatest(o,d)=hi
    left join t using(o,dt,hr) left join arrivals using(d,ad,ah)
    left join a using(o) left join b using(d) left join e using(c) left join f using(o,d)
    left join p using(o,d,c) left join r using(o,d)""")
    row=q("""select mo,count(*),sum(y),count(*) filter(rr is null),count(*) filter(ao is null or bd is null or cc is null),
    count(*) filter(ot is null or dtf is null or gap is null or gap>1e-8 or diff<>0),count(*) filter(tz>360),sum((sh=0)::int)
    from result group by mo""").fetchone()
    print(row,flush=True)
    rows.append(row)
    assert row[5]==0
    q(f"""copy (select * exclude(gap,diff,tz),coalesce(rr,(select avg(y) from prev)) route_rate
        from result) to '{cache}/m{i}.parquet' (format parquet)""")
assert sum(t[1] for t in rows[:10])==6174948 and sum(t[1] for t in rows[10:])==1232081
with (out/'audit.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('month flights events missing_route_rate missing_other_rate bad_traffic_or_market date_fallback zero_share'.split())
    w.writerows(rows)
