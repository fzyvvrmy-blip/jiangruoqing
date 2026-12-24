import duckdb, numpy as np, scipy
db=duckdb.connect(config={'threads':3})
db.read_parquet([f'data/clean/flights_2024_{i:02}.parquet' for i in range(1,11)]).create_view('flights')
db.execute("create view f as from flights where HasArrival and ArrDel15 is not null and HHILag1 is not null")
for k,cols,limit in [('origin','OriginCityMarketID',50000),('destination','DestCityMarketID',50000),('pair','OriginCityMarketID,DestCityMarketID',5000)]:
 names=', '.join("mode("+c.replace("MarketID","Name")+") as label"+str(i)+",string_agg(distinct "+c.replace("CityMarketID","")+", '/' order by "+c.replace("CityMarketID","")+") as airports"+str(i) for i,c in enumerate(cols.split(',')))
 q=f"""select {cols},{names}, count(*) as flights_n,round(100*avg(ArrDel15),2) as rate15,round(100*avg(Delay60),2) as rate60 from f group by all having count(*)>={limit} and count(distinct Month)=10 order by rate15 desc"""
 a=db.sql(q).fetchall()
 print(k,len(a),a[:5],a[-2:])
 db.execute("copy ("+q+") to 'output/tables/geo_"+k+".csv' (header,format csv)")

q="""select case when Distance<500 then '1 <500' when Distance<1000 then '2 500-999' when Distance<1500 then '3 1000-1499' when Distance<2000 then '4 1500-1999' else '5 2000+' end miles,count(*) flights_n,round(avg(ArrDel15)*100,2) rate15,round(avg(Delay60)*100,2) rate60 from f group by all order by miles"""
db.execute("copy ("+q+") to 'output/tables/geo_distance.csv' (header,format csv)")
print(db.sql("""with a as (from 'output/tables/geo_pair.csv') select a.label0,a.label1,a.airports0,a.airports1,a.rate15,b.rate15,a.flights_n,b.flights_n from a join a b on a.OriginCityMarketID=b.DestCityMarketID and a.DestCityMarketID=b.OriginCityMarketID order by a.rate15-b.rate15 desc limit 5""").fetchall())

