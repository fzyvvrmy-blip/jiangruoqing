import duckdb
db=duckdb.connect(config={'threads':3})
db.read_parquet([f'data/clean/flights_2024_{i:02}.parquet' for i in range(1,11)]).create_view('flights')
db.execute("create view f as from flights where HasArrival and ArrDel15 is not null and HHILag1 is not null")
import csv
b={r['term']:float(r['coefficient']) for r in csv.DictReader(open('output/tables/logit_m4_coefficients.csv',encoding='utf-8-sig'))}
z=['Distance/1000*'+str(b['Distance_1000mi']), 'ln(MarketFlightsLag1)*'+str(b['LogMarketFlightsLag1']),str(b['Intercept'])]
joins=[]
for i,key in enumerate(['Month','ScheduledHour','DayOfWeek','Origin','Dest','Marketing_Airline_Network']):
    db.execute(f'create temp table l{i}(category varchar, beta double)')
    db.executemany(f'insert into l{i} values (?,?)',[(t[len(key)+1:],v) for t,v in b.items() if t.startswith(key+'_')])
    col=key if i>=3 else f'cast({key} as integer)'
    joins.append(f'left join l{i} on cast({col} as varchar)=l{i}.category')
    z.append(f'coalesce(l{i}.beta,0)')
h=b['HHILag1']

db.execute(f"""create temp table fitted as select case when HHILag1=1 then 10 else greatest(2,floor(round(HHILag1,12)*10)::int) end band, ArrDel15 y, 1/(1+exp(-({' + '.join(z)}+{h}*HHILag1))) p, MarketFlightsLag1 n, LCC,HHILag1 from f {' '.join(joins)}""")

m1={r['term']:float(r['coefficient']) for r in csv.DictReader(open('output/tables/logit_m1.csv',encoding='utf-8-sig'))}
rows=db.execute(f"""select band,count(*),avg(y),
avg(1/(1+exp(-({m1['Intercept']}+{m1['HHILag1']}*HHILag1)))),avg(p) from fitted group by all order by 1""").fetchall()
eda=list(csv.DictReader(open('output/eda_data/fig4_bins.csv',encoding='utf-8-sig')))
assert len(rows)==len(eda)==9
assert all(int(r['n'])==n and abs(float(r['rate'])-obs)<1e-9 for r,(_,n,obs,_,_) in zip(eda,rows))
def save(name,header,rows):
 with open('output/combined_cn/'+name+'.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(header);w.writerows(rows)
save('hhi_comparison',['上月HHI区间','航班数','实际延误率','M1组内平均拟合概率','M4组内平均拟合概率'],[(r['interval'],*a[1:]) for r,a in zip(eda,rows)])
markets=db.execute("""with x as (select Month,OriginAirportID,DestAirportID, HHILag1=1 single_brand,MarketFlightsLag1 n,count(*) flights,sum(ArrDel15) delayed from f group by all)
select single_brand,count(*),median(n),sum(flights),sum(delayed)/sum(flights) from x group by all order by single_brand desc""").fetchall()
print(rows,markets)
save('markets',['上月营销品牌','航线月份数','上月班次中位数','本月有效航班数','延误率'],[('单品牌' if r[0] else '多品牌',*r[1:]) for r in markets])

