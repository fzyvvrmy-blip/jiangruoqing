"""Run from any directory. Only monthly 01–10 Parquet files are opened."""
from pathlib import Path
import csv
from base64 import b64encode
import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


root = Path(__file__).resolve().parents[1]
data = root / "data/clean"
out = root / "output"
figs, tables, points = out/"figures", out/"tables", out/"eda_data"
for path in (figs,tables,points):
    path.mkdir(parents=True,exist_ok=True)
db = duckdb.connect(config={"threads":3,"memory_limit":"1800MB"})
def sql(s):
    return db.execute(s).df()
def check(condition, msg):
    if not condition:
        raise ValueError(msg)
def save(df,name,folder=points):
    df.to_csv(folder/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")
with (data/"quality.csv").open(encoding="utf-8-sig") as f:
    counts={r["period"]:int(r["rows"]) for r in csv.DictReader(f)}
annual=sum(counts[f"2024_{m:02}"] for m in range(1,13))
paths=[str(data/f"flights_2024_{m:02}.parquet") for m in range(1,11)]
db.read_parquet(paths).create_view("source")
db.execute("""
CREATE TEMP TABLE flights AS SELECT Month::int AS mo, OriginAirportID AS orig,
 DestAirportID AS dest, Marketing_Airline_Network AS brand, ScheduledHour AS hr,
 LCC, ArrDelay, ArrDel15, Delay60, Cancelled, Diverted, HasArrival,
 HHILag1,NumAirlinesLag1,MarketFlightsLag1,LargestShareLag1,Distance,CRSElapsedTime,
 DayOfWeek, Year AS yr FROM source;
CREATE TEMP VIEW arrivals AS SELECT * FROM flights WHERE HasArrival;
CREATE TEMP VIEW main AS SELECT *, CASE WHEN HHILag1=1 THEN 10 ELSE least(9,greatest(2,floor(round(HHILag1,12)*10)::int)) END AS bin
 FROM arrivals WHERE HHILag1 IS NOT NULL;
""")
check(dict(db.execute("SELECT mo,count(*) FROM flights GROUP BY mo").fetchall())==
      {m:counts[f"2024_{m:02}"] for m in range(1,11)},"Unexpected month counts")
check(db.execute("""SELECT count(*) FROM flights WHERE yr IS DISTINCT FROM 2024
 OR HasArrival IS DISTINCT FROM (Cancelled=0 AND Diverted=0 AND ArrDelay IS NOT NULL)
 OR (HasArrival AND (ArrDel15 IS DISTINCT FROM (ArrDelay>=15)::int
 OR Delay60 IS DISTINCT FROM (ArrDelay>=60)::int))
 OR (HHILag1 IS NOT NULL AND (HHILag1<=0 OR HHILag1>1 OR (HHILag1=1)<>(NumAirlinesLag1=1)))
 OR (HHILag1 IS NULL)<>(MarketFlightsLag1 IS NULL)
 OR LCC IS NULL OR hr NOT BETWEEN 0 AND 23""").fetchone()[0]==0,"Invalid labels or market data")
check(db.execute("""SELECT count(*) FROM main WHERE
 orig IS NULL OR dest IS NULL OR brand IS NULL
 OR Distance IS NULL OR CRSElapsedTime IS NULL OR DayOfWeek IS NULL OR hr IS NULL
 OR NumAirlinesLag1 IS NULL OR LargestShareLag1 IS NULL OR MarketFlightsLag1<=0""").fetchone()[0]==0,"Check complete cases")
base=sql("""SELECT count(*) n,count(distinct brand) brands,
 (SELECT count(*) FROM (SELECT orig FROM flights UNION SELECT dest FROM flights)) airports,
 count(distinct (orig,dest)) routes,avg(Cancelled) cancel,avg(LCC) lowcost,
 sum(Cancelled) nc,sum(Diverted) nd FROM flights""").iloc[0]
arr=sql("""SELECT count(*) n,avg(ArrDel15) late,avg(Delay60) severe,
 avg((ArrDelay<0)::int) early,avg((ArrDelay NOT BETWEEN -60 AND 180)::int) outside,
 count(HHILag1) model FROM arrivals""").iloc[0]
overview=pd.DataFrame([
 ("Scheduled flights · full year",annual,"2024"),
 ("Scheduled flights",base.n,"Jan–Oct"),("Marketing brands",base.brands,"Scheduled"),
 ("Airports",base.airports,"Both endpoints"),("Directional routes",base.routes,"Scheduled"),
 ("Cancellation rate",base.cancel,"Scheduled"),("Broad LCC share",base.lowcost,"Scheduled"),
 ("Valid arrivals",arr.n,"Excl. cancellations and diversions"),
 ("Arrival delay rate ≥15 min",arr.late,"Valid arrivals"),("Severe delay rate ≥60 min",arr.severe,"Valid arrivals"),
 ("Missing previous market",arr.n-arr.model,"Valid arrivals"),("Model sample",arr.model,"Valid arrivals with lagged HHI")
],columns=["Metric","Value","Base"])
save(overview,"table1_sample",tables)
stats=[]
for col in "ArrDelay ArrDel15 HHILag1 NumAirlinesLag1 MarketFlightsLag1 LargestShareLag1 Distance CRSElapsedTime".split():
    mean,sd,lo,q,hi=db.execute(f"SELECT avg({col}),stddev_samp({col}),min({col}),quantile_cont({col},[.25,.5,.75]),max({col}) FROM main").fetchone()
    stats.append([col,mean,sd,lo,*q,hi])
summary=pd.DataFrame(stats,columns="Variable Mean SD Min P25 Median P75 Max".split())
save(summary,"table2_summary",tables)
market=sql("""SELECT mo,orig,dest,min(HHILag1) hhi,min(NumAirlinesLag1) brands,
 count(*) n,count(HHILag1) k,max(HHILag1)-min(HHILag1) spread,
 max(NumAirlinesLag1)-min(NumAirlinesLag1) diff FROM flights GROUP BY ALL""")
check(((market.k==0)|((market.k==market.n)&(market.spread==0)&(market['diff']==0))).all(),"Nonunique market data")
mk=market.dropna(subset=["hhi"])
hist=sql("SELECT ArrDelay AS minutes,count(*) n FROM arrivals GROUP BY 1 ORDER BY 1")
hist["share"]=hist.n/arr.n
save(hist,"fig1_minutes")
def rates(key,view="arrivals"):
    return sql(f"SELECT {key},count(*) n,avg(ArrDel15) rate FROM {view} GROUP BY ALL ORDER BY ALL")
months,hours=rates("mo"),rates("hr")
save(months,"fig2_month");save(hours,"fig2_hour")
brands=mk.groupby("brands").size().rename("n").reset_index()
brands["share"]=brands.n/len(mk)
save(brands,"fig3_brands")
edges=np.arange(21)/20
freq=np.histogram(mk.hhi[mk.hhi<1].round(12),edges)[0]
hh=pd.DataFrame({"left":edges[:-1],"right_exclusive":edges[1:],"n":freq})
hh.loc[len(hh)]=[1,np.nan,(mk.hhi==1).sum()]
hh["share"]=hh.n/len(mk)
save(hh,"fig3_hhi")
bins=rates("bin,avg(HHILag1) mean_hhi,count(distinct (orig,dest,mo)) route_months","main")
types=rates("bin,LCC,avg(HHILag1) mean_hhi","main")
bins["share"]=bins.n/arr.model
types["within_type_share"]=types.n/types.groupby("LCC").n.transform("sum")
labels=["<0.3"]+[f"{i/10:.1f}–{(i+1)/10:.1f}" for i in range(3,10)]+["1.0"]
for df,name in [(bins,"fig4_bins"),(types,"fig5_carriers")]:
    df["interval"]=df.bin.map(dict(enumerate(labels,2)))
    save(df,name)
check(hist.n.sum()==months.n.sum()==hours.n.sum()==arr.n and hh.n.sum()==brands.n.sum()==len(mk)
      and bins.n.sum()==types.n.sum()==arr.model and np.all(types.groupby("bin").n.sum().values==bins.n.values),"Counts do not reconcile")
db.close()

# Figures use percentages of the full relevant sample, even when tails are hidden.
ink,muted,teal,orange,blue="#122D42","#496478","#00796F","#C54B21","#285C9C"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.labelcolor":muted,
    "xtick.color":muted,"ytick.color":muted,"font.size":11,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#CEDBE1",
    "xtick.major.size":0,"ytick.major.size":0,"axes.labelpad":10})
titles=["Arrival delays have a long right tail","Delays peak in July and around 8 pm",
        "One brand served most route-months","Delay rates do not move steadily with concentration",
        "The delay gap varies across concentration bands"]
def canvas(i,sub,panels=1):
    f,aa=plt.subplots(1,panels,figsize=(12.8,6.6),squeeze=False)
    f.subplots_adjust(left=.073,right=.962,bottom=.206,top=.705 if panels==2 else .746,wspace=.22)
    f.text(.047,.927,f"FIGURE  {i:02}     /     US DOMESTIC FLIGHTS      •      JAN–OCT 2024",color=teal,weight="bold",size=10)
    f.text(.046,.857,titles[i-1],size=21,weight="bold")
    f.text(.047,.803,sub,size=11.5,color=muted)
    for a in aa[0]:
        a.set_axisbelow(True)
        a.grid(axis='y',color="#E1EBEF",lw=.9)
        a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        a.tick_params(pad=6)
    return f,*aa[0]
def finish(f,i,note):
    f.text(.047,.048,note,size=10,color=muted)
    f.savefig(figs/f"eda_{i:02}.png",dpi=180,facecolor="white")
    plt.close(f)
def tag(a,x,y,t,color=ink,dy=9,size=11):
    a.annotate(t,(x,y),xytext=(0,dy),textcoords="offset points",ha="center",
               va="bottom" if dy>0 else "top",color=color,weight="bold",fontsize=size)
f,a=canvas(1,f"Share of {arr.n:,.0f} valid arrivals per 5-minute interval    /    Negative values mean early arrival")
x=np.arange(-60,180,5)
v=np.histogram(hist.minutes,bins=np.append(x,180),weights=hist.share)[0]
a.bar(x,v,width=4.7,align="edge",color=[teal if i<0 else blue if i<15 else orange for i in x])
a.set(xlim=(-60,180),ylim=(0,max(v)*1.28),xticks=np.arange(-60,181,30),xlabel="Arrival relative to schedule (minutes)")
for i,t,align in [(0,"On time  0","right"),(15,"Delayed  15","left"),(60,"Severe  60","left")]:
    a.axvline(i,color=ink,lw=1,ls="--",ymax=.9)
    a.text(i,.94,t,ha=align,transform=a.get_xaxis_transform(),size=10,weight="bold")
a.text(.64,.64,f"{arr.early:.1%} arrived early\n{arr.late:.1%} were at least 15 min late\n{arr.severe:.1%} were at least 60 min late",transform=a.transAxes,linespacing=1.8,size=13)
finish(f,1,f"Source: BTS marketing carriers. The chart omits {arr.outside:.2%} outside −60 to 180 minutes. All valid arrivals remain in the denominator.")
f,a,b=canvas(2,"Share arriving at least 15 minutes late    /    Valid arrivals, by scheduled departure month and local hour",2)
for ax,title,df,xx,lo,hi in [(a,"A    Month",months,months.mo,10,7),(b,"B    Scheduled departure hour",hours,hours.hr,5,20)]:
    ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=13)
    ax.plot(xx,df.rate,color=teal,marker="o",lw=2.5,ms=5)
    ax.set(ylim=(.05,.356),yticks=np.arange(.05,.351,.05))
    ax.axhline(arr.late,ls="--",color=muted,lw=1)
    for k in (lo,hi):
        y=df.rate[xx==k].iat[0]
        ax.scatter(k,y,color=orange,s=48,zorder=4)
        tag(ax,k,y,f"{y:.1%}",orange,8 if k==hi else -7)
a.set_xticks(range(1,11),"Jan Feb Mar Apr May Jun Jul Aug Sep Oct".split())
a.set_xlim(.5,10.7)
b.set_xticks([0,3,6,9,12,15,18,21,23])
b.axvspan(-.5,4.5,color="#ECF1F4",zorder=-1)
finish(f,2,f"Dashed line: overall delay rate ({arr.late:.2%}). Shaded hours 00–04 account for only {hours.n[:5].sum()/arr.n:.2%} of arrivals. Source: BTS.")
f,a,b=canvas(3,f"{len(mk):,} directional airport-pair months with prior data    /    Each market-month counts once",2)
for ax,t in [(a,"A    Previous month’s HHI"),(b,"B    Marketing brands in prior month")]:
    ax.set_title(t,loc="left",weight="bold",size=13,pad=13)
    ax.set(ylim=(0,.8),yticks=np.arange(0,.81,.2))
a.bar(edges[:-1]+.025,hh.share[:-1],width=.043,color=teal)
a.bar(1.05,hh.share.iat[-1],width=.045,color=orange)
a.axvline(1,ls=":",color=muted)
a.set_xticks([.2,.4,.6,.8,1.05],["0.2","0.4","0.6","0.8","= 1"])
a.set_xlim(.12,1.14)
tag(a,1.05,hh.share.iat[-1],f"{hh.share.iat[-1]:.1%}",orange)
a.text(.06,.70,f"{len(mk)-brands.n[0]:,} markets had\nmultiple brands ({1-brands.share[0]:.1%}).",transform=a.transAxes,size=13,linespacing=1.5)
b.bar(brands.brands,brands.share,color=[orange]+[teal]*7,width=.68)
b.set_xticks(range(1,9))
for r in brands.itertuples():
    tag(b,r.brands,r.share,f"{r.share:.1%}" if r.share>=.001 else "<0.1%",size=10)
finish(f,3,"HHI sums squared shares of scheduled flights. Bins are 0.05 wide below 1. The separate orange bar represents HHI = 1. Source: BTS.")
f,a=canvas(4,f"Arrivals delayed ≥15 min    /    Each dot shows the flight-weighted mean HHI and delay rate for one band")
a.set(ylim=(.173,.255),xlim=(.2,1.055),xticks=np.arange(.2,1.01,.1),xlabel="Previous month’s HHI   ·   higher values indicate greater concentration")
a.axhline(summary.Mean[1],color=muted,ls="--",lw=1)
for r in bins.itertuples():
    c=orange if r.bin==10 else teal
    a.scatter(r.mean_hhi,r.rate,s=95,color=c,zorder=4)
    dy=9 if r.bin in (2,4,5,7,8,10) else -9
    tag(a,r.mean_hhi,r.rate,f"{r.rate:.2%}\nn={r.n:,}",c,dy,10)
finish(f,4,f"Dashed line: {summary.Mean[1]:.2%} overall. Bands: <0.3, then 0.1 steps excluding upper bounds, then HHI = 1 (orange). Unadjusted. Source: BTS.")
f,a=canvas(5,"Arrival delay rate by marketing brand type    /    Same HHI bands as Figure 4, weighted by flights")
a.set(ylim=(.165,.30),xticks=range(9),xticklabels=labels,xlabel="Previous month’s HHI band   ·   upper bounds excluded, 1.0 shown separately")
for flag,c,marker,label in [(0,blue,"o","Network"),(1,orange,"D","Low cost (incl. ultra-low cost)")]:
    sub=types[types.LCC==flag]
    a.plot(range(9),sub.rate,color=c,marker=marker,ms=7,lw=2.4,label=label)
    for r in sub.itertuples():
        up=(flag==1) != (r.bin==8)
        tag(a,r.bin-2,r.rate,f"{r.rate:.1%}",c,9 if up else -9,10)
a.legend(loc="upper right",frameon=False,ncol=2)
finish(f,5,f"Lines connect grouped averages, not fitted values. The [0.9, 1.0) band includes {types.query('bin==9 and LCC==1').n.iat[0]:,} low-cost flights. Source: BTS, project brand mapping.")

# Standalone HTML can be shared without an accompanying image directory.
def picture(i):
    payload=b64encode((figs/f"eda_{i:02}.png").read_bytes()).decode()
    return f'<img alt="{titles[i-1]}" src="data:image/png;base64,{payload}">'
def table(frame):
    return '<div class="scroll">'+frame.to_html(index=False,border=0,justify="right")+'</div>'
metrics=["全年计划航班","开发期计划航班","营销航司品牌","机场","有方向航线","取消率","广义低成本航班占比","有效到达航班","延误率（≥15 分钟）","严重延误率（≥60 分钟）","缺少上月市场记录","主模型候选样本"]
values=[f"{v:.2%}" if v<1 else f"{v:,.0f}" for v in overview.Value]
notes=["仅引用质量表行数","1–10 月","按销售品牌识别","出发与到达机场并集","往返分开","全部计划航班","全部计划航班","排除取消、备降及缺失","有效到达","有效到达","有效到达中剔除","有效到达且上月指标齐全"]
t1=pd.DataFrame({"指标":metrics,"数值":values,"口径":notes})
t2=summary.copy()
for c in t2.columns[1:]:
    t2[c]=[f"{v:,.3f}" if i in (1,2,5) else f"{v:,.2f}" for i,v in enumerate(t2[c])]
t2.columns="变量 均值 样本标准差 最小值 P25 中位数 P75 最大值".split()
network,low=[types[types.LCC==i].reset_index(drop=True) for i in (0,1)]
def weighted(t):
    return np.average(t.rate,weights=t.n)
def below_half(t):
    return t.loc[t.bin<5,"within_type_share"].sum()
multi=weighted(bins[bins.bin<10])
single=bins.rate.iat[-1]
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>航空市场集中度与航班延误｜2024 年 1–10 月</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;padding:32px 5%;max-width:1140px;background:#fff;color:#163449;font:16px/1.8 'Segoe UI','Microsoft YaHei',sans-serif}}
h1,h2,h3{{line-height:1.4}}h1{{font-size:clamp(26px,4vw,40px);margin:12px 0}}h2{{font-size:24px;border-top:1px solid #cbdadd;padding-top:25px;margin-top:42px}}
h3{{font-size:17px;color:#00796f}}nav a,small,b{{color:#006e66}}nav a{{display:inline-block;margin-right:24px}}small{{font-weight:bold;letter-spacing:1px}}
.lead{{background:#eaf6f3;padding:15px 20px;border-left:4px solid #00796f}}p{{max-width:58em}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px;text-align:right;white-space:nowrap}}
td,th{{padding:6px 12px;border-bottom:1px solid #dbe5e8}}th{{background:#18394c;color:white}}tr:nth-child(even){{background:#f1f6f8}}td:first-child,th:first-child{{text-align:left}}
.scroll{{overflow:auto}}img{{width:100%;border:1px solid #dce6eb;display:block;margin:1em 0}}figure{{margin:26px 0;break-inside:avoid}}footer{{font-size:14px;color:#496478}}
@media print{{body{{padding:0;font-size:12px}}nav{{display:none}}table{{font-size:10px}}td,th{{padding:3px}}h2,h3{{break-after:avoid}}}}
</style>
<small>美国国内航班　/　BTS　·　2024 年 1–10 月</small>
<h1>航空市场越集中，航班越准点吗？</h1>
<p class="lead">上月仅一个品牌的市场中，本月航班延误率为 <b>{single:.2%}</b>，多品牌市场为 <b>{multi:.2%}</b>。但细分市场后，集中度与延误率没有呈现单调关系。两类航司的差距也随区间变化。以下比较均未控制其他条件。</p>
<nav><a href="#s1">01 样本</a><a href="#s2">02 时间规律</a><a href="#s3">03 市场结构</a><a href="#s4">04 集中度与延误</a><a href="#s5">05 航司类型</a></nav>
<h2 id="s1">01　从计划航班到主模型样本</h2>
<p>全年仅报告计划航班总量。其余统计限于 1–10 月，11–12 月保留给最终测试。每条航班记录等权，未按旅客人数加权。</p>
<h3>表 1　样本概况</h3>{table(t1)}
<p>开发期取消 {base.nc:,.0f} 班、备降 {base.nd:,.0f} 班。缺少上月市场记录的航班仍计入到达统计，涉及集中度时再剔除。主模型样本量按当前计划特征核算，未来如增加字段应重新检查缺失。</p>
<h3>表 2　主模型候选样本的变量分布（N = {arr.model:,.0f}）</h3>{table(t2)}
<p>ArrDelay 和 CRSElapsedTime 以分钟计，Distance 以英里计。ArrDel15 为延误至少 15 分钟的指示变量。所有 Lag1 字段均来自上一个自然月。表 2 按航班加权，市场指标会在同一市场内重复。</p>
<p>上月班次中位数 {summary.Median[4]:,.0f}，最大 {summary.Max[4]:,.0f}，最小 {summary.Min[4]:,.0f}。可在 Logistic 模型中比较原值与对数变换，按时间验证选择。延误分钟数的极端值保留，后续可回查异常记录。</p>
<h2 id="s2">02　多数航班提前到达，少数长延误拉高均值</h2>
<figure>{picture(1)}<figcaption><b>图 1</b>　{arr.early:.2%} 的有效到达航班早于计划时间。每柱 5 分钟，范围外 {arr.outside:.2%} 仍计入分母。主样本中位数为提前 {-summary.Median[0]:.0f} 分钟，均值却为晚到 {summary.Mean[0]:.2f} 分钟。用 15 分钟阈值衡量延误发生风险，另看 60 分钟阈值以保留严重程度信息。</figcaption></figure>
<figure>{picture(2)}<figcaption><b>图 2</b>　7 月延误率最高（{months.rate[6]:.2%}），10 月最低（{months.rate[9]:.2%}）。按出发地当地计划时间，05 时至 20 时从 {hours.rate[5]:.2%} 升至 {hours.rate[20]:.2%}，随后回落。凌晨 0–4 时航班少，应谨慎比较。月份和计划小时适合作为控制变量。单年数据无法确认规律逐年重复，也不能单独识别延误传播。</figcaption></figure>
<h2 id="s3">03　按市场看和按航班看，结论有多大差异？</h2>
<figure>{picture(3)}<figcaption><b>图 3</b>　按出发机场 ID、到达机场 ID 与月份去重。{len(market):,} 个有方向的航线月份中，{len(market)-len(mk):,} 个缺少上月记录。其余 {len(mk):,} 个中，{brands.n[0]:,} 个上月仅一个品牌，占 {brands.share[0]:.2%}。按主样本航班加权则为 {bins.share.iat[-1]:.2%}，说明单品牌市场通常班次较少。</figcaption></figure>
<p>HHI 是各营销品牌上月计划班次份额的平方和，含取消及备降。1 月使用 2023 年 12 月基数。HHI = 1 仅指上月在 BTS 所覆盖的该方向机场对中只有一个品牌，无法排除邻近机场和中转竞争。</p>
<h2 id="s4">04　集中度与延误率没有稳定的单调关系</h2>
<figure>{picture(4)}<figcaption><b>图 4</b>　按上月 HHI 分箱，横坐标为组内航班的平均 HHI。首组低于 0.3，此后每 0.1 一组，左闭右开，1 单列。低于 0.5 的三组延误率约 23%，[0.6, 0.7) 降至 {bins.rate[4]:.2%}，[0.8, 0.9) 又升至 {bins.rate[6]:.2%}。</figcaption></figure>
<p>[0.9, 1) 只有 {bins.n[7]:,} 班，HHI = 1 则有 {bins.n[8]:,} 班。局部波动可能反映航线构成，不能据此判定 U 型或因果效应。可比较连续 HHI、单品牌指示变量和树模型的样本外表现。</p>
<h2 id="s5">05　两类航司经营的市场不同</h2>
<figure>{picture(5)}<figcaption><b>图 5</b>　网络型航司延误率 {weighted(network):.2%}，广义低成本航司（含超低成本）为 {weighted(low):.2%}，相差 {(weighted(low)-weighted(network))*100:.2f} 个百分点。在九组中有八组低成本航司的延误率更高，例外是 [0.8, 0.9)。折线仅连接组均值。</figcaption></figure>
<p>两类航司的市场分布也有差异。广义低成本航司有 {below_half(low):.2%} 的航班落在 HHI 低于 0.5 的市场，网络型为 {below_half(network):.2%}。原始差距包含航线和班次构成差异，尚不能判断哪类航司更敏感。</p>
<p class="lead"><b>后续检验</b>　控制计划出发小时、月份、机场、距离和上月班次后检验 HHI × LCC，比较同一条件下的预测概率。若已纳入完整品牌固定效应，省略 LCC 主效应。再用双向合并市场复核，按月份滚动验证加入 HHI 的预测增益。</p>
<footer>来源：美国 BTS Marketing Carrier On-Time Performance，项目清洗表及品牌映射。数据按航班计，未测量票价、利润与质量投入。实时预测前还需要核对上月数据的公布时间。</footer></html>"""
(out/"EDA.html").write_text(html,encoding="utf-8")
print("EDA complete:", int(base.n), int(arr.n), int(arr.model), len(mk), f"multi-brand delay {multi:.3%}")
