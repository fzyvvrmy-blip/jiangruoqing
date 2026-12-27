"""Tables for the reduced specification. Run after 31-34."""
import csv
from pathlib import Path
import duckdb
out=Path('output/reduced_checks')
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def lookup(file,key):
    return next(t for t in read(file) if t['term']==key)
def save(name,header,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
rows=[]
for file,terms in [('main',['HHI','HHI_two_way']),('pooled',['Pooled']),('brands',['Brands']),('severe',['HHI']),
                   ('interaction',['HHI','LCC_slope','Interaction','Interaction_two_way']),('interaction_noWN',['HHI','LCC_slope','Interaction']),
                   ('type',['LCC']),('type_noWN',['LCC'])]:
    for term in terms:
        a=lookup(file,term)
        assert float(a['score'])<1e-5
        rows.append([a[k] for k in 'spec term n beta se p low high'.split()])
for a in read('matched'):
    assert float(a['score'])<1e-5
    rows.append([a[k] for k in 'spec term n beta se p low high'.split()])
save('estimates','spec term n beta se p low high',rows)
for f in ['interaction','interaction_noWN']:
    a=read(f+'_curve')
    print(f,[(float(a[4][k])-float(a[3][k]))*100 for k in ['Network','LCC']])
def bymodel(name):
    return {a['model']:a for a in read(name)}
avg=bymodel('trees_mean')|bymodel('logit_mean')
rows=[]
for k,j in [('M4','M4_noHHI'),('rf_with','rf_noHHI'),('gbdt_with','gbdt_noHHI')]:
    v=[]
    for metric in ('auc','logloss'):
        a,b=float(avg[k][metric]),float(avg[j][metric])
        v.extend([a,b,a-b])
    rows.append([k]+v)
save('hhi_test','model auc_with auc_without delta_auc loss_with loss_without delta_loss',rows)
db=duckdb.connect(config={'threads':1,'memory_limit':'300MB'})
db.execute(f"""copy (with r as (select month(dt) m,y,M4,ntile(10) over(partition by month(dt)
 order by M4,dt,dep,orig,dest,brand,flight) decile from '{out}/logit_*.parquet')
 select m,decile,count(*) flights,avg(y) actual,avg(M4) predicted from r group by all order by 1,2)
 to '{out}/risk.csv' (header)""")
for m in [11,12]:
    assert db.execute(f"""select count(*) from '{out}/trees_{m}.parquet' t
        positional join '{out}/logit_{m}.parquet' l where (t.dt,t.dep,t.flight,t.orig,t.dest,t.brand,t.y)
        is distinct from (l.dt,l.dep,l.flight,l.orig,l.dest,l.brand,l.y)""").fetchone()[0]==0

svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 540" font-family="Microsoft YaHei, sans-serif" fill="#163248"><rect width="1100" height="540" fill="white"/>']
def text(x,y,t,size=18,color='#163248',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{t}</text>')
text(48,46,'市场集中度与两类航司的预测延误率',30)
text(48,80,'蓝色为网络型航司，橙色为低成本航司。横轴为上月 HHI，纵轴为到达延误至少 15 分钟的预测概率。')
for i,file in enumerate(['interaction','interaction_noWN']):
    x=95+525*i
    data=read(file+'_curve')
    text(x+198,128,['全部航司','剔除西南航空的航班'][i],22,anchor='middle')
    for v in [19,21,23,25,27]:
        y=438-32*(v-19)
        svg.append(f'<path d="M{x} {y}h400" stroke="#DCE3EA"/>')
        text(x-10,y+6,str(v)+'%',16,anchor='end')
    for j in range(0,9,2):text(x+50*j,465,data[j]['HHI'],16,anchor='middle')
    for key,color in [('Network','#245D98'),('LCC','#CA4F20')]:
        pts=[(x+50*j,438-32*(float(t[key])*100-19)) for j,t in enumerate(data)]
        assert all(155<y<450 for _,y in pts)
        points=' '.join(f'{u},{v}' for u,v in pts)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4"/>')
        for u,v in pts:svg.append(f'<circle cx="{u}" cy="{v}" r="4" fill="{color}"/>')
text(48,515,'各组保留自身航班特征并改变 HHI，部分情景涉及外推。曲线高度差含样本构成差异，不能当作类型净效应。',16)
(out/'curves.svg').write_text(''.join(svg)+'</svg>',encoding='utf8')
