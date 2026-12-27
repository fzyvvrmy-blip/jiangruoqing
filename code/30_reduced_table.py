"""Assemble a standalone regression table from 29 outputs."""
import csv,statistics as st
from pathlib import Path
out=Path('output/logit_reduced')
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
fits=read('fit')
models=[a['model'] for a in fits]
cv=read('cv')
assert len(cv)==20 and len(fits)==4
terms={(r['model'],r['term']):r for r in read('key')}
labels=['航程（千英里）','航程平方','计划出发班次对数','计划到达班次对数','航司上月延误率','上月 HHI','上月航线班次对数','航线上月延误率']
def cell(r):
    if not r:return '—'
    return '{:.4f}{} ({:.4f})'.format(float(r['beta']),'*'*sum(float(r['p'])<v for v in [.05,.01,.001]),float(r['cluster_se']))
table=['# 航班到达延误的四层 Logit 回归（精简版）','',
'2024 年 1–10 月，共 6,174,948 班，1,306,255 班到达延误至少 15 分钟。四列使用同一批有效到达且有上月市场信息的航班。每列保留前一列的全部变量。','',
'|变量|M1 航班|M2 加机场|M3 加航司|M4 加航线市场|','|---|---:|---:|---:|---:|']
def line(label,values):table.append('|'+label+'|'+'|'.join(values)+'|')
for title,t in zip(labels,[t for m,t in terms if m=='M4']):
    line(title,[cell(terms.get((m,t))) for m in models])
for i,k in enumerate(['月份、星期、计划出发小时','出发和到达机场固定效应','营销航司固定效应']):
    line(k,['是' if j>=i else '—' for j in range(4)])
line('参数个数',[r['parameters'] for r in fits])
line('样本内 AUC',[f"{float(r['train_auc']):.5f}" for r in fits])
def avg(m,k):return st.mean(float(r[k]) for r in cv if r['model']==m)
for k,t in [('auc','五折平均 AUC'),('logloss','五折平均 Log Loss')]:
    line(t,[f'{avg(m,k):.5f}' for m in models])
table+=['','括号内为按 6,665 条有方向机场对聚类的标准误。星号从一至三颗依次表示双侧 p < 0.05、0.01、0.001。上月延误率以 10 个百分点为一单位，HHI 以 0.1 为一单位。系数以对数几率计。','',
'## 与上一版逐折配对比较','',
'M1 直接沿用。M2 起移除出发、到达机场上月延误率，保留机场固定效应与分时计划流量。M3 起移除营销航司上月航线份额，保留航司固定效应和航司上月延误率。M4 仍增加 HHI、航线规模与上月航线延误率。','',
'|模型|原 AUC|新 AUC|差值|原 Log Loss|新 Log Loss|差值|','|---|---:|---:|---:|---:|---:|---:|']
def prior(name):
    with (out.parent/'logit_layers'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
old=prior('cv')
assert [(r['model'],r['month'],r['n']) for r in cv]==[(r['model'],r['month'],r['n']) for r in old]
assert [int(r['parameters']) for r in fits]==[41,753,763,766]
assert all(float(r['score'])<1e-5 for r in cv+fits)
assert not {'CarrierShare','OriginRate','DestRate'} & {t for m,t in terms}
with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow('model old_auc new_auc delta_auc old_loss new_loss delta_loss'.split())
    for m in models:
        v=[]
        for k in ['auc','logloss']:
            a=st.mean(float(r[k]) for r in old if r['model']==m)
            b=avg(m,k)
            v.extend([a,b,b-a])
        line(m,[f'{x:.6f}' for x in v])
        w.writerow([m]+v)
table+=['','差值为精简版减上一版。按 6–10 月逐月向前验证，前序月份扩展训练，五个月等权。AUC 越高越好，Log Loss 越低越好。未用 11–12 月重新选模或评估。','',
'## M4 的主要系数','',
'|变量|原系数|新系数|新 p 值|新 95% 区间|','|---|---:|---:|---:|---:|']
prev={r['term']:r for r in prior('key') if r['model']=='M4'}
for title,t in zip(labels,[t for m,t in terms if m=='M4']):
    a=terms['M4',t]
    line(title,[f"{float(prev[t]['beta']):.5f}",f"{float(a['beta']):.5f}",f"{float(a['p']):.4f}" if float(a['p'])>=0.0001 else '<0.0001',f"{float(a['ci_low']):.5f} 至 {float(a['ci_high']):.5f}"])
table+=['','M4 同时移除了三个变量，无法把前后差异归因于其中一个变量。航线上月延误率可能吸收持续的市场差异，HHI 系数只表示既定控制变量下的条件相关性。','',
'复现时保留 [上一版](../logit_layers/README.md) 的结果和 code/26_layers_data.py 生成的中间表，在项目根目录依次运行 code/29_logit_reduced.py 和 code/30_reduced_table.py。']
(out/'README.md').write_text('\n'.join(table)+'\n',encoding='utf8')
