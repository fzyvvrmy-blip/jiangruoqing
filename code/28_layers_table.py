"""Assemble a standalone regression table from 27 outputs."""
import csv,statistics as st
from pathlib import Path
out=Path('output/logit_layers')
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
fits=read('fit')
models=[a['model'] for a in fits]
cv=read('cv')
assert len(cv)==20 and len(fits)==4
terms={(r['model'],r['term']):r for r in read('key')}
labels=['航程（千英里）','航程平方','计划出发班次对数','计划到达班次对数','出发机场上月延误率','到达机场上月延误率','航司上月航线份额','航司上月延误率','上月 HHI','上月航线班次对数','航线上月延误率']
def cell(r):
    if not r:return '—'
    return '{:.4f}{} ({:.4f})'.format(float(r['beta']),'*'*sum(float(r['p'])<v for v in [.05,.01,.001]),float(r['cluster_se']))
table=['# 航班到达延误的四层 Logit 回归','',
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
table+=['','括号内为按 6,665 条有方向机场对聚类的标准误。星号从一至三颗依次表示双侧 p < 0.05、0.01、0.001。上月延误率和份额以 10 个百分点为一单位，HHI 以 0.1 为一单位。系数以对数几率计。','',
'## 主要发现','',
'1. 控制航班、机场和航司等特征后，同一时段计划出发和到达班次越多，延误风险越高。M4 中两端班次各自增加 10% 对应的平均局部变化分别约为 +0.21、+0.21 个百分点，不能直接解释为实际拥堵的因果效应。','',
'2. M4 中，航线上月延误率高 10 个百分点，对应本月延误赔率约高 22.2%（平均局部概率变化约 +3.12 个百分点）。两个机场历史率在 M2、M3 中为正，到 M4 转负。航线历史率与出发、到达机场历史率的样本相关系数分别为 0.695 和 0.651。M4 比较的是航线历史率等给定时的机场差异，不能推断机场上月延误越多越有利。','',
'3. 航司份额与 HHI 在航班样本中的相关系数为 0.896。M4 对 HHI 的估计为负，p = 0.287。HHI 高 0.1 对应的赔率比约为 0.997（95% 区间 0.992–1.002）。市场规模与航司份额也未达到 5% 显著性。原 M4Q 的 HHI 系数按 1 单位计，与本表比较时需除以 10。加入历史表现与份额后，估计对象有所变化，不能将显著性的变化归于某个单一变量。','',
'## 按月向前验证','',
'|验证月份|M1 AUC|M2 AUC|M3 AUC|M4 AUC|','|---|---:|---:|---:|---:|']
for month in range(6,11):
    line(str(month),[f"{float(r['auc']):.5f}" for r in cv if int(r['month'])==month])
table+=['','M4 五个月的 AUC 均高于 M3，但 6、7、10 月 Log Loss 上升，平均 Log Loss 最低的是 M3。M4 同时加入三项，增益不能单独归于 HHI 或航线历史率。每折只拟合当年 1 月至验证月前一个月的数据。未见月份或机场用训练期按频数加权的平均对数几率效应。五个月等权，属于开发期的探索性比较，未重新评估 11–12 月。','',
'## 变量口径与复现','',
'- 机场流量按各端当地计划日期、小时统计同机场计划出发或到达班次，含本班及取消、备降航班，取自然对数。它衡量排班密度，未按机场容量调整。按计划时长及两地钟点推算到达日期，隐含时差超过 6 小时时按时刻是否跨日近似处理，样本内 2 班。月界补取相邻日期的计划字段，包括 11 月初的排班，不使用 11 月延误标签。',
'- 四个历史率均为上一自然月有效到达中延误至少 15 分钟的比例，分别按出发机场、到达机场、营销航司、有方向机场对汇总。1 月使用 2023 年 12 月记录。未平滑，样本小的航线可能波动较大。回测假设上月运营结果与当期机场计划表在预测时可用。',
'- 市场份额为上月本品牌在该方向机场对的计划班次占比，上月未运营时记零。HHI 为同市场各品牌份额平方和，规模为上月计划总班次的自然对数。航司固定效应控制相对稳定的品牌差异。',
'- [逐月指标](cv.csv) · [主要系数和置信区间](key.csv) · [全部系数](coefficients.csv) · [样本核验](audit.csv)。local_pp_per_unit 是平均局部斜率换成的概率百分点，非精确情景差值。',
'- 从 CourseProject 根目录用 Python 3.13 顺序运行 code/26_layers_data.py、code/27_layers_logit.py、code/27_layers_logit.py cv、code/28_layers_table.py。需要本地 data/csv/bts_marketing_2023_12.csv 和原清洗表。中间文件写入 ../tmp/layers。']
(out/'README.md').write_text('\n'.join(table)+'\n',encoding='utf8')
