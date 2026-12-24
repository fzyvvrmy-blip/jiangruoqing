from pathlib import Path
import math,csv,statistics
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as V

out=Path('output')
dest=out/'combined_cn'
dest.mkdir(exist_ok=True)
def read(n):
    with (out/'tables'/('logit_'+n+'.csv')).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
models={}
for label,fn in zip(['M1','M2','M3','M4','LCC','M5'],['m1','m23','m23','m4_coefficients','lcc_coefficients','m5_coefficients']):
    models[label]={r['term']:r for r in read(fn) if r.get('model',label)==label}
rob={r['spec']:r for r in read('robustness')}
cv=read('m23_validation'),read('m4_validation')
def avg(n,key):return statistics.mean(float(x[key]) for x in cv[n])
def params(r):
    b=float(r['coefficient']);se=float(r.get('route_cluster_se',r.get('se')))
    p=math.erfc(abs(b/se)/math.sqrt(2))
    return b,se,p,b-1.96*se,b+1.96*se
def coef(r):
    if not r:return '—'
    b,se,p,*_=params(r)
    star='***' if p<.01 else '**' if p<.05 else '*' if p<.1 else ''
    return f'{b:.4f}{star}\n({se:.4f})'.replace('-','−')
def num(x):return f'{x:.4f}'.replace('-','−')
D=Document()
sec=D.sections[0]
sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
sec.left_margin=sec.right_margin=Inches(.885)
sec.top_margin=sec.bottom_margin=Inches(.8)
def font(r,sz,bold=False,color='151515'):
    r.font.name='Times New Roman';r.font.size=Pt(sz);r.font.bold=bold
    r.font.color.rgb=RGBColor.from_string(color)
    r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'微软雅黑' if bold else '宋体')
for style in ['Normal','Title','Heading 1','Heading 2']:
    st=D.styles[style]
    st.font.name='Times New Roman';st.font.size=Pt(12)
    for b in st.element.xpath('./w:pPr/w:pBdr'):b.getparent().remove(b)
def para(s,kind='p'):
    p=D.add_paragraph(style={'title':'Title','h':'Heading 1','cap':'Heading 2'}.get(kind,'Normal'))
    f=p.paragraph_format;f.space_before=Pt(6 if kind in ('cap','h') else 2);f.space_after=Pt(4)
    f.line_spacing=Pt(dict(title=26,h=21,cap=17,p=17,n=14)[kind])
    font(p.add_run(s),dict(title=18,h=14,cap=11,p=11.5,n=9.5)[kind],kind in ('title','h','cap'),'444444' if kind=='n' else '163248' if kind in ('title','h','cap') else '111111')
    return p
def table(rows,widths):
    t=D.add_table(rows=0,cols=len(widths));t.autofit=False
    for c,w in zip(t.columns,widths):c.width=Inches(w)
    borders=E('w:tblBorders')
    for side in ['top','bottom','insideH']:
        el=E('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'8' if side!='insideH' else '4');el.set(qn('w:color'),'375263' if side!='insideH' else 'D9D9D9');borders.append(el)
    t._tbl.tblPr.append(borders)
    for i,row in enumerate(rows):
        rr=t.add_row()
        if not i:rr._tr.get_or_add_trPr().append(E('w:tblHeader'))
        for j,(c,s) in enumerate(zip(rr.cells,row)):
            c.width=Inches(widths[j]);c.vertical_alignment=V.CENTER
            p=c.paragraphs[0];f=p.paragraph_format;f.alignment=A.RIGHT if j else A.LEFT
            f.space_before=f.space_after=Pt(1.6);f.line_spacing=Pt(13)
            for a,line in enumerate(s.split('\n')):
                if a:p.add_run().add_break()
                font(p.add_run(line),9.5 if a else 10.5,i==0,'284857' if not i else ('555555' if a else '121212'))
            if not i:
                sh=E('w:shd');sh.set(qn('w:fill'),'E7EFF3');c._tc.get_or_add_tcPr().append(sh)
terms={'HHILag1':'上月 HHI','Distance_1000mi':'航程（千英里）','LogMarketFlightsLag1':'上月班次对数','Intercept':'常数项','LCC':'低成本航司','HHILag1_x_LCC':'HHI × LCC'}
def reg(keys,cols):return [[terms[x]]+[coef(models[k].get(x)) for k in cols] for x in keys]

def page(title):
    para(title,'h').paragraph_format.page_break_before=True
def pic(i):
    p=D.add_paragraph()
    p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(2)
    p.paragraph_format.line_spacing=1.0
    p.add_run().add_picture(str(next((dest/'figures').glob(f'{i:02}_*.png'))),width=Inches(6.5))
def sensitivity(keys):
    rr=[['检验设定','核心变量','系数','聚类标准误','p 值']]
    for key,label,var in keys:
        b,se,p,*_=params(rob[key]);rr.append([label,var,num(b),num(se),'<0.001' if p<.001 else f'{p:.4f}'])
    table(rr,[2.03,1.35,.95,1.26,.91])
p=sec.footer.paragraphs[0];p.alignment=A.CENTER
e=E('w:fldSimple');e.set(qn('w:instr'),'PAGE');p._p.append(e)
para('航空市场越集中，航班越准点吗？','title')
para('2024 年美国国内航班的探索性分析与 Logit 回归','cap')
para('上月市场集中度较高的航线，到达延误率略低。控制运营条件、机场和航司差异后，这一关联明显减弱。加入集中度指标几乎没有改善次月预测。')
para('1　研究样本与延误特征','h')
para('数据来自美国交通统计局（BTS）营销航司准点表现表。全年共 7,546,968 个计划航班，本文仅分析 1–10 月，11–12 月留作最终测试。每班权重相同。')
para('表 1　从计划航班到主回归样本','cap')
table([['统计口径','航班数','筛选与说明'],['计划航班','6,300,427','10 个营销品牌，356 个机场，6,844 条有方向航线'],['有效到达','6,188,731','排除取消、备降或缺少到达记录的航班'],['主回归样本','6,174,948','再排除缺少上月记录的 13,783 班，延误率 21.15%']],[1.22,1.02,4.26])
para('有效到达航班中，61.63% 提前到达，21.16% 晚到至少 15 分钟，7.59% 晚到至少 60 分钟。主样本的到达时间差中位数为提前 6 分钟，少数长延误将均值拉至晚到 7.68 分钟。我们用二元 Logit 估计晚到至少 15 分钟的概率，另检验 60 分钟阈值。')
para('表 2　主回归样本的描述统计（按航班等权）','cap')
with (out/'tables/table2_summary.csv').open(encoding='utf-8-sig') as f:
    desc={r['Variable']:r for r in csv.DictReader(f)}
stats=[['变量','均值','标准差','下四分位','中位数','上四分位']]
for key,lab in [('ArrDelay','到达时间差（分钟）'),('HHILag1','上月集中度（HHI）'),('NumAirlinesLag1','上月营销品牌数'),('MarketFlightsLag1','上月计划班次'),('Distance','航程（英里）')]:
    stats.append([lab]+[format(float(desc[key][field]),'.3f' if key=='HHILag1' else '.2f' if field in ('Mean','SD') else ',.0f').replace('-','−') for field in ['Mean','SD','P25','Median','P75']])
table(stats,[1.78,.83,.85,1.06,.93,1.05])
pic(1)
para('注　虚线为全部有效到达航班的延误率（21.16%）。凌晨 0–4 时仅占样本的 0.26%。','n')
para('7 月的延误率为 29.28%，10 月为 13.06%。按出发地当地时间，延误率从早上 5 时的 9.00% 升至晚间 8 时的 31.15%，随后回落。因此，回归对月份、星期和计划出发小时分别设置分类变量。')
page('2　从市场结构到延误风险')
para('按有方向机场对和月份划分市场。HHI 为上月各营销品牌计划班次份额的平方和，越大表示越集中。计划班次含取消和备降，1 月使用 2023 年 12 月数据。')
para('表 3　单品牌市场与多品牌市场的规模和延误率','cap')
table([['上月品牌数','航线月份数','上月班次中位数','本月航班数','延误率'],['一个品牌','40,002','42','2,418,951','20.01%'],['多个品牌','18,604','167','3,755,997','21.89%']],[1.26,1.23,1.59,1.37,1.05])
para('注　班次中位数按航线月份计算，延误率按航班计算。58,611 个有上月记录的计划航线月份中，5 个无有效到达航班，主样本保留 58,606 个。单品牌仅指 BTS 覆盖的有方向机场对。','n')
para('单品牌市场占航线月份的 68.26%，只占航班的 39.17%。多品牌市场的班次中位数约为其四倍。为区分规模和集中度，回归控制上月计划班次的自然对数。')
para('表 4　到达延误至少 15 分钟的 Logit 回归','cap')
m=['M1','M2','M3','M4']
table([['变量']+m]+reg(list(terms)[:4],m)+[['时间固定效应','否','是','是','是'],['出发和到达机场效应','否','否','否','是'],['营销航司固定效应','否','否','否','是']],[1.82,1.17,1.17,1.17,1.17])
para('注　各列均用 6,174,948 班。括号内为按 6,665 条航线聚类的稳健标准误。***、**、* 对应双侧 p < 0.01、0.05、0.10。M2 为运营基准，M3 仅增加 HHI，M4 再控制机场与航司差异。','n')
pic(2)
para('注　横轴为上月 HHI，区间左闭右开，1 单列。按各组实际航班特征计算平均拟合概率。','n')
para('实际延误率并未随 HHI 单调下降。在 [0.8, 0.9) 区间，实际值为 23.81%，M1 拟合值为 20.62%，M4 为 23.28%。考虑航班特征后，拟合值更接近实际值。')
page('3　集中度的统计关联与预测价值')
para('只考虑 HHI 时，M1 的系数为 −0.2201。控制运营条件后，M3 的系数缩小至 −0.0525。进一步控制机场和航司差异后，M4 的系数为 −0.0598，标准误降低，95% 置信区间不再包含零。')
pic(3)
para('在 M4 中，将每班的 HHI 从 0.5 调至 0.6，其他特征保持不变，平均预测延误率从 21.33% 降至 21.24%，变化仅为 −0.094 个百分点。图 2 的局部起伏与此并不冲突。图 2 保留了不同区间的航班构成，图 3 则报告其他特征不变时的系数。')
para('表 5　五折时间验证的月均表现','cap')
table([['模型','AUC 越高越好','Log Loss 越低越好']]+[[name,f'{avg(i,x):.7f}',f'{avg(i,y):.7f}'] for name,i,x,y in [('M2　运营基准',0,'auc_m2','logloss_m2'),('M3　运营基准加 HHI',0,'auc_m3','logloss_m3'),('M4　不含 HHI',1,'auc_no_hhi','loss_no_hhi'),('M4　含 HHI',1,'auc_m4','loss_m4')]], [2.65,1.75,2.1])
para('先用 1–5 月预测 6 月，再逐月扩展至预测 10 月，各月等权。新月份和未见机场采用训练期相应效应的航班加权均值。回测假定能取得上月市场数据，未模拟实际发布时滞。','n')
para('从 M3 到 M4，加入机场和航司信息后，平均 AUC 提高约 0.0105。固定这些信息后，加入 HHI 只提高约 0.000002，Log Loss 也几乎不变。')
para('表 6　每次改变一项设定，复核 M4 的结论','cap')
sensitivity([('M4_pooled_HHI','合并往返班次','双向 HHI'),('M4_carrier_count','替换集中度指标','航司数量'),('M4_delay60','延误至少 60 分钟','上月 HHI')])
para('三项检验均沿用表 4 的样本和聚类方式。航司数量越多通常意味着竞争越强，方向与 HHI 相反。因此，品牌数量的正系数和 HHI 的负系数指向相同。合并往返或改看严重延误时，负相关仍然存在。')
page('4　两类航司的延误风险有何不同？')
para('低成本组（LCC，含超低成本）和网络型组各有五个品牌，原始延误率分别为 23.11% 和 20.32%。两组在 HHI 低于 0.5 市场中的航班占比分别为 31.96% 和 23.46%。')
pic(4)
para('注　左图横坐标为各组实际平均 HHI，线段连接分组均值。右图在各组内保留其他特征，仅改变 HHI。右图两条线的高度差不等于在同一批航班上估计的类型差距。','n')
para('表 7　航司类型与集中度的交互作用','cap')
table([['变量','LCC 主效应模型','M5 交互模型']]+reg(['LCC','HHILag1','HHILag1_x_LCC','Distance_1000mi','LogMarketFlightsLag1','Intercept'],['LCC','M5'])+[['营销航司固定效应','否','是']],[2.5,2,2])
para('注　两列均控制时间和出发、到达机场，样本和统计口径同表 4。M5 的航司固定效应吸收 LCC 主效应。','n')
para('以类型替代航司固定效应，在同一批航班特征下，低成本和网络型的平均预测延误率为 23.81% 和 20.05%，相差 3.76 个百分点。M5 中，HHI 从 0.5 升到 0.6 时，两组的平均预测延误率分别下降 0.252 和 0.048 个百分点。')
para('西南航空占低成本组约 64%。剔除后，样本剩 5,000,593 班，调整后的类型差距仍有 4.90 个百分点，但交互项从 −0.1191 变为 −0.0583（p = 0.211）。两组延误率的高低排序保持不变，斜率差异则对样本构成敏感。')
para('结论　机场和航司信息比 HHI 更有助于预测延误。由于仍有航线差异未被控制，不能据此推断减少竞争能提高准点率，或低成本经营本身导致延误。')
D.save(dest/'EDA_Logit_CN.docx')

