from pathlib import Path
import math,csv,statistics
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as V

out=Path('output')
dest=out/'logit_report'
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
def export():
    with (dest/'Logit_estimates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['模型','变量','系数','航线聚类标准误','双侧p值','95%下限','95%上限','航班数','航线数','来源'])
        for key,data in models.items():
            for term,r in data.items():
                if term in ['HHILag1','Intercept','Distance_1000mi','LogMarketFlightsLag1','LCC','HHILag1_x_LCC']:
                    w.writerow([key,term,*params(r),6174948,6665,dict(M1='logit_m1',M2='logit_m23',M3='logit_m23',M4='logit_m4_coefficients',LCC='logit_lcc_coefficients',M5='logit_m5_coefficients')[key]+'.csv'])
        for key,term in zip(['M4_pooled_HHI','M4_carrier_count','M4_delay60','LCC_no_WN','M5_interaction_no_WN'],['PooledHHI','NumAirlinesLag1','HHILag1','LCC','HHILag1_x_LCC']):
            r=rob[key];w.writerow([key,term,*params(r),r['flights'],r['routes'],'logit_robustness.csv'])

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
    f=p.paragraph_format;f.space_before=Pt(6 if kind in ('cap','h') else 2);f.space_after=Pt(5)
    f.line_spacing=Pt(dict(title=26,h=21,cap=17,p=17,n=14)[kind])
    font(p.add_run(s),dict(title=18,h=14,cap=11,p=11.5,n=9.5)[kind],kind in ('title','h','cap'),'444444' if kind=='n' else '111111')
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
            f.space_before=f.space_after=Pt(2);f.line_spacing=Pt(13)
            for a,line in enumerate(s.split('\n')):
                if a:p.add_run().add_break()
                font(p.add_run(line),9.5 if a else 10.5,i==0,'284857' if not i else ('555555' if a else '121212'))
            if not i:
                sh=E('w:shd');sh.set(qn('w:fill'),'E7EFF3');c._tc.get_or_add_tcPr().append(sh)
terms={'HHILag1':'上月 HHI','Distance_1000mi':'航程（千英里）','LogMarketFlightsLag1':'上月班次对数','Intercept':'常数项','LCC':'低成本航司','HHILag1_x_LCC':'HHI × LCC'}
def reg(keys,cols):return [[terms[x]]+[coef(models[k].get(x)) for k in cols] for x in keys]
def build():
    export()
    p=sec.footer.paragraphs[0];p.alignment=A.CENTER
    e=E('w:fldSimple');e.set(qn('w:instr'),'PAGE');p._p.append(e)
    para('市场集中度与美国航班到达延误','title')
    para('我们使用美国交通统计局（BTS）2024 年 1–10 月的 6,174,948 个航班，研究到达延误至少 15 分钟的概率。样本排除取消、备降及缺少到达记录或上月市场数据的航班。市场按有方向机场对和月份划分。上月各营销品牌计划班次份额的平方和为 HHI，值越大，市场越集中。')
    para('1　控制运营条件后，集中度与延误的关联减弱','h')
    para('表 1　到达延误的二元 Logit 回归','cap')
    m=['M1','M2','M3','M4']
    table([['变量']+m]+reg(list(terms)[:4],m)+[['时间固定效应','否','是','是','是'],['出发、到达机场效应','否','否','否','是'],['营销航司固定效应','否','否','否','是'],['航班数']+['6,174,948']*4],[1.82,1.17,1.17,1.17,1.17])
    para('注　括号内为按 6,665 条有方向航线聚类的稳健标准误。***、**、* 分别表示双侧 p < 0.01、0.05、0.10。时间控制含月份、星期和计划出发小时。班次取自然对数。','n')
    para('M1 中 HHI 与延误呈负相关。加入航程、市场规模和时间控制后，M3 的关联减弱。M4 再控制机场与航司差异，HHI 系数为 −0.0598（p = 0.0064）。保持其他特征不变，HHI 从 0.5 升至 0.6 时，平均预测延误率从 21.33% 降至 21.24%，仅下降 0.094 个百分点。')
    para('2　加入 HHI 几乎不改善次月预测','h')
    para('表 2　按时间顺序进行五折验证的月均表现','cap')
    table([['模型','AUC 越高越好','Log Loss 越低越好']]+[[name,f'{avg(i,x):.7f}',f'{avg(i,y):.7f}'] for name,i,x,y in [('M2　运营基准',0,'auc_m2','logloss_m2'),('M3　运营基准加 HHI',0,'auc_m3','logloss_m3'),('M4　不含 HHI',1,'auc_no_hhi','loss_no_hhi'),('M4　含 HHI',1,'auc_m4','loss_m4')]], [2.65,1.75,2.1])
    para('先用 1–5 月预测 6 月，再逐月扩展训练期至预测 10 月，各月等权。新增机场和航司信息后，平均 AUC 提高约 0.0105。固定这些信息后，加入 HHI 只提高约 0.000002。')
    para('注　新月份及未见机场采用训练期对应效应的航班加权均值。回测假定上月指标已知，未模拟发布时滞。11–12 月留作测试。','n')
    p=para('3　低成本航司的延误率更高，斜率差异受样本构成影响','h')
    p.paragraph_format.page_break_before=True
    para('表 3　航司类型与市场集中度的交互作用','cap')
    table([['变量','LCC 主效应模型','M5 交互模型']]+reg(['LCC','HHILag1','HHILag1_x_LCC','Distance_1000mi','LogMarketFlightsLag1','Intercept'],['LCC','M5'])+[['营销航司固定效应','否','是'],['航班数','6,174,948','6,174,948']],[2.5,2,2])
    para('注　两列均控制时间和出发、到达机场，标准误和星号同表 1。LCC 合并低成本和超低成本品牌，网络型为参照。M5 的品牌固定效应吸收 LCC 主效应。','n')
    para('用航司类型替代品牌固定效应后，在同一组航班特征下，低成本组与网络型组的平均预测延误率分别为 23.81% 和 20.05%，相差 3.76 个百分点。品牌自身的差异也可能影响这一估计。')
    para('M5 中，HHI 从 0.5 升至 0.6 时，低成本组和网络型组的平均预测延误率分别下降 0.252 和 0.048 个百分点。交互项显著（p < 0.001），但西南航空占低成本样本的 64%。剔除该品牌后，两组斜率差异的证据减弱。')
    para('4　更换市场定义和延误标准后，主要关联方向一致','h')
    para('表 4　稳健性与样本敏感性检验','cap')
    rr=[['模型及变动','核心变量','系数','聚类标准误','p 值']]
    for key,label,var in [('M4_pooled_HHI','M4　合并往返','双向 HHI'),('M4_carrier_count','M4　替换指标','航司数量'),('M4_delay60','M4　延误 ≥ 60 分钟','上月 HHI'),('LCC_no_WN','主效应　剔除西南','LCC'),('M5_interaction_no_WN','M5　剔除西南','HHI × LCC')]:
        b,se,p,*_=params(rob[key]);rr.append([label,var,num(b),num(se),'<0.001' if p<.001 else f'{p:.4f}'])
    table(rr,[2.03,1.35,.95,1.26,.91])
    para('注　前三行沿用表 1 样本，每次只调整一项。后两行保留 5,000,593 班，按 5,848 条航线聚类。市场份额仍含西南航空的计划班次。','n')
    para('航司数量越多通常意味着竞争越强，故其正系数与 HHI 的负系数含义一致。剔除西南航空后，低成本组的预测延误率仍高出 4.90 个百分点，但交互项不再显著（p = 0.211）。这些结果反映条件相关性，无法确定竞争对延误的因果影响。')
    D.save(dest/'Logit_results.docx')
if __name__=='__main__':build()
