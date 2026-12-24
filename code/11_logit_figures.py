"""Build offline presentation figures from the regression exports.
Lupi Basics gallery templates/basics-gallery.html, Wire palette.
F2 Hairline Line (Thirty days of sign-ups); F12 Dumbbell Queue
(Onboarding, before and after), adapted for coefficient intervals.
"""
from pathlib import Path
import runpy,html
data=runpy.run_path(str(Path(__file__).with_name('10_logit_report.py')))
models,read,avg,params,rob=[data[k] for k in ('models','read','avg','params','rob')]
dst=data['dest']/'figures'
dst.mkdir(exist_ok=True)
ink,red,gray,pale='#22211F','#F5572F','#65645F','#E3E2DB'
def text(x,y,s,size=21,c=ink,bold=False,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{html.escape(str(s))}</text>')
def line(x,y,u,v,c=pale,w=1,dash='none'):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def dot(x,y,c,r=6,hollow=False):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{"white" if hollow else c}" stroke="{c}" stroke-width="2.5"/>')
def start(i,title,sub):
    global svg
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720" font-family="Arial, Microsoft YaHei, sans-serif"><title>'+title+'</title><rect width="1280" height="720" fill="white"/>']
    text(56,52,'LOGIT     /     0'+str(i)+'         美国国内航班     2024 年 1–10 月',18,gray,True)
    text(54,118,title,39,ink,True)
    text(56,164,sub,23,gray)
def finish(name,foot):
    line(54,641,1226,641)
    text(56,685,foot,19,gray)
    svg.append('</svg>')
    val=''.join(svg)
    (dst/(name+'.svg')).write_text(val,encoding='utf8')
    return '<div class="card">'+val+'</div>'
def curve(vs,x,y,c,hollow=False):
    pts=' L '.join(f'{x(j)} {y(v)}' for j,v in enumerate(vs))
    svg.append(f'<path d="M{pts}" fill="none" stroke="{c}" stroke-width="4" pathLength="1" class="draw"/>')
    for j,v in enumerate(vs):
        dot(x(j),y(v),c,6 if len(vs)<10 or j%8==0 else 3.2,hollow)
def interval(labels,rs,left,right,ticks,ys,focus):
    x=lambda v: 315+(v-left)/(right-left)*605
    for tick in ticks:
        u=x(tick)
        line(u,233,u,546,gray if not tick else pale,2 if not tick else 1,'6 5' if not tick else 'none')
        text(u,584,('0' if not tick else f'{tick:.2f}').replace('-','−'),20,gray,False,'middle')
    text(56,222,'模型设定',19,gray)
    text(618,222,'回归系数与 95% 置信区间',19,gray,False,'middle')
    text(1055,222,'系数',19,gray,False,'end')
    text(1216,222,'p 值',19,gray,False,'end')
    for j,(label,r,y) in enumerate(zip(labels,rs,ys)):
        b,se,p,lo,hi=params(r)
        c=red if j==focus else ink
        text(56,y+8,label,23,ink,j==focus)
        line(x(lo),y,x(hi),y,c,3)
        for v in [lo,hi]:line(x(v),y-9,x(v),y+9,c,3)
        dot(x(b),y,c,8)
        text(1055,y+8,f'{b:.4f}'.replace('-','−'),23,ink,True,'end')
        text(1216,y+8,'<0.001' if p<.001 else f'{p:.4f}',23,ink,False,'end')
cards=[]
start(1,'控制运营条件后，市场集中度与延误的负相关减弱','上月 HHI 越高，市场越集中。横线显示估计的不确定性，虚线表示系数为零。')
interval(['M1   仅含 HHI','M3   加入运营条件','M4   再控制机场和航司'],[models[k]['HHILag1'] for k in ('M1','M3','M4')],-.30,.05,[-.30,-.25,-.2,-.15,-.10,-.05,0,.05],[280,394,510],2)
cards.append(finish('01_HHI','M4 中，HHI 从 0.5 升至 0.6 时，平均预测延误率下降 0.094 个百分点。标准误按 6,665 条航线聚类。'))
start(2,'机场和航司信息改善了预测，HHI 的额外贡献很小','五折时间验证的月均 AUC，越高越好。每一行只改变是否加入上月 HHI。')
x=lambda v:316+(v-.640)/.016*652
for j in range(5):
    v=.64+.004*j
    line(x(v),246,x(v),520)
    text(x(v),562,f'{v:.3f}',21,gray,False,'middle')
text(56,222,'控制变量',19,gray)
text(1144,222,'AUC 变化',19,gray,False,'middle')
for j,(name,a,b) in enumerate([('运营条件',avg(0,'auc_m2'),avg(0,'auc_m3')),('运营条件、机场和航司',avg(1,'auc_no_hhi'),avg(1,'auc_m4'))]):
    y=302+157*j
    text(56,y+7,name,22,ink,True)
    line(316,y,968,y,pale,2)
    line(x(a),y-16,x(b),y+16,gray,2)
    dot(x(a),y-16,ink,8,True);dot(x(b),y+16,red,8)
    text(x(a)+20,y-9,f'{a:.7f}',21,ink)
    text(x(b)+20,y+23,f'{b:.7f}',21,ink)
    text(1144,y+8,f'{b-a:+.7f}'.replace('-','−'),24,ink,True,'middle')
dot(330,606,ink,7,True);text(349,613,'不含 HHI',20)
dot(585,606,red,7);text(605,613,'含 HHI',20)
cards.append(finish('02_AUC','每折用之前所有月份预测次月，6–10 月等权平均。点的横坐标表示 AUC，上下错开仅为便于阅读。'))
start(3,'控制航班条件后，低成本组的预测延误率高出 3.76 个百分点','LCC 主效应模型用航司类型替代品牌固定效应。调整后，两组使用同一批航班特征计算平均预测概率。')
x=lambda v:320+(v-19)*670/6
for tick in range(19,26):
    line(x(tick),240,x(tick),510)
    text(x(tick),552,str(tick)+'%',20,gray,False,'middle')
text(56,221,'到达延误率',19,gray)
text(1140,221,'组间差距',19,gray,False,'middle')
for j,r in enumerate(read('lcc_gap')[:2]):
    y=309+152*j
    a,b=100*float(r['network_rate']),100*float(r['lcc_rate'])
    text(56,y+8,['原始样本','调整后预测'][j],25,ink,True)
    line(x(a),y,x(b),y,gray,2)
    for v,col in [(a,ink),(b,red)]:
        dot(x(v),y,col,9,col==ink)
        text(x(v),y-24,f'{v:.2f}%',23,ink,True,'middle')
    text(1140,y+8,f"{float(r['difference_pp']):.2f} 个百分点",23,ink,True,'middle')
dot(402,602,ink,7,True);text(422,610,'网络型航司',20)
dot(690,602,red,7);text(710,610,'低成本航司',20)
cards.append(finish('03_gap','调整后差距的 95% 置信区间为 3.42 至 4.10 个百分点。组间差距按未四舍五入的概率计算，不能解释为因果效应。'))
start(4,'低成本航司的预测延误率随 HHI 上升而下降得更快','纵轴为预测到达延误率。M5 在各组内部保留航班的其他特征，仅改变上月 HHI。')
x=lambda j:130+55*j
y=lambda v:516-(v-20)*66
for i in range(20,25):
    line(130,y(i),1010,y(i));text(105,y(i)+8,str(i)+'%',21,gray,False,'end')
for j in range(17):
    line(x(j),547,x(j),555,gray)
    if not j%2:text(x(j),584,f'{.2+j*.05:.1f}',20,gray,False,'middle')
line(130,555,1010,555,gray)
for k,c,label in [('LCC',red,'低成本航司'),('Network',ink,'网络型航司')]:
    vals=[float(r[k])*100 for r in read('m5_curves')]
    curve(vals,x,y,c,k=='Network')
    for j in (0,8,16):text(x(j)+(35 if not j else 0),y(vals[j])-17,f'{vals[j]:.2f}%',21,ink,True,'middle')
    text(1038,y(vals[-1])+8,label,24,ink,True)
text(570,620,'上月市场集中度（HHI）  →  竞争减弱',21,gray,False,'middle')
cards.append(finish('04_carriers','橙线含低成本及超低成本品牌。全样本的斜率差异显著，但剔除西南航空后不再显著。'))
start(5,'剔除西南航空后，两组斜率差异不再显著','西南航空占低成本组航班的 64%。剔除后重新估计 M5，交互项的 95% 置信区间跨过零。')
interval(['全样本','剔除西南航空'],[models['M5']['HHILag1_x_LCC'],rob['M5_interaction_no_WN']],-.20,.05,[-.20,-.15,-.10,-.05,0,.05],[312,465],1)
text(618,619,'HHI × LCC 交互项系数',20,gray,False,'middle')
cards.append(finish('05_sensitivity','低成本组与网络型组的斜率差异对样本构成敏感。剔除西南航空后，样本由 617 万班减少至 500 万班。'))
(dst/'index.html').write_text("""<!doctype html><html lang="zh"><meta charset="utf-8"><title>航班到达延误与市场集中度</title><style>body{background:#F0F0EE;margin:0}.card{margin:16px auto;max-width:1280px}svg{display:block;width:100%;height:auto}@media(prefers-reduced-motion:no-preference){.draw{stroke-dasharray:1;animation:trace 1.2s ease-out}@keyframes trace{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}}</style>"""+''.join(cards)+'</html>',encoding='utf8')
