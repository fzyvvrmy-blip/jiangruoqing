"""Lupi Basics F2 Hairline Line and F12 Dumbbell Queue (interval adaptation), custom blue/orange."""
import csv,html,runpy
from pathlib import Path
base=Path('output/combined_cn')
dst=base/'figures'
def read(f):
    with open('output/'+f+'.csv',encoding='utf-8-sig') as a:return list(csv.DictReader(a))
ink,blue,red,gray,pale='#163248','#245D98','#CA4F20','#475F70','#DDE6EB'
def text(x,y,s,size=21,c=ink,bold=False,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{html.escape(str(s))}</text>')
def line(x,y,u,v,c=pale,w=1,dash='none'):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def dot(x,y,c,r=6,hollow=False):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{"white" if hollow else c}" stroke="{c}" stroke-width="2.5"/>')

cards=[]
def start(i,title):
    global svg
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="510" viewBox="0 0 1280 510" font-family="Arial, Microsoft YaHei, sans-serif"><title>'+title+'</title><rect width="1280" height="510" fill="white"/>']
    text(16,47,f'图 {i}　{title}',34,ink,True)
    line(16,68,1264,68)
def finish(name):
    val=''.join(svg)+'</svg>'
    (dst/(name+'.svg')).write_text(val,encoding='utf8')
    cards.append('<div class="card">'+val+'</div>')
def path(vals,x,y,c,hollow=False,dash='none',radius=5):
    pts=' L '.join(f'{x(i)} {y(v)}' for i,v in enumerate(vals))
    svg.append(f'<path d="M{pts}" fill="none" stroke="{c}" stroke-width="4" stroke-dasharray="{dash}"/>')
    for i,v in enumerate(vals):
        if radius:dot(x(i),y(v),c,radius,hollow)
def axes(x0,x1,ticks,y):
    for t in ticks:
        line(x0,y(t),x1,y(t));text(x0-14,y(t)+8,str(t)+'%',23,gray,False,'end')
def legend(x,y,t,c,h=False):
    dot(x,y-8,c,7,h);text(x+16,y,t,24,c,True)
start(1,'到达延误率随月份和计划出发时间变化')
for idx,(f,title,lo,hi,mode) in enumerate([('month','按月份',105,587,[6,9]),('hour','按计划出发小时（当地时间）',737,1237,[5,20])]):
    vals=[100*float(r['rate']) for r in read('eda_data/fig2_'+f)]
    x=lambda j:lo+(hi-lo)*j/(len(vals)-1)
    y=lambda v:443-v*8.6
    axes(lo,hi,[0,10,20,30],y)
    text(lo,120,title,26,ink,True)
    line(lo,y(21.156),hi,y(21.156),gray,2,'7 5')
    path(vals,x,y,blue,False,radius=4 if idx else 6)
    for i in mode:
        dot(x(i),y(vals[i]),red,7)
        text(x(i),y(vals[i])+(-19 if i==mode[0] and not idx or i==20 else 36),f'{vals[i]:.1f}%',25,red,True,'middle')
    for i in (range(10) if not idx else [0,4,8,12,16,20,23]):
        text(x(i),481,i+1 if not idx else i,23,gray,False,'middle')
finish('01_time')
start(2,'各集中度区间的实际延误率与模型拟合值')
r=read('combined_cn/hhi_comparison')
x=lambda i:112+i*137
y=lambda v:429-(v-19)*53
axes(112,1208,[19,20,21,22,23,24],y)
legend(110,117,'实际延误率',blue)
legend(453,117,'M1 仅含 HHI',gray,True)
legend(835,117,'M4 完整模型',red,True)
for k,c,h,dash,rad in [('M1组内平均拟合概率',gray,True,'9 7',5),('实际延误率',blue,False,'none',8),('M4组内平均拟合概率',red,True,'none',5)]:
    path([float(a[k])*100 for a in r],x,y,c,h,dash,rad)
for i,a in enumerate(r):text(x(i),474,a['上月HHI区间'],23,gray,False,'middle')
text(x(6)-13,159,'23.81%',24,blue,True,'end')
finish('02_fit')
start(3,'控制运营条件后，HHI 与延误的负相关减弱')
m=runpy.run_path('code/10_logit_report.py')
x=lambda v:327+605*(v+.30)/.35
text(22,124,'模型设定',24,gray)
text(629,124,'HHI 系数及 95% 置信区间',24,gray,False,'middle')
text(1080,124,'系数',24,gray,False,'end')
text(1248,124,'p 值',24,gray,False,'end')
for tick in [-.3,-.25,-.2,-.15,-.1,-.05,0,.05]:
    line(x(tick),144,x(tick),425,gray if tick==0 else pale,2,'7 6' if not tick else 'none')
    text(x(tick),470,('0' if not tick else f'{tick:.2f}').replace('-','−'),22,gray,False,'middle')
for i,(key,t) in enumerate([('M1','仅含 HHI'),('M3','加入运营条件'),('M4','再控制机场和航司')]):
    b,se,p,l,u=m['params'](m['models'][key]['HHILag1'])
    y=190+i*96;c=red if i==2 else blue
    text(22,y+8,key+'   '+t,24,ink,True)
    line(x(l),y,x(u),y,c,4)
    for n in [l,u]:line(x(n),y-10,x(n),y+10,c,4)
    dot(x(b),y,c,9)
    text(1080,y+8,m['num'](b),25,ink,True,'end')
    text(1248,y+8,'<0.001' if p<.001 else f'{p:.4f}',25,ink,False,'end')
finish('03_effects')
start(4,'两类航司的实际延误率与调整后预测曲线')
legend(830,46,'网络型',blue)
legend(1010,46,'低成本',red)
raw=read('eda_data/fig5_carriers')
fit=read('tables/logit_m5_curves')
for lft,idx in [(98,0),(741,1)]:
    y=lambda v:427-(v-18)*28
    x=lambda v:lft+(v-.2)*610
    text(lft,114,['实际分组均值','M5 组内平均预测值'][idx],26,ink,True)
    axes(lft,x(1),[18,21,24,27],y)
    for v in [.2,.4,.6,.8,1.0]:text(x(v),463,f'{v:.1f}',23,gray,False,'middle')
    for j,c in enumerate([blue,red]):
        a=[r for r in raw if int(r['LCC'])==j]
        xx=[x(float(r['HHILag1' if idx else 'mean_hhi'])) for r in (fit if idx else a)]
        path([float(r[('LCC' if j else 'Network') if idx else 'rate'])*100 for r in (fit if idx else a)],lambda i:xx[i],y,c,not j,radius=3 if idx else 6)
text(643,500,'上月市场集中度（HHI）',23,gray,False,'middle')
finish('04_types')
(dst/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>航空市场与到达延误</title><style>body{background:#eef3f6}.card{max-width:1280px;margin:16px auto}svg{width:100%;height:auto;display:block}@media(prefers-reduced-motion:no-preference){.card{animation:show .5s}@keyframes show{from{opacity:0}}}</style>'+''.join(cards)+'</html>',encoding='utf8')

