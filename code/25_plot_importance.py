"""F6 Paired Rungs, basics-gallery.html, This year against last, plan by plan.
Rotate pairs for nine labels. F12 crowds close values; F5 only supports a single series.
"""
from pathlib import Path
import csv,math
from PIL import Image,ImageDraw,ImageFont
out=Path(__file__).resolve().parents[1]/'output/importance'
data=list(csv.DictReader((out/'importance.csv').open()))
names=dict(ScheduledHour='计划出发小时',Month='月份',Marketing_Airline_Network='营销航司',Dest='到达机场',Origin='出发机场',Distance='航程',DayOfWeek='星期几',MarketFlightsLag1='上月市场班次',HHILag1='上月 HHI')
ink,blue,orange,gray='#163248','#245D98','#CA4F20','#526779'
W,H=1200,880
im=Image.new('RGB',(W*2,H*2),'white')
d=ImageDraw.Draw(im)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Microsoft YaHei, sans-serif"><rect width="100%" height="100%" fill="white"/>']
def label(x,y,t,size,color=ink,bold=False):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size*2)
    d.text((x*2,y*2),t,font=font,anchor='lm',fill=color)
    svg.append(f'<text x="{x}" y="{y+size*.36}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{t}</text>')
def box(x,y,w,h,c):
    d.rectangle((x*2,y*2,max(x*2,(x+w)*2-1),(y+h)*2-1),fill=c)
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
label(48,48,'两种模型都最看重计划出发小时和月份',36,ink,True)
label(48,100,'训练特征重要性占比  ·  每个模型合计 100%',21,gray)
for x,t,c in [(746,'随机森林',blue),(934,'梯度提升树',orange)]:
    box(x,92,32,16,c)
    label(x+44,100,t,21,c,True)
for i,row in enumerate(data):
    y=167+i*70
    box(48,y-35,1104,1,'#DFE6EA')
    label(48,y,names[row['feature']],22,ink,True)
    for j,c in enumerate([blue,orange]):
        v=float(row[['rf_pct','gbdt_pct'][j]])
        yy=y-14+28*j
        for k in range(math.ceil(v)):
            box(243+k*15,yy-8,14*min(1,v-k),16,c)
        label(254+v*15,yy,f'{v:.2f}%',20,c,True)
box(48,762,1104,1,'#DFE6EA')
label(48,795,'2024 年 1–10 月  ·  同一批 12 万班航班  ·  按原始变量汇总分裂带来的不纯度下降，航程含平方项。',18,gray)
label(48,834,'11 月和 12 月均为新月份，月份编码在测试时全部为零。图中占比不代表样本外预测增益。',18,gray)
svg.append('</svg>')
s=''.join(svg)
(out/'importance.svg').write_text(s,encoding='utf8')
(out/'importance.html').write_text('<!doctype html><meta charset="utf-8"><title>航班延误预测 · 特征重要性</title><style>body{max-width:1200px;margin:auto}svg{width:100%}</style>'+s,encoding='utf8')
im.save(out/'importance.png')
im.resize((780,572)).save(out/'preview.png')
