"""Model 5: mean predicted probabilities, averaged within each carrier group."""
from pathlib import Path
import csv
import runpy
import numpy as np
from scipy.special import expit

root = Path(__file__).resolve().parents[1]
tables = root/'output/tables'
fig = root/'output/figures/logit_m5_curves'
grid = np.arange(4,21)/20


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def predictions():
    b = {r['term']:float(r['coefficient']) for r in read(tables/'logit_m5_coefficients.csv')}
    names,blocks = runpy.run_path(str(root/'code/05_logit_m4.py'))['load']()
    low = [names.index('Marketing_Airline_Network_'+r['Marketing_Airline_Network'])
           for r in read(root/'data/carrier_types_2024.csv') if r['LCC']=='1']
    slopes = [b['HHILag1'],b['HHILag1']+b['HHILag1_x_LCC']]
    b['HHILag1'] = 0
    coef = np.array([b[t] for t in names])
    totals = np.zeros((2,len(grid)))
    groups = read(tables/'logit_m5_groups.csv')
    for X,_,_ in blocks:
        base = X @ coef
        flag = np.asarray(X[:,low].sum(axis=1)).ravel()
        for t in (0,1):
            offset = base[flag==t]
            totals[t] += [expit(offset+h*slopes[t]).sum() for h in grid]
    for t,row in enumerate(groups):
        totals[t] /= int(row['flights'])
        np.testing.assert_allclose(totals[t,6:9:2],[float(row['p05']),float(row['p06'])],atol=1e-10,rtol=0)
    with (tables/'logit_m5_curves.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['HHILag1','Network','LCC'])
        w.writerows(zip(grid,*totals))
    return totals*100


def render(curves):
    # Lupi Basics F2 Hairline Line, templates/basics-gallery.html, Thirty days of sign-ups
    # Two series, Wire palette. SVG coordinates shared by the HTML and print versions.
    ink,accent,muted = '#22211F','#F5572F','rgba(31,30,28,.72)'
    x = lambda i: 94+45*i
    y = lambda v: 412-(v-20)*59
    s = ['''<svg xmlns="http://www.w3.org/2000/svg" id="dayline" viewBox="0 0 1024 580" width="1024" height="580" font-family="Arial, Microsoft YaHei, sans-serif">
<title>两类航司的预测到达延误率与上月市场集中度</title>
<rect width="1024" height="580" fill="white"/>''']
    def txt(a,b,value,size=17,color=ink,anchor='start',weight=400):
        s.append(f'<text x="{a}" y="{b}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')
    txt(38,50,'市场集中度越高，低成本航司的预测延误率降幅越大',29,ink,'start',700)
    txt(39,84,'Model 5   /   美国国内航班   ·   2024 年 1–10 月   ·   到达延误至少 15 分钟',17,muted)
    for v in range(20,25):
        txt(76,y(v)+6,f'{v}%',17,muted,'end')
        s.append(f'<path d="M94 {y(v)} H814" stroke="#F0F0EE" stroke-width="2"/>')
    for i in range(17):
        s.append(f'<path d="M{x(i)} 445 v-7" stroke="#8F8E86"/>')
        if i%2==0:
            txt(x(i),471,f'{grid[i]:.1f}',17,muted,'middle')
    s.append('<path d="M94 445 H814" stroke="#C0BFB7"/>')
    for t,label,color in [(1,'低成本航司',accent),(0,'网络型航司',ink)]:
        vals = curves[t]
        pts = ' L '.join(f'{x(i)} {y(v)}' for i,v in enumerate(vals))
        s.append(f'<path d="M{pts}" class="draw" pathLength="1" stroke="{color}" stroke-width="3" fill="none"/>')
        for i,v in enumerate(vals):
            big = i in (0,8,16)
            radius = 5 if big else 2.6
            s.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="{radius}" stroke="{color}" stroke-width="2" fill="{color if big else "white"}"><title>{label} · HHI {grid[i]:.2f} · {v:.3f}%</title></circle>')
            if big:
                txt(x(i)+(33 if i==0 else 0),y(v)-15,f'{v:.2f}%',18,ink,'middle',700)
        txt(838,y(vals[-1])+7,label,20,ink,'start',700)
    txt(454,510,'上月市场集中度（HHI）   →   竞争减弱',18,ink,'middle',600)
    txt(39,555,'按各组航班特征分别求平均。橙线含低成本及超低成本航司，黑线为网络型航司。曲线表示模型估计的关联。',15,muted)
    svg = ''.join(s)+'</svg>'
    fig.parent.mkdir(exist_ok=True,parents=True)
    fig.with_suffix('.svg').write_text(svg,encoding='utf-8')
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>Model 5 · 预测延误率</title>
<style>body{margin:0;background:#F0F0EE}.card{max-width:1024px;margin:auto}svg{width:100%;height:auto;display:block}
@media(prefers-reduced-motion:no-preference){.draw{stroke-dasharray:1;animation:draw 1.2s ease-out}@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}}</style>
<div class="card">"""+svg+'</div></html>'
    fig.with_suffix('.html').write_text(html,encoding='utf-8')


if __name__ == '__main__':
    render(predictions())
