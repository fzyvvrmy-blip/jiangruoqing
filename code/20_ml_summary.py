"""Check fold alignment and render paired HHI contrasts. No raw file access."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import base64

out=Path(__file__).resolve().parents[1]/'output/ml'
def table(name):
    return pd.read_csv(out/(name+'.csv'),float_precision='round_trip')
base = table("m4q")
rf, gb = table("rf"), table("gbdt")
models = ["M4Q", "Random Forest", "Gradient Boosting"]
keys = ["month", "train_n", "flights", "events"]
cols = ["auc_no_hhi", "auc_with_hhi", "delta_auc",
        "loss_no_hhi", "loss_with_hhi", "delta_loss"]
assert list(base.month) == [6, 7, 8, 9, 10]
assert base.flights.sum() == 3199931
assert (base.train_n + base.flights).iloc[-1] == 6174948
assert list(base.train_n.diff()[1:]) == list(base.flights[:-1])
assert base.fit_n.equals(base.train_n)


def check(df):
    assert df[keys].equals(base[keys])
    assert np.isfinite(df[cols]).all().all()
    for metric in ["auc", "loss"]:
        difference = df[metric + "_with_hhi"] - df[metric + "_no_hhi"]
        np.testing.assert_allclose(difference, df["delta_" + metric], atol=1e-12)


parts = [base, rf, gb]
for df in parts:
    check(df)
monthly = pd.concat([df.assign(model=name) for name, df in zip(models, parts)])
monthly[["model"] + keys + ["fit_n"] + cols].to_csv(out / "monthly.csv", index=False)
mean = monthly.groupby("model", sort=False)[cols].mean()
mean["months_auc_better"] = [(x.delta_auc > 0).sum() for x in parts]
mean["months_loss_better"] = [(x.delta_loss < 0).sum() for x in parts]
mean.to_csv(out / "summary.csv")

# Check chosen settings against both tuning months. Repeat without re-selection.
tuning, repeats = [], []
for method, name, primary in zip(["rf", "gbdt"], models[1:], [rf, gb]):
    scores = table(method + "_tuning")
    grid = scores.pivot(index="value", columns="month", values="auc")
    assert list(grid.columns) == [4, 5] and grid.notna().all().all()
    grid["mean"] = grid.mean(axis=1)
    best = grid["mean"].idxmax()
    assert scores.selected.equals(scores.value == best)
    grid["selected"] = grid.index == best
    tuning.append(grid.reset_index().assign(model=name))
    repeat = table(method + "_repeat")
    check(repeat)
    for seed, df in [(42, primary), (2024, repeat)]:
        assert (df.selected == best).all() and (df.fit_n == 120000).all()
        repeats.append(df[cols].mean().rename(name + " / " + str(seed)))
    pd.DataFrame(repeats[-2:]).to_csv(out / (method + "_seed_check.csv"), index_label="model_seed")
seeds = pd.DataFrame(repeats)
grid = pd.concat(tuning)[["model", "value", 4, 5, "mean", "selected"]]
grid.columns = ["模型", "候选值", "4 月 AUC", "5 月 AUC", "平均 AUC", "选中"]
grid["选中"] = grid["选中"].map({True: "✓", False: ""})
print(mean.to_string(float_format=lambda v: f"{v:.9f}"))
print(seeds.to_string(float_format=lambda v: f"{v:.9f}"))
ink='#152F46'
colors=['#2656A4','#007D73','#BD501E']
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#CCD9DF','xtick.color':ink,
 'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0})
for delta in [False,True]:
    f,axs=plt.subplots(1,2,figsize=(13.6,6.6))
    f.subplots_adjust(left=.087,right=.97,bottom=.235,top=.718,wspace=.29)
    f.text(.04,.932,'US DOMESTIC FLIGHTS     /     EXPANDING-WINDOW VALIDATION     •     2024',size=10,color=colors[1],weight='bold')
    f.text(.039,.847,'Does adding HHI improve next-month predictions?' if delta else 'Next-month performance by model',size=22,weight='bold')
    f.text(.04,.79,'Change = with HHI minus without HHI. The last column shows the equal-weight mean.' if delta else 'Baseline features only, without HHI. Each point represents one held-out month.',size=12)
    for ax,k,title in zip(axs,['auc','loss'],['AUC','Log loss']):
        ax.set_title(('Change in ' if delta else '')+title+('   /   higher is better' if k=='auc' else '   /   lower is better'),weight='bold',loc='left',size=13,pad=11)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#E0E8EE')
        if delta:
            ax.axhline(0,color=ink,lw=1)
            ax.axvspan(4.5,5.5,color='#EDF3F6',zorder=-2)
        for j,x in enumerate(parts):
            opts=dict(color=colors[j],label=models[j])
            if delta:
                y=x['delta_'+k].to_list()+[mean.loc[models[j],'delta_'+k]]
                ax.bar(np.arange(6)+(j-1)*.23,y,width=.21,**opts)
            else:
                ax.plot(range(5),x[k+'_no_hhi'],lw=2.3,marker=['o','s','^'][j],ms=6,**opts)
        ax.set_xticks(range(6 if delta else 5),'Jun Jul Aug Sep Oct'.split()+(['Mean'] if delta else []))
        ax.tick_params(pad=7)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f' if delta else '%.3f'))
        ax.margins(y=.13)
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.09),frameon=False,ncol=3)
    f.text(.04,.04,'BTS marketing carriers   •   3,199,931 validation flights   •   Arrival delay ≥15 min   •   November and December excluded',color='#536C7E',size=10)
    f.savefig(out/('delta.png' if delta else 'baseline.png'),dpi=170)
    plt.close(f)

def img(key):
    return '<img alt="'+key+'" src="data:image/png;base64,'+base64.b64encode((out/(key+'.png')).read_bytes()).decode()+'">'
def display(d):
    t=d[cols].copy()
    for c in cols:
        t[c]=t[c].map(lambda v: f'{v:+.8f}' if c.startswith('delta') else f'{v:.8f}')
    t.columns=['AUC 基准','AUC +HHI','ΔAUC','损失基准','损失 +HHI','Δ损失']
    t.index.name=None
    return '<div>'+t.to_html(border=0)+'</div>'
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>市场集中度与航班延误预测</title><style>
body{max-width:1100px;margin:36px auto;padding:0 4%;color:#152f46;font:16px/1.75 "Microsoft YaHei",sans-serif}
h2{border-top:1px solid #d0e0e8;padding-top:20px}h3,small{color:#007d73}div{overflow:auto}
table{font-size:14px;white-space:nowrap;width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:8px;border-bottom:1px solid #cce0e6}thead{background:#16374e;color:white}img{width:100%}
article{padding:14px 22px;border-left:4px solid #007d73;background:#ecf6f3}section,img{break-inside:avoid}
</style><small>美国国内航班　 /　 2024 年 1–10 月　 /　 开发集验证</small>
<h1>上月市场集中度能改善次月航班延误预测吗？</h1>
<article>每次比较只增减上月 HHI。Δ = 加入后减去加入前。AUC 上升表示排序改善，Log Loss 下降表示概率预测改善。以下为 6–10 月的等权平均，保留小数用于核对微小差异。</article>"""
page += "<h2>五个月的平均表现</h2>"
page += """<p>在当前设置下，加入 HHI 后三种模型的平均 AUC 变化均小于 0.001（绝对值）。M4Q 的两项指标几乎不变。两种树的平均 Log Loss 略降，平均 AUC 也略降。没有哪种模型在两项指标上都表现出稳定提升。</p>
<p>全量训练的 M4Q 平均 AUC 最高、Log Loss 最低。两种树每折抽取 12 万班训练，样本量和未知类别处理均与 M4Q 不同。重点看同一模型加入 HHI 前后的差值，跨模型排名仅描述本次配置。</p>"""
page += display(mean)
for model, r in mean.iterrows():
    page += f'<p><b>{model}</b>　AUC 改善 {int(r.months_auc_better)}/5 个月，Log Loss 改善 {int(r.months_loss_better)}/5 个月。</p>'
page += img("delta") + img("baseline") + "<h2>逐月对照</h2>"
for model, x in zip(models, parts):
    page += f'<section><h3>{model}</h3>' + display(x.set_index("month")) + '</section>'
page += """<h2>如何选参数</h2><p>仅用不含 HHI 的模型，分别以 1–3 月预测 4 月、1–4 月预测 5 月。按两月平均 AUC 选择随机森林最大深度和梯度提升轮数。两个入选值都是候选上限，不能据此确定全局最优。6–10 月两组沿用相同设置。</p>"""
page += "<div>" + grid.to_html(index=False, border=0) + "</div>"
page += "<h2>换一批训练航班，结论会变吗？</h2><p>主结果用种子 42。复跑将训练抽样和模型种子一起改为 2024，保留所选参数及完整验证月。两种树的平均 AUC 仍略降，平均 Log Loss 却由略降变为略升。主分析中微小的概率预测改善没有在第二次抽样中重现。</p>" + display(seeds)
page += """<h2>验证设计与解释边界</h2>
<p>2024 年 1–10 月主样本 6,174,948 班。保留有效到达且上月 HHI 齐全的航班，到达延误至少 15 分钟记为 1。1–5 月训练、6 月验证，逐月扩展至 1–9 月训练、10 月验证。共 3,199,931 班参与验证。11–12 月未读取。</p>
<p>共同特征包括航程（千英里）及平方、上月市场班次对数、月份、星期、计划出发小时、出发机场、到达机场和营销品牌。HHI 为上月同向机场对营销品牌计划班次份额平方和。假设上月数据可用，未模拟发布时滞。</p>
<p>各折仅在拟合样本上学习独热编码。每个验证月都是新月份。无惩罚 M4Q 将未知类别的系数设为训练期按频率加权的平均值，树模型将对应类别组编码为全零。</p>
<p>两种树使用相同的 12 万班无放回训练样本。随机森林有 128 棵树，每棵树在子样本内有放回抽样，每次分裂随机考虑平方根数量的特征。梯度提升学习率 0.05，树深 2。两种树的叶节点最少 20 个样本。均使用 scikit-learn。</p>
<p>五折共享部分训练期，属于开发期比较。结果不能证明市场集中度对延误有因果影响，也不能排除其他配置下的预测增益。</p></html>"""
(out / "report.html").write_text(page, encoding="utf8")
