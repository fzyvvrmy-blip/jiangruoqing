# jiangruoqing
人工智能建模与推断大作业

## 航空市场竞争与航班准点率

研究问题是航线市场集中度与到达延误风险有何关联，以及在已知航班计划和机场等信息后，市场结构能提供多少额外预测信息。结果按相关性解释。

## 开发期分析（2024 年 1–10 月）

- [异质性与稳健性](output/logit_q/README.md) 包含 M4Q、M5Q、剔除西南航空和双向聚类等结果及复现顺序。可查看 [M5Q 曲线](output/logit_q/M5Q.svg) 和 [新旧设定对照](output/logit_q/comparison.csv)。
- [机器学习与复现步骤](output/ml/README.md) 说明如何选参和按月验证。可直接查看 [五个月均值](output/ml/summary.csv)、[加入 HHI 前后的变化图](output/ml/delta.png)，或下载 [完整报告](output/ml/report.html) 后在浏览器中打开。

以上结果采用航程二次项设定，旧版合稿尚未同步。

## 最终测试（2024 年 11–12 月）

固定使用 1–10 月训练的模型，逐月评估 1,232,081 班航班。两个测试月已使用。查看[复核报告与复现步骤](output/final_test/README.md)、[模型比较](output/final_test/summary.csv)、[逐月结果](output/final_test/monthly.csv)和[逐航班预测文件](output/final_test/)。

[树模型特征重要性](output/importance/README.md) · [对比图](output/importance/importance.png) · [月份编码与跨月预测的局限](output/final_test/README.md#研究局限)

## 目录

- `code/` 存放下载、清洗和市场口径比较脚本。
- `data/raw/` 在本地存放美国 BTS 营销航司准点表现月度 ZIP，仓库不随附原始压缩包。原始 CSV 在 ZIP 内，[下载清单](data/manifest.csv) 记录来源和 SHA-256。2023 年 12 月只用来构造滞后变量。
- `data/clean/` 存放 2024 年 12 个月的 Parquet，共 7,546,968 条计划航班记录。可先看 [500 行预览](data/clean/preview_2024_01.csv)、[中文字段表](data/bts_fields_zh.csv) 和 [清洗说明](data/clean/清洗说明.md)。
- `output/tables/` 存放结果表，`output/figures/` 存放图形。

## 运行

在项目根目录用 Python 3.13 运行。已有清洗表可直接执行以下命令。

```sh
python -m pip install -r requirements.txt
python code/02_compare_hhi.py
python code/03_eda.py
```

## 描述性统计

[中文 EDA 报告](output/EDA.html) 可下载后用浏览器离线打开。脚本生成两张 [CSV 表](output/tables/)、五张 [英文 PNG 图](output/figures/) 和 [绘图明细](output/eda_data/)。CSV 中比例以 0–1 表示。文字解读针对当前数据版本。

脚本只打开 2024 年 1–10 月的 Parquet，全年班次来自 quality.csv。图 1–2 使用有效到达航班。图 3 按当月有计划班次且上月信息可用的方向机场对月份等权统计。表 2、图 4–5 使用有效到达且有上月市场指标的航班，每班等权。HHI 分组为低于 0.3、从 0.3 起步长 0.1 的左闭右开区间、单独的 1。图 4 用各组 HHI 均值定位，图 5 按组别等距排列。

如需重建，先运行 `python code/00_download_bts.py` 核验已有 ZIP 并下载缺失月份，再运行 `python code/01_clean_flights.py`。清洗脚本优先使用本地 `data/csv/bts_marketing_YYYY_MM.csv`，没有时逐月临时解压 ZIP。解压副本无需提交。

## 市场定义

主分析按出发机场、到达机场和月份划分市场，以各营销航司品牌上月计划班次份额的平方和衡量集中度。HHI 越大，集中度越高。到达延误分析使用 HasArrival 为真的航班，主结果为 ArrDel15。事前模型不使用实际出发时间、出发延误或延误原因。

[口径比较表](output/tables/hhi_comparison.csv) 使用 2024 年 1–9 月班次构造 2–10 月的滞后指标，保留有方向 HHI 可用的航线月份。合并往返班次后按品牌重新计算份额。表中 gap 为两种 HHI 的绝对差，分别按航线月份和航班数计算差值小于 0.01 的占比。此表只检验指标变化，尚未比较模型结果。11–12 月留作测试。

航司经营模式见 [品牌对照表](data/carrier_types_2024.csv) 和 [分类依据](data/clean/清洗说明.md)。如已有旧版清洗表，执行 `python code/carrier_types.py` 即可更新。

## Logistic Regression

- [中文短稿与四张回归结果表（PDF）](output/logit_report/Logit_results.pdf) · [可编辑 Word](output/logit_report/Logit_results.docx) · [主要系数及置信区间](output/logit_report/Logit_estimates.csv)
- [五张汇报插图（PNG 和 SVG）](output/logit_report/figures) · [报告和插图压缩包](output/Logit_materials.zip)
- [模型 1–3 与时间验证](output/logit_m23_notes.md) · [模型 4](output/logit_m4_notes.md) · [航司类型交互项](output/logit_m5_notes.md) · [稳健性检验](output/robustness_notes.md)

在仓库根目录安装 requirements.txt 中的依赖后，按下列顺序运行。回归和五折时间验证使用 2024 年 1–10 月的清洗表，11–12 月留作测试。稳健性分析使用的 [2023 年 12 月班次汇总](data/bts_2023_12_brand_counts.csv) 已随仓库提供。

```sh
python code/03_logit_m1.py
python code/04_logit_m23.py
python code/05_logit_m4.py
python code/06_logit_m5.py
python code/07_plot_m5.py
python code/08_logit_lcc.py
python code/09_robustness.py
python code/10_logit_report.py
python code/11_logit_figures.py
```

回归结果在 [output/tables](output/tables) 中，文件名以 logit_ 开头。脚本 10 和 11 生成 Word、CSV、SVG 和 HTML。PDF 和 PNG 为另行导出的展示版本。
