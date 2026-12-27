# 美国国内航班延误风险分析与预测

用起飞前可获得的信息估计航班到达延误至少 15 分钟的概率。数据来自美国 BTS，2024 年 1–10 月用于开发，11–12 月用于事后复评。

## 当前结果

- [精简版 M1–M4 回归表](output/logit_reduced/README.md) · [逐月时间验证](output/logit_reduced/cv.csv)
- [异质性、稳健性与预测复评](output/reduced_checks/README.md) · [两类航司曲线](output/reduced_checks/curves.svg) · [系数及置信区间](output/reduced_checks/estimates.csv)
- [Logit 复评](output/reduced_checks/logit_test.csv) · [随机森林和梯度提升树](output/reduced_checks/trees_test.csv) · [HHI 增量](output/reduced_checks/hhi_test.csv) · [风险十分组](output/reduced_checks/risk.csv)

四个模型依次加入航班、机场、营销航司和航线市场信息。最终版保留机场分时流量、航司和航线上月延误率，移除两端机场历史延误率和航司市场份额。output/logit_layers 仅供复用 M1 和对照。旧版模型材料可从 [559cc46](https://github.com/fzyvvrmy-blip/jiangruoqing/tree/559cc46) 查阅。

|模型|五折平均 AUC|11–12 月复评 AUC|复评 Log Loss|
|---|---:|---:|---:|
|M1|0.64301|0.59399|0.46599|
|M2|0.65143|0.60786|0.46414|
|M3|0.65560|0.61237|0.46143|
|M4|0.65874|0.61702|0.45913|

各月等权。11–12 月已用于早期模型评估，不能视为全新的独立测试。历史特征按月更新，假定上月运营记录已可用。仅有一个预测年度，训练期间未出现 11、12 月，Logit 对新月份使用训练期加权平均效应，树模型将月份虚拟变量置零。两种树沿用早期选定的参数和 12 万行抽样，未用新特征重跑五折树模型验证或特征重要性。

## 复现当前分析

已提交清洗表和逐航班预测文件。重新拟合还需从 [下载清单](data/manifest.csv) 首行获取 2023 年 12 月 BTS 压缩包，解压其中的 CSV 至 data/csv/bts_marketing_2023_12.csv。原始压缩包和展开文件均不入库。中间矩阵写入项目同级目录 tmp 下的 layers 和 recheck。

~~~sh
python -m pip install -r requirements.txt
python code/26_layers_data.py
python code/27_layers_logit.py
python code/27_layers_logit.py cv
python code/28_layers_table.py
python code/29_logit_reduced.py
python code/30_reduced_table.py
python code/31_recheck_data.py
python code/32_reduced_checks.py
python code/33_reduced_route.py
python code/34_reduced_test.py
python code/34_reduced_test.py trees
python code/35_reduced_summary.py
~~~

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

[口径比较表](output/tables/hhi_comparison.csv) 使用 2024 年 1–9 月班次构造 2–10 月的滞后指标，保留有方向 HHI 可用的航线月份。合并往返班次后按品牌重新计算份额。表中 gap 为两种 HHI 的绝对差，分别按航线月份和航班数计算差值小于 0.01 的占比。新版模型检验与 11–12 月复评见上方报告。

航司经营模式见 [品牌对照表](data/carrier_types_2024.csv) 和 [分类依据](data/clean/清洗说明.md)。如已有旧版清洗表，执行 `python code/carrier_types.py` 即可更新。
