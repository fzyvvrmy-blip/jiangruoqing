# jiangruoqing
人工智能建模与推断大作业

## 航空市场竞争与航班准点率

研究问题是航线市场集中度与到达延误风险有何关联，以及在已知航班计划和机场等信息后，市场结构能提供多少额外预测信息。结果按相关性解释。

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
