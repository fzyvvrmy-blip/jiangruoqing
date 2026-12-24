# 上月 HHI 能否改善到达延误预测？

从仓库根目录运行。压缩包不含数据，需使用仓库 data/clean 下的 flights_2024_01.parquet 至 flights_2024_10.parquet。仅使用这十个文件。环境为 Python 3.13，scikit-learn 1.9.1。无需先运行历史 Logit 脚本。

~~~sh
python -m pip install -r requirements.txt
python code/18_m4q_cv.py
python code/19_tree_cv.py rf
python code/19_tree_cv.py gbdt
python code/19_tree_cv.py rf --repeat
python code/19_tree_cv.py gbdt --repeat
python code/20_ml_summary.py
~~~

## 课堂方法与项目调整

- Week 3 第 54–55 页。对有效到达且有上月 HHI 的航班预测 ArrDel15，AUC 衡量排序，Log Loss 衡量概率预测。M4Q 使用 sklearn 无惩罚 LogisticRegression、航程及其平方和原控制变量。训练样本中每组类别去掉一列作为基准。对于新月份或其他新类别，沿用团队方法，在对数胜算上加该组系数的训练频率加权均值。
- Week 4 第 32、42–43 页。ml_common.py 按月扩展训练窗口。机场与品牌的 ASCII 字节仅转换成固定标识，随后作为类别使用。独热编码器只在各折实际训练行上 fit。树模型新类别对应的一组列均为零。使用上月市场信息，假设预测时已能获取。筛选有效到达是定义研究样本，未将实际到达情况作为预测特征。
- Week 6 Notebook W6-C07 和课件第 52–54 页。使用 RandomForestClassifier 和 GradientBoostingClassifier，按月验证代替随机分折。用 1–3 月预测 4 月、1–4 月预测 5 月，按不含 HHI 的平均 AUC 选参数。随机森林比较深度 12、20，梯度提升用 staged_predict_proba 比较 25、50、75、100、125 轮。其余参数固定。加 HHI 后沿用所选设置，衡量固定设置下的增量价值。
- 6–10 月逐月评估，不在这五个月重选参数。M4Q 使用全训练折，两种树为控制计算量，从相同训练池无放回抽取相同的 120,000 行。RF 在子样本内另做 bootstrap。验证始终覆盖整月。train_n 是可用训练池大小，fit_n 是实际送入模型的行数。跨模型排名同时受样本量和编码影响。
- 主分析随机种子为 42。--repeat 将树模型和训练抽样的种子同时改为 2024，复用已选参数。两次运行只能检验部分随机波动，不能作为统计显著性检验。开发期结果不能用于因果推断。
- 代码参考课堂方法并借助 OpenAI Codex 编写和核查。项目自行采用时间窗口、上月市场指标及配对比较。数据来自团队清洗的 BTS Marketing Carrier On-Time Performance。

## 结果文件

report.html 可离线打开。summary.csv 是五个月等权均值，monthly.csv 为逐月明细。delta 表示加入 HHI 后减去加入前，AUC 正值和 Log Loss 负值表示改善。*_tuning.csv 为逐月选参结果，*_repeat.csv 和 *_seed_check.csv 为第二种子逐月结果及两种子均值。图表与报告由 20_ml_summary.py 生成，其中中文解读对应本次运行，改变设置后请重新核对。
