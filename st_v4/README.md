# ST V4 五日收益率实验

从项目根目录运行。依赖已有的 src、st_v2、st_v3、tools/score_st_v3.py 和 US-Market V1 完整面板。保留旧实验目录。

```bash
bash st_v4/run.sh
tail -f st_v4.log
```

默认恢复 56 维输入，28 个特征和 28 个掩码。新目录与原 46 维及历史 56 维结果隔离。

## 六个预测周期

```bash
bash st_v4/horizons.sh
tail -f st_v4_horizons.log
```

默认独立训练 5、10、15、20、25、30 日 Full，固定 60 日历史，每个周期按自身验证 MAE 选检查点，全部选好后再评估 TEST。比较 Zero 与训练集中位数。累计收益来自同一连续段的期货指数比值，逐日复利交叉校验，禁止跨分区。每个周期采用自身有效样本，日期和标签数可能不同。以训练集各周期均有有效标签的商品交集为准，US-Market V1 为 31 个；乙醇在 25 和 30 日无有效训练标签，保留其输入及输出占位，所有周期均屏蔽其监督与评估。常规 run.sh 仍为 32 个目标。不同周期不要单按原始 MAE 排名。

结果在 runs/st_v4/us_v1_f56_horizons_n1/，含 VAL.md、TEST.md、逐种子 CSV 和 h05 至 h30 子目录。相对降幅为 (基准 MAE − Full MAE) / 基准 MAE。仅验证可用 python -m st_v4 --horizons。

默认 nohup、GPU 1、seed 42、微批 2、窗口 60、阈值 0.70。训练完成所有模型并冻结验证选择后才评估 TEST。同命令可以恢复最近完整 epoch。修改参数需换 tag。下列命令分别用于多种子实验和仅在验证集研究阈值。

```bash
CUDA_VISIBLE_DEVICES=0 ST_V4_LOG=v4_n5.log bash st_v4/run.sh --seed-count 5
nohup python -u -m st_v4 --tag p80 --top-p .80 > p80.log 2>&1 </dev/null &
```

默认报告在 runs/st_v4/us_v1_f56_suite_n1/ 的 VAL.md、TEST.md 和相应 CSV。子目录 seed42/full/test_predictions.csv.gz 每行含预测起点、商品、预测、标签、入选数 k 和四个归一化权重。仅导出有效标签。test_daily.csv 含每日相关系数。test_complete.json 标志整套完成。

## 模型与对照

宏观、微观、空间、交互四头各输出一个商品的标准化五日预测。路由输入共 330 维，含四路表示、商品身份、三状态概率、当日标准化 20 日波动率、四头预测及其标准差和极差。预测及分歧在路由输入处停止梯度。训练和评估均按概率降序累计到至少 p，平局按专家原顺序，保留的概率重新归一化。所有专家均需先计算，稀疏性只作用于融合。p=0.70 时最多入选 3 个，p=1 保留全部可用专家。概率未做置信度校准。

默认损失为商品等权 MAE，加 0.2 倍专家平均 MAE、0.1 倍路由 KL、0.05 倍逐日 1−IC 和原市场状态 KL。路由目标对各专家绝对误差除以该商品训练标准差和温度 0.25 后取负 softmax，停止梯度。路由 KL 使用截断前分布并乘对应训练标准差，IC 项乘平均训练标准差，至少 3 个有效商品且真实收益有变化才参与。超参数未经搜索。仅用 VAL5 MAE 选检查点。V3_only5 与深度基线保留既有输出结构，仅五日预测参与预测误差。Ridge 沿用训练集逐周期独立闭式解。对比 dense 可单独检验稀疏化，no_ic、no_route_loss、no_expert_loss 检验损失贡献。原有 TEST 已被查看，结果用于探索。

MAE 按商品等权，RMSE、DA 合并有效样本，DA 将零作为独立方向。IC 和 Rank IC 按日期计算，IR 未年化。多种子报告均值与样本标准差，降幅为每种子 (对照 MAE − Full MAE) / 对照 MAE × 100% 后汇总。

模拟测试命令为 `PYTHONPATH=src python3 -m unittest st_v4.test_v4`。
