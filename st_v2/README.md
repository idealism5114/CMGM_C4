# ST V2

在项目根目录运行。只新增这个包，依赖仓库原有的面板读取、指标、图网络和优化器模块。它与原来的 `c4v2/full` 是两个独立模型。需要 Python 3.9+、PyTorch、NumPy 和 pandas，运行平台为 Linux 或 macOS。

默认读取 `datasets/portbench_pysystemtrade/processed/v1` 和同一数据根目录下的 `PYSYSTEMTRADE_DOWNLOAD.json`、`raw/pysystemtrade/data/futures/multiple_prices_csv`。保留逐合约源文件和 processed/v1/futures_marks。无需重建面板。仅适配这一版 PortBench，不将国内数据自动套入。

## 启动

```bash
python -m st_v2 --check
CUDA_VISIBLE_DEVICES=1 nohup python -u -m st_v2 --suite --test >> st_v2.log 2>&1 </dev/null &
tail -f st_v2.log
```

第一行仅检查，可单独执行。第二行是全套实验，默认单个 seed 42。追加 `--seed-count 5` 可跑 42 至 46，请放在日志重定向前面。不带 `--suite` 只跑 Full、Zero、Median、Ridge。不带 `--test` 仅训练和验证，之后在完全相同的命令中增加 `--test` 可复用结果。固定使用指定卡，无自动排队。中断后重跑同一命令，从最近完整 epoch 恢复。相同目录使用排他锁。改变代码或配置时使用新的 `--tag exp2` 另存。使用 `--batch 2` 可减小显存占用，也会改变 V2 的优化批大小。

默认完整套件结果在 `runs/st_v2/main_suite_w60_n1/`。按 split 查看 VAL.md、TEST.md 以及 val_complete.json、test_complete.json。每个模型文件夹保存指标及各商品误差，神经网络保存 best.pt、latest.pt。主模型指标文件的 routing 给出专家权重均值、时间标准差和商品间标准差，按 1、5、10、20 日排列。所有检查点依据验证集 MAE5 选择，全部完成后才评估测试集。Deep 模型用 TRAIN 按周期和品种计算的标准差还原成小数收益率。每个商品分别计算有效标签的 MAE，再对商品平均。表中百分比为每个种子的 (对照 MAE5 − Full MAE5) / 对照 MAE5 × 100%，多种子汇总均值和样本标准差。

## 模型与数据

- 60 个交易日，105 个股票类节点、26 个债券类节点、43 个期货节点。每个节点有 26 个原特征槽位、2 个期限结构槽位和 28 个有效性通道。期货参与输入。输出为 [批次, 4, 43]，沿用原有换月处理和切分边界。
- 逐合约文件通过 SHA-256 校验，按原面板当日选中时间匹配 PRICE 和合约编号。优先使用同时间更远月份的 FORWARD，否则尝试月份不同的 CARRY，按实际月份排序。近远价差取 1 − 远价/近价，年化对数价差取 12 × log(近价/远价) / 月份间隔。月份仅为交割月近似，不等同实际剩余到期日。缺失、非正价格和同月份无效。汇总 TRAIN 有效报价标准化，截断到 ±6。不同日期使用的合约组合可能不同。逐品种覆盖数见 protocol.json。没有推造持仓量或成交量。
- 空间专家使用分市场输入层、节点时间注意力和商品查询，对全部有效节点计算可学习静态图与样本动态图的加权和。保留自身残差输入和商品身份。两个共享参数的 GRU 分别编码各商品最近 10 日和完整窗口，各自跨商品共享参数。无行情的时间步以零向量输入，递推仍推进。三专家分别产生四个周期的候选值。路由基于商品身份、专家表示和周期嵌入选择权重。
- Full 的 MAE 权重为 0.15、0.55、0.15、0.15。按 TRAIN 各商品各周期标签数倒数加权。V2 默认 Adam、学习率 0.001、batch 4、最多 80 轮、早停 10 轮。可通过 --epochs 限制轮数。

## 对照与消融

- futures_only、with_stock、with_bond 分别仅保留商品、商品加股票、商品加债券。pooled 将专家表示跨商品平均后仍保留商品 ID。global_route 共享同日同周期路由，uniform 三专家等权，no_moe 改为平均隐表示加线性头。
- no_spatial、no_temporal、no_short、no_long 屏蔽相应专家及其路由输入。static_graph、dynamic_graph 仅保留一种图。no_curve 同时移除期限结构值和掩码。window20、window40 改变历史长度。only5 仅训练和报告 5 日。equal_loss 四周期等权，scaled_loss 在训练标准差单位下优化。
- Zero 恒零，Median 为 TRAIN 分品种分周期中位数。Ridge 使用全部资产当日特征和该商品历史一日收益率，带截距，惩罚 10。三者均为确定性对照。
- 11 个神经网络对照接收同一完整输入，模型内部利用方式不同。原有八个读取 configs/baselines 中各自的优化设置，通过梯度累积限制显存。MSGNet 和 CrossGNN 在完整输入窗口做频谱分析与多尺度运算。GraphWaveNet 的时间感受野为 66 步，MTGNN 在 60 日窗口使用 5 个扩张卷积块，时间感受野为 63 步。窗口起点以前采用左侧零填充。DLinear 和 PatchTST 按资产独立计算，不能利用跨市场关系。以上结果不能视作官方实现逐项复现。

合成数据回归测试可用 `PYTHONPATH=src python -m unittest st_v2.test_pipeline`。真实训练表现以独立运行输出为准。

### 固定训练配置

以下采用上游命令行默认值，保留项目统一的多周期损失、验证指标和输入格式。没有对本数据调参。有效 batch 通过分批累计梯度实现，最后一批按实际数量计算。

| 模型与论文 | 默认参数来源 | Adam 学习率 | 有效 batch | 最大轮数 | 早停耐心 | 调度 |
|---|---|---:|---:|---:|---:|---|
| [DLinear](https://arxiv.org/abs/2205.13504) | [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear/blob/main/run_longExp.py) | 0.0001 | 32 | 10 | 3 | type1 |
| [PatchTST](https://arxiv.org/abs/2211.14730) | [监督训练入口](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/run_longExp.py) | 0.0001 | 128 | 100 | 100 | [type3](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/utils/tools.py) |
| [iTransformer](https://arxiv.org/abs/2310.06625) | [训练入口](https://github.com/thuml/iTransformer/blob/main/run.py) | 0.0001 | 32 | 10 | 3 | type1 |

已有旧 V2 结果时请加 --tag fair60 使用新目录。旧协议检查点与新的图结构和优化设置不兼容。
