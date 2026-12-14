# PortBench 与 pysystemtrade 跨市场数据

本目录保存两个上游快照的原始下载文件。文件清单记录每个文件的来源、字节数和校验值。`DOWNLOAD_COVERAGE.json` 记录源表覆盖范围，后续对齐时以各资产的有效观测为准。

已校验 302 个文件。PortBench 发布的股票和债券宽表均覆盖 2015-01-02 至 2025-12-31，含 126 个股票类标的、15 个债券 ETF 和 22 条 FRED 债券相关序列。pysystemtrade 有 74 个候选代码含可识别主合约的报价，其中农产品 36、金属 18、能源 20，最后一笔有效报价日期为 2024-03-28。各代码的起止日期见覆盖文件。

| 数据 | 本地目录 | 实验用途 |
|---|---|---|
| PortBench 股票及股票 ETF | `raw/portbench/processed/`、`raw/portbench/raw_data/yahoo/equities/`、`raw/portbench/raw_data/kaggle/equities/` | 股票市场输入 |
| PortBench 债券 ETF、国债收益率和信用利差等序列 | `raw/portbench/processed/`、`raw/portbench/raw_data/yahoo/bonds/`、`raw/portbench/raw_data/fred/bonds/` | 债券市场输入 |
| pysystemtrade 商品期货候选序列 | `raw/pysystemtrade/data/futures/` | 同一品种在预测时点及以前的行情用于输入，未来收益率用于标签 |

- PortBench 快照包含发布方处理后的股票和债券宽表、Yahoo 原始行情、FRED 债券序列及 Nasdaq-100 历史行情源文件。处理后宽表中的短缺口由发布方前向填充。后续构建输入时，须按原始数据和各市场可得时间核对有效观测。[PortBench 源版本](https://huggingface.co/datasets/AgenticFinLab/PortBench-RawData/tree/f0aac06fa74e98834a81b20cd7e0da8961d4d9c6)
- pysystemtrade 快照保存源分类为 `Ags`、`Metals`、`OilGas` 的商品候选序列，并按名称和描述排除加密货币。文件保留商品合约编号、原始时间戳、多个合约报价、已发布的连续价格及换月日历。候选序列包括同一商品的迷你、微型和季节性版本，原始代码数与最终商品数会有差异。[pysystemtrade 源版本](https://github.com/pst-group/pysystemtrade/tree/bbf5cf823e16be1cca27493a94099eb8cf33f6e7/data/futures)

## ST 研究面板

`processed/v1/` 是可由 `MarketPanel` 读取的训练面板，包括 105 个股票类节点、26 个债券节点和 43 个商品期货节点。债券节点为 15 个 ETF 和 11 条美国名义及实际国债收益率。全部 43 个入选期货节点都同时参与输入和预测，标签期限为 1、5、10、20 个参考交易日。

| 划分 | 交易日期 | 有标签预测起点 | 有效 5 日标签 |
|---|---|---:|---:|
| TRAIN | 2015-04-01 至 2020-12-31 | 1,449 | 58,569 |
| VAL | 2021-01-04 至 2022-12-30 | 502 | 20,289 |
| TEST | 2023-01-03 至 2024-03-28 | 310 | 12,766 |

- 以 QQQ、IWM、VTI 完全一致的实际报价日期作为美股参考日历，并用 2015 年一季度作为预热。股票、债券 ETF 和期货缺报均保留掩码。国债收益率只使用早于参考日的观测，最多沿用 5 个自然日。决策截点定义为参考日次日纽约时间 08:00。
- 期货以每个归档日最后一条有效报价为观察基准。换月时用同一时刻的新旧合约报价复合旧合约和新合约两段收益。缺少换月配对报价或参考日端点时，该收益链中断。收益是本币价格收益，并以完整链生成窗口特征和标签。归档价格和换月证据见 `futures_marks/`、`futures_daily_return.npy` 和 `roll_events.json`。
- 复用 TriWeave 的 26 个特征槽位。无法从源数据构造的通道通过掩码处理。标准化仅使用 TRAIN 的有效特征。标签终点和起点在同一划分，且每个有效标签均由完整的日收益链独立复算核对。
- 期货节点筛选使用事先列出的同品种规格与基准重复规则，以及 TRAIN、VAL 的有效标签数。股票节点使用 PortBench 可回溯的原始价格源和 TRAIN 支持数。纳入理由和排除原因见 `asset_manifest.json` 和 `coverage.json`。TEST 用于标签覆盖核对和最终评估。
- PortBench 股票候选池来自当前发布的回顾性样本，对应用于市场表现外推时须考虑成分股存活偏差。FRED 文件为固定快照，缺少首次发布版本记录。期货跨地区合约以归档日期对齐，具体的逐合约发布日期仍以来源记录为准。
- MSGNet 接收 43 个期货节点和 4 个股票及债券摘要节点。本面板的 47 个节点使用适配后的 48 维潜在表示，按 8 个注意力头的整数倍补足宽度。其训练配置沿用项目原有的 MSGNet 配置。[MSGNet 原始实现](https://github.com/YoZhibo/MSGNet/blob/main/models/MSGNet.py)

服务器可以直接下载并处理。在项目根目录用训练环境执行以下命令。需要 NumPy、pandas 和 PyTorch。

```bash
nohup python -u tools/fetch_prepare_portbench.py >> portbench_prepare.log 2>&1 </dev/null &
```

该入口按两份下载清单锁定版本和 SHA-256。已校验的文件会在重跑时复用。PortBench 主站下载失败时会尝试镜像，pysystemtrade 的 Raw 下载失败时会按文件哈希请求 GitHub 官方 Blob API。每轮结束后会自动重试失败项，所有下载统一校验。源文件全部齐备后自动生成 `processed/v1` 并运行面板审计。用 `tail -f portbench_prepare.log` 查看进度。若进程中断，可重跑同一命令。

如果源文件已经齐备，也可以指定一个新的输出目录来重建独立副本。

pysystemtrade 发布的 `adjusted_prices_csv/` 是对照归档。训练使用 `multiple_prices_csv/` 的带合约编号报价重建收益链，因此仅缺少前者时，可以直接运行 `python tools/prepare_portbench_pysystemtrade.py` 生成默认面板。构建器仍校验训练所需文件，并在 `AUDIT.json` 的 `missing_reference_files` 记录缺少的归档。

```bash
python tools/prepare_portbench_pysystemtrade.py --output datasets/portbench_pysystemtrade/processed/rebuild_v1
```

使用现有训练入口检查面板。加上 `--execute` 即可开始一次正式训练。

```bash
python run.py train --data-dir datasets/portbench_pysystemtrade/processed/v1 --output runs/portbench_pst_st_v1
```

运行完整测试集对比时，在项目根目录执行下面一条。默认使用 seed 42，包含 ST Full、12 个消融和 8 个 baseline。需要多种子时添加 `--seed-count 5` 等参数。

```bash
CUDA_VISIBLE_DEVICES=1 nohup python -u tools/run_portbench_suite.py >> portbench_suite.log 2>&1 </dev/null &
```

用 `tail -f portbench_suite.log` 查看进度和最终对比表。每组先按 VAL 5 日商品 Macro MAE 选检查点，全部冻结后评估 TEST，并报告 1、5、10、20 日商品 Macro MAE 和 ST 相对各对照的 5 日误差降幅。新面板的 ST 使用 batch size 4，baseline 沿用各自训练配置。已有的 seed 42 ST Full 在通过协议和检查点校验后可以复用。中断后重跑同一命令即可续跑，默认结果目录为 `runs/portbench_pst_suite/seed42/`。
