# 美国市场日频数据预处理

输入为 `raw/public_v1/` 的冻结下载文件。输出为 `processed/v2/` 下的 Parquet、换月日志和覆盖统计。股票、债券和期货使用同一套 NYSE 参考交易日，由 `exchange-calendars==4.5.6` 的 XNYS 日历生成，并补入 2025-01-09 临时休市。日历版本和日期哈希写入 `calendar_manifest.json`。[NYSE 临时休市公告](https://ir.theice.com/press/news-details/2024/The-New-York-Stock-Exchange-Will-Close-Markets-on-January-9-to-Honor-the-Passing-of-Former-President-Jimmy-Carter-on-National-Day-of-Mourning/default.aspx)

从项目根目录复现。已有输出时，使用 `--output` 指定另一个目录。

```bash
python3 -m pip install 'exchange-calendars==4.5.6' numpy pandas duckdb xlrd
python3 tools/prepare_us_market.py
```

| 文件 | 内容 |
|---|---|
| `calendar.parquet` | 美国股票日期及共有交易日索引 |
| `equities.parquet` | 全部 FINSABER 股票。使用复权收盘价计算 1、5、10、20 日价格收益、5/20 日波动率和距移动平均线的偏离；用合法的日内 OHLC 计算振幅和开收盘变化 |
| `sp500_members_aligned.parquet` | 按当日历史标普 500 成分匹配股票特征，保留缺行情的成员行与 `price_observed` |
| `corporate_bonds.parquet` | 逐 CUSIP 的含应计利息报价，以及价格收益、波动率、久期、到期收益率和成交特征。价格收益以净价加应计利息的报价变化计算，付息现金流需要另行核算 |
| `corporate_bond_buckets_aligned.parquet` | 六个剩余期限组合的等权报价收益和有效单券数。只用本次公开版面板可验证的字段 |
| `treasury_rates_reference.parquet` | 国库券、名义国债和 TIPS 的 55 个期限序列。包含收益率水平、基点变化及名义/TIPS 零息估值价格和同类价格特征。美联储曲线使用当前发布版本，属于研究参考序列 |
| `futures_eia_aligned.parquet` | WTI、天然气、RBOB 汽油、取暖油的近月结算价、同合约日收益、多周期收益、波动率及月间价差 |
| `futures_eia_targets.parquet` | 四种能源期货的未来 1/5/10/20 个股票交易日收益，含 `origin_date`、`target_date` 及 `label_valid` |
| `futures_eia_rolls.csv` | 每次换月的旧持仓月份、新持仓月份、用于计算收益的同合约结算价及新合约结算价 |
| `futures_exploratory_intraday.parquet` | 18 个公开近月代码的日内振幅、开收盘变化和成交量。仅在 OHLC 关系合理时保留当日价格特征；来源缺逐日真实合约代码 |
| `futures_archived_contracts.parquet` | 育肥牛、猪期货、燕麦早期档案。按单一合约计算收益，保持与现代样本分开 |
| `coverage.json` | 文件行数、日期及目标有效数 |

## 清洗与缺失值

股价和公司债报价的空值、非正价格以及冲突的重复记录都保持无效。股票按历史成分的生效日期匹配。公司债观察日保留在 `observed_date`，用于对齐的日期是下一股票交易日。同一只券有多次观察映射到同一交易日时，选用最新观察。逐券收益只使用恰好相隔相应交易日数的两个有效报价；滚动波动率要求完整的每日收益。公司债组合提供每日参与统计的价格和收益数量。

股票、公司债和期货的价格缺口用 null 表示。国债参考表只对利率水平最多前向保留两个交易日，并标记 `yield_forward_filled`。`processed/v2/` 保留原始尺度。

## ST 的 TriWeave 26 通道特征

从项目根目录运行。脚本读取 `processed/v2/`、已有公开快照和 `processed/futures_all_v2/`，将数组和清单写入 `processed/triweave_v2/`。调整切分后重跑时，使用 `--output` 指定新目录。

```bash
python3 tools/build_us_triweave_features.py
```

26 个通道沿用国内 ST 的顺序、收益和滚动窗口公式。同一经济类型、同一通道共用一组训练期均值和总体标准差，共 55 组。国内冻结的特征字典与这里生成的 `feature_registry.json` 的 SHA-256 一致，字典中的中国来源名称和币种是原版定义。美国的具体来源见 `asset_manifest.json` 和下表。 [TriWeave 源代码](https://github.com/idealism5114/TriWeave/blob/d8d3144eeb4899cb1e8880922ec9f08b4ff36948/src/triweave/after_close.py#L240)

| 输入 | 美国数据的映射 |
|---|---|
| 标普 500 | 按当日历史成分取样，以股票代码和 CIK 区分身份，使用通过价格和 OHLC 质量检查的复权收盘价。历史成分身份固定成列，缺行情时当天掩码为无效。股份成交量可计算变化率，缺成交金额和换手率。 |
| 国债利率 | 六条美国财政部国库券利率，按下一参考交易日可用处理，最多沿用 5 个自然日，遇到最新原始记录无效则留空。美联储名义零息与 TIPS 曲线通常按周发布且会修订，留在国债参考表中。期限利差及 AAA 信用利差通道留空。 |
| 公司债 | 六个期限组合的等权报价收益连成指数，缺少连续收益时重新起算。报价的可用日沿用预处理的下一参考交易日，观测年龄按组合内最早的有效报价日计算，最长保留 5 个自然日。指数反映报价变化，现金票息未计入。 |
| 商品期货 | 24 个品种有固定输入和目标位置。期货收益、均线偏离和滚动波动使用同合约日收益连成的指数。单独检查指数的有效性，均线在连续的局部窗口内计算。公开近月 OHLC 只进入当日振幅 `(high-low)/close` 和报价可用性。无同合约成交量或持仓量序列时，相应变化率留空。 |

ST 的资产轴依次是股票、债券、商品期货。国债利率 `BOND_YIELD` 和公司债期限组合 `BOND_WEALTH_INDEX` 在图上同属 `bond` 市场，计算特征和拟合标准化时各用本经济类型的规则。每个资产的图分组写入 `asset_manifest.json` 的 `market`，分组尺寸写入 `coverage.json` 的 `st_shape`。生成时校验三组连续排列，商品节点顺序与目标清单一致。

默认沿用预处理版本的日期划分，2005-10-03 至 2017-12-31 为训练期，2018–2020 年为验证期，2021 年起为测试期。全品种到齐后，按真实覆盖用 `--train-start`、`--train-end` 和 `--val-end` 指定正式切分。归一化参数仅用训练期的有效特征拟合。默认每组至少 30 个有效训练观测，标准差低于 `1e-8` 时只中心化，单位缩放因子取 1。预测起点和标签终点必须处在同一划分，标签保留小数收益率。

| 文件 | 内容 |
|---|---|
| `features.npy`、`feature_valid_mask.npy` | `[交易日, 输入资产, 26]`，无效格值为 0，读取时使用掩码 |
| `input_valid_mask.npy`、`feature_applicable_mask.npy` | 当日资产报价是否可用、通道是否适用于该资产 |
| `labels.npy`、`label_valid_mask.npy` | `[交易日, 24 个期货, 4 个周期]`，周期为 1、5、10、20 个交易日 |
| `reference_dates.npy`、`split.npy` | 日期和切分，行号与输入、标签相同 |
| `asset_manifest.json`、`target_manifest.json`、`scaler_params.json`、`coverage.json` | 资产和目标轴顺序、训练期标准化参数，以及各划分的有效标签数 |

正式导出要求逐合约结算覆盖全部 24 品种，且每个品种在训练、验证、测试各划分的四个预测周期都有有效标签。EIA 输出用于来源核对。如需单独生成待接入的输入面板，运行 `python3 tools/build_us_triweave_features.py --features-only`，写入 `processed/triweave_v2_inputs/`。

## 期货换月口径

EIA 按近到远发布结算价。根据 EIA 的到期规则在已观测的 EIA 交易日上推导合约月份。头寸以每日结算后持有第二近月为约定。平日的收益用两个交易日的第二近月结算价；交易日跨过近月到期时，**上一交易日的第二近月在今天变成第一近月**，先用旧持仓在两天的同一合约价格算收益，然后切换到新的第二近月。由此避免把新旧合约价格差计为收益。当前数据的月份是规则推导结果，若补到逐合约交易所结算文件，可按实际合约代码复核。

NYSE 休市而 EIA 有结算的日收益归入下一股票交易日。收益区间两端都要求有正的结算价，区间内部也要求有可用收益。标签从预测日之后开始复利计算。公开近月行情因缺少合约标识，只计算日内特征。其日频收盘序列先保留作核对。

[EIA 石油期货口径](https://www.eia.gov/dnav/pet/TblDefs/pet_pri_fut_tbldef2.asp) · [EIA 天然气期货口径](https://www.eia.gov/dnav/ng/tbldefs/ng_pri_fut_tbldef2.asp) · [美联储国债曲线与修订说明](https://www.federalreserve.gov/data/yield-curve-models.htm)

## 全品种期货预测目标

美国实验以原计划的 23 个商品和后来加入的 Brent 为目标，共 24 个。现有 EIA 标签用于核对四个能源品种。全品种标签按同一套逐合约结算价和换月规则构造。

| 市场 | 目标代码 |
|---|---|
| NYMEX | `CL NG RB HO BZ PL PA` |
| COMEX | `GC SI HG` |
| CBOT | `ZC ZW KE ZS ZM ZL ZO` |
| CME | `LE GF HE` |
| ICE Futures U.S. | `SB KC CC CT` |

代码按现代产品归类。采购历史文件时，`KE` 在清算或早期记录中可能用 `KW`，需连同交易所迁移历史核验。`BZ` 指 NYMEX 的 Brent Last Day Financial。[CME 谷物代码](https://www.cmegroup.com/tools-information/lookups/advisories/ser/SER-7347.html) · [CME Brent 合约](https://www.cmegroup.com/tools-information/lookups/advisories/ser/SER-6887.html)

逐合约数据统一导出为 `raw/public_v1/futures/contract_settlements.csv`。一行对应一个标准单月合约在一个交易日的正式结算价。日期使用交易所交易日，格式为 `YYYY-MM-DD`。

| 列 | 含义 |
|---|---|
| `date` | 交易所交易日 |
| `symbol` | 表中品种代码 |
| `contract` | 带交割月份和年份的单月合约唯一代码 |
| `settlement` | 原始结算价，缺失留空 |
| `last_trade_date` | 该合约最后交易日，用于对同品种合约排序 |
| `exit_by` | 该合约的退出截止日，用首个交割通知日与最后交易日中较早者。仅有最后交易日的现金交割合约使用最后交易日 |

导出完整的单月结算价，便于同时核对换月日的新旧两个合约。每天结算后持有第二个尚未到退出日的合约。日收益用上次选择的合约在两天的同合约结算价计算。结算价缺失或非正、持仓已经到退出日时保留缺失。脚本对全部 24 个品种分别输出 1、5、10、20 日标签与有效性，并报告全部品种同时有标签的预测起点数。

```bash
python3 tools/build_us_futures_targets.py && python3 tools/build_us_triweave_features.py
```

可以运行 `python3 tools/build_us_futures_targets.py --status` 查看现有文件的覆盖统计。完整逐合约输入就绪后，换月及标签输出到 `processed/futures_all_v2/`，其中记录结算文件和参考交易日历的 SHA-256。供应商导出的结算字段应为交易所日结算价，并保留原始文件供核查。[CME DataMine](https://www.cmegroup.com/datamine.html) · [ICE 历史结算数据订阅](https://www.ice.com/report-center/data-subscription)

## 参数化训练

正式数据生成后，从项目根目录传入完整的带标签目录。第一条命令只检查 TRAIN/VAL 标签、节点与维度。第二条命令启动 ST。默认种子是 42，美国 ST 默认批大小是 4，可用 `--batch-size`、`--lr`、`--weight-decay` 和 `--max-epochs` 覆盖训练参数。

```bash
python3 run.py train --data-dir datasets/us_market/processed/triweave_v2 --output runs/us_st_seed42
python3 run.py train --data-dir datasets/us_market/processed/triweave_v2 --output runs/us_st_seed42 --device cuda:0 --execute
```

同一命令加 `--resume` 可接着已有检查点运行。训练使用数据清单中的市场维度，从时间轴构造以当日结尾的 20 日窗口。TRAIN 和 VAL 使用各自有效的标签。某批次整个预测周期缺标签时，该周期跳过损失计算，其他有效标签继续参与。C4 消融和单模型 baseline 可通过 `--model` 选择。新数据按相同种子重新初始化，baseline 沿用各自的训练配置和掩码感知输入适配器。

训练目录保存 `train_val_metrics.json` 和最佳检查点。评估从检查点读取数据指纹与模型维度。如果数据已移动，可传 `--data-dir` 指定新位置。测试评估在模型冻结后单独启动。

```bash
python3 run.py evaluate --run-dir runs/us_st_seed42 --split test --allow-test --device cuda:0 --output runs/us_st_seed42_test
```
