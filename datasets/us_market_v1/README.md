# US-Market V1

使用 2015-01-02 至 2024-03-28 的 2,325 个参考交易日。正式面板为 `datasets/us_market_v1/processed/v1`。沿用 PortBench + pysystemtrade 原实验的日历和时间切分。训练、验证、测试各自的标签区间不跨边界。

## 服务器重建

使用原项目环境，在项目根目录执行。保留旧的 datasets/portbench_pysystemtrade 原始文件、清单和 processed/v1。同步新增的 tools/build_us_market_v1.py 与 datasets/us_market_v1/ 下受版本管理的文件。下载需要访问 GitHub Releases 和 FRED，以及本地 curl。首次使用会在新数据目录的 .deps 中安装缺少的 DuckDB。

```bash
nohup bash datasets/us_market_v1/build.sh > us_market_v1.log 2>&1 </dev/null &
tail -f us_market_v1.log
```

日志出现 US Market V1 verified 表示读取验证通过。大文件按分片下载，重跑时复用完整分片。整个文件验证发布方 SHA-256，FRED 校验研究日期范围的固定快照。若历史数据被上游修订，构建会停止。已构建成功后重复执行只核验现有面板。仅核验可运行 `bash datasets/us_market_v1/build.sh --verify`。

V3 默认仍读原版，可显式指定新数据和独立结果目录。例如以下命令只检查模型，不进行训练。

```bash
python -m st_v3 --check --data-dir datasets/us_market_v1/processed/v1
```

完整实验如需启动，应同时指定 `--data-dir datasets/us_market_v1/processed/v1 --tag us_v1`。新图有 771 个节点，全图矩阵元素数约为原来的 19.6 倍，尚未实测服务器显存。不要复用 174 个节点的检查点。

## 数据与统计

- 股票取 [社区历史快照](https://github.com/Johnbrick123/sp500-data/releases/tag/snapshot-2026-12) 的历史成分区间与复权价格。按纳入日含、退出日不含构建每日成员掩码，和 559 个快照核对。701 个历史标识，每日 502–508 个成员证券，含多股类。排除标记为 carried 的记录与零成交量记录。1,172,591 个成员日中有效 1,172,462 个。未入选日期不计算股票特征，不跨缺口计算收益率。成交量取相邻两日正成交量之比的对数。股票在窗口内有效的历史日仍会被时间池化。57 个标识在 TRAIN 无有效行情，其特征采用同类资产的训练期标准化参数，商品预测模型不能从训练中学习这些新标识的独有参数。
- 债券侧有 12 个债券 ETF、11 个名义国债利率、5 个实际国债利率、2 个企业债收益率、3 个信用利差、5 个期限或通胀相关序列。剔除 BNDX、IGOV、EMB。债券 ETF 以美国市场为主，未逐券核实发行人国籍。新增 [FRED](https://fred.stlouisfed.org/) DGS3、DGS7、DGS20、DFII7、DFII20、DAAA、DBAA。FRED 使用严格早于参考日且不超过 5 个自然日的观测，不代表历史实时发布版本。
- 期货从原版 43 个目标中选取 pysystemtrade 区域 US 且币种 USD 的 32 个品种，含农产品 21、能源 5、金属 6。未逐合约审定全期间交易场所。根据当日合约编号和换月时同时间戳的两份报价重算收益率，共 2,060 次换月，其中 1,875 次有效。缺失链接切断累计收益路径。未使用模拟报价或跨合约直接比价。
- 原始文件按来源分开，行情大文件本地名 sp500_verified.parquet。sources.json 固定新增来源。原版 PortBench 和 pysystemtrade 的版本见原档及面板 protocol.json。数据文件和依赖不纳入 Git，使用前按原始来源的许可与使用条件处理。
- 26 个面板特征槽位，在 st_v2.data.Data 加入 2 个期限结构槽位与 28 个掩码。按经济类型、特征仅拟合 TRAIN。验证了 TRAIN 前缀重建、32 个期货四周期标签与原版逐列一致（误差容限 1e-12），以及无效观测屏蔽。下表为本地实测。

| 划分 | 参考日期 | 预测日期数 | 有效 5 日标签 | 期货报价覆盖 |
|---|---|---:|---:|---:|
| 预热 | 2015-01-02 至 2015-03-31 | — | — | — |
| TRAIN | 2015-04-01 至 2020-12-31 | 1,449 | 44,033 | 99.30% |
| VAL | 2021-01-04 至 2022-12-30 | 502 | 15,415 | 99.28% |
| TEST | 2023-01-03 至 2024-03-28 | 310 | 9,697 | 99.66% |

输出文件包括 asset_manifest.json、stock_membership.npy、target_manifest.json、coverage.json、AUDIT.json 和逐合约标记。比较新旧股票池时，应使用相同的 32 个商品和相同有效日期。由于测试期与已有实验重叠，新面板不构成全新时间外测试。
