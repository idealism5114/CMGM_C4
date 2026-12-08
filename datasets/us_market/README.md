# 美国市场数据

美国市场的原始文件放在 `raw/public_v1/`，与项目的国内 `data/` 分开。早期和更新版的标普成分文件都保留在 `stocks/`，选股时以带 `updated` 的社区版本为参考。原始数据在 Git 中忽略。

清洗、日频对齐、价格特征和期货收益标签见 [预处理说明](PREPROCESSING.md)。修订版 TriWeave 26 通道输入位于 `processed/triweave_v2_inputs/`。完整逐合约结算齐备后，正式的 24 品种特征和标签写入 `processed/triweave_v2/`。[生成及导入方法](PREPROCESSING.md#st-的-triweave-26-通道特征) · [参数化训练](PREPROCESSING.md#参数化训练)

| 位置 | 已取得的数据 | 用途与限制 |
|---|---|---|
| `raw/public_v1/stocks/` | 标普 500 社区版历史成分，更新版含 2,720 个成分变动快照，最后一条为 2026-08-18 | 可核对历史股票池。正式样本建议使用 CRSP 历史成分及 PERMNO，再与日频收益匹配。[来源](https://github.com/fja05680/sp500) |
| `raw/public_v1/bonds/` | 美联储名义曲线和 TIPS 曲线、美国财政部短期国库券利率、OSBAP 两份逐券公司债日频 Parquet | OSBAP 两份合计 31,344,732 行。可用期限和投资级标记做初步分组。AAA、AA、BBB、BB 等具体外部评级需要用授权数据按 CUSIP 和生效日期补齐。国债利率曲线属于利率输入，单券收益另需 CRSP Treasury。[OSBAP](https://openbondassetpricing.com/data/) · [美联储](https://www.federalreserve.gov/econres/economic-research-data.htm) · [短期国库券利率](https://home.treasury.gov/interest-rates-data-csv-archive/) |
| `raw/public_v1/futures/` | EIA 的 WTI、天然气、RBOB 汽油和取暖油，由近至远各四个合约序号。工作簿另含旧汽油、丙烷和天然气现货 | 四类能源期货均到 2024-04-05。EIA 工作簿按到期顺序发布价格，正式构造期货收益仍需要实际合约代码与换月记录。[石油](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm) · [天然气](https://www.eia.gov/dnav/ng/NG_PRI_FUT_S1_D.htm) |
| `raw/public_v1/exploratory/` | 172 个股票代码的公开日频价格，以及 18 个商品期货的连续近月 OHLCV | 试跑用。股票没有覆盖完整的逐日历史成员池。期货包含原清单的 17 项和额外的 Brent，检查发现 6,664 行 OHLC 关系异常。这批文件未清洗。缺 `KE`、`ZM`、`ZL`、`ZO`、`GF`、`HE`。[股票](https://www.kaggle.com/datasets/andrewmvd/sp-500-stocks/versions/1023) · [期货](https://dataset.aethereal.top/datasets/commodity-prices) |

`raw/public_v1/manifest.json` 记录来源、下载状态和 SHA-256。`raw/public_v1/coverage.csv` 记录这次检查得到的按品种覆盖与 OHLC 异常行数。股票覆盖按存在复权收盘价统计，EIA 按有数值的观测统计。

从项目根目录重新抓取公开来源。两份公司债文件共约 2 GB。使用新的 `--snapshot` 名称可获取新快照，原有快照仍可复用。

```bash
python3 tools/fetch_us_market_public.py --include-bond-panel
```

正式样本待补的数据包括完整的 CRSP 个股日频和国债单券、公司债的历史评级，以及 CME Group / ICE Futures U.S. 的逐合约日结算价、成交量、持仓量及到期信息。24 品种训练入口使用 `--data-dir` 读取完整带标签的产物。

## 股票和期货补充数据

以下路径均相对于 `raw/public_v1/`。

| 文件 | 核验后的覆盖 | 使用口径 |
|---|---|---|
| `stocks/finsaber/price_daily/` | FINSABER V2 的全部 26 个年度价格文件，2000-01-03 至 2025-12-31。约 490 万条有效复权价格，1,018 个股票代码。 | 与历史标普 500 名单按日期和代码匹配后，累计覆盖 922 个历史成分代码。绝大多数年份都可按历史成分构造股票池。全时段每日匹配数量中位数 458，在原样本的交易日期上为 487，首批同口径为 133。[数据来源](https://huggingface.co/datasets/finsaber-team/FINSABER-V2-Data) |
| `stocks/sp500_25_years_kaggle.zip` | 503 个股票代码，2000-01-03 至 2026-12-02。 | 备用价格源，未提供独立复权收盘价列。历史成分覆盖以 FINSABER 与成分名单的匹配结果为准。[数据来源](https://www.kaggle.com/datasets/darkmatternet/s-and-p-500-stocks-25-years-of-data-updated-daily) |
| `futures/archive_GF_feeder_cattle.zip` | 育肥牛历史档案，220 个旧代码 `FC` 的单月合约，1973-09-06 至 2000-01-27。 | 早期档案，供核对合约和换月流程。[数据来源](https://www.turtletrader.com/hpd/) |
| `futures/archive_HE_hogs.zip` | 猪期货历史档案，229 个 `LH` 文件，1969-06-25 至 1999-12-14。 | 早期包含旧猪合约规格，跨年代使用时需区分合约规则。[数据来源](https://www.turtletrader.com/hpd/) |
| `futures/archive_ZO_oats.zip` | 燕麦历史档案，216 个旧代码 `O` 的单月合约，1959-07-01 至 1999-12-20。 | 早期档案，供核对合约和换月流程。[数据来源](https://www.turtletrader.com/hpd/) |

三份期货档案基本早于本轮共同样本区间。现代样本的六个缺口仍为 `KE`、`ZM`、`ZL`、`ZO`、`GF`、`HE`。全部下载记录汇总在 `manifest.json`，新增股票与期货的覆盖统计见 `coverage_supplement.json`。

```bash
python3 tools/fetch_us_market_public.py --supplement
```
