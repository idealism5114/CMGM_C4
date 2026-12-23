# China-Market V1 服务器采集

项目根目录执行，Linux Python 3.10+，需要 venv 和互联网。只用公开接口，不读取已有实验的本地数据。依赖安装在当前目录独立 .env。行情文件与日志由 Git 忽略。

```bash
bash datasets/china_market_v1/fetch.sh
tail -f datasets/china_market_v1/fetch.log
```

默认从 2007-01-31 尝试到上海时间昨天，按债券、期货、股票顺序。优先读取 AKShare 安装包自带日历，缺失或覆盖不足时尝试 BaoStock 和新浪。实际日历与来源见快照目录 calendar.csv。若仅有部分覆盖，缺失范围写入 failed.csv。可用 --start 和 --end 固定日期，用 --market bond、--market futures、--market stock 分开跑。重跑会复用通过检查的 CSV，--refresh 可重新请求已有分片。连续 15 次同源失败跳过余下未缓存请求并写入清单，可用 --stop-after 修改；--pause 0.35、--timeout 75、--retries 2。相同起日禁止并发写入。日期变更时某些区间会重新请求。不要在行情发布前使用当日数据。

默认目录 datasets/china_market_v1/runs/2007-01-31/。events.jsonl 为逐任务流水，raw 内有历史分片。snapshot_结束日期/ 为重建结果，单市场任务另加市场后缀，按相同区间重复会更新该报告。最近写入的报告用 bash datasets/china_market_v1/status.sh 查看。任务中断后的旧报告不代表新任务已完成，检查日志末尾。

针对 2026-12-20 快照的补采命令如下。脚本内置 nohup，日志追加到 fetch.log。

```bash
bash datasets/china_market_v1/fetch.sh --repair --end 2026-12-20
bash datasets/china_market_v1/status.sh
```

补采优先处理股票，复用 raw 缓存，报告写到 snapshot_2026-12-20_repair/。大商所逐合约和企业债接口仅查缓存，企业债仍接受 supplement_bonds.csv。另用新浪连续合约日线尝试获取大商所 18 个品种，保存在 raw/sina_continuous/。future_proxy 统计有效收盘价，future 统计同合约日收益。两者可能重叠，不能相加。连续行情没有核验换月，不能直接作为同合约收益标签。补采有跳过项时仍会显示需补充。

- failed.csv 记录失败，skipped.csv 记录因连续失败或补采策略跳过的请求。coverage.csv 有每个节点首尾、条数、状态。gaps.csv 记录相对参考日历缺口，含停牌、不同市场节假日、数据源无历史等情况，不表示每个缺口都应填补。部分响应需用 --refresh 重查。request.json 记录设置和版本。
- 股票使用 BaoStock query_zz500_stocks 按交易日获取名单，members.csv 为历史成分，不回填未来成分。raw/stock 是后复权日线，按成员日和交易状态筛选后方可用于研究。不同上市期与变更可能使成员并集超过500。覆盖取决于服务历史深度，早期返回空表会被记录。
- 期货通过 AKShare 交易所逐合约日线。47个代码见 fetch.py 的 VENUES。郑商所该接口从 2010-08-25 起尝试，能源中心从 2018-03-26 起。保留原始合约代码，郑商所旧代码 ME、RO 分别归并 MA、OI，按交易日解析三位年月。raw/contracts 保存按交易所及日期划分的标准化合约表。continuous/ 按品种输出日收益和分段指数。每个交易日用前一交易日有效持仓量最大且在交割月前的合约，同持仓取较近月，连续段中不回滚到更近月份。日收益为所选同一合约两日结算价之比减一；首个报价日、日历缺口、合约缺价均不跨段计算。换月看 roll、previous_contract、contract、prior_settle 和 settle。指数每段从100起，不能跨段比较。采用收盘后信息，不是交易执行回测。缺口统计从首个有效分片后开始，头部缺失还要查看 failed.csv。
- bonds.csv 为 36 列，收益率单位百分数，财富为指数点，利差为基点。GOV 8、BANK 5、NOTE 5 取中债国债、商业银行普通债AAA、中短期票据AAA，WEALTH 7 取中债国债财富指数。CORP 5 尝试中国货币网企业债(AAA)最近三个月，历史回补尝试中债金融时报日期查询，只接受页面明确标注对应日期的同名曲线；公开页面可能仅有最新值。TERM 为国债10年减1/3/5年，CREDIT 为企业债减同期限国债，只对同日有效观测求差。不可把不同曲线来源视为天然可拼接，核对 raw/corp 和 raw/corp_history 后再训练。
- 如有可核实的免费补充债券数据，在 runs/起始日期/supplement_bonds.csv 写入 date,node,value,source 四列，例如 node 为 CORP_1Y。只补缺失，不覆盖成功行情。缺口未验证前不要将这套快照当作完成的训练面板。

离线测试在当前目录执行 python -m unittest test_fetch，模拟数据写入临时目录。

## 补采快照离线审计

在项目根目录执行，脚本自动后台运行。默认读取 2007-01-31 起、2026-12-20 截止的 repair 快照和同一批 raw 缓存。采集期间请勿启动。报告写入 runs/2007-01-31/audits/ 下的独立时间戳目录。

```bash
bash datasets/china_market_v1/audit.sh
tail -f datasets/china_market_v1/audit.log
```

- stocks.csv、stock_daily.csv 仅统计当日成分。停牌以 tradestatus=0 为准。采集时已经过滤非正收盘价，缺记录可能包含被过滤的停牌，无法单凭缺行判定原因。
- bonds.csv 对齐参考日历，统计首条有效记录后的缺日，复核期限利差及信用利差。非参考日记录单列。
- futures.csv 以日收益计算覆盖率。events.csv 列出换月、复算不一致和绝对日收益至少 10% 的候选事件。roll_gap 按换月前一日新旧合约结算价之比减一计算，并非当日收益。异常阈值仅供定位，不删值。大商所只检查新浪收盘价，不跨缺日计算，无法确认换月或复权。
- samples.csv、samples_by_symbol.csv、train_starts.csv 分别按划分及年份、品种、候选训练起年统计。默认验证从 2023-01-01 开始，测试从 2025-01-01 开始，可传 --val 和 --test 修改。仅要求单品种连续60日收益和未来5日收益齐全，历史可跨界，预测期不可跨划分。训练起年只限制预测起点。contract_settle 与 sina_close 分列，后者仅估算。样本统计未考虑股票和债券特征可用性，不能直接当作训练验收。
- 离线测试在本目录执行 python -m unittest test_audit test_fetch。

## 新浪过期合约抽查

在项目根目录执行，默认抽查 M1505、I1609、JD1805、JM2009、LH2309、C2505。使用采集环境和 nohup。只查一个可在命令后加 M1505。

```bash
bash datasets/china_market_v1/probe.sh
tail -f datasets/china_market_v1/probe.log
```

每次独立写入 runs/sina_probe/时间戳/。非空响应保存为合约名 CSV，即使未通过也保留原始返回表供排查。summary.csv 逐个更新。请求超时45秒，普通失败最多重试两次。未全部通过时 Python 进程返回非零。请求失败为0行，具体情况看 reason。

初筛检查日期、重复值、正结算价、非负持仓及正持仓天数。交割月之后或提前超过两年出现的行情按疑似串码标记失败。少于60个同日有效日期、末日早于交割月前一个月或参考日历有差异等情况列为需复核。这些是筛查阈值，不是合约上市规则。使用 2026-12-20 补采快照中的 A 股日历，仅比较首末记录间的日期，缺日历时跳过。初筛通过不证明完整覆盖、来源正确或可以生成连续收益标签。

若 AKShare 报 KeyError，在项目根目录执行以下诊断。默认抽查原六个合约及八个跨年对照，支持在 --diagnose 后指定具体合约。
```bash
bash datasets/china_market_v1/probe.sh --diagnose
tail -f datasets/china_market_v1/probe.log
```
此模式按 AKShare 公开源码的新浪日线接口直接请求，区分空数组、网页、格式异常和缺列。保留识别出的行情列，报告写入 runs/sina_diagnose/时间戳/。按交易日记录首个有效结算日、零值数、缺失或非数值数和正持仓但结算价无效的行数。缺少非核心列也标记复核。诊断是新请求，无法还原上一次请求的原始响应。不会用收盘价替代结算价。

## 检查新浪连续收盘价的换月价差

项目根目录运行。只读取服务器 2026-12-20 补采快照日历和逐合约原始文件，另取上期所、能源中心和郑商所 29 个品种的新浪连续行情。用同一采集环境，无需重跑采集。首次运行需要网络，重跑复用独立缓存。

```bash
bash datasets/china_market_v1/roll.sh
tail -f datasets/china_market_v1/roll.log
```

报告在 runs/2007-01-31/roll_check/ 时间戳目录。overall.csv 为合并统计，summary.csv 按品种，switches.csv 为识别的切换，daily/ 为逐日依据，failed.csv 列获取失败。所有比较限 2015 年起的参考日历，未用作训练数据。

1. 对照成交量和持仓量，允许交易所两字段同时为新浪的 1、2 或 0.5 倍。正值且唯一匹配才推断合约月份，不用收盘价决定身份。成交量口径不同、报价缺失等会降低匹配率。match_pct 的分母为日历内有效新浪收盘日。
2. 相邻日月份不同记为切换。对当天匹配到的新合约，计算当日收盘价除以上一交易日同合约收盘价减一。另按旧合约昨收计算直接拼接收益。gap 为新旧合约在前一天的收盘价比减一。缺报价、无成交或匹配不唯一时不跨缺口计算。
3. 仅对绝对价差至少 50 bp 的可比切换分类。新浪收益与直接拼接相差不超过 1 bp 且与同合约相差超过 1 bp 记 raw_splice，反向记 same_contract，其余为 other。阈值是诊断设置，不能据此确认官方复权规则。
4. 逐日复合未来五个交易日的有效收益，分别对跨切换和普通窗口计算平均绝对差。100 bp 等于 1 个百分点。重叠窗口并非独立观测。空值表示缺少可比样本。大商所18个品种不能由其他交易所的匹配结果直接推断。

## China-Market V1 正式预处理

在服务器项目根目录使用平时运行 ST 的 Python 环境，需安装 PyTorch、pandas、NumPy。构建离线运行，不占用 GPU，不训练模型。脚本使用 nohup 并追加 build.log。

```bash
bash datasets/china_market_v1/build.sh
tail -f datasets/china_market_v1/build.log
```

默认输入是 runs/2007-01-31/snapshot_2026-12-20_repair/ 和同级 raw/。默认输出 datasets/china_market_v1/processed/v1/。不读取新浪连续行情和大商所合约。新面板在临时目录构建，校验通过才发布。首次运行看到“China V1 验收通过”和“已保存”后检查 samples.csv 的各品种各划分数量。已有输出只复核校验和、掩码、标签和 V4 读取，不自动更新。原始文件改变后请用 --output datasets/china_market_v1/processed/v1_new 单独重建。相对参数以项目根目录为基准。

- 2014 年用于历史预热。训练起点为 2015 年首个交易日，验证从 2023 年开始，测试从 2025 年开始。每个目标需要截至预测日的连续 60 日有效日收益。未来 h 个交易日累计收益等于同期每日同合约结算价比的连乘减一，不经过标准化。标签不能跨划分。面板保留框架要求的 1、5、10、20 日四列，V4 仅使用第 2 列的 5 日标签。
- 股票沿用后复权日线。按 2014 年起的历史证券代码并集分配稳定 ID，只有当日成分且正常交易才有有效输入。未入选、停牌和缺价均掩码，滚动窗口不跨缺口。500 是每日名义股票数。数据张量和图参数按历史并集分配，节点数会超过 557。未获取逐日成分公布时间，按采集的成分生效日使用。
- 债券 28 个节点排除全空 CORP 和 CREDIT。债券按 A 股日历滞后一个交易日，无填充。TERM 利差由基点转成百分点，财富指数按价格处理。保守滞后不能替代历史发布时点或修订记录核查。
- 29 个期货的输入和目标顺序保持一致。复算原始结算价及换月后构建分段指数。成交量及持仓量变化在换月日屏蔽，日内振幅用实际合约收盘价。期限结构选同日更远月、正结算价、正持仓中持仓最大者，同持仓取较近月。缺少远月时屏蔽。以收盘后且当日结算数据已可得为预测时点。
- 使用 tools/_triweave_features.py 的 26 个基础通道，追加曲线价差、年化基差。按经济类型和通道仅用 TRAIN 拟合基础特征，少于 30 个观测的通道屏蔽，曲线按 TRAIN 期货池标准化并截断至正负 6 个标准差。无效值清零，V4 读取时附加对应的 28 维掩码。
- 主要产物为 asset_manifest.json、target_manifest.json、feature_registry.json、scaler.json、curve_scaler.json、samples.csv、daily_returns.npy、面板数组和 checksums.json。通过验收仅说明现有文件的内部一致性及批次读取通过。
- 中国数据使用独立入口 v4_cn.py，接受 --data-dir，默认 batch 设为 1，默认仅做训练和验证，显式 --test 才评估测试集。原美国入口仍用于美国数据。本次构建命令不会启动该入口。

离线单元测试在本目录执行 python -m unittest test_build test_roll test_probe test_audit test_fetch。
