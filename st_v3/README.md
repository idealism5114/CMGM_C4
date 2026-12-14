# ST V3

在服务器项目根目录执行。依赖当前仓库的 src、configs、已修正时间窗口的 st_v2，以及完整的 PortBench + pysystemtrade 数据。读取 datasets/portbench_pysystemtrade/processed/v1、逐合约原始报价和校验清单，沿用 V2 面板与特征，不改写原数据或 V2 结果。

## 启动和查看

```bash
bash st_v3/run.sh
tail -f st_v3.log
```

脚本使用 nohup、非缓冲输出和追加日志。未设置 CUDA_VISIBLE_DEVICES 时使用物理 GPU 1，进程内使用 cuda:0。指定其他卡可在命令前加 CUDA_VISIBLE_DEVICES=0。脚本直接启动，不等待显存。退出 tail 用 Ctrl+C。启动提示只表示已提交，请从日志确认进度。服务器重启或任务被终止后，重新执行相同启动命令即可从最近完整 epoch 继续。不要并发启动相同输出目录的任务。

默认 seed 42。每个种子有 Full、21 个消融、14 个 baseline 和重新训练的 ST V2 对照，共 37 行。加 --seed-count 5 运行 42 至 46，结果进入另一个目录。可设 ST_V3_LOG=st_v3_5.log 分开日志。每次运行先完成所有验证集选模，再用相应的最佳检查点评估测试集。复用已完成的结果时校验协议与神经网络检查点，若代码或配置变化，请用 --tag exp2 开启独立目录。仅运行主模型和三个简单对照可加 --core。

默认目录 runs/st_v3/main_suite_n1/ 下有 VAL.md、TEST.md、protocol.json 及 val_complete.json 和 test_complete.json。日志中各模型会打印 MAE5 和相对降幅，汇总表包含 1、5、10、20 日商品 Macro MAE。每个种子先算 (对照 MAE5 − Full MAE5) / 对照 MAE5 × 100%，正值表示 V3 误差较低，多个种子显示均值 ± 样本标准差。单周期消融只报告 MAE5。seed42/full/test.json 的 diagnostics 保存状态分布、转移矩阵、各周期专家权重均值、日期与商品间标准差。状态没有预设经济标签。

以下命令分别执行真实验证窗口检查、合成数据测试、仅训练和验证。最后一条会进行正式训练，若只需检查请使用前两条。

```bash
python -m st_v3 --check
PYTHONPATH=src python -m unittest st_v3.test_v3
python -u -m st_v3
```

## 架构

- 输入过去 60 日的 174 个资产节点，每个节点有 28 个特征槽位及对应有效标记。股票、债券、商品分别编码。逐日对三市场分别提取注意力加权表示和离散度，以两层带相对位置偏置的因果 Transformer 生成 128 维宏观表示。
- 每个历史窗口从均匀状态先验和零微状态开始。三个状态的 Markov 滤波器采用可学习转移矩阵与当日证据。三套状态专属 MLP 接收宏观表示、商品当日输入、商品 ID 和前一微状态，概率加权得到每个商品的 64 维微状态。商品缺失时保持上一微状态。原版状态 KL 系数从第 1 轮的 0 线性升到第 20 轮的 0.0005。
- 末日状态概率混合三个可学习的 174 × 174 有向图先验，作用于时间池化后的节点。两个边注意力 MixHop 块各混合 0、1、2 跳消息，之后提取 43 个商品节点。图表示的是学习到的关联。状态是窗口终点的状态，未构造逐日多跳图。
- 宏观、微观、空间及宏微观融合后的时空交互分别经独立预测头生成候选值。以商品 ID、预测周期和四组特征为条件进行软路由，输出 4 × 43 个累计收益率。默认 V3 与 V2 的主要训练配置相同，使用商品等权 MAE 和 0.15、0.55、0.15、0.15 的周期权重，按 VAL5 选模。默认批量 4，Adam 学习率 0.001，最多 80 轮，早停耐心 10 轮。baseline 使用 st_v2 的独立配置。

## 消融解释

- futures_only、with_stock、with_bond 在两个分支同步屏蔽不参与的市场。
- no_temporal 移除时间和交互专家，图先验等权。no_spatial 移除图和交互专家，保留三市场宏观信息。no_moe 对四组特征取均值后使用单个预测头。分支删除会影响依赖该分支的专家。
- no_transformer 直接使用逐日表示。no_markov 仅用当日证据。uniform_state 固定状态等概率。shared_transition 只令微状态转移网络共享。shared_micro 关闭商品专有微状态输入，使用共享微状态。no_micro 删除微观专家和交互输入中的微状态，但保留状态对图的影响。
- no_state_graph 仅让三个图先验等权。single_hop 改为单块一跳，深度也随之改变。plain_mixhop 保留多跳和图先验，取消内容边注意力。
- no_interaction 删除交互专家。global_route 共享各商品权重。shared_horizon 共享各周期权重。uniform 固定四专家等权。no_curve 去期限结构值及掩码。only5 仅优化五日预测。
