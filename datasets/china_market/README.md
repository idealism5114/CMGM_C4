# 国内市场数据

原始文件导入到 `datasets/china_market/raw/`，与 `datasets/us_market/` 并列。内部目录沿用原数据的划分。

| 目录 | 内容 |
|---|---|
| `raw/train_val/` | ST 和消融实验的训练与验证数据 |
| `raw/test_release/` | ST 和消融实验的测试数据 |
| `raw/baseline_train_val/` | Baseline 的训练与验证数据 |
| `raw/baseline_test_release/` | Baseline 的测试数据 |

在含原 `data/` 的服务器项目根目录执行：

```bash
python3 tools/import_china_market.py
```

脚本依据 [迁移清单](../../provenance/migration_manifest.json) 复制并校验 74 个文件（约 429 MB）。也可以用 `--source` 指定另一个已有的国内数据副本。当前训练配置沿用原 `data/`，整理出的副本由 Git 忽略。
