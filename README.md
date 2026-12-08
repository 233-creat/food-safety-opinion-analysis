# 食品安全事件多维可视化分析 · 文本分析与指标建模模块

**远程仓库：https://github.com/233-creat/food-safety-opinion-analysis** （`main` 分支，公开）

本仓库存放《网络舆情分析与引导》高阶实验报告中「文本分析与指标建模模块（组员 B / 刘淑源）」的全部核心代码与可复现产物。对应报告：`3120240906145-刘淑源-高阶实验.docx`。

## 运行环境

- 操作系统：Windows 11
- 解释器：CPython 3.13.13（`D:\Program Files\Python313\python.exe`）
- 依赖：pandas 3.0.6、numpy 2.5.4、matplotlib 3.11.2、scikit-learn 1.9.1、jieba 0.42.1、gensim 4.4.0

## 目录结构

```
food-safety-opinion-analysis/
├── scripts/                     第 1~4 阶段：验收、清洗、标注、分析
│   ├── config.py                全局配置（窗口、黑名单、常量列、LLM 接口）
│   ├── stage1_verify.py         八项数据验收 → 三档结论
│   ├── stage2_clean.py          口径统一 → 清洗漏斗 / 统一时序
│   ├── stage3_label.py          立场标注
│   ├── stage3b_spotcheck.py     人工抽检
│   └── stage4_analyze.py        汇总分析
├── analysis2/
│   ├── scripts/build_timeline.py   五阶段划分 + 六项指标 + 归一化曲线
│   ├── scripts/build_lda.py        分词 + c_v 选 K + 分阶段 LDA + 迁移矩阵
│   ├── metrics2.json              六项指标结果
│   ├── TIMELINE_REPORT.md         热度曲线分析报告
│   └── LDA_REPORT.md              LDA 主题演化报告
└── audit/                      验收与清洗的审计产物
    ├── audit8_summary.csv       八话题体检汇总（八选四依据）
    ├── A_ACCEPTANCE.md          八项验收报告（三档结论）
    ├── B_audit8.md              八话题体检明细
    └── _clean_funnel.csv        四话题清洗漏斗
```

## 四步流水线与复现命令

工作目录：`D:\spo-s\网络舆情\进阶版\analysis-B`

```bash
# ① 数据验收：八项检查、三档结论
python .\scripts\stage1_verify.py

# ② 口径统一：--dry 只打印漏斗、不写文件
python .\scripts\stage2_clean.py --dry
python .\scripts\stage2_clean.py

# ③ 指标建模：五阶段划分 + 六项指标 + 归一化曲线
python .\analysis2\scripts\build_timeline.py

# ④ 议题演化：分词 + c_v 选 K + 阶段×主题迁移
python .\analysis2\scripts\build_lda.py
```

## 核心函数索引（报告「核心代码」小节摘录处）

| 脚本 | 函数 | 行号 | 作用 |
|---|---|---|---|
| scripts/stage1_verify.py | `norm_id()` / `blank_rate()` | L35 / L47 | 主键去浮点尾、计算填充率 |
| scripts/stage1_verify.py | `verify_topic()` | L56 | 八项验收主流程 |
| scripts/stage2_clean.py | `window_filter_posts()` | L63 | 事件时间窗半开区间过滤 |
| scripts/stage2_clean.py | `window_filter_comments()` | L70 | 评论按「所属帖文」归属 |
| scripts/stage2_clean.py | `entity_filter()` / `dedup_comments()` | L77 / L93 | 实体黑名单、双维去重 |
| scripts/stage2_clean.py | `opinion_view()` | L107 | 观点去重口径 |
| analysis2/scripts/build_timeline.py | `split_stages()` | L123 | 自适应五阶段切分 |
| analysis2/scripts/build_timeline.py | `compute_metrics()` | L184 | 六项指标计算 |
| analysis2/scripts/build_timeline.py | `build_curve()` | L423 | 峰值=100 归一化 |
| analysis2/scripts/build_lda.py | `tokenize()` | L82 | jieba 分词与过滤 |
| analysis2/scripts/build_lda.py | `make_vectorizer()` / `make_lda()` | L176 / L181 | 词袋与 LDA 模型 |
| analysis2/scripts/build_lda.py | `select_k()` | L186 | c_v 一致性遍历 K=3~8 |
| analysis2/scripts/build_lda.py | `build_migration()` | L266 | 阶段×主题迁移矩阵 |

## 数据契约

- 输入：A 组交付的 `posts` / `comments` 明细 CSV（含 `post_id`、`publish_time`、`text`、`uid_hash` 等字段）
- 中间：`cleannew/` 统一时序与清洗明细
- 输出：`metrics2.json`、`curves.json`、四话题图表、`migration_T0x.csv`、`T0x_k_selection.csv`

## 注意事项

- `response_precedes_peak`：官方通报早于或等于峰值，导致 `volume_decay_from_response = null`。
- 高位期四例均为 0 条，五阶段实际退化为四段，迁移矩阵保留结构性空行并标记 `insufficient_sample`。
- gensim c_v 在部分环境不可用时，整批降级为 sklearn perplexity，保证 `metric_type` 一致。
- 本仓库已推送至 GitHub 公开仓库 `233-creat/food-safety-opinion-analysis`，可直接克隆后按上述命令复现。
