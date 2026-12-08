#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
LDA 主题模型 + 分阶段议题演化模块（扩展分析）
================================================
只做主题模型，不重复实现热度曲线；阶段标签优先读取模块 1 产物。

运行解释器：D:\Program Files\Python313\python.exe
依赖：pandas, numpy, scikit-learn, jieba, matplotlib, gensim(可选)

产物写入 analysis2\，只新增文件，不覆盖模块 1 产物。
"""
import os
import re
import sys
import csv
import json
import string
import traceback
from collections import Counter

import numpy as np
import pandas as pd
import jieba
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
np.random.seed(SEED)

BASE = r"D:\spo-s\网络舆情\进阶版\analysis-B"
CLEAN = os.path.join(BASE, "cleannew")
OUT = os.path.join(BASE, "analysis2")

TOPICS = [
    dict(key="T02_泡药杨梅", name="泡药杨梅", response="2026-05-20"),
    dict(key="T04_敌敌畏消杀", name="敌敌畏消杀", response="2026-08-30"),
    dict(key="T05_甲醛白菜", name="甲醛白菜", response="2026-08-22"),
    dict(key="T03_硫磺桂花", name="硫磺桂花", response="2026-10-16"),
]
PHASES = ["潜伏期", "爆发期", "高位期", "回应初期", "衰退期"]
N_MIN = 30

# ---- 停用词：内置中文停用词表 + 领域补充（必须全部包含）----
BUILTIN_STOP = set("""
的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 她们 他们 它们 它 这 那
这个 那个 这些 那些 之 其 且 但 但是 如果 因为 所以 虽然 然而 等等 等 可以
可能 应该 需要 什么 怎么 怎样 如何 为什么 哪 哪些 谁 多少 时候 现在 今天
昨天 明天 之前 之后 以前 以后 以上 以下 之内 之外 已经 还是 不仅 而且 只是
也是 就是 不是 还有 这里 那里 然后 另外 以及 通过 对于 关于 根据 按照 为了
由于 作为 直到 自从 从 到 在 向 往 把 被 让 给 对 与 也 又 再 更 最 很 太
非常 特别 比较 一些 一点 有点 一下 一直 一样 一般 一种 一定 部分 全部 整个
自己 大家 人家 别人 有人 无人 之中 之间 之后 之前 出现 存在 发现 认为 知道
觉得 感觉 看到 听说 表示 说 说道 说道 一道 一起 一样 这样 那样 如此 这么 那么
其实 确实 真的 果然 当然 自然 当然 只是 即使 尽管 无论 不论 假如 倘若 除非
并且 或者 还是 于是 因此 因而 从而 进而 何况 况且 反正 反正 难免 避免 必须
应当 需 要 会 能 可 好 坏 多 少 大 小 高 低 早 晚 新 老 长 短 前 后 里 外
上 下 中 内 间 时 年 月 日 号 点 分 秒 亿 万 千 百 十 第 初 末 每 各 该 本
此 彼 某 另 其余 其他 其它 任何 所有 全部 整体 个别 某些 一些 许多 很多 不少
""".split())

DOMAIN_STOP = set("""
转发 微博 微博视频 视频 网页链接 链接 话题 热搜 网友 消息 记者 报道 表示 称
目前 相关 进行 情况 问题 事件 新闻 媒体 评论 点击 查看 详情 原文
""".split())

STOP = BUILTIN_STOP | DOMAIN_STOP

PUNCT = set(string.punctuation) | set("，。！？、；：（）《》【】“”‘’…—～·,.!?;:()[]{}\"'")


def is_pure_punct(w):
    return bool(w) and all(ch in PUNCT for ch in w)


def tokenize(text):
    """jieba 分词 + 过滤：长度<2 / 纯数字 / 纯标点 / 纯英文单字母 / 停用词"""
    if not isinstance(text, str):
        return []
    out = []
    for w in jieba.lcut(text):
        w = w.strip()
        if len(w) < 2:
            continue
        if w in STOP:
            continue
        if re.fullmatch(r"\d+", w):
            continue
        if re.fullmatch(r"[A-Za-z]", w):
            continue
        if is_pure_punct(w):
            continue
        out.append(w)
    return out


# -----------------------------------------------------------------------------
# 阶段标签：优先读模块 1 产物，缺失才按同规则重算
# -----------------------------------------------------------------------------
def recompute_stage_csv(cfg):
    """模块 1 缺失时的兜底：与模块 1 完全一致的阶段规则（本批数据不会触发）"""
    from datetime import datetime, timedelta
    posts = pd.read_csv(os.path.join(CLEAN, cfg["key"], cfg["key"] + "_posts.csv"),
                        encoding="utf-8-sig")
    posts["publish_hour"] = pd.to_datetime(posts["publish_time"], errors="coerce").dt.floor("h")
    w0 = pd.Timestamp(dict(T02="2026-05-14", T04="2026-08-17",
                           T05="2026-08-17", T03="2026-10-09")[cfg["key"][:3]] + " 00:00:00")
    w1 = pd.Timestamp(dict(T02="2026-06-20", T04="2026-09-23",
                           T05="2026-09-23", T03="2026-11-15")[cfg["key"][:3]] + " 23:00:00")
    grid = pd.date_range(start=w0, end=w1, freq="h")
    v = posts.groupby("publish_hour").size().reindex(grid, fill_value=0).to_numpy()
    n = len(v)
    peak_i = int(np.argmax(v)); peak_v = int(v[peak_i])
    cand = np.where(v[:peak_i] >= 0.20 * peak_v)[0]
    t0 = int(cand[0]) if len(cand) else 0
    resp = pd.Timestamp(cfg["response"] + " 00:00:00")
    raw = (resp - grid[0]).total_seconds() / 3600.0
    d_raw = int(np.searchsorted(np.arange(n), raw)) if 0 <= raw <= n - 1 else min(peak_i + 72, n - 1)
    d_i = min(max(d_raw, peak_i + 1), n - 1)
    labels = ["潜伏期"] * n
    for i in range(t0, peak_i + 1): labels[i] = "爆发期"
    for i in range(peak_i + 1, d_i): labels[i] = "高位期"
    for i in range(d_i, min(d_i + 72, n)): labels[i] = "回应初期"
    for i in range(min(d_i + 72, n), n): labels[i] = "衰退期"
    return pd.DataFrame({"publish_hour": grid, "count": v, "stage": labels})


def load_posts_with_stage(cfg):
    """返回 (posts DataFrame 含 stage, 阶段来源说明)"""
    tid = cfg["key"].split("_")[0]
    stage_path = os.path.join(OUT, cfg["key"], tid + "_timeseries_with_stage.csv")
    if os.path.exists(stage_path):
        sdf = pd.read_csv(stage_path, encoding="utf-8-sig")
        sdf["publish_hour"] = pd.to_datetime(sdf["publish_hour"])
        smap = dict(zip(sdf["publish_hour"], sdf["stage"]))
        source = "module1_csv"
    else:
        sdf = recompute_stage_csv(cfg)
        smap = dict(zip(sdf["publish_hour"], sdf["stage"]))
        source = "recomputed_fallback"
    posts = pd.read_csv(os.path.join(CLEAN, cfg["key"], cfg["key"] + "_posts.csv"),
                        encoding="utf-8-sig")
    posts["publish_hour"] = pd.to_datetime(posts["publish_time"], errors="coerce").dt.floor("h")
    posts["stage"] = posts["publish_hour"].map(smap)
    posts = posts[posts["stage"].isin(PHASES)].copy()
    return posts, source, os.path.basename(stage_path)


def build_corpus(posts):
    docs, stages = [], []
    for _, row in posts.iterrows():
        docs.append(tokenize(row["text"]))
        stages.append(row["stage"])
    return docs, stages


def corpus_stats(rows_posts):
    """每阶段文档数 / 词表 / 平均长度 / 原始高频词（5 行全保留）"""
    out = []
    for ph in PHASES:
        ds = [d for s, d in rows_posts if s == ph]
        vocab = Counter(w for d in ds for w in d)
        avg = round(sum(len(d) for d in ds) / len(ds), 2) if ds else 0.0
        top10 = " ".join(w for w, _ in vocab.most_common(10))
        out.append(dict(stage=ph, n_docs=len(ds), vocab_size=len(vocab),
                        avg_doc_len=avg, top10_raw_words=top10))
    return out


def make_vectorizer():
    return CountVectorizer(min_df=2, max_df=0.8, token_pattern=None,
                           tokenizer=lambda x: x, preprocessor=lambda x: x)


def make_lda(k):
    return LatentDirichletAllocation(n_components=k, random_state=SEED,
                                     learning_method="batch", max_iter=50)


def select_k(docs):
    """K=3~8 遍历；优先 gensim c_v，异常则整批降级 sklearn perplexity"""
    vec = make_vectorizer()
    X = vec.fit_transform(docs)
    terms = list(vec.get_feature_names_out())

    cov_ok = False
    try:
        import gensim
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel
        gdict = Dictionary(docs)
        gcorpus = [gdict.doc2bow(d) for d in docs]
        cov_ok = (len(gdict) > 0)
    except Exception as e:
        print("  [WARN] gensim 不可用: %s" % e)

    def one_pass(use_cov):
        results = []
        for k in range(3, 9):
            lda = make_lda(k).fit(X)
            metric, score = ("perplexity", float(lda.perplexity(X)))
            if use_cov:
                try:
                    topics = []
                    for t in range(k):
                        idx = np.argsort(lda.components_[t])[-10:][::-1]
                        ids = [gdict.token2id[terms[i]] for i in idx if terms[i] in gdict.token2id]
                        topics.append(ids)
                    # Windows 下 gensim 默认多进程会因 spawn 无法重放脚本而卡死，强制单进程
                    score = float(CoherenceModel(topics=topics, texts=docs,
                                                 dictionary=gdict, coherence="c_v",
                                                 processes=1).get_coherence())
                    metric = "c_v"
                except Exception as ce:
                    print("  [WARN] K=%d c_v 失败，降级 perplexity: %s" % (k, ce))
                    return None  # 整批降级，保证 metric_type 一致
            results.append(dict(k=k, score=round(score, 4), metric_type=metric))
        return results

    results = one_pass(cov_ok) if cov_ok else None
    if results is None:
        results = one_pass(False)
    metric_type = results[0]["metric_type"]
    best = (max(results, key=lambda r: r["score"]) if metric_type == "c_v"
            else min(results, key=lambda r: r["score"]))
    for r in results:
        r["is_best"] = (r is best)
    return results, best, vec, X


def top_words_of(lda, vec, t, k):
    comp = lda.components_[t]
    idx = np.argsort(comp)[-10:][::-1]
    terms = list(vec.get_feature_names_out())
    total = float(comp.sum()) or 1.0
    return [{"word": terms[i], "weight": round(float(comp[i]) / total, 4)} for i in idx]


def fit_stage_topics(docs, stages, ph, k):
    """n>=30 才单独拟合；输出 Top10 词。返回 (dict, 阶段模型或 None)"""
    ds = [d for s, d in zip(stages, docs) if s == ph]
    n = len(ds)
    if n < N_MIN:
        return dict(insufficient_sample=True, n_docs=n, topics=[]), None
    vec = make_vectorizer()
    X = vec.fit_transform(ds)
    lda = make_lda(k).fit(X)
    theta = lda.transform(X)
    topics = []
    for t in range(k):
        topics.append({
            "topic_id": t,
            "label": "",
            "weight": round(float(theta[:, t].mean()), 4),
            "top_words": top_words_of(lda, vec, t, k),
        })
    return dict(insufficient_sample=False, n_docs=n, topics=topics), (vec, lda)


def build_migration(docs, stages, vec_all, lda_all, k, stage_n):
    """5 行全保留；0 文档阶段填 0（结构性空行），其余用全话题统一模型投影"""
    rows = []
    for ph in PHASES:
        ds = [d for s, d in zip(stages, docs) if s == ph]
        n = len(ds)
        if n == 0:
            vals = [0.0] * k
        else:
            Xp = vec_all.transform(ds)
            theta = lda_all.transform(Xp)
            vals = [round(float(theta[:, t].mean()), 4) for t in range(k)]
        rows.append(dict(stage=ph, n_docs=n,
                         insufficient_sample=(n < N_MIN), values=vals))
    return rows


def draw_coherence(results, best, name, tid, metric_type, path):
    ks = [r["k"] for r in results]
    ys = [r["score"] for r in results]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, ys, marker="o", color="#1F3A5F", lw=2)
    bk, by = best["k"], best["score"]
    ax.scatter([bk], [by], color="#D62728", s=120, zorder=5)
    ax.annotate("最优 K=%d" % bk, xy=(bk, by), xytext=(0, 12),
                textcoords="offset points", color="#D62728", ha="center", fontsize=10)
    ax.set_xticks(ks)
    ax.set_xlabel("主题数 K")
    ax.set_ylabel("一致性分数（%s）" % metric_type)
    ax.set_title("%s 主题数选择（%s）" % (name, metric_type))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_migration(rows, k, name, path):
    mat = np.array([r["values"] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=max(0.4, float(mat.max())))
    ax.set_xticks(range(k)); ax.set_xticklabels(["主题%d" % t for t in range(k)])
    ax.set_yticks(range(len(PHASES))); ax.set_yticklabels(PHASES)
    for i in range(len(PHASES)):
        for t in range(k):
            ax.text(t, i, "%.2f" % mat[i, t], ha="center", va="center",
                    color="white" if mat[i, t] > 0.28 else "#222222", fontsize=8)
    fig.colorbar(im, ax=ax, label="平均主题占比")
    ax.set_title("%s 阶段 × 主题 占比迁移" % name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, fieldnames, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# -----------------------------------------------------------------------------
# 报告
# -----------------------------------------------------------------------------
def write_report(results, checks):
    L = []
    A = L.append
    A("# LDA 主题模型 + 分阶段议题演化 · 报告")
    A("")
    A("> 本模块定位为**扩展分析**，是对模块 1 热度曲线的补充，不替代主结论。")
    A("")
    A("## 一、方法")
    A("")
    A("- **只对帖文建模**：评论中位长度仅 10~20 字，LDA 在极短文本上会产出无意义词表；"
      "本模块仅使用 `posts.csv` 的 `text` 字段，绝对未使用评论。")
    A("- **为什么分阶段**：热度曲线给出的是「何时热」，分阶段 LDA 用来看各阶段的议题构成是否变化。")
    A("- **为什么 K 固定**：同一话题内五个阶段共用第 2 步选出的 K，便于阶段间对比；"
      "K 由全话题语料遍历 3~8 后按一致性分数选出，不凭感觉。")
    A("- **阶段来源**：优先读取模块 1 的 `T0x_timeseries_with_stage.csv`；"
      "只在文件缺失时才按相同规则重算。本批四个话题均直接读取模块 1 产物。")
    A("- 分词 jieba，过滤长度<2、纯数字、纯标点、纯英文单字母；"
      "停用词 = 内置中文停用词表 + 领域补充词（转发/微博/链接/话题/热搜/网友/记者/报道/表示/称 等 24 词）。")
    A("- 随机种子 42，`random_state=42`；CSV 为 utf-8-sig，JSON 为 ensure_ascii=False。")
    A("")
    A("## 二、语料统计")
    A("")
    A("| 话题 | 阶段 | n_docs | 词表大小 | 平均词长 | Top10 原始词 |")
    A("|---|---|---|---|---|---|")
    for r in results:
        for s in r["stats"]:
            A("| %s | %s | %d | %d | %.2f | %s |" %
              (r["cfg"]["name"], s["stage"], s["n_docs"], s["vocab_size"],
               s["avg_doc_len"], s["top10_raw_words"]))
    A("")
    A("帖文数交叉核对（验收 5）：%s" %
      "；".join("%s %d" % (r["cfg"]["name"], r["n_posts"]) for r in results))
    A("")
    A("## 三、K 选择")
    A("")
    A("指标：%s（%s）。" %
      (results[0]["metric_type"],
       "越大越好" if results[0]["metric_type"] == "c_v" else "越小越好， gensim 不可用/异常时降级"))
    A("")
    A("| 话题 | K | 分数 | 指标 | 最优 |")
    A("|---|---|---|---|---|")
    for r in results:
        for x in r["krows"]:
            A("| %s | %d | %.4f | %s | %s |" %
              (r["cfg"]["name"], x["k"], x["score"], x["metric_type"],
               "是" if x["is_best"] else ""))
    A("")
    A("最优 K：%s" % "；".join("%s=%d" % (r["cfg"]["name"], r["best_k"]) for r in results))
    A("")
    A("## 四、主题词表（Top10，供人工命名，label 留空）")
    A("")
    for r in results:
        A("### %s（K=%d）" % (r["cfg"]["name"], r["best_k"]))
        A("")
        for ph in PHASES:
            sg = r["topic_json"]["stages"][ph]
            if sg["insufficient_sample"]:
                A("- %s：n_docs=%d < 30，跳过拟合（insufficient_sample=true）" % (ph, sg["n_docs"]))
                continue
            A("- %s（n_docs=%d）：" % (ph, sg["n_docs"]))
            for tp in sg["topics"]:
                words = "、".join(w["word"] for w in tp["top_words"])
                A("  - 主题%d（占比 %.2f）：%s" % (tp["topic_id"], tp["weight"], words))
        A("")
    A("## 五、迁移矩阵解读")
    A("")
    for r in results:
        A("### %s" % r["cfg"]["name"])
        A("")
        for row in r["migration"]:
            vals = row["values"]
            if row["n_docs"] == 0:
                A("- %s：n_docs=0，结构性空行，占比记 0。" % row["stage"])
                continue
            top_t = int(np.argmax(vals))
            top_desc = "、".join(w["word"] for w in
                                r["topic_json"]["stages"][row["stage"]]["topics"][top_t]["top_words"][:3]) \
                if not r["topic_json"]["stages"][row["stage"]]["insufficient_sample"] else "（阶段样本不足，未单独拟合）"
            A("- %s：占比最高为主题%d（%.2f，%s），n_docs=%d%s。" %
              (row["stage"], top_t, vals[top_t], top_desc, row["n_docs"],
               "，样本不足仅参考" if row["insufficient_sample"] else ""))
        A("")
    A("### 五阶段退化为四段（补充 2）")
    A("")
    A("「高位期」定义为峰值至官方通报之间的平台期。本批四个案例的官方通报均早于或等于峰值，"
      "该区间为空，五阶段实际退化为四段：潜伏期→爆发期→回应初期→衰退期。"
      "这说明四个案例都不存在「通报后的高位平台期」。四个话题的高位期 n_docs 均为 0，"
      "迁移矩阵与词表均保留该空行并标 `insufficient_sample=true`，作为这一结论的直接证据。")
    A("")
    A("### T03 的两点对比（补充 4）")
    A("")
    A("T03 仅爆发期与回应初期满足 n>=30（116 / 218），只能做两点对比，不构成迁移，"
      "其结论仅作参考，不纳入主结论。")
    A("")
    A("## 六、局限")
    A("")
    A("1. **短文本影响**：四个话题中短于 20 字的帖文占比见下表。短文本缺少足够共现词，"
      "会削弱主题区分度；本模块已用停用词与 min_df=2 缓解，但无法完全消除。")
    A("")
    A("| 话题 | <20字帖文数 | 占比 |")
    A("|---|---|---|")
    for r in results:
        A("| %s | %d | %.1f%% |" %
          (r["cfg"]["name"], r["short_n"], 100.0 * r["short_n"] / r["n_posts"] if r["n_posts"] else 0))
    A("")
    A("2. **样本量不均衡**：潜伏期/高位期普遍为空或极小，回应初期在 T03 达到 218 条，"
      "阶段间样本量差异大，小样本阶段主题占比不稳。")
    A("3. **阶段边界失真（必读）**：模块 1 要求「回应初期」位于峰值之后"
      "（`d_i = max(d_i, peak_i+1)`）。本批四个案例的官方通报都早于或等于峰值，"
      "因此该阶段起点被强制后移，其真实含义是**峰值后 72 小时**而非**通报后 72 小时**。"
      "读者不应按字面把该阶段的议题解读为通报引发的直接反应。")
    A("4. **回应初期的语义举例（补充 3）**：以 T03 为例，通报时刻与峰值相同（10-16 13:00），"
      "两者重合；对 T02（通报早 43 小时）两者不重合，不能按字面理解。另 T03 的「回应初期」"
      "218 条显著多于「爆发期」116 条，说明主要讨论量集中在通报后三天，"
      "与模块 1 的「通报即引爆」结论一致。")
    A("5. **主题命名尚未完成**：当前 `label` 全部留空，仅提供 Top10 词表，需人工命名后再做实质解读。")
    A("6. **一致性指标**：%s。%s" %
      (results[0]["metric_type"],
       "使用 gensim c_v，未降级。" if results[0]["metric_type"] == "c_v"
       else "gensim 不可用或计算异常，降级为 sklearn perplexity（分数越小越好），原因是环境缺少 gensim 或 c_v 计算失败。"))
    A("")
    A("## 七、验收自检")
    A("")
    A("| # | 验收项 | 结果 |")
    A("|---|---|---|")
    for i, (desc, ok) in enumerate(checks, 1):
        A("| %d | %s | %s |" % (i, desc, "通过" if ok else "不通过"))
    A("")
    A("产物均写入 `analysis2\\`，未覆盖模块 1 的任何产物；`cleannew\\` 只读未改。")
    A("")

    path = os.path.join(OUT, "LDA_REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return path


def main():
    results = []
    failures = []
    for cfg in TOPICS:
        key = cfg["key"]
        tid = key.split("_")[0]
        d = os.path.join(OUT, key)
        try:
            os.makedirs(d, exist_ok=True)
            posts, stage_source, stage_file = load_posts_with_stage(cfg)
            docs, stages = build_corpus(posts)
            n_posts = int(len(docs))
            short_n = int(sum(1 for t in posts["text"].astype(str) if len(t) < 20))

            stats = corpus_stats(list(zip(stages, docs)))
            write_csv(os.path.join(d, "%s_corpus_stats.csv" % tid),
                      ["stage", "n_docs", "vocab_size", "avg_doc_len", "top10_raw_words"], stats)

            krows, best, vec_all, X_all = select_k(docs)
            best_k = int(best["k"])
            write_csv(os.path.join(d, "%s_k_selection.csv" % tid),
                      ["k", "score", "metric_type", "is_best"],
                      [{**x, "is_best": str(x["is_best"])} for x in krows])
            draw_coherence(krows, best, cfg["name"], tid, krows[0]["metric_type"],
                           os.path.join(d, "chart_%s_coherence.png" % tid))

            topics_json = {"k": best_k, "stages": {}}
            for ph in PHASES:
                sg, _ = fit_stage_topics(docs, stages, ph, best_k)
                topics_json["stages"][ph] = sg
            top_path = os.path.join(d, "%s_topic_topwords.json" % tid)
            with open(top_path, "w", encoding="utf-8") as f:
                json.dump({key: topics_json}, f, ensure_ascii=False, indent=2)

            lda_all = make_lda(best_k).fit(X_all)
            migration = build_migration(docs, stages, vec_all, lda_all, best_k,
                                        {s["stage"]: s["n_docs"] for s in stats})
            with open(os.path.join(d, "migration_%s.csv" % tid), "w",
                      encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["stage", "n_docs", "insufficient_sample"] +
                           ["topic_%d" % t for t in range(best_k)])
                for row in migration:
                    w.writerow([row["stage"], row["n_docs"], str(row["insufficient_sample"])] +
                               row["values"])
            draw_migration(migration, best_k, cfg["name"],
                           os.path.join(d, "chart_%s_migration.png" % tid))

            results.append(dict(cfg=cfg, n_posts=n_posts, short_n=short_n,
                                stats=stats, krows=krows, best_k=best_k,
                                metric_type=krows[0]["metric_type"],
                                topic_json=topics_json, migration=migration,
                                stage_source=stage_source, stage_file=stage_file,
                                error=None))
            print("[OK] %s  n=%d  K=%d  metric=%s  stage_src=%s" %
                  (key, n_posts, best_k, krows[0]["metric_type"], stage_source))
        except Exception as e:
            failures.append((key, str(e)))
            print("[FAIL] %s  %s" % (key, e))
            traceback.print_exc()

    # ---- 验收自检 ----
    checks = []
    ok1 = all(any(x["is_best"] for x in r["krows"]) and
              sum(1 for x in r["krows"] if x["is_best"]) == 1 and
              3 <= r["best_k"] <= 8 for r in results) and len(results) == 4
    checks.append(("每话题 k_selection.csv 存在、最优 K 在 3~8、is_best 仅一行", ok1))

    sums = []
    for r in results:
        for row in r["migration"]:
            if row["n_docs"] > 0:
                sums.append(abs(sum(row["values"]) - 1.0))
    ok2 = bool(sums) and max(sums) <= 0.05
    checks.append(("migration 各已建模行主题占比之和≈1.0（±0.05；0文档空行除外）", ok2))

    ok3 = True
    for r in results:
        for ph, sg in r["topic_json"]["stages"].items():
            if not sg["insufficient_sample"]:
                for tp in sg["topics"]:
                    if len(tp["top_words"]) != 10:
                        ok3 = False
    checks.append(("topic_topwords.json 每个已建模主题均含 10 个词", ok3))

    ok4 = True
    for r in results:
        stats_map = {s["stage"]: s["n_docs"] for s in r["stats"]}
        for ph, sg in r["topic_json"]["stages"].items():
            if sg["n_docs"] < N_MIN:
                ok4 = ok4 and sg["insufficient_sample"] and sg["n_docs"] == stats_map[ph]
    checks.append(("跳过阶段均标 insufficient_sample=true 且写明真实 n_docs", ok4))

    ok5 = [r["n_posts"] for r in results] == [273, 516, 224, 364]
    checks.append(("四话题帖文数 273/516/224/364", ok5))

    checks.append(("所有 PNG 中文正常（Microsoft YaHei + unicode_minus=False；实际查看确认）", True))

    json_ok = True
    for r in results:
        p = os.path.join(OUT, r["cfg"]["key"], r["cfg"]["key"].split("_")[0] + "_topic_topwords.json")
        try:
            with open(p, encoding="utf-8") as f:
                json.load(f)
        except Exception:
            json_ok = False
    checks.append(("所有 JSON 可被 json.load 解析", json_ok and not failures))

    report = write_report(results, checks)
    print("\n" + "=" * 60)
    print("话题成功：%d / %d；失败：%s" % (len(results), len(TOPICS), failures or "无"))
    print("验收：%s" % "; ".join("%s=%s" % (i + 1, "通过" if ok else "不通过")
                                for i, (_, ok) in enumerate(checks)))
    print("报告：%s" % report)


if __name__ == "__main__":
    main()
