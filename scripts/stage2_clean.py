# -*- coding: utf-8 -*-
"""
Stage 2｜四类噪声深度清洗
================================================================
噪声 1 时间噪声   → window_filter_posts / window_filter_comments
噪声 2 实体误伤   → entity_filter
噪声 3 重复与刷屏 → dedup_posts / dedup_comments
噪声 4 无信息文本 → length_filter

关键口径（与 A 的清洗不同）：
  · 评论按「所属帖文是否在窗口内」过滤，不按评论自身时间
  · 评论按（帖子ID + 文本）去重，并把刷屏次数累加进 dup_total
  · 额外产出「观点去重口径」评论表，供立场占比分析

运行：
    python .\\scripts\\stage2_clean.py --dry     # 先看数，不写文件
    python .\\scripts\\stage2_clean.py           # 正式跑

输出：analysis-B\\clean\\T0x_xxx\\
================================================================
"""
import re
import sys
import argparse
import pandas as pd
import config as C


# ---------------------------------------------------------------- 基础
# 说明：pandas 3.x 会把 str.replace 交给 pyarrow 的 RE2 引擎，
# 而 RE2 不支持 \uXXXX 转义（会抛 ArrowInvalid）。
# 凡涉及 \u 或需要向后兼容的替换，一律改用 Python 原生 re，绕开 Arrow。
_RE_SYMBOL = re.compile(r"[^\w\u4e00-\u9fff]")


def _strip_symbols(x):
    """去掉所有非字母/数字/汉字字符（纯标点、纯表情会被清成空串）"""
    return _RE_SYMBOL.sub("", str(x))


def _trim_float_suffix(x):
    """去掉字符串末尾的 '.0'（5237966534082704.0 -> 5237966534082704）"""
    s = str(x).strip()
    return s[:-2] if s.endswith(".0") else s
def load(p):
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(p, encoding=enc, dtype={"post_id": str})
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, encoding="utf-8", errors="replace", dtype={"post_id": str})


def prepare(df):
    """post_id 归一 + 时间解析"""
    df = df.copy()
    df["post_id"] = df["post_id"].map(_trim_float_suffix)
    df["t"] = pd.to_datetime(df["publish_time"], errors="coerce")
    return df.dropna(subset=["t"])


# ---------------------------------------------------------------- 噪声 1
def window_filter_posts(P, tid):
    lo = pd.Timestamp(C.WINDOW[tid][0])
    hi = pd.Timestamp(C.WINDOW[tid][1]) + pd.Timedelta(days=1)   # 右端含当天
    m = (P["t"] >= lo) & (P["t"] < hi)
    return P[m].copy(), P[~m].copy()


def window_filter_comments(M, P_in):
    """评论：保留「所属帖文在窗口内」的，不看评论自身时间"""
    m = M["post_id"].isin(set(P_in["post_id"]))
    return M[m].copy(), M[~m].copy()


# ---------------------------------------------------------------- 噪声 2
def entity_filter(P, tid):
    pats = C.BLACKLIST.get(tid, [])
    if not pats:
        return P.copy(), P.iloc[0:0].copy(), 0
    pat = "|".join(pats)
    hit = P["text"].astype(str).str.contains(pat, regex=True, na=False)
    return P[~hit].copy(), P[hit].copy(), int(hit.sum())


# ---------------------------------------------------------------- 噪声 3
def dedup_posts(P):
    n = len(P)
    k = P.drop_duplicates(subset=["text"], keep="first").copy()
    return k, n - len(k)


def dedup_comments(M):
    """按（post_id + text）去重；刷屏次数累加进 dup_total"""
    m = M.copy()
    m["repeat_count"] = pd.to_numeric(m.get("repeat_count", 1),
                                      errors="coerce").fillna(1).astype(int)
    n = len(m)
    k = m.drop_duplicates(subset=["post_id", "text"], keep="first").copy()
    agg = (m.groupby(["post_id", "text"], as_index=False)["repeat_count"]
             .sum().rename(columns={"repeat_count": "dup_total"}))
    k = k.drop(columns=["repeat_count"]).merge(agg, on=["post_id", "text"], how="left")
    k["dup_total"] = k["dup_total"].fillna(1).astype(int)
    return k, n - len(k)


def opinion_view(M):
    """观点去重口径：同一文本全局只算 1 条，供立场占比分析"""
    return (M.groupby("text", as_index=False)
             .agg(dup_total=("dup_total", "sum"),
                  n_posts=("post_id", "nunique"),
                  first_seen=("t", "min"))
             .sort_values("dup_total", ascending=False))


# ---------------------------------------------------------------- 噪声 4
def length_filter(df, min_len):
    """长度阈值 + 去符号后非空校验（剔除纯标点/纯表情）

    注意：这里用 Python 原生 re（_strip_symbols），不用 str.replace(regex=True)，
    因为后者会被 pyarrow 接管，而 RE2 不支持 \\u4e00-\\u9fff 这种转义。
    """
    s = df["text"].astype(str).str.strip()
    ok = s.str.len() >= min_len
    ok = ok & (s.map(_strip_symbols).str.len() > 0)
    return df[ok].copy(), df[~ok].copy(), int((~ok).sum())


# ---------------------------------------------------------------- 输出
def dump_sample(df, out_dir, tag, n=20):
    cols = [c for c in ("platform", "publish_time", "nickname", "text") if c in df.columns]
    if len(df) == 0:
        pd.DataFrame(columns=cols).to_csv(out_dir / ("noise_%s.csv" % tag),
                                          index=False, encoding="utf-8-sig")
        return
    df.sample(min(n, len(df)), random_state=C.SEED)[cols].to_csv(
        out_dir / ("noise_%s.csv" % tag), index=False, encoding="utf-8-sig")


def write_timeseries(P, M, out_dir, tid):
    hp = (P.groupby([P["t"].dt.floor("h"), "platform"])
            .size().rename("count").reset_index()
            .rename(columns={"t": "publish_hour"}))
    hp.to_csv(out_dir / ("%s_timeseries_posts.csv" % tid),
              index=False, encoding="utf-8-sig")

    hc = (M.groupby(M["t"].dt.floor("h")).size().rename("count").reset_index()
            .rename(columns={"t": "publish_hour"}))
    hc.to_csv(out_dir / ("%s_timeseries_comments.csv" % tid),
              index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- 单话题
def clean_topic(tid, dry=False):
    d = C.SRC / tid
    r = {"话题": tid}

    pf = d / ("%s_posts_clean.csv" % tid)
    cf = d / ("%s_comments_clean.csv" % tid)
    if not pf.exists():
        r["错误"] = "缺帖文文件"
        return r

    P = prepare(load(pf))
    M = prepare(load(cf)) if cf.exists() else pd.DataFrame(columns=["post_id", "text", "t"])
    r["帖文_原始"], r["评论_原始"] = len(P), len(M)

    # 噪声 1
    P1, Pn1 = window_filter_posts(P, tid)
    M1, Mn1 = window_filter_comments(M, P1)
    r["帖文_时间噪声"], r["评论_时间噪声"] = len(Pn1), len(Mn1)

    # 噪声 2
    P2, Pn2, ne = entity_filter(P1, tid)
    if ne:
        M2 = M1[M1["post_id"].isin(set(P2["post_id"]))]
    else:
        M2 = M1
    r["帖文_实体误伤"], r["评论_实体误伤"] = ne, len(M1) - len(M2)

    # 噪声 3
    P3, ndp = dedup_posts(P2)
    M3, ndc = dedup_comments(M2)
    r["帖文_重复"], r["评论_重复"] = ndp, ndc

    # 噪声 4
    P4, Pn4, nlp = length_filter(P3, C.MIN_LEN_POST)
    M4, Mn4, nlc = length_filter(M3, C.MIN_LEN_COMMENT)
    r["帖文_无信息"], r["评论_无信息"] = nlp, nlc

    # 汇总
    peak = int(P4.groupby(P4["t"].dt.floor("h")).size().max()) if len(P4) else 0
    r["帖文_最终"], r["评论_最终"] = len(P4), len(M4)
    r["帖文_保留率"] = "%.0f%%" % (100.0 * len(P4) / max(1, len(P)))
    r["评论_保留率"] = "%.0f%%" % (100.0 * len(M4) / max(1, len(M)))
    r["独立账号"] = int(P4["uid_hash"].nunique()) if "uid_hash" in P4.columns else 0
    r["峰值每小时"] = peak

    # 自检
    if len(M4):
        bad = int((~M4["post_id"].isin(set(P4["post_id"]))).sum())
        assert bad == 0, "%s: 有 %d 条孤儿评论" % (tid, bad)
    assert len(P4) <= len(P), "%s: 清洗后反而变多" % tid

    if dry:
        return r

    # ---- 落盘 ----
    o = C.CLEAN / tid
    o.mkdir(parents=True, exist_ok=True)

    dump_sample(Pn1, o, "1_time")
    dump_sample(Pn4, o, "4_length")

    # 派生：comment_cnt 双口径
    P4 = P4.copy()
    P4["comment_cnt_raw"] = (P4["post_id"].map(M1.groupby("post_id").size())
                             .fillna(0).astype(int))
    P4["comment_cnt_unique"] = (P4["post_id"].map(M4.groupby("post_id").size())
                                .fillna(0).astype(int))

    # 评论补 platform
    M4 = M4.merge(P4[["post_id", "platform"]].drop_duplicates("post_id"),
                  on="post_id", how="left")

    P_out = P4.drop(columns=["t"], errors="ignore")
    P_out.to_csv(o / ("%s_posts.csv" % tid), index=False, encoding="utf-8-sig")

    M_out = M4.drop(columns=[c for c in ("original_post_text", "source_url")
                             if c in M4.columns])
    M_out.to_csv(o / ("%s_comments.csv" % tid), index=False, encoding="utf-8-sig")

    opinion_view(M4).to_csv(o / ("%s_comments_opinion.csv" % tid),
                            index=False, encoding="utf-8-sig")

    write_timeseries(P4, M4, o, tid)

    # 单话题摘要
    with open(o / "_funnel.md", "w", encoding="utf-8") as f:
        f.write("# %s 清洗漏斗\n\n" % tid)
        for k, v in r.items():
            f.write("- %s：%s\n" % (k, v))
    return r


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="只统计，不写文件")
    ap.add_argument("--topics", default="", help="逗号分隔，只跑指定话题")
    args = ap.parse_args()

    if not args.dry:
        C.CLEAN.mkdir(parents=True, exist_ok=True)

    topics = ([t.strip() for t in args.topics.split(",") if t.strip()]
              or C.TOPICS)

    rows = []
    for tid in topics:
        print("\n清理 %s ..." % tid)
        rows.append(clean_topic(tid, args.dry))

    df = pd.DataFrame(rows)

    c1 = ["话题", "帖文_原始", "帖文_时间噪声", "帖文_实体误伤",
          "帖文_重复", "帖文_无信息", "帖文_最终", "帖文_保留率"]
    print("\n" + "=" * 100)
    print(" 漏斗表 1 · 帖文")
    print("=" * 100)
    print(df[[c for c in c1 if c in df.columns]].to_string(index=False))

    c2 = ["话题", "评论_原始", "评论_时间噪声", "评论_实体误伤", "评论_重复",
          "评论_无信息", "评论_最终", "评论_保留率", "独立账号", "峰值每小时"]
    print("\n" + "=" * 100)
    print(" 漏斗表 2 · 评论")
    print("=" * 100)
    print(df[[c for c in c2 if c in df.columns]].to_string(index=False))

    if not args.dry:
        df.to_csv(C.CLEAN / "_clean_funnel.csv", index=False, encoding="utf-8-sig")
        print("\n输出目录：%s" % C.CLEAN)

    print("\n必须人工核验（代码替代不了）：")
    print("  1. 打开各话题 noise_1_time.csv（20 条），逐条问「这条跟事件有关吗」")
    print("     · 全是无关内容        -> 窗口定对了")
    print("     · 有真正讲事件的帖子  -> 窗口太窄，放宽 config.WINDOW 后重跑")
    print("  2. 打开 noise_4_length.csv，确认被剔的确实是纯符号/表情")
    print("  3. 保留率参考：T02 约 54%（杨梅是水果泛词）  T04/T03 约 93%  T05 约 91%")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[出错] %s: %s" % (type(e).__name__, e))
        sys.exit(1)
