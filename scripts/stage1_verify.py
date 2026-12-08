# -*- coding: utf-8 -*-
"""
Stage 1｜A 交付数据验收（8 项检查 x 4 话题）
================================================================
方法：数据剖析 + 完整性校验 + 参照完整性校验 + 有效性与统计功效检查
检查项：
  1 行数真实性（len(df) vs 文件行数）
  2 必需列完整性
  3 关键字段填充率
  4 常量列检测（零方差 = 字段失效）
  5 主外键完整性（孤儿评论 = 0）
  6 时间有效性（解析失败率）
  7 量级与统计功效（窗口内帖文、峰值/小时、评论覆盖）
  8 重复与复读（重复文本率、repeat_count 最大值）

运行：python .\\scripts\\stage1_verify.py
输出：analysis-B\\audit\\A_ACCEPTANCE.md
================================================================
"""
import sys
import pandas as pd
import config as C


def load(p):
    """读 CSV：兼容 BOM / GBK，post_id 强制为字符串"""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(p, encoding=enc, dtype={"post_id": str})
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, encoding="utf-8", errors="replace", dtype={"post_id": str})


def norm_id(s: pd.Series) -> pd.Series:
    """去掉浮点尾巴：5237966534082704.0 -> 5237966534082704

    不用 str.replace(regex=True) —— pandas 3.x 会交给 pyarrow 的 RE2 引擎，
    在部分版本上对转义序列支持不一致。这里用逐元素字符串处理，最稳。
    """
    def _trim(x):
        t = str(x).strip()
        return t[:-2] if t.endswith(".0") else t
    return s.map(_trim)


def blank_rate(s: pd.Series) -> float:
    return (s.isna() | s.astype(str).str.strip().isin(["", "nan", "None"])).mean()


def file_lines(p) -> int:
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def verify_topic(tid: str) -> dict:
    d = C.SRC / tid
    r = {"话题": tid}

    pf = d / f"{tid}_posts_clean.csv"
    cf = d / f"{tid}_comments_clean.csv"

    if not pf.exists():
        r["结论"] = "缺帖文文件"
        return r

    P = load(pf)
    P["post_id"] = norm_id(P["post_id"])

    # ---- 检查 1：行数真实性 ----
    n = file_lines(pf)
    r["真实条数"] = len(P)
    r["文件行数"] = n
    r["检查1_行数"] = "警告-内嵌换行" if (n - 1) > len(P) * 1.05 else "通过"

    # ---- 检查 2：必需列 ----
    miss = [c for c in C.REQUIRED_POST if c not in P.columns]
    r["检查2_必需列"] = "通过" if not miss else "缺列:" + ",".join(miss)

    # ---- 检查 3：填充率 ----
    uid_fill = 1 - blank_rate(P["uid_hash"]) if "uid_hash" in P.columns else 0.0
    txt_fill = 1 - blank_rate(P["text"]) if "text" in P.columns else 0.0
    r["uid填充率"] = "%.0f%%" % (uid_fill * 100)
    r["text填充率"] = "%.0f%%" % (txt_fill * 100)
    r["检查3_填充率"] = ("通过" if (uid_fill >= C.TH["uid_fill_min"] and txt_fill >= 0.99)
                        else "不通过")

    # ---- 检查 4：常量列（零方差） ----
    consts = []
    for c in C.CONST_WATCH:
        if c in P.columns:
            u = P[c].astype(str).unique()
            if len(u) <= 1:
                consts.append("%s=%s" % (c, u[0] if len(u) else "空"))
    r["检查4_常量列"] = "; ".join(consts) if consts else "无"

    # ---- 检查 6：时间有效性 ----
    t = pd.to_datetime(P["publish_time"], errors="coerce")
    fail = float(t.isna().mean())
    r["时间解析失败"] = "%.1f%%" % (fail * 100)
    r["检查6_时间"] = "通过" if fail <= C.TH["time_fail_max"] else "不通过"
    if t.notna().any():
        r["时间跨度"] = "%s~%s" % (t.min().strftime("%Y-%m-%d"),
                                   t.max().strftime("%Y-%m-%d"))

    # ---- 检查 7：量级与峰值 ----
    lo = pd.Timestamp(C.WINDOW[tid][0])
    hi = pd.Timestamp(C.WINDOW[tid][1]) + pd.Timedelta(days=1)
    mask = (t >= lo) & (t < hi)
    r["窗口内帖文"] = int(mask.sum())
    r["保留率"] = "%.0f%%" % (100.0 * mask.sum() / max(1, len(P)))
    peak = int(t[mask].dt.floor("h").value_counts().max()) if mask.any() else 0
    r["峰值每小时"] = peak
    ok7 = (r["窗口内帖文"] >= C.TH["posts_min"]) and (peak >= C.TH["peak_hour_min"])
    r["检查7_量级"] = "通过" if ok7 else "偏薄"

    # ---- 检查 8：重复与复读 ----
    dup = float(P["text"].astype(str).duplicated().mean()) if "text" in P.columns else 0.0
    r["重复文本率"] = "%.1f%%" % (dup * 100)
    r["检查8_重复"] = "通过" if dup <= C.TH["dup_rate_max"] else "偏高"

    # ---- 检查 5：外键完整性（评论侧） ----
    if cf.exists():
        M = load(cf)
        M["post_id"] = norm_id(M["post_id"])
        orphan = int((~M["post_id"].isin(set(P["post_id"]))).sum())
        cover = M["post_id"].nunique() / max(1, len(P))
        r["评论条数"] = len(M)
        r["孤儿评论"] = orphan
        r["评论覆盖率"] = "%.0f%%" % (cover * 100)
        r["检查5_外键"] = "通过" if orphan == 0 else "不通过(%d条)" % orphan
        r["检查5_覆盖"] = "通过" if cover >= C.TH["cmt_cover_min"] else "偏低"
        if "repeat_count" in M.columns:
            rc = pd.to_numeric(M["repeat_count"], errors="coerce").fillna(1)
            r["最大复读"] = int(rc.max())
            r["复读大于1占比"] = "%.0f%%" % (100.0 * (rc > 1).mean())
    else:
        r["检查5_外键"] = "缺评论文件"

    # ---- 三档结论 ----
    hard_bad = (r.get("检查3_填充率") != "通过"
                or r.get("检查6_时间") != "通过"
                or r.get("检查5_外键", "").startswith("不通过")
                or str(r.get("检查2_必需列", "")).startswith("缺列"))
    soft_bad = (r.get("检查7_量级") != "通过"
                or r.get("检查5_覆盖") != "通过"
                or r.get("检查8_重复") != "通过")
    r["结论"] = "不合格" if hard_bad else ("有条件合格" if soft_bad else "合格")
    return r


def main():
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    rows, md = [], [
        "# A 交付数据验收报告", "",
        "方法：数据剖析（data profiling）+ 完整性校验 + 参照完整性校验 + 有效性与统计功效检查", "",
        "结论分三档：合格 / 有条件合格 / 不合格", "",
        "硬性项（不合格需退回）：uid 填充率、时间解析失败率、孤儿评论、必需列",
        "软性项（警告，写进局限即可）：窗口内帖文、峰值/小时、评论覆盖、重复文本率", "",
    ]

    for tid in C.TOPICS:
        print("\n" + "=" * 86)
        print("  " + tid)
        print("=" * 86)
        r = verify_topic(tid)
        rows.append(r)

        if "真实条数" in r:
            print("  [1] 真实条数 %d（文件 %d 行）   %s" %
                  (r["真实条数"], r["文件行数"], r["检查1_行数"]))
            print("  [2] 必需列 %s" % r["检查2_必需列"])
            print("  [3] 填充率 uid %s / text %s   %s" %
                  (r["uid填充率"], r["text填充率"], r["检查3_填充率"]))
            print("  [4] 常量列 %s   <- 只有1个取值=字段失效" % r["检查4_常量列"])
            print("  [5] 评论 %s 条  孤儿 %s  %s  覆盖 %s %s" %
                  (r.get("评论条数", "-"), r.get("孤儿评论", "-"), r.get("检查5_外键", "-"),
                   r.get("评论覆盖率", "-"), r.get("检查5_覆盖", "")))
            print("  [6] 时间 解析失败 %s %s  跨度 %s" %
                  (r.get("时间解析失败", "-"), r.get("检查6_时间", "-"),
                   r.get("时间跨度", "-")))
            print("  [7] 窗口内 %s 条  峰值/小时 %s  %s" %
                  (r.get("窗口内帖文", "-"), r.get("峰值每小时", "-"),
                   r.get("检查7_量级", "-")))
            print("  [8] 重复文本 %s %s   最大复读 %s" %
                  (r.get("重复文本率", "-"), r.get("检查8_重复", "-"),
                   r.get("最大复读", "-")))
        print("  >>> 结论：%s" % r["结论"])

        md.append("\n## %s · %s\n" % (tid, r["结论"]))
        for k, v in r.items():
            if k not in ("话题", "结论"):
                md.append("- %s：%s" % (k, v))

    df = pd.DataFrame(rows)
    cols = [c for c in ["话题", "真实条数", "窗口内帖文", "峰值每小时", "评论条数",
                        "评论覆盖率", "孤儿评论", "检查3_填充率", "结论"] if c in df.columns]

    print("\n" + "=" * 86)
    print("  汇总")
    print("=" * 86)
    print(df[cols].to_string(index=False))

    md.append("\n## 汇总\n\n```\n" + df[cols].to_string(index=False) + "\n```\n")
    out = C.AUDIT / "A_ACCEPTANCE.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n  报告已写入：%s" % out)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[出错] %s: %s" % (type(e).__name__, e))
        sys.exit(1)
