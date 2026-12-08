# -*- coding: utf-8 -*-
"""
Stage 4｜阶段划分 + 六项指标 + 归一化曲线
================================================================
前置：
    analysis-B\\topics_index.csv  必须存在（含 event_date / debunk_date）
    stage3_label.py 已产出 *_posts_labeled.csv / *_comments_labeled.csv

运行：python .\\scripts\\stage4_analyze.py

输出：
    analysis-B\\analysis\\metrics.json   6 项指标 x 4 话题
    analysis-B\\analysis\\curves.json    4 条归一化曲线
================================================================
"""
import sys
import json
import numpy as np
import pandas as pd
import config as C


# ---------------------------------------------------------------- 元信息
def load_index():
    f = C.BASE / "topics_index.csv"
    if not f.exists():
        # 四个案例均为已被官方通报确认的真实事件 → is_rumor = 0
        tpl = pd.DataFrame([
            {"topic_id": t.split("_")[0], "topic_name": t.split("_", 1)[1],
             "category": "食品安全", "is_rumor": 0,
             "event_date": "", "official_response_date": "",
             "response_source": "", "response_type": "", "note": ""}
            for t in C.TOPICS])
        tpl.to_csv(f, index=False, encoding="utf-8-sig")
        print("已生成模板：%s" % f)
        print("请填好 event_date（事件首发日）与 official_response_date（官方通报日）后重跑。")
        sys.exit(1)

    idx = pd.read_csv(f, encoding="utf-8-sig", dtype=str).fillna("")
    return {("%s_%s" % (r["topic_id"], r["topic_name"])): r
            for _, r in idx.iterrows()}


def parse_ts(s):
    s = str(s).strip()
    if not s:
        return None
    t = pd.to_datetime(s, errors="coerce")
    return None if pd.isna(t) else t


# ---------------------------------------------------------------- 时序
def hourly(P):
    s = P.set_index(P["t"].dt.floor("h")).sort_index()
    return s.groupby(level=0).size().rename("count")


# ---------------------------------------------------------------- 阶段
def split_stages(ts, resp_ts):
    """五段：潜伏 / 爆发 / 高位 / 回应初期 / 衰退。切分点全部由数据决定。"""
    v = ts.values.astype(float)
    idx = ts.index
    peak_i = int(np.argmax(v))
    peak_v = float(v[peak_i])

    thr = C.PEAK_THRESHOLD * peak_v
    pre = np.where(v[:peak_i + 1] >= thr)[0]
    t0 = int(pre[0]) if len(pre) else 0

    if resp_ts is not None:
        d_i = int(idx.searchsorted(resp_ts))
    else:
        d_i = int(min(peak_i + C.DEBUNK_WINDOW_H, len(idx) - 1))
    d_i = max(d_i, peak_i + 1)

    labels = np.full(len(v), "衰退期", dtype=object)
    labels[:t0] = "潜伏期"
    labels[t0:peak_i + 1] = "爆发期"
    labels[peak_i + 1:d_i] = "高位期"
    labels[d_i:min(d_i + C.DEBUNK_WINDOW_H, len(v))] = "回应初期"

    stage_map = pd.Series(labels, index=idx)

    seg = []
    def add(name, a, b):
        if b > a:
            seg.append({"phase": name,
                        "start": idx[a].strftime("%Y-%m-%d %H:%M"),
                        "end": idx[b - 1].strftime("%Y-%m-%d %H:%M"),
                        "hours": int(b - a),
                        "count": int(v[a:b].sum())})
    add("潜伏期", 0, t0)
    add("爆发期", t0, peak_i + 1)
    add("高位期", peak_i + 1, d_i)
    add("回应初期", d_i, min(d_i + C.DEBUNK_WINDOW_H, len(idx)))
    add("衰退期", min(d_i + C.DEBUNK_WINDOW_H, len(idx)), len(idx))

    return seg, stage_map, t0, peak_i, peak_v


# ---------------------------------------------------------------- 指标
def half_life(ts, peak_i):
    v = ts.values.astype(float)
    t = ts.index
    half = 0.5 * v[peak_i]
    after = np.where(v[peak_i:] <= half)[0]
    if len(after):
        return float((t[peak_i + after[0]] - t[peak_i]) / pd.Timedelta(hours=1)), False
    k = int(min(peak_i + 24, len(v) - 1))
    if k - peak_i < 3:
        return None, True
    x = np.arange(peak_i, k)
    y = np.log(np.maximum(v[peak_i:k], 1e-6))
    slope = float(np.polyfit(x, y, 1)[0])
    if slope >= 0:
        return None, True
    return float(np.log(2) / -slope), True


def concentration(P):
    p = P.copy()
    p["interact"] = (pd.to_numeric(p.get("like_cnt", 0), errors="coerce").fillna(0)
                     + pd.to_numeric(p.get("repost_cnt", 0), errors="coerce").fillna(0))
    g = p.groupby("uid_hash")["interact"].sum()
    n = max(1, int(len(g) * 0.01))
    return {"value": round(float(g.nlargest(n).sum() / max(1, g.sum())), 4),
            "top_n_accounts": n, "total_accounts": int(len(g))}


def discussion_depth(P, M):
    depth = M.groupby("post_id").size()
    if len(depth) == 0:
        return {"cmt_per_post_median": 0.0, "cmt_post_ratio": 0.0,
                "top10pct_cmt_share": None}
    top = max(1, int(len(depth) * 0.10))
    return {"cmt_per_post_median": float(depth.median()),
            "cmt_post_ratio": round(len(M) / max(1, len(P)), 2),
            "top10pct_cmt_share": round(float(depth.nlargest(top).sum()
                                             / max(1, depth.sum())), 4)}


def response_ratio(Mlab, resp_ts):
    """官方回应前后：批评 → 认可 的转向比

    语义（舆情分析框架）：
      分子 = 回应后 72h 内 approve_response（肯定官方处置）的条数
      分母 = 回应前 72h 内 blame_business + blame_regulator（批评）的条数
      value > 0 表示「回应后出现了认可」，越大说明回应越能扭转态度

    另附 volume_decay：回应前后声量衰减率，直接回答「回应有没有压住舆情」
    """
    empty = {"value": None, "numerator": None, "denominator": None,
             "volume_decay": None, "reason": None}
    if resp_ts is None:
        empty["reason"] = "未填 official_response_date"
        return empty
    if Mlab is None or "stance" not in Mlab.columns or Mlab["stance"].notna().sum() == 0:
        empty["reason"] = "pending_labeling"
        return empty

    t = pd.to_datetime(Mlab["publish_time"], errors="coerce")
    w = pd.Timedelta(hours=C.DEBUNK_WINDOW_H)
    pre = Mlab[(t >= resp_ts - w) & (t < resp_ts)]
    post = Mlab[(t >= resp_ts) & (t < resp_ts + w)]

    crit = int(pre["stance"].isin(["blame_business", "blame_regulator"]).sum())
    appr = int((post["stance"] == "approve_response").sum())

    # 声量衰减率：回应前 24h 均值 vs 回应后 72h 均值（按小时折算）
    dec = None
    vol = Mlab.assign(_h=t.dt.floor("h"))
    pre24 = vol[(t >= resp_ts - pd.Timedelta(hours=24)) & (t < resp_ts)]
    post72 = vol[(t >= resp_ts) & (t < resp_ts + w)]
    m_pre = len(pre24) / 24.0
    m_post = len(post72) / (C.DEBUNK_WINDOW_H * 1.0)
    if m_pre > 0:
        dec = round((m_pre - m_post) / m_pre, 4)

    return {"value": round(appr / crit, 4) if crit else None,
            "numerator": appr, "denominator": crit,
            "volume_decay": dec,
            "reason": None if crit else "回应前无批评类样本"}


def emotion_matrix(Mlab, stage_map):
    if Mlab is None or "sentiment" not in Mlab.columns:
        return {}
    m = Mlab.copy()
    hr = pd.to_datetime(m["publish_time"], errors="coerce").dt.floor("h")
    m["stage"] = hr.map(stage_map).fillna("衰退期")
    g = m.groupby("stage")["sentiment"].value_counts(normalize=True).unstack(fill_value=0)
    return {k: {kk: round(float(vv), 4) for kk, vv in v.items()}
            for k, v in g.round(4).to_dict("index").items()}


def normalize(ts, t0, peak_i):
    rel = ((ts.index - ts.index[t0]) / pd.Timedelta(hours=1)).astype(int)
    val = ts.values.astype(float) / max(1e-9, float(ts.iloc[peak_i])) * 100
    g = np.arange(C.GRID[0], C.GRID[1] + 1)
    y = np.interp(g, rel, val, left=np.nan, right=np.nan)
    return g.tolist(), [None if np.isnan(x) else round(float(x), 2) for x in y]


# ---------------------------------------------------------------- 主流程
def main():
    idx = load_index()
    C.ANA.mkdir(parents=True, exist_ok=True)

    topics_out, series_out = {}, {}

    for tid in C.TOPICS:
        d = C.CLEAN / tid
        pf = d / ("%s_posts.csv" % tid)
        if not pf.exists():
            print("[跳过] 缺 %s（先跑 stage2_clean.py）" % pf.name)
            continue

        print("\n" + "=" * 80)
        print("  " + tid)
        print("=" * 80)

        P = pd.read_csv(pf, encoding="utf-8-sig", dtype={"post_id": str})
        P["t"] = pd.to_datetime(P["publish_time"], errors="coerce")
        P = P.dropna(subset=["t"])

        lf = d / ("%s_comments_labeled.csv" % tid)
        Mlab = pd.read_csv(lf, encoding="utf-8-sig", dtype={"post_id": str}) if lf.exists() else None
        if Mlab is None:
            print("  [提示] 无 comments_labeled.csv，立场相关指标将标为待生成")

        meta = idx.get(tid, {})
        # 兼容两种列名：official_response_date（新） / debunk_date（旧）
        resp_raw = meta.get("official_response_date", "") or meta.get("debunk_date", "")
        resp = parse_ts(resp_raw)
        if resp is None:
            print("  [警告] topics_index.csv 中 official_response_date 为空，回应类指标不可用")

        ts = hourly(P)
        if ts.empty:
            print("  [跳过] 无时序")
            continue

        seg, stage_map, t0, peak_i, peak_v = split_stages(ts, resp)
        hl, extrap = half_life(ts, peak_i)
        hours_to_peak = max(1.0, float((ts.index[peak_i] - ts.index[t0]) / pd.Timedelta(hours=1)))

        deg = []
        if peak_v < C.TH["peak_hour_min"]:
            deg.append("peak_too_flat")
        if hl is None:
            deg.append("half_life_undefined")
        if len(P) < C.TH["posts_min"]:
            deg.append("small_sample")
        if resp is None:
            deg.append("no_response_node")
        if Mlab is None:
            deg.append("pending_labeling")

        metrics = {
            "peak_hour": {"iso": ts.index[peak_i].strftime("%Y-%m-%d %H:%M"),
                          "peak_day": ts.index[peak_i].strftime("%Y-%m-%d"),
                          "offset_hours": round(hours_to_peak, 1),
                          "value": int(peak_v)},
            "growth_rate": {"value": round(peak_v / hours_to_peak, 2), "unit": "条/小时"},
            "half_life_hours": {"value": None if hl is None else round(hl, 1),
                                "from": "peak", "extrapolated": extrap},
            "response_ratio": response_ratio(Mlab, resp),
            "concentration_top1pct": concentration(P),
            "discussion_depth": discussion_depth(P, pd.read_csv(
                d / ("%s_comments.csv" % tid), encoding="utf-8-sig",
                dtype={"post_id": str})),
        }

        topics_out[tid] = {
            "topic_name": tid.split("_", 1)[1],
            "category": meta.get("category", "食品安全"),
            "is_rumor": int(float(meta.get("is_rumor") or 0)),
            "event_date": meta.get("event_date") or None,
            "official_response_date": resp_raw or None,
            "response_source": (meta.get("response_source")
                                or meta.get("debunk_source") or None),
            "response_type": (meta.get("response_type")
                              or meta.get("debunk_type") or None),
            "window": {"start": C.WINDOW[tid][0], "end": C.WINDOW[tid][1]},
            "n_posts": int(len(P)),
            "n_comments": int(len(pd.read_csv(d / ("%s_comments.csv" % tid),
                                              encoding="utf-8-sig"))),
            "account_count": int(P["uid_hash"].nunique()) if "uid_hash" in P.columns else 0,
            "metrics": metrics,
            "stages": seg,
            "emotion_matrix": emotion_matrix(Mlab, stage_map),
            "degenerate": deg,
        }

        g, y = normalize(ts, t0, peak_i)
        series_out[tid] = {
            "topic_name": tid.split("_", 1)[1],
            "status": "ok",
            "x_hours": g,
            "y_pct": y,
            "peak_day": ts.index[peak_i].strftime("%Y-%m-%d"),
            "peak_value_per_hour": int(peak_v),
            "peak_offset_hours": round(float((ts.index[peak_i] - ts.index[t0])
                                             / pd.Timedelta(hours=1)), 1),
            "response_offset_hours": (None if resp is None else
                                      round(float((resp - ts.index[t0])
                                                  / pd.Timedelta(hours=1)), 1)),
            "n_points": int(np.sum(~np.isnan(np.array(y, dtype=float)))),
            "degenerate": deg,
        }

        print("  峰值 %s  %d 条/小时" % (metrics["peak_hour"]["iso"], int(peak_v)))
        print("  半衰期 %s 小时%s" % (metrics["half_life_hours"]["value"],
                                    "（外推）" if extrap else ""))
        print("  集中度 %.1f%%（前 %d / %d 账号）" %
              (metrics["concentration_top1pct"]["value"] * 100,
               metrics["concentration_top1pct"]["top_n_accounts"],
               metrics["concentration_top1pct"]["total_accounts"]))
        rr = metrics["response_ratio"]
        print("  回应转向比 %s（回应后认可 %s / 回应前批评 %s）  声量衰减 %s" %
              (rr["value"], rr["numerator"], rr["denominator"], rr["volume_decay"]))
        if deg:
            print("  降级项 %s" % deg)

    # ---- 导出 ----
    metrics_doc = {
        "meta": {
            "schema_version": "v2",
            "fill_status": "computed",
            "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "generated_by": "B 任务 · stage4_analyze.py",
            "topics": C.TOPICS,
            "topic_count": len(C.TOPICS),
            "window_policy": "事件首发日 -7 天 ~ 官方通报日 +30 天",
            "label_source": "%s, temperature=0" % C.LLM_MODEL,
            "stance_taxonomy": ["blame_business", "blame_regulator",
                                "sympathize", "approve_response", "neutral"],
            "response_window_hours": C.DEBUNK_WINDOW_H,
            "peak_threshold": C.PEAK_THRESHOLD,
            "normalize_policy": "峰值 = 100，t = 0 为爆发起点（首次达到峰值 20%%）",
            "metric_notes": {
                "peak_hour": "峰值时刻：绝对时间 + 相对爆发起点的小时数。反映留给官方回应的窗口有多长",
                "growth_rate": "爆发期增速 = 峰值条数 / 从爆发起点到峰值的小时数。反映需要多快回应",
                "half_life_hours": "衰减半衰期 = 从峰值降到 50% 的时长；观测窗内未达 50% 时指数外推，并置 extrapolated=true",
                "response_ratio": "回应转向比 = 官方通报后 72h 内 approve_response 条数 / 通报前 72h 内 blame_business+blame_regulator 条数；越大说明回应越能扭转批评",
                "volume_decay": "声量衰减率 = (通报前 24h 均值 − 通报后 72h 均值) / 通报前 24h 均值；直接回答回应有没有压住舆情",
                "concentration_top1pct": "传播集中度 = 互动量（赞+转）前 1% 账号贡献的互动量占比",
                "discussion_depth": "讨论深度 = 每帖评论数中位数 / 评论帖文比 / 前 10% 帖子贡献的评论占比",
            },
        },
        "topics": topics_out,
        "cross_topic": {
            "status": "computed",
            "peak_hour_rank": [k for k, _ in sorted(
                topics_out.items(),
                key=lambda kv: kv[1]["metrics"]["peak_hour"]["value"],
                reverse=True)],
        },
    }

    curves_doc = {
        "meta": {
            "schema_version": "v2",
            "fill_status": "computed",
            "generated_at": metrics_doc["meta"]["generated_at"],
            "generated_by": "B 任务 · stage4_analyze.py",
            "topics": C.TOPICS,
            "grid": {"x_start": C.GRID[0], "x_end": C.GRID[1],
                     "x_step": 1, "n_points": C.GRID[1] - C.GRID[0] + 1},
            "normalize_policy": "每条曲线各自归一：峰值=100，t=0 定在该话题的爆发起点",
            "why_normalize": "4 个话题绝对量级差 5 倍以上，只有归一化后比形状，才能回答谁衰减得更快",
        },
        "series": series_out,
        "chart_contract": {
            "x_axis": {"label": "相对爆发起点的小时数", "range": [C.GRID[0], C.GRID[1]]},
            "y_axis": {"label": "相对峰值的百分比", "range": [0, 100]},
            "annotations": [
                {"field": "response_offset_hours", "type": "vertical_line",
                 "label": "官方通报", "style": "dashed"}],
            "note": "y_pct 中的 null 直接断线，不要补 0",
        },
    }

    (C.ANA / "metrics.json").write_text(
        json.dumps(metrics_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (C.ANA / "curves.json").write_text(
        json.dumps(curves_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print("  已导出：")
    print("    %s" % (C.ANA / "metrics.json"))
    print("    %s" % (C.ANA / "curves.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[出错] %s: %s" % (type(e).__name__, e))
        sys.exit(1)
