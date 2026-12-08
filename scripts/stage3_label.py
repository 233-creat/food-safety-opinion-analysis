# -*- coding: utf-8 -*-
"""
Stage 3｜抽样 + LLM 打标（情感 + 立场）
================================================================
· 帖文：全量标注
· 评论：按帖子分层抽样（热帖/中位帖/冷帖），单帖上限 20 条
· 温度=0，断点续跑，每条结果立刻落盘

前置：
    $env:DEEPSEEK_API_KEY = "sk-..."
    python -m pip install openai

运行：
    python .\\scripts\\stage3_label.py --limit 30    # 先随机 30 条验证
    python .\\scripts\\stage3_label.py               # 全量

输出：analysis-B\\clean\\T0x_xxx\\T0x_posts_labeled.csv / T0x_comments_labeled.csv
================================================================
"""
import os
import sys
import json
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import config as C

LOCK = threading.Lock()

PROMPT = """你是中文社交媒体舆情分析标注员。对下面文本打两个标签，只输出 JSON。

【情感 sentiment】
neg = 负面（担忧、愤怒、恐惧、谴责、不安、失望）
neu = 中性（客观陈述、新闻报道、纯信息转述、无情绪）
pos = 正面（轻松、调侃、肯定、支持）

【立场 stance】—— 指这条帖子对「食品安全事件」的态度指向
blame_business   = 归责涉事商家/企业/收购商/作坊（骂主体不守规矩、缺德、要求严惩主体）
blame_regulator  = 归责监管部门（质疑监管失职、要求追责问责、批评排查不到位）
sympathize       = 同情受害者（为受损的果农/商户/消费者说话、呼吁别一刀切）
approve_response = 肯定官方处置（认可通报、点赞处置速度或力度）
neutral          = 客观转述、新闻播报、无个人态度

判定顺序（依次判断，命中即停）：
1. 全篇只是转述通报/新闻、没有个人评价 → neutral
2. 明确肯定官方处置（"处理得好""够快""刑拘得好"）→ approve_response
3. 主要骂商家/企业/收购商 → blame_business
4. 主要骂监管部门/要求问责 → blame_regulator
5. 主要为果农/商户/消费者抱不平 → sympathize
6. 都对不上 → neutral

补充规则：
- 调侃、讽刺语气如果实质是批评商家，仍记 blame_business（情感记 pos）
- 一条帖子同时骂商家和监管部门时，取篇幅占比更大的那一个

文本：
{text}

严格输出 JSON，不要 markdown 代码块：
{"sentiment":"neg","stance":"blame_business","reason":"不超过15字"}
"""

VALID_S = {"neg", "neu", "pos"}
VALID_T = {"blame_business", "blame_regulator", "sympathize",
           "approve_response", "neutral"}
PROMPT_VERSION = "v3-qingyu"   # 换 prompt 时改这个值，便于追溯


def make_client():
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        print("缺 API Key。先执行： $env:DEEPSEEK_API_KEY = \"sk-...\"")
        sys.exit(1)
    from openai import OpenAI
    return OpenAI(api_key=key, base_url=C.LLM_BASE_URL), os.getenv("LLM_MODEL", C.LLM_MODEL)


def label_one(cli, model, text, retries=3):
    t = str(text).strip()[:1200]
    if not t:
        return {"sentiment": "neu", "stance": "neutral", "reason": "空文本"}
    for i in range(retries):
        try:
            r = cli.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT.replace("{text}", t)}],
                temperature=0,
                response_format={"type": "json_object"},
                timeout=60,
            )
            o = json.loads(r.choices[0].message.content)
            s = str(o.get("sentiment", "")).strip().lower()
            st = str(o.get("stance", "")).strip().lower()
            if s in VALID_S and st in VALID_T:
                return {"sentiment": s, "stance": st,
                        "reason": str(o.get("reason", ""))[:40]}
        except Exception:
            time.sleep(1.5 * (i + 1))
    return {"sentiment": "neu", "stance": "neutral", "reason": "FAILED"}


def sample_comments(M, per_topic=None, per_post_cap=None):
    """按帖子分层抽样：热帖 5 个 / 中位 15 个 / 冷帖 10 个，单帖上限 per_post_cap"""
    per_topic = per_topic or C.CMT_SAMPLE_PER_TOPIC
    per_post_cap = per_post_cap or C.CMT_PER_POST_CAP
    depth = M.groupby("post_id").size().sort_values(ascending=False)
    n = len(depth)
    if n == 0:
        return M.head(0)
    picks = (list(depth.index[:max(1, n // 10)][:5])
             + list(depth.index[n // 10:max(1, n // 2)][:15])
             + list(depth.index[max(1, n // 2):][:10]))
    parts = []
    for pid in picks:
        sub = M[M["post_id"] == pid]
        parts.append(sub.sample(min(per_post_cap, len(sub)), random_state=C.SEED))
    out = pd.concat(parts) if parts else M.head(0)
    return out.drop_duplicates(subset=["post_id", "text"]).head(per_topic)


def run_labeling(df, out_path, cli, model, limit=0):
    if len(df) == 0:
        print("  无数据，跳过")
        return df
    if limit:
        df = df.sample(min(limit, len(df)), random_state=C.SEED).reset_index(drop=True)
        print("  试跑：随机抽 %d 条" % len(df))
    else:
        df = df.reset_index(drop=True)

    # 注意：列名不能以 _ 开头 —— pandas 的 itertuples() 会把这种列
    # 改写成位置名（_rid -> _1），导致 rr._rid 取不到而报 AttributeError。
    df = df.assign(rid=df.index.astype(str))
    ck = out_path.parent / ("_%s_ckpt.csv" % out_path.stem)

    done = set()
    if ck.exists():
        old = pd.read_csv(ck, encoding="utf-8-sig", dtype=str)
        if "_rid" in old.columns and "rid" not in old.columns:   # 兼容旧检查点
            old = old.rename(columns={"_rid": "rid"})
            old.to_csv(ck, index=False, encoding="utf-8-sig")
        done = set(old["rid"].dropna().astype(str))
        print("  检查点已有 %d 条，跳过" % len(done))

    todo = df[~df["rid"].isin(done)]
    if len(todo):
        print("  待处理 %d 条，并发 %d" % (len(todo), C.LABEL_WORKERS))
        with ThreadPoolExecutor(max_workers=C.LABEL_WORKERS) as pool:
            fut = {pool.submit(label_one, cli, model, r.text): r
                   for r in todo.itertuples()}
            for i, f in enumerate(as_completed(fut), 1):
                rr = fut[f]
                res = f.result()
                with LOCK:
                    pd.DataFrame([{"rid": rr.rid, **res}]).to_csv(
                        ck, mode="a", header=not ck.exists(),
                        index=False, encoding="utf-8-sig")
                if i % 50 == 0 or i == len(todo):
                    print("    进度 %d/%d" % (i, len(todo)))

    lab = pd.read_csv(ck, encoding="utf-8-sig", dtype={"rid": str})
    out = df.merge(lab, on="rid", how="left").drop(columns=["rid"])
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("  已标注 %d 条 -> %s" % (out["sentiment"].notna().sum(), out_path.name))
    for c in ("sentiment", "stance"):
        vc = out[c].value_counts().to_dict()
        print("    %s: %s" % (c, vc))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="随机抽 N 条试跑")
    ap.add_argument("--topics", default="")
    args = ap.parse_args()

    cli, model = make_client()
    topics = [t.strip() for t in args.topics.split(",") if t.strip()] or C.TOPICS

    # 每个话题单独 try：一个话题失败不拖累其他三个
    summary = []
    for tid in topics:
        d = C.CLEAN / tid
        pf = d / ("%s_posts.csv" % tid)
        cf = d / ("%s_comments.csv" % tid)
        if not pf.exists():
            print("[跳过] %s：缺 %s" % (tid, pf.name))
            summary.append((tid, "跳过-缺文件", 0, 0))
            continue

        print("\n" + "=" * 80)
        print("  " + tid)
        print("=" * 80)
        try:
            P = pd.read_csv(pf, encoding="utf-8-sig", dtype={"post_id": str})
            print("[帖文] 全量 %d 条" % len(P))
            op = run_labeling(P, d / ("%s_posts_labeled.csv" % tid),
                              cli, model, args.limit)
            n_post = int(op["sentiment"].notna().sum())

            n_cmt = 0
            if cf.exists():
                M = pd.read_csv(cf, encoding="utf-8-sig", dtype={"post_id": str})
                S = sample_comments(M)
                print("[评论] 共 %d 条，分层抽 %d 条" % (len(M), len(S)))
                oc = run_labeling(S, d / ("%s_comments_labeled.csv" % tid),
                                  cli, model, args.limit)
                n_cmt = int(oc["sentiment"].notna().sum())

            summary.append((tid, "完成", n_post, n_cmt))
        except KeyboardInterrupt:
            print("\n[中断] 用户按了 Ctrl+C，检查点已保存，重跑会从断点继续")
            summary.append((tid, "中断", 0, 0))
            break
        except Exception as e:
            print("\n[失败] %s: %s" % (type(e).__name__, e))
            print("       该话题跳过，继续处理下一个（检查点已保存，修好后可重跑）")
            summary.append((tid, "失败:" + type(e).__name__, 0, 0))
            continue

    # 批次汇总
    print("\n" + "=" * 80)
    print("  批次汇总")
    print("=" * 80)
    for tid, st, np_, nc in summary:
        print("  %-18s %-22s 帖文 %4d 条  评论 %4d 条" % (tid, st, np_, nc))

    print("\n下一步：运行 stage3b_spotcheck.py 生成人工抽检表")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[出错] %s: %s" % (type(e).__name__, e))
        sys.exit(1)
