# -*- coding: utf-8 -*-
"""
Stage 3b｜导出「人工抽检」Excel 表格
================================================================
作用：从清洗后的数据里分层抽样，生成一张带下拉选项的 Excel，
     人工填 100 条 → 再去和模型结果比对，算准确率。

为什么单列一个脚本：
    stage3_label.py 产出的是「机器打标结果」（CSV），
    本脚本产出的是「给人填的抽检表」（Excel）。两者用途不同。

设计要点：
    Sheet1「人工标注」——不含任何模型答案，避免锚定偏差
    Sheet2「模型结果」——填完 Sheet1 后再对照，用于算准确率

运行：python .\\scripts\\stage3b_spotcheck.py
      python .\\scripts\\stage3b_spotcheck.py --n 200
输出：analysis-B\\analysis\\人工抽检表.xlsx
================================================================
"""
import sys
import argparse
import pandas as pd
import config as C

PER_TOPIC_POST = 10      # 每话题抽多少条帖文
PER_TOPIC_CMT = 15       # 每话题抽多少条评论


def load(p):
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(p, encoding=enc, dtype={"post_id": str})
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, encoding="utf-8", errors="replace", dtype={"post_id": str})


def pick(df, n, seed):
    """分层随机抽样：尽量覆盖不同互动量层次"""
    if len(df) <= n:
        return df.copy()
    d = df.copy()
    # 有 like 就按互动量分三层抽，没有就纯随机
    if "like_cnt" in d.columns:
        d["_l"] = pd.to_numeric(d["like_cnt"], errors="coerce").fillna(0)
        d = d.sort_values("_l", ascending=False).reset_index(drop=True)
        hi = d.iloc[: max(1, len(d) // 5)]
        mid = d.iloc[len(d) // 5: len(d) * 4 // 5]
        lo = d.iloc[len(d) * 4 // 5:]
        q = max(1, n // 3)
        parts = [hi.sample(min(q, len(hi)), random_state=seed),
                 mid.sample(min(q, len(mid)), random_state=seed),
                 lo.sample(min(n - 2 * q if n - 2 * q > 0 else q, len(lo)),
                           random_state=seed)]
        return pd.concat(parts).drop(columns=["_l"], errors="ignore")
    return d.sample(n, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="总条数（默认 4 话题 x 25）")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    rows = []
    for tid in C.TOPICS:
        d = C.CLEAN / tid
        pf = d / ("%s_posts.csv" % tid)
        cf = d / ("%s_comments.csv" % tid)
        if not pf.exists():
            print("[跳过] 缺 %s" % pf.name)
            continue

        P = load(pf)
        sp = pick(P, PER_TOPIC_POST, args.seed)
        for _, r in sp.iterrows():
            rows.append({"话题": tid, "类型": "帖文",
                         "post_id": r.get("post_id", ""),
                         "platform": r.get("platform", ""),
                         "publish_time": r.get("publish_time", ""),
                         "nickname": r.get("nickname", ""),
                         "text": r.get("text", "")})

        if cf.exists():
            M = load(cf)
            sc = pick(M, PER_TOPIC_CMT, args.seed)
            for _, r in sc.iterrows():
                rows.append({"话题": tid, "类型": "评论",
                             "post_id": r.get("post_id", ""),
                             "platform": r.get("platform", ""),
                             "publish_time": r.get("publish_time", ""),
                             "nickname": r.get("nickname", ""),
                             "text": r.get("text", "")})

    if not rows:
        print("没有抽到数据，先确认 clean 目录里有 *_posts.csv")
        sys.exit(1)

    df = pd.DataFrame(rows)
    if args.n and len(df) > args.n:
        df = df.sample(args.n, random_state=args.seed).reset_index(drop=True)
    df.insert(0, "序号", range(1, len(df) + 1))
    df["情感(人工)"] = ""
    df["立场(人工)"] = ""
    df["备注"] = ""

    out = C.ANA / "人工抽检表.xlsx"
    C.ANA.mkdir(parents=True, exist_ok=True)

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
        from openpyxl.utils import get_column_letter
    except ImportError:
        # 没装 openpyxl 就退化成 CSV
        csv_out = C.ANA / "人工抽检表.csv"
        df.to_csv(csv_out, index=False, encoding="utf-8-sig")
        print("未安装 openpyxl，已退化为 CSV：%s" % csv_out)
        print("如需 Excel：python -m pip install openpyxl")
        return

    wb = Workbook()

    # ================= Sheet1：人工标注 =================
    ws = wb.active
    ws.title = "人工标注"
    cols = ["序号", "话题", "类型", "platform", "publish_time",
            "nickname", "text", "情感(人工)", "立场(人工)", "备注"]
    ws.append(cols)

    head_fill = PatternFill("solid", fgColor="DDEBF7")
    for c in range(1, len(cols) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.fill = head_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r in df[cols].itertuples(index=False):
        ws.append(list(r))

    widths = [6, 16, 7, 10, 17, 14, 70, 11, 11, 16]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"

    n = len(df) + 1
    # 情感下拉
    dv1 = DataValidation(type="list", formula1='"neg,neu,pos"', allow_blank=True,
                         showDropDown=False)
    dv1.error = "只能填 neg / neu / pos"
    dv1.errorTitle = "取值不合法"
    ws.add_data_validation(dv1)
    dv1.add("H2:H%d" % n)

    # 立场下拉
    dv2 = DataValidation(type="list",
                         formula1='"belief,doubt,refute,mock"',
                         allow_blank=True, showDropDown=False)
    dv2.error = "只能填 belief / doubt / refute / mock"
    dv2.errorTitle = "取值不合法"
    ws.add_data_validation(dv2)
    dv2.add("I2:I%d" % n)

    # 说明区
    note_row = n + 2
    notes = [
        "填写说明（请先读完再填）",
        "",
        "情感(人工)：neg=负面（担忧/愤怒/恐惧/谴责）  neu=中性（客观陈述/新闻报道/无情绪）  pos=正面（轻松/调侃/支持/看戏）",
        "立场(人工)：belief=相信或传播  doubt=质疑存疑  refute=辟谣反驳  mock=调侃嘲讽",
        "",
        "判定顺序（依次判断，命中即停）：",
        "  1. 有明确辟谣结论（不实/编造/系谣言/假的） → refute",
        "  2. 只是「官方已介入调查、已回应」 → doubt（注意：这不等于辟谣）",
        "  3. 明显玩梗看戏 → mock",
        "  4. 其余默认谣言为真（恐惧/愤怒/不敢吃/要求追责） → belief",
        "",
        "不要看 Sheet2（模型结果）再填，否则准确率会虚高。",
    ]
    for i, t in enumerate(notes):
        c = ws.cell(row=note_row + i, column=1, value=t)
        if i == 0:
            c.font = Font(bold=True, size=12)

    # ================= Sheet2：模型结果 =================
    ws2 = wb.create_sheet("模型结果（填完再看）")
    lab_rows = []
    for tid in C.TOPICS:
        for fn, kind in ((("%s_posts_labeled.csv" % tid), "帖文"),
                         (("%s_comments_labeled.csv" % tid), "评论")):
            f = C.CLEAN / tid / fn
            if not f.exists():
                continue
            L = load(f)
            if "sentiment" not in L.columns:
                continue
            la = L[L["sentiment"].notna()].copy()
            for _, r in la.iterrows():
                lab_rows.append({"话题": tid, "类型": kind,
                                 "post_id": r.get("post_id", ""),
                                 "sentiment_模型": r.get("sentiment", ""),
                                 "stance_模型": r.get("stance", ""),
                                 "reason_模型": r.get("reason", "")})

    if lab_rows:
        pd.DataFrame(lab_rows).to_excel(wb, sheet_name="模型结果（填完再看）",
                                        index=False)
        ws2 = wb["模型结果（填完再看）"]
    else:
        ws2.append(["模型还没跑（或没跑完），本表为空。"])
        ws2.append([""])
        ws2.append(["先运行：python .\\scripts\\stage3_label.py --limit 30"])
        ws2.append(["全量：  python .\\scripts\\stage3_label.py"])
        ws2.append(["跑完再重新执行本脚本，这里才会出现模型结果。"])
        ws2.column_dimensions["A"].width = 70

    wb.save(out)

    print("已生成：%s" % out)
    print("  Sheet1「人工标注」：%d 条（%d 帖文 + %d 评论）" %
          (len(df), (df["类型"] == "帖文").sum(), (df["类型"] == "评论").sum()))
    print("  Sheet2「模型结果」：%s" % ("已填入 %d 条" % len(lab_rows)
                                      if lab_rows else "为空（还没跑 stage3）"))
    print("")
    print("下一步：")
    print("  1. 打开 Excel，只填 Sheet1 的「情感(人工)」「立场(人工)」两列（有下拉）")
    print("  2. 填完另存为 人工抽检表_已填.xlsx")
    print("  3. 再跑本脚本一次（或手工比对 Sheet1 与 Sheet2）算准确率")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[出错] %s: %s" % (type(e).__name__, e))
        sys.exit(1)
