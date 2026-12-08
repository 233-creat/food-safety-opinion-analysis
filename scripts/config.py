# -*- coding: utf-8 -*-
"""
B 任务｜共享配置
================================================================
所有脚本都 import 这个文件（config.py），
改参数只改这里，不用动逻辑代码。

运行前提：本文件与 stage*.py 在同一目录，从 analysis-B 目录调用：
    python .\\scripts\\stage1_verify.py
================================================================
"""
from pathlib import Path

# ---------------- 路径 ----------------
SRC   = Path(r"D:\spo-s\网络舆情\进阶版\output")        # A 的交付（只读）
BASE  = Path(r"D:\spo-s\网络舆情\进阶版\analysis-B")    # B 的工作区

# 清洗产物目录：优先 cleannew（当前实际目录），否则回退 clean
CLEAN = BASE / "cleannew"
if not CLEAN.exists():
    _alt = BASE / "clean"
    if _alt.exists():
        CLEAN = _alt

ANA   = BASE / "analysis"                               # 最终交付 JSON
AUDIT = BASE / "audit"                                  # 验收报告

# ---------------- 话题 ----------------
# 注意：你说的"硫磺桂花"在数据目录里是 T03_硫磺桂花
TOPICS = [
    "T02_泡药杨梅",
    "T04_敌敌畏消杀",
    "T05_甲醛白菜",
    "T03_硫磺桂花",
]

# ---------------- 噪声 1：事件窗口 ----------------
# ⚠ 占位值！必须替换为查证后的真实日期：
#   起始 = 事件首发日 - 7 天
#   截止 = 官方辟谣日 + 30 天
WINDOW = {
    "T02_泡药杨梅":   ("2026-05-14", "2026-06-20"),   # 自动峰值 2026-05-21
    "T04_敌敌畏消杀": ("2026-08-17", "2026-09-23"),   # 自动峰值 2026-08-24
    "T05_甲醛白菜":   ("2026-08-17", "2026-09-23"),   # 自动峰值 2026-08-24
    "T03_硫磺桂花":   ("2026-10-09", "2026-11-15"),   # 自动峰值 2026-10-16
}

# ---------------- 噪声 2：实体误伤黑名单 ----------------
# 先留空。跑完第一遍，打开 noise_1_time.csv 看过再填。
# 例：
#   T05_甲醛白菜: [r"装修", r"除甲醛", r"检测仪"]     # 排除装修广告
#   T03_硫磺桂花: [r"桂花糕", r"桂花茶", r"桂花蜜"]   # 排除普通食品
BLACKLIST = {t: [] for t in TOPICS}

# ---------------- 噪声 4：长度阈值 ----------------
MIN_LEN_POST = 5      # 帖文
MIN_LEN_COMMENT = 2   # 评论（保住"恶心""假的"这类核心短评）

# ---------------- 验收：必需列与阈值 ----------------
REQUIRED_POST = ["post_id", "text", "publish_time", "uid_hash",
                 "like_cnt", "repost_cnt", "platform", "repeat_count"]
REQUIRED_CMT  = ["comment_id", "post_id", "text", "publish_time",
                 "uid_hash", "repeat_count"]
# 需要做"零方差"检测的列（只有 1 个取值 = 字段失效）
CONST_WATCH   = ["ip_region", "is_verified", "follower_cnt",
                 "platform", "data_type", "source_keyword"]

TH = {
    "uid_fill_min":    0.95,   # uid_hash 填充率下限
    "time_fail_max":   0.01,   # 时间解析失败率上限
    "posts_min":       300,    # 窗口内帖文数下限（5 阶段 x 4 立场 x 15 条/格）
    "peak_hour_min":   30,     # 每小时峰值下限
    "cmt_cover_min":   0.30,   # 评论覆盖帖子比例下限
    "dup_rate_max":    0.05,   # 重复文本率上限
}

# ---------------- 标注与分析参数 ----------------
LLM_BASE_URL   = "https://api.deepseek.com"
LLM_MODEL      = "deepseek-chat"
LABEL_WORKERS  = 4
CMT_SAMPLE_PER_TOPIC = 500   # 每话题评论抽样条数
CMT_PER_POST_CAP     = 20    # 单帖最多抽多少条评论
SEED           = 42

# ---------------- 指标参数 ----------------
GRID = (-24, 168)        # 归一化曲线网格：爆发点前 24h ~ 后 168h
DEBUNK_WINDOW_H = 72     # 辟谣声量统计窗（小时）
PEAK_THRESHOLD  = 0.20   # 爆发起点判定：首次达到峰值的 20%
