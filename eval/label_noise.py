# -*- coding: utf-8 -*-
"""训练标签噪声报告：300 条 LLM 标注里到底错了哪些、错在什么类型上。

输出 eval/results/label_noise.md（可直接贴进 README 或面试时翻）。
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN = os.path.join(ROOT, "data", "llm_annotated.csv")
OUT = os.path.join(ROOT, "eval", "results", "label_noise.md")

NEG = ("不", "没", "别", "无", "未")
TURN = ("但", "可是", "不过", "然而")


def tag(t):
    tags = []
    if len(t) <= 8:
        tags.append("短文本")
    if any(w in t for w in NEG):
        tags.append("含否定")
    if any(w in t for w in TURN):
        tags.append("含转折")
    if len(t) >= 100:
        tags.append("长文本")
    return "/".join(tags) if tags else "普通"


def main():
    d = pd.read_csv(ANN)
    d["label"] = d["label"].astype(int)
    has = d["llm_label"].notna()
    d["llm_label"] = d["llm_label"].fillna(-1).astype(int)

    n = len(d)
    nulls = int((d["llm_label"] == -1).sum())
    ok = d[d["llm_label"] != -1]
    bad = ok[ok["label"] != ok["llm_label"]]
    agree = len(ok) - len(bad)

    lines = []
    lines.append("# 训练标签噪声报告\n")
    lines.append("数据：`data/llm_annotated.csv`（300 条，含真实标签与 LLM 标签）\n")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---|")
    lines.append("| 总条数 | %d |" % n)
    lines.append("| 解析失败（返回非正向/负向） | %d |" % nulls)
    lines.append("| 参与比对 | %d |" % len(ok))
    lines.append("| 与真标签一致 | %d（一致率 %.4f） |" % (agree, agree / max(len(ok), 1)))
    lines.append("| 判错 | %d（错误率 %.4f） |" % (len(bad), len(bad) / max(len(ok), 1)))
    lines.append("")

    # 错判方向
    lines.append("## 错判方向\n")
    lines.append("| 真标签 | LLM 判成 | 条数 |")
    lines.append("|---|---|---|")
    for (t, p), g in bad.groupby(["label", "llm_label"]):
        lines.append("| %s | %s | %d |" % ("正向" if t == 1 else "负向",
                                           "正向" if p == 1 else "负向", len(g)))
    lines.append("")

    # 按类型分布
    lines.append("## 错判集中在什么类型\n")
    bad_tags = bad["review"].astype(str).map(tag)
    all_tags = ok["review"].astype(str).map(tag)
    lines.append("| 类型 | 错判数 | 该类型总数 | 错误率 |")
    lines.append("|---|---|---|---|")
    for k in sorted(set(all_tags)):
        nb = int((bad_tags == k).sum())
        na = int((all_tags == k).sum())
        lines.append("| %s | %d | %d | %.2f%% |" % (k, nb, na, 100.0 * nb / max(na, 1)))
    lines.append("")

    lines.append("## 错判样例（前 8 条）\n")
    for _, r in bad.head(8).iterrows():
        txt = str(r["review"])[:80].replace("\n", " ")
        lines.append("- 真：%s / LLM：%s ｜ %s" % ("正向" if r["label"] == 1 else "负向",
                                                  "正向" if r["llm_label"] == 1 else "负向",
                                                  txt))
    lines.append("")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("written", OUT)


if __name__ == "__main__":
    main()
