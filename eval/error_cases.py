# -*- coding: utf-8 -*-
"""错误分析：把错判样本导出并自动打上粗标签，方便人工归类。

面试里"模型错在哪"必须答得出来。这里先按规则粗分四类，再人工复核：
  短文本 / 否定 / 转折 / 反讽 / 其他

用法：
    python -m eval.error_cases --data data/data.csv --n-small 300 --n-cases 40
输出：
    eval/results/error_cases.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_loader import load_data          # noqa: E402
from src.features import build_vectorizer      # noqa: E402

NEG = ("不", "没", "别", "无", "未", "非")
TURN = ("但", "可是", "不过", "然而", "就是", "只是")
IRONY = ("呵呵", "哈哈", "笑死", "呵呵哒", "真好呢", "真是太")


def tag(text):
    tags = []
    if len(text) <= 6:
        tags.append("短文本")
    if any(w in text for w in NEG):
        tags.append("否定")
    if any(w in text for w in TURN):
        tags.append("转折")
    if any(w in text for w in IRONY):
        tags.append("反讽")
    return "|".join(tags) if tags else "其他"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data.csv")
    ap.add_argument("--n-small", type=int, default=300)
    ap.add_argument("--n-cases", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/results/error_cases.csv")
    args = ap.parse_args()

    df = load_data(args.data)
    tr, te = train_test_split(df, test_size=0.2, random_state=args.seed,
                              stratify=df["label"].values)
    small = tr.sample(args.n_small, random_state=args.seed)

    vec = build_vectorizer()
    clf = MultinomialNB(alpha=1.0).fit(
        vec.fit_transform(small["review"].astype(str).values),
        small["label"].astype(int).values)

    Xte = vec.transform(te["review"].astype(str).values)
    proba = clf.predict_proba(Xte)
    pred = proba.argmax(1)
    conf = proba.max(1)
    y = te["label"].astype(int).values
    texts = te["review"].astype(str).values

    wrong = np.where(pred != y)[0]
    print("测试集 %d 条，错 %d 条（acc=%.4f）" % (len(y), len(wrong), (pred == y).mean()))

    rng = np.random.RandomState(args.seed)
    pick = rng.choice(wrong, min(args.n_cases, len(wrong)), replace=False)
    rows = []
    for i in pick:
        rows.append({"text": texts[i][:120].replace("\n", " "),
                     "true": int(y[i]), "pred": int(pred[i]),
                     "conf": round(float(conf[i]), 3), "auto_tag": tag(texts[i])})
    rows.sort(key=lambda r: -r["conf"])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "true", "pred", "conf", "auto_tag"])
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    for k, v in Counter(r["auto_tag"] for r in rows).most_common():
        print("  %-8s %d" % (k, v))
    print("已写入", args.out)


if __name__ == "__main__":
    main()
