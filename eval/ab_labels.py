# -*- coding: utf-8 -*-
"""标注成本对照实验：300 条弱监督 vs 全量真标签。

原项目只用 300 条 LLM 标注训练。但 online_shopping_10_cats 自带真实标签，
所以可以问一个更有价值的问题：**多花 200 倍标注量，能换来多少准确率？**

用法：
    python -m eval.ab_labels --data data/data.csv --n-small 300
输出：
    eval/results/ab_labels.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_loader import load_data          # noqa: E402
from src.features import build_vectorizer      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data.csv")
    ap.add_argument("--n-small", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/results/ab_labels.json")
    args = ap.parse_args()

    t0 = time.time()
    df = load_data(args.data)
    X = df["review"].astype(str).values
    y = df["label"].astype(int).values
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    print("清洗去重后 %d 条（正 %d / 负 %d）" % (len(df), n_pos, n_neg))

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y)

    # 全量真标签
    vec = build_vectorizer()
    Xtr_v, Xte_v = vec.fit_transform(Xtr), vec.transform(Xte)
    res = {"n_total": int(len(df)), "n_pos": n_pos, "n_neg": n_neg,
           "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
           "dim": int(Xtr_v.shape[1]), "full": {}, "small": {}}

    for name, clf in [("nb", MultinomialNB(alpha=1.0)),
                      ("lr", LogisticRegression(max_iter=1000, C=4.0))]:
        pred = clf.fit(Xtr_v, ytr).predict(Xte_v)
        res["full"][name] = {"acc": round(float(accuracy_score(yte, pred)), 4),
                             "macro_f1": round(float(f1_score(yte, pred, average="macro")), 4)}
        print("全量 %-2s  acc=%.4f  macroF1=%.4f" % (
            name.upper(), res["full"][name]["acc"], res["full"][name]["macro_f1"]))

    # 只标 n_small 条
    rng = np.random.RandomState(args.seed)
    idx = rng.choice(len(Xtr), args.n_small, replace=False)
    vec2 = build_vectorizer()
    Xs = vec2.fit_transform(Xtr[idx])
    pred_s = MultinomialNB(alpha=1.0).fit(Xs, ytr[idx]).predict(vec2.transform(Xte))
    res["small"]["nb"] = {"n": args.n_small,
                          "acc": round(float(accuracy_score(yte, pred_s)), 4),
                          "macro_f1": round(float(f1_score(yte, pred_s, average="macro")), 4)}
    print("%d 条真标签  acc=%.4f" % (args.n_small, res["small"]["nb"]["acc"]))

    res["cost_ratio"] = round(len(Xtr) / args.n_small, 1)
    res["gap_pp"] = round((res["full"]["nb"]["acc"] - res["small"]["nb"]["acc"]) * 100, 2)
    print("标注量差 %.1f 倍，准确率差 %.2f 个点" % (res["cost_ratio"], res["gap_pp"]))
    print("耗时 %.1fs" % (time.time() - t0))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("已写入", args.out)


if __name__ == "__main__":
    main()
