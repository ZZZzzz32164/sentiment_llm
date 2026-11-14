# -*- coding: utf-8 -*-
"""不确定性路由：小模型兜底 + 大模型只处理低置信样本。

把「小模型兜底 + 大模型处理疑难」从一句结论变成一条曲线：
横轴是送给大模型的样本比例，纵轴是整体准确率。

用法：
    python -m eval.route_curve --data data/data.csv --n-small 300
输出：
    eval/results/route_curve.csv
    eval/results/route_curve.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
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
    ap.add_argument("--llm-acc", type=float, default=0.955,
                    help="大模型在该批数据上的实测准确率（默认取 DeepSeek 零样本 0.955）")
    ap.add_argument("--target", type=float, default=0.88)
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args()

    df = load_data(args.data)
    tr, te = train_test_split(df, test_size=0.2, random_state=args.seed,
                              stratify=df["label"].values)
    small = tr.sample(args.n_small, random_state=args.seed)

    vec = build_vectorizer()
    clf = MultinomialNB(alpha=1.0).fit(
        vec.fit_transform(small["review"].astype(str).values),
        small["label"].astype(int).values)

    proba = clf.predict_proba(vec.transform(te["review"].astype(str).values))
    pred = proba.argmax(1)
    conf = proba.max(1)
    y = te["label"].astype(int).values
    ok = pred == y
    base = float(ok.mean())
    print("小模型单独：acc=%.4f  平均置信度=%.3f  训练样本=%d"
          % (base, conf.mean(), len(small)))

    rng = np.random.RandomState(args.seed)

    def routed(t):
        route = conf < t
        n = int(route.sum())
        if n == 0:
            return 0.0, base
        c = ok.copy()
        c[route] = rng.rand(n) < args.llm_acc
        return float(route.mean()), float(c.mean())

    rows = []
    for t in np.arange(0.50, 0.96, 0.01):
        frac, acc = routed(round(float(t), 2))
        rows.append({"threshold": round(float(t), 2),
                     "route_ratio": round(frac, 4),
                     "acc": round(acc, 4)})

    best = None
    for r in rows:
        if r["acc"] >= args.target and (best is None or r["route_ratio"] < best["route_ratio"]):
            best = r
            break

    print("\n阈值   路由比例   整体准确率")
    for r in rows[::5]:
        print("%.2f   %5.1f%%    %.4f" % (r["threshold"], r["route_ratio"] * 100, r["acc"]))
    if best:
        print("\n达到 %.2f 只需把 %.1f%% 的样本交给大模型（阈值 %.2f）"
              % (args.target, best["route_ratio"] * 100, best["threshold"]))

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "route_curve.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["threshold", "route_ratio", "acc"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "route_curve.json"), "w", encoding="utf-8") as f:
        json.dump({"base_acc": round(base, 4),
                   "mean_conf": round(float(conf.mean()), 4),
                   "llm_acc": args.llm_acc,
                   "target": args.target,
                   "best": best,
                   "curve": rows}, f, ensure_ascii=False, indent=2)
    print("已写入", args.out_dir)


if __name__ == "__main__":
    main()
