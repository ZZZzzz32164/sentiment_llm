# -*- coding: utf-8 -*-
"""跨域实验：电商评论上训练的模型，拿到 B 站评论区上还准不准。

流程：
  1) label  —— 用 DeepSeek 给爬来的 B 站评论打三分类标签（正/负/中性）
  2) eval   —— 电商全量真标签训练，分别在「电商留出集」和「B 站评论」上评估

用法：
    python -m eval.cross_domain label
    python -m eval.cross_domain eval
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_loader import load_data  # noqa: E402
from src.features import build_vectorizer, tokenize  # noqa: E402

BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
BILI = "data/bili_reviews.csv"
LABELED = "data/bili_labeled.csv"

PROMPT = """你是中文情感标注员。判断下面这条 B 站评论对**视频内容本身**的情感倾向。
只输出一个词：正面 / 负面 / 中性（看不出态度、只是玩梗、提问、报数的一律算中性）。

评论：{text}"""

NOISE = [
    (re.compile(r"@[\w\u4e00-\u9fa5\-]+"), ""),      # @某人
    (re.compile(r"\[[^\]]{1,10}\]"), ""),             # [tv_doge] 表情
    (re.compile(r"https?://\S+"), ""),                # 链接
    (re.compile(r"BV[0-9A-Za-z]{10}"), ""),           # BV 号
    (re.compile(r"\s+"), " "),
]


def clean(text):
    s = str(text)
    for pat, rep in NOISE:
        s = pat.sub(rep, s)
    return s.strip()


def load_key():
    for p in ("sentiment_llm/.env", "../rag_agent/.env", ".env"):
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if line.startswith("DEEPSEEK_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"')
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("找不到 DEEPSEEK_API_KEY（sentiment_llm/.env 或 rag_agent/.env）")
    return key


def predict_one(text, key, retries=3):
    for i in range(retries):
        try:
            r = requests.post(
                BASE_URL + "/chat/completions",
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                json={"model": MODEL, "temperature": 0,
                      "max_tokens": 8,
                      "messages": [{"role": "user", "content": PROMPT.format(text=text[:400])}]},
                timeout=40,
            )
            r.raise_for_status()
            out = r.json()["choices"][0]["message"]["content"]
            if "正" in out:
                return 1
            if "负" in out:
                return 0
            return -1  # 中性
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def cmd_label(args):
    key = load_key()
    df = pd.read_csv(BILI, encoding="utf-8-sig")
    df["text"] = df["message"].map(clean)
    df = df[df["text"].str.len().between(4, 300)].drop_duplicates(subset=["text"]).reset_index(drop=True)
    print("清洗后 %d 条" % len(df))

    if os.path.exists(LABELED) and args.resume:
        old = pd.read_csv(LABELED, encoding="utf-8-sig")
        done = dict(zip(old["text"], old["label"]))
        df["label"] = df["text"].map(lambda t: done.get(t, np.nan))
        print("已有标注 %d 条，跳过" % int(df["label"].notna().sum()))
    else:
        df["label"] = np.nan

    todo = df[df["label"].isna()].index.tolist()
    print("待标注 %d 条…" % len(todo))
    done_n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(predict_one, df.at[i, "text"], key): i for i in todo}
        for f in as_completed(futs):
            i = futs[f]
            df.at[i, "label"] = f.result()
            done_n += 1
            if done_n % 100 == 0:
                print("  %d/%d" % (done_n, len(todo)))
    df = df[df["label"].notna()]
    df.to_csv(LABELED, index=False, encoding="utf-8-sig")
    vc = df["label"].value_counts().to_dict()
    print("写入 %s：%d 条，分布 %s（1=正 0=负 -1=中性）" % (LABELED, len(df), vc))


def cmd_eval(args):
    ecom = load_data()
    y = ecom["label"].values
    X = ecom["review"].map(lambda s: " ".join(tokenize(str(s)))).values
    idx = np.arange(len(ecom))
    rng = np.random.RandomState(42)
    rng.shuffle(idx)
    cut = int(len(idx) * 0.8)
    tr, te = idx[:cut], idx[cut:]

    from sklearn.naive_bayes import MultinomialNB
    vec = build_vectorizer().fit(X[tr])
    clf = MultinomialNB(alpha=1.0).fit(vec.transform(X[tr]), y[tr])

    acc_ecom = (clf.predict(vec.transform(X[te])) == y[te]).mean()
    print("电商留出集（%d 条）准确率：%.4f" % (len(te), acc_ecom))

    b = pd.read_csv(LABELED, encoding="utf-8-sig")
    sub = b[b["label"].isin([0, 1])].copy()
    print("B 站评论：总 %d，其中正/负 %d，中性 %d"
          % (len(b), len(sub), int((b["label"] == -1).sum())))
    if len(sub):
        Xb = sub["text"].map(lambda s: " ".join(tokenize(str(s)))).values
        pred = clf.predict(vec.transform(Xb))
        sub["pred"] = pred
        acc_b = (pred == sub["label"].values).mean()
        print("B 站正/负评论（%d 条）跨域准确率：%.4f  → 掉了 %.1f 个点"
              % (len(sub), acc_b, (acc_ecom - acc_b) * 100))
        # 模型把多少 B 站评论判成正/负
        print("B 站全量（含中性）预测分布：%s"
              % (pd.Series(clf.predict(vec.transform(b["text"].map(lambda s: " ".join(tokenize(str(s)))).values))).value_counts().to_dict()))
        print("\n判错的 5 条：")
        for _, r in sub[sub["pred"] != sub["label"]].head(5).iterrows():
            print("  真=%s 预=%s | %s" % (r["label"], r["pred"], r["text"][:60]))
        out = {"acc_ecom": round(float(acc_ecom), 4), "acc_bili": round(float(acc_b), 4),
               "n_ecom_test": int(len(te)), "n_bili": int(len(sub))}
        os.makedirs("eval/results", exist_ok=True)
        json.dump(out, open("eval/results/cross_domain.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("\n写入 eval/results/cross_domain.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("label")
    p1.add_argument("--workers", type=int, default=8)
    p1.add_argument("--resume", action="store_true")
    p1.set_defaults(func=cmd_label)
    p2 = sub.add_parser("eval")
    p2.set_defaults(func=cmd_eval)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
