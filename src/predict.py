# -*- coding: utf-8 -*-
"""预测封装：加载训练好的模型与向量化器，输入文本即可判别情感。

命令行用法：
    python -m src.predict --text "房间干净，服务很好"
    python -m src.predict --text "太差了" --probs
    python -m src.predict --file reviews.txt      # 一行一条
    echo "还行吧" | python -m src.predict
"""
import argparse
import os
import sys

import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "model.joblib")
VEC_PATH = os.path.join(ROOT, "vectorizer.joblib")

_LABEL_MAP = {1: "正向", 0: "负向"}

_CACHE = {}


def load():
    """加载模型与向量化器（进程内缓存，避免批量调用时重复读盘）。"""
    if "model" not in _CACHE:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH)):
            raise FileNotFoundError(
                "找不到 model.joblib / vectorizer.joblib，请先运行 python -m src.train --data data/data.csv"
            )
        _CACHE["model"] = joblib.load(MODEL_PATH)
        _CACHE["vec"] = joblib.load(VEC_PATH)
    return _CACHE["model"], _CACHE["vec"]


def predict_one(text: str) -> str:
    """判别单条文本情感，返回"正向"/"负向"。"""
    return predict_with_proba([text])[0]["label"]


def predict_many(texts):
    return [item["label"] for item in predict_with_proba(texts)]


def predict_with_proba(texts):
    """批量判别并返回标签与置信度。"""
    model, vec = load()
    X = vec.transform(list(texts))
    labels = model.predict(X)
    try:
        proba = model.predict_proba(X)
        confs = proba.max(axis=1)
    except AttributeError:  # 非概率模型时降级
        confs = [float("nan")] * len(labels)
    return [
        {
            "text": t,
            "label": _LABEL_MAP.get(int(l), "未知"),
            "confidence": round(float(c), 4) if c == c else None,
        }
        for t, l, c in zip(texts, labels, confs)
    ]


def _read_texts(args):
    if args.text:
        return [args.text]
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    data = sys.stdin.read().strip()
    if data:
        return [line.strip() for line in data.splitlines() if line.strip()]
    return ["这家酒店服务很好，房间干净舒适。", "房间太差，前台态度也不好。"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="中文情感判别（朴素贝叶斯 / TF-IDF）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--text", "-t", help="待判别的一句话")
    group.add_argument("--file", "-f", help="文本文件，一行一条")
    parser.add_argument("--probs", action="store_true", help="同时输出置信度")
    parser.add_argument("--json", action="store_true", help="按 JSON 行输出，便于管道处理")
    args = parser.parse_args(argv)

    texts = _read_texts(args)
    results = predict_with_proba(texts)

    for item in results:
        if args.json:
            import json

            print(json.dumps(item, ensure_ascii=False))
        elif args.probs:
            print("%s\t%s\t%s" % (item["label"], item["confidence"], item["text"]))
        else:
            print("%s\t%s" % (item["label"], item["text"]))


if __name__ == "__main__":
    main()
