# -*- coding: utf-8 -*-
"""体检脚本：把项目里几处「看着没问题、被问就露馅」的地方量化出来。

1) 训练标签本身的噪声：300 条里 LLM 标注和真标签一致率多少
2) 300 条 LLM 标签 vs 300 条真标签，在同一个大测试集上的差距
3) TF-IDF + MultinomialNB 这个组合是否最优（对比 CountVectorizer）
4) 特征里丢掉单字（len(w)==1）损失了多少

用法：python -m eval.diagnostics
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jieba                                    # noqa: E402
from src.data_loader import load_data           # noqa: E402
from src.features import STOPWORDS, build_vectorizer, clean, tokenize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "data.csv")
ANN = os.path.join(ROOT, "data", "llm_annotated.csv")
SEED = 42


def tok_keep_single(text):
    """保留单字（当前方案）：只去停用词与纯标点。"""
    words = jieba.lcut(clean(text))
    return [w for w in words if w.strip() and w not in STOPWORDS]


def tok_drop_single(text):
    """丢弃单字（旧方案，用于消融对照）。"""
    words = jieba.lcut(clean(text))
    return [w for w in words if w.strip() and w not in STOPWORDS and len(w) > 1]


def main():
    df = load_data(DATA)
    X, y = df["review"].astype(str).values, df["label"].astype(int).values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    print("全量：训练 %d / 测试 %d" % (len(Xtr), len(Xte)))

    # ---- 1) 训练标签噪声 ----
    ann = pd.read_csv(ANN)
    agree = float((ann["label"].astype(int) == ann["llm_label"].astype(int)).mean())
    n_bad = int((ann["label"].astype(int) != ann["llm_label"].astype(int)).sum())
    print("\n[1] 300 条标注里，LLM 标签与真标签一致率 %.4f（错 %d 条）" % (agree, n_bad))

    # ---- 2) 300 条 LLM 标签 vs 300 条真标签，同一测试集 ----
    v_llm = build_vectorizer()
    Xl = v_llm.fit_transform(ann["review"].astype(str).values)
    m_llm = MultinomialNB(alpha=1.0).fit(Xl, ann["llm_label"].astype(int).values)
    acc_llm = accuracy_score(yte, m_llm.predict(v_llm.transform(Xte)))

    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(Xtr), len(ann), replace=False)
    v_true = build_vectorizer()
    Xt = v_true.fit_transform(Xtr[idx])
    m_true = MultinomialNB(alpha=1.0).fit(Xt, ytr[idx])
    acc_true = accuracy_score(yte, m_true.predict(v_true.transform(Xte)))
    print("[2] 同一测试集上：300 条 LLM 标签 -> %.4f ；300 条真标签 -> %.4f" % (acc_llm, acc_true))

    # ---- 3) 特征/模型组合 ----
    print("\n[3] 全量 5 万条上的组合对比")
    v_tf = build_vectorizer()
    Xtf_tr, Xtf_te = v_tf.fit_transform(Xtr), v_tf.transform(Xte)
    acc_nb_tfidf = accuracy_score(yte, MultinomialNB(alpha=1.0).fit(Xtf_tr, ytr).predict(Xtf_te))
    acc_lr_tfidf = accuracy_score(
        yte, LogisticRegression(max_iter=1000, C=4.0).fit(Xtf_tr, ytr).predict(Xtf_te))

    cv = CountVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                         min_df=2, max_features=5000)
    Xc_tr, Xc_te = cv.fit_transform(Xtr), cv.transform(Xte)
    acc_nb_count = accuracy_score(yte, MultinomialNB(alpha=1.0).fit(Xc_tr, ytr).predict(Xc_te))
    print("  TF-IDF + NB        %.4f   <- 当前方案" % acc_nb_tfidf)
    print("  TF-IDF + LR        %.4f" % acc_lr_tfidf)
    print("  Count  + NB        %.4f   <- 与多项式NB的假设更匹配" % acc_nb_count)

    # ---- 4) 丢单字的影响 ----
    print("\n[4] 特征里保留单字 vs 丢弃单字（全量，同一 80/20 切分）")
    v_keep = TfidfVectorizer(tokenizer=tok_keep_single, token_pattern=None,
                             ngram_range=(1, 2), min_df=2, max_features=5000,
                             sublinear_tf=True)
    Xk_tr, Xk_te = v_keep.fit_transform(Xtr), v_keep.transform(Xte)
    acc_keep = accuracy_score(yte, MultinomialNB(alpha=1.0).fit(Xk_tr, ytr).predict(Xk_te))

    v_drop = TfidfVectorizer(tokenizer=tok_drop_single, token_pattern=None,
                             ngram_range=(1, 2), min_df=2, max_features=5000,
                             sublinear_tf=True)
    Xd_tr, Xd_te = v_drop.fit_transform(Xtr), v_drop.transform(Xte)
    acc_drop = accuracy_score(yte, MultinomialNB(alpha=1.0).fit(Xd_tr, ytr).predict(Xd_te))
    print("  保留单字（当前方案） %.4f" % acc_keep)
    print("  丢弃单字（旧方案）   %.4f   差 %+.4f" % (acc_drop, acc_keep - acc_drop))


if __name__ == "__main__":
    main()
