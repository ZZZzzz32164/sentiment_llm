# -*- coding: utf-8 -*-
"""爬 B 站热门视频评论区，作为真实中文短文本语料。

为什么用评论区：公开接口、无需登录、翻页稳定；语言是真实网络口语
（梗、反讽、缩写、表情符号），和电商评论是不同领域，正好用来测跨域。

用法：
    python -m src.crawl_bili --videos 10 --per-video 500 --out data/bili_reviews.csv
"""
import argparse
import csv
import json
import os
import random
import time

import requests

API_MAIN = "https://api.bilibili.com/x/v2/reply/main"
API_RANK = "https://api.bilibili.com/x/web-interface/ranking/v2"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.bilibili.com",
}
FIELDS = ["aid", "title", "rpid", "message", "like", "ctime"]


def top_videos(n):
    r = requests.get(API_RANK, params={"rid": 0, "type": "all"}, headers=HEADERS, timeout=30)
    r.raise_for_status()
    items = r.json()["data"]["list"]
    items.sort(key=lambda x: x["stat"]["reply"], reverse=True)
    return [{"aid": it["aid"], "title": it["title"], "n_reply": it["stat"]["reply"]}
            for it in items if it["stat"]["reply"] >= 500][:n]


def crawl_video(aid, title, limit, delay):
    """用 reply/main 的 cursor 翻页（mode=3 按热度，稳定返回约 16 条/页）。"""
    rows, nxt, guard = [], 0, 0
    while len(rows) < limit and guard < 200:
        guard += 1
        params = {"type": 1, "oid": aid, "mode": 3, "next": nxt}
        data = None
        for attempt in range(3):
            try:
                r = requests.get(API_MAIN, params=params, headers=HEADERS, timeout=30)
                data = r.json()
                break
            except Exception as e:
                if attempt == 2:
                    print("    [warn] %s 第 %d 页失败：%s" % (aid, guard, type(e).__name__))
                else:
                    time.sleep(2.0 + attempt * 2.0)
        if data is None:
            break
        if data.get("code") != 0:
            break
        d = data.get("data") or {}
        replies = d.get("replies") or []
        if not replies:
            break
        for it in replies:
            msg = (it.get("content", {}) or {}).get("message", "") or ""
            if not msg.strip():
                continue
            rows.append({
                "aid": aid,
                "title": title,
                "rpid": it.get("rpid"),
                "message": msg.replace("\n", " ").strip(),
                "like": it.get("like") or 0,
                "ctime": it.get("ctime") or 0,
            })
        cur = d.get("cursor") or {}
        nxt = cur.get("next") or 0
        if not nxt or cur.get("is_end"):
            break
        # 一页之后要带上 offset，否则会重复第一页
        pr = cur.get("pagination_reply") or {}
        off = pr.get("next_offset")
        if off:
            params["pagination_str"] = json.dumps({"offset": off}, ensure_ascii=False)
        time.sleep(delay + random.random() * 0.15)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=10)
    ap.add_argument("--per-video", type=int, default=500)
    ap.add_argument("--out", default="data/bili_reviews.csv")
    ap.add_argument("--delay", type=float, default=0.45)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    vids = top_videos(args.videos)
    print("候选视频 %d 个，开始抓评论…" % len(vids))

    all_rows, seen = [], set()
    if os.path.exists(args.out) and args.append:
        with open(args.out, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                seen.add(row["rpid"])
                all_rows.append(row)
        print("已有 %d 条，继续追加" % len(all_rows))
    for i, v in enumerate(vids, 1):
        rows = crawl_video(v["aid"], v["title"], args.per_video, args.delay)
        for r in rows:
            if r["rpid"] in seen:
                continue
            seen.add(r["rpid"])
            all_rows.append(r)
        print("  [%d/%d] %-26s → %d 条（累计 %d）"
              % (i, len(vids), v["title"][:26], len(rows), len(all_rows)))
        time.sleep(args.delay)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print("写入 %s：%d 条" % (args.out, len(all_rows)))


if __name__ == "__main__":
    main()
