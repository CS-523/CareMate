#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""爬虫抓取 + 向量库增量入库闭环脚本。

用法：
    python script/run_crawler_ingest.py --spider iyanghua --max-items 50
    python script/run_crawler_ingest.py --spider cta --max-items 50 --domain fish
    python script/run_crawler_ingest.py --ingest-only   # 仅将已有 data/crawled/ 增量灌库
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from script.build_vector_store import DEFAULT_CRAWLED_DIR, ingest_crawled
from src.embedding_client import RemoteTextEmbedder
from src import vector_store as vs


def run_spider(spider: str, max_items: int) -> int:
    crawler_dir = REPO_ROOT / "crawler"
    cmd = [
        sys.executable,
        "-m",
        "scrapy",
        "crawl",
        spider,
        "-s",
        f"CLOSESPIDER_ITEMCOUNT={max_items}",
    ]
    print("执行爬虫：", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(crawler_dir))
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Scrapy 爬取 + 增量灌入 Chroma text_chunks")
    parser.add_argument("--spider", default="iyanghua", help="Scrapy spider 名称，如 iyanghua / cta / mlcscs")
    parser.add_argument("--max-items", type=int, default=50, help="单次抓取条数上限（CLOSESPIDER_ITEMCOUNT）")
    parser.add_argument("--domain", choices=["fish", "flower"], default=None)
    parser.add_argument("--ingest-only", action="store_true", help="跳过爬取，仅将 data/crawled 增量灌库")
    parser.add_argument("--embedding-url", default="http://localhost:8002/v1")
    parser.add_argument("--model", default="Qwen3-Embedding-0.6B")
    args = parser.parse_args()

    if not args.ingest_only:
        rc = run_spider(args.spider, args.max_items)
        if rc != 0:
            print(f"爬虫退出码 {rc}，继续尝试对已落盘数据做增量入库……")

    client = vs.get_client()
    embedder = RemoteTextEmbedder(base_url=args.embedding_url, model=args.model)
    summary = ingest_crawled(DEFAULT_CRAWLED_DIR, args.domain, embedder, client)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
