#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4.1 向量库灌库脚本：读取 data/processed → 编码 → 写入 Chroma。

用法：
    python script/build_vector_store.py                     # 文本+图片全部灌库
    python script/build_vector_store.py --text-only         # 只灌文本
    python script/build_vector_store.py --images-only       # 只灌图片
    python script/build_vector_store.py --domain fish       # 只灌养鱼领域
    python script/build_vector_store.py --rebuild           # 删库重建
    python script/build_vector_store.py \
        --embedding-url http://localhost:8002/v1 --concurrency 16

前置：Qwen3-Embedding 已用 swift deploy 部署（默认 8002，--task_type embedding）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.embedding_client import LocalImageEmbedder, RemoteTextEmbedder
from src import vector_store as vs

TEXT_ENCODE_BATCH = 1000   # 文本分批编码+落库
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_CRAWLED_DIR = REPO_ROOT / "data" / "crawled"
DEFAULT_VIDEOS_DIR = REPO_ROOT / "data" / "processed_videos"

_SITE_DEFAULT_DOMAIN = {
    "cta": "fish",
    "discuz_fish": "fish",
    "tieba": "fish",
    "iyanghua": "flower",
    "mlcscs": "flower",
    "znds": "fish",
}


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #

def load_book_dirs(processed_dir: Path, domain: Optional[str]) -> List[Tuple[str, Path]]:
    """返回 (书名, 书目录) 列表，跳过没有 chunks.jsonl 的目录。"""
    books: List[Tuple[str, Path]] = []
    for book_dir in sorted(p for p in processed_dir.iterdir() if p.is_dir()):
        chunks_path = book_dir / "chunks.jsonl"
        if not chunks_path.exists():
            continue
        books.append((book_dir.name, book_dir))
    return books


def read_chunks(chunks_path: Path, domain: Optional[str]) -> List[Dict[str, Any]]:
    chunks = []
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            if domain and chunk.get("domain") != domain:
                continue
            chunks.append(chunk)
    return chunks


# --------------------------------------------------------------------------- #
# 文本灌库
# --------------------------------------------------------------------------- #

def ingest_text(
    books: List[Tuple[str, Path]],
    domain: Optional[str],
    embedder: RemoteTextEmbedder,
    client,
) -> Dict[str, int]:
    # 汇总：空文本跳过（含图片的块经 images 库承载），id 去重
    pending: List[Dict[str, Any]] = []
    seen_ids = set()
    skipped_empty = 0
    skipped_dup = 0
    for _, book_dir in books:
        for chunk in read_chunks(book_dir / "chunks.jsonl", domain):
            if not chunk.get("text", "").strip():
                skipped_empty += 1
                continue
            chunk_id = chunk.get("chunk_id", "")
            if not chunk_id or chunk_id in seen_ids:
                skipped_dup += 1
                continue
            seen_ids.add(chunk_id)
            pending.append(chunk)

    print(f"[文本] 待入库 {len(pending)} 块；跳过空文本块 {skipped_empty}、重复 id {skipped_dup}")
    if not pending:
        return {"upserted": 0, "skipped_empty": skipped_empty, "skipped_dup": skipped_dup}

    embedder.health_check()
    text_dim = embedder.dim
    print(f"[文本] Embedding 服务正常，向量维度 {text_dim}")

    collection = vs.get_collection(client, vs.TEXT_SPEC)
    upserted = 0
    for start in range(0, len(pending), TEXT_ENCODE_BATCH):
        batch = pending[start : start + TEXT_ENCODE_BATCH]
        texts = [c["text"] for c in batch]
        print(f"[文本] 编码 {start + 1}~{start + len(batch)} / {len(pending)}")
        vectors = embedder.encode(texts)
        ids = [c["chunk_id"] for c in batch]
        metadatas = [vs.clean_text_metadata(c) for c in batch]
        vs.upsert_batched(collection, ids, vectors, metadatas, documents=texts)
        upserted += len(batch)

    print(f"[文本] 完成，collection 现有 {collection.count()} 块")
    return {
        "upserted": upserted,
        "skipped_empty": skipped_empty,
        "skipped_dup": skipped_dup,
        "total_in_collection": collection.count(),
    }


# --------------------------------------------------------------------------- #
# 图片灌库
# --------------------------------------------------------------------------- #

def _image_id(rel_file: str) -> str:
    return "img_" + hashlib.sha1(rel_file.encode("utf-8")).hexdigest()[:24]


def collect_image_entries(
    books: List[Tuple[str, Path]], domain: Optional[str]
) -> List[Dict[str, Any]]:
    """汇总所有图片条目（按书名+相对路径去重），补全本地绝对路径与来源信息。"""
    merged: Dict[str, Dict[str, Any]] = {}
    missing = 0
    for book, book_dir in books:
        for chunk in read_chunks(book_dir / "chunks.jsonl", domain):
            for img in chunk.get("images") or []:
                rel_file = img.get("file", "")
                if not rel_file:
                    continue
                abs_path = book_dir / rel_file
                if not abs_path.exists():
                    missing += 1
                    continue
                dedup_key = f"{book}/{rel_file}"
                if dedup_key in merged:
                    continue
                merged[dedup_key] = {
                    "file": rel_file,
                    "dedup_key": dedup_key,
                    "abs_path": str(abs_path),
                    "source_book": book,
                    "domain": chunk.get("domain", ""),
                    "caption": img.get("caption", ""),
                    "context": img.get("context", chunk.get("text", "")),
                    "page": img.get("page"),
                }
    if missing:
        print(f"[图片] {missing} 个条目文件不存在，已跳过")
    return list(merged.values())


def ingest_images(
    books: List[Tuple[str, Path]],
    domain: Optional[str],
    embedder: LocalImageEmbedder,
    client,
) -> Dict[str, int]:
    entries = collect_image_entries(books, domain)
    print(f"[图片] 待入库 {len(entries)} 张")
    if not entries:
        return {"upserted": 0, "unreadable": 0, "missing": 0}

    collection = vs.get_collection(client, vs.IMAGE_SPEC)
    paths = [e["abs_path"] for e in entries]
    vectors: List[List[float]] = []
    unreadable = 0

    # 逐张容错：损坏图片计数跳过，其余按批编码
    valid_entries: List[Dict[str, Any]] = []
    valid_paths: List[str] = []
    from PIL import Image

    for entry, path in zip(entries, paths):
        try:
            with Image.open(path) as img:
                img.verify()
            valid_entries.append(entry)
            valid_paths.append(path)
        except Exception:  # noqa: BLE001
            unreadable += 1

    print(f"[图片] 可读 {len(valid_entries)} 张，损坏 {unreadable} 张；开始编码")
    image_dim = embedder.dim
    vectors = embedder.encode_images(valid_paths)

    ids = [
        _image_id(e["file"] if e["source_book"] in e["file"] else e["dedup_key"])
        for e in valid_entries
    ]
    metadatas = [vs.clean_image_metadata(e) for e in valid_entries]
    vs.upsert_batched(collection, ids, vectors, metadatas)

    print(f"[图片] 完成，collection 现有 {collection.count()} 张")
    return {
        "upserted": len(valid_entries),
        "unreadable": unreadable,
        "missing": 0,
        "total_in_collection": collection.count(),
    }


# --------------------------------------------------------------------------- #
# 爬虫数据与视频分段增量灌库
# --------------------------------------------------------------------------- #

def _split_crawled_text(text: str, max_chars: int = 600, overlap: int = 80) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(text):
        part = text[start : start + max_chars].strip()
        if part:
            chunks.append(part)
        if start + max_chars >= len(text):
            break
        start += step
    return chunks


def collect_crawled_chunks(
    crawled_dir: Path, domain: Optional[str] = None
) -> List[Dict[str, Any]]:
    """读取 data/crawled/<site>/*.jsonl 并转为与 text_chunks 对齐的块列表。"""
    if not crawled_dir.exists():
        return []
    chunks: List[Dict[str, Any]] = []
    seen_ids = set()
    for jsonl_path in sorted(crawled_dir.rglob("*.jsonl")):
        site = jsonl_path.parent.name
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item_domain = (
                    item.get("domain")
                    or _SITE_DEFAULT_DOMAIN.get(site, "")
                )
                if domain and item_domain != domain:
                    continue
                title = (item.get("title") or "").strip()
                content = (item.get("content") or "").strip()
                replies = item.get("replies") or []
                reply_lines = [
                    f"[回复] {r.get('content', '').strip()}"
                    for r in replies[:5]
                    if (r.get("content") or "").strip()
                ]
                full_parts = [p for p in (title, content, "\n".join(reply_lines)) if p]
                full_text = "\n".join(full_parts).strip()
                if len(full_text) < 40:
                    continue
                url = (item.get("url") or "").strip()
                base_key = url or f"{site}:{title}:{full_text[:60]}"
                for idx, part in enumerate(_split_crawled_text(full_text)):
                    cid = "crawl_" + hashlib.sha1(f"{base_key}#{idx}".encode("utf-8")).hexdigest()[:20]
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    try:
                        rel_source = str(jsonl_path.relative_to(REPO_ROOT))
                    except ValueError:
                        rel_source = str(jsonl_path)
                    chunks.append({
                        "chunk_id": cid,
                        "text": part,
                        "source": rel_source,
                        "source_type": "web",
                        "parse_backend": f"scrapy-{site}",
                        "domain": item_domain,
                        "book": f"社区经验·{site}",
                        "chapter_path": [title] if title else [site],
                        "pages": [],
                        "char_count": len(part),
                        "token_est": len(part),
                        "url": url,
                        "post_type": item.get("post_type", ""),
                        "quality_score": item.get("quality_score"),
                    })
    return chunks


def ingest_crawled(
    crawled_dir: Path,
    domain: Optional[str],
    embedder: RemoteTextEmbedder,
    client,
) -> Dict[str, int]:
    """增量将 data/crawled/ 清洗数据编码写入 text_chunks（已存在 id 跳过）。"""
    pending = collect_crawled_chunks(crawled_dir, domain)
    print(f"[爬虫] 发现候选块 {len(pending)} 条（目录：{crawled_dir}）")
    if not pending:
        return {"upserted": 0, "skipped_existing": 0}

    collection = vs.get_collection(client, vs.TEXT_SPEC)
    # 增量去重：跳过已入库的 chunk_id
    new_chunks: List[Dict[str, Any]] = []
    for start in range(0, len(pending), 500):
        batch = pending[start : start + 500]
        existing = set((collection.get(ids=[c["chunk_id"] for c in batch]) or {}).get("ids") or [])
        for c in batch:
            if c["chunk_id"] not in existing:
                new_chunks.append(c)

    skipped_existing = len(pending) - len(new_chunks)
    if not new_chunks:
        print(f"[爬虫] 全部 {skipped_existing} 条均已入库，跳过")
        return {"upserted": 0, "skipped_existing": skipped_existing, "total_in_collection": collection.count()}

    embedder.health_check()
    vs.verify_fingerprint({
        "embedding_url": embedder.base_url,
        "text_model": embedder.model,
        "text_dim": embedder.dim,
    })
    for start in range(0, len(new_chunks), TEXT_ENCODE_BATCH):
        batch = new_chunks[start : start + TEXT_ENCODE_BATCH]
        texts = [c["text"] for c in batch]
        print(f"[爬虫] 编码 {start + 1}~{start + len(batch)} / {len(new_chunks)}")
        vectors = embedder.encode(texts)
        ids = [c["chunk_id"] for c in batch]
        metadatas = [vs.clean_text_metadata(c) for c in batch]
        vs.upsert_batched(collection, ids, vectors, metadatas, documents=texts)

    print(f"[爬虫] 完成，新增 {len(new_chunks)} 块，跳过已存在 {skipped_existing} 块，总计 {collection.count()} 块")
    return {
        "upserted": len(new_chunks),
        "skipped_existing": skipped_existing,
        "total_in_collection": collection.count(),
    }


def ingest_videos(
    videos_dir: Path,
    domain: Optional[str],
    embedder: RemoteTextEmbedder,
    client,
) -> Dict[str, int]:
    """增量将 data/processed_videos/*/segments.jsonl 编码写入 video_segments。"""
    if not videos_dir.exists():
        print(f"[视频] 目录不存在：{videos_dir}，跳过")
        return {"upserted": 0, "skipped_existing": 0}

    pending: List[Dict[str, Any]] = []
    seen_ids = set()
    for seg_path in sorted(videos_dir.rglob("segments.jsonl")):
        with seg_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    seg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if domain and seg.get("domain") != domain:
                    continue
                text = (seg.get("text") or "").strip()
                seg_id = seg.get("segment_id") or ""
                if not text or not seg_id or seg_id in seen_ids:
                    continue
                seen_ids.add(seg_id)
                pending.append(seg)

    print(f"[视频] 发现候选分段 {len(pending)} 条")
    if not pending:
        return {"upserted": 0, "skipped_existing": 0}

    collection = vs.get_collection(client, vs.VIDEO_SPEC)
    new_segs: List[Dict[str, Any]] = []
    for start in range(0, len(pending), 500):
        batch = pending[start : start + 500]
        existing = set((collection.get(ids=[s["segment_id"] for s in batch]) or {}).get("ids") or [])
        for s in batch:
            if s["segment_id"] not in existing:
                new_segs.append(s)

    skipped_existing = len(pending) - len(new_segs)
    if not new_segs:
        print(f"[视频] 全部 {skipped_existing} 条均已入库，跳过")
        return {"upserted": 0, "skipped_existing": skipped_existing, "total_in_collection": collection.count()}

    embedder.health_check()
    vs.verify_fingerprint({
        "embedding_url": embedder.base_url,
        "text_model": embedder.model,
        "text_dim": embedder.dim,
    })
    for start in range(0, len(new_segs), TEXT_ENCODE_BATCH):
        batch = new_segs[start : start + TEXT_ENCODE_BATCH]
        texts = [s["text"] for s in batch]
        vectors = embedder.encode(texts)
        ids = [s["segment_id"] for s in batch]
        metadatas = [vs.clean_video_metadata(s) for s in batch]
        vs.upsert_batched(collection, ids, vectors, metadatas, documents=texts)

    print(f"[视频] 完成，新增 {len(new_segs)} 条，跳过已存在 {skipped_existing} 条，总计 {collection.count()} 条")
    return {
        "upserted": len(new_segs),
        "skipped_existing": skipped_existing,
        "total_in_collection": collection.count(),
    }


# --------------------------------------------------------------------------- #
# 编排
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="4.1 向量库灌库（书籍 / 爬虫 / 视频 → Chroma）")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--crawled-dir", type=Path, default=DEFAULT_CRAWLED_DIR)
    parser.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    parser.add_argument("--domain", choices=["fish", "flower"], default=None)
    parser.add_argument("--rebuild", action="store_true", help="删除旧库全部重建")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--images-only", action="store_true")
    parser.add_argument("--include-crawled", action="store_true", help="同时增量灌入 data/crawled 数据")
    parser.add_argument("--crawled-only", action="store_true", help="仅增量灌入 data/crawled 数据")
    parser.add_argument("--include-videos", action="store_true", help="同时增量灌入 data/processed_videos 分段")
    parser.add_argument("--videos-only", action="store_true", help="仅增量灌入 data/processed_videos 分段")
    parser.add_argument("--embedding-url", default="http://localhost:8002/v1")
    parser.add_argument("--model", default="Qwen3-Embedding-0.6B", help="文本 embedding 服务的模型名")
    parser.add_argument("--image-model", default="AI-ModelScope/chinese-clip-vit-large-patch14")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    started = time.monotonic()
    if args.rebuild:
        print("删除旧库（--rebuild）")
        vs.reset_store()

    only_extra = args.crawled_only or args.videos_only
    do_books_text = (not only_extra) and (not args.images_only)
    do_books_images = (not only_extra) and (not args.text_only)
    do_crawled = args.crawled_only or args.include_crawled
    do_videos = args.videos_only or args.include_videos

    books: List[Tuple[str, Path]] = []
    if do_books_text or do_books_images:
        if not args.processed_dir.exists():
            print(f"处理数据目录不存在：{args.processed_dir}；请先运行 script/process_books.py")
            return 1
        books = load_book_dirs(args.processed_dir, args.domain)
        if not books:
            print("没有找到包含 chunks.jsonl 的书籍目录")
            return 1
        print(f"书籍目录 {len(books)} 个：" + "、".join(b for b, _ in books))

    text_dim = vs.TEXT_SPEC.dim
    image_dim = vs.IMAGE_SPEC.dim
    client = vs.get_client()
    summary: Dict[str, Any] = {}
    text_embedder: Optional[RemoteTextEmbedder] = None

    def _get_text_embedder() -> RemoteTextEmbedder:
        nonlocal text_embedder
        if text_embedder is None:
            text_embedder = RemoteTextEmbedder(
                base_url=args.embedding_url,
                model=args.model,
                concurrency=args.concurrency,
            )
        return text_embedder

    if do_books_text:
        emb = _get_text_embedder()
        summary["text"] = ingest_text(books, args.domain, emb, client)
        text_dim = emb.dim

    if do_crawled:
        emb = _get_text_embedder()
        summary["crawled"] = ingest_crawled(args.crawled_dir, args.domain, emb, client)
        text_dim = emb.dim

    if do_videos:
        emb = _get_text_embedder()
        summary["videos"] = ingest_videos(args.videos_dir, args.domain, emb, client)
        text_dim = emb.dim

    if do_books_images:
        image_embedder = LocalImageEmbedder(model_id=args.image_model)
        summary["images"] = ingest_images(books, args.domain, image_embedder, client)
        image_dim = image_embedder.dim

    partial: Dict[str, Any] = {"embedding_url": args.embedding_url}
    if do_books_text or do_crawled or do_videos:
        partial["text_model"] = args.model
        partial["text_dim"] = text_dim
    if do_books_images:
        partial["image_model"] = args.image_model
        partial["image_dim"] = image_dim
    vs.verify_fingerprint(partial)

    elapsed = round(time.monotonic() - started, 1)
    print("\n===== 灌库汇总 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"总耗时 {elapsed}s；向量库位置：{vs.CHROMA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
