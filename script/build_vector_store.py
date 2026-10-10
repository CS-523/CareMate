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
    """汇总所有图片条目（按相对路径去重），补全本地绝对路径与来源信息。"""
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
                if rel_file in merged:
                    continue
                merged[rel_file] = {
                    "file": rel_file,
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

    ids = [_image_id(e["file"]) for e in valid_entries]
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
# 编排
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="4.1 向量库灌库（data/processed → Chroma）")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--domain", choices=["fish", "flower"], default=None)
    parser.add_argument("--rebuild", action="store_true", help="删除旧库全部重建")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--images-only", action="store_true")
    parser.add_argument("--embedding-url", default="http://localhost:8002/v1")
    parser.add_argument("--model", default="Qwen3-Embedding-0.6B", help="文本 embedding 服务的模型名")
    parser.add_argument("--image-model", default="AI-ModelScope/chinese-clip-vit-large-patch14")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    if not args.processed_dir.exists():
        print(f"处理数据目录不存在：{args.processed_dir}；请先运行 script/process_books.py")
        return 1

    started = time.monotonic()
    if args.rebuild:
        print("删除旧库（--rebuild）")
        vs.reset_store()

    books = load_book_dirs(args.processed_dir, args.domain)
    if not books:
        print("没有找到包含 chunks.jsonl 的书籍目录")
        return 1
    print(f"书籍目录 {len(books)} 个：" + "、".join(b for b, _ in books))

    do_text = not args.images_only
    do_images = not args.text_only

    text_dim = vs.TEXT_SPEC.dim
    image_dim = vs.IMAGE_SPEC.dim
    image_embedder = None

    client = vs.get_client()
    summary: Dict[str, Any] = {}

    if do_text:
        text_embedder = RemoteTextEmbedder(
            base_url=args.embedding_url,
            model=args.model,
            concurrency=args.concurrency,
        )
        summary["text"] = ingest_text(books, args.domain, text_embedder, client)
        text_dim = text_embedder.dim

    if do_images:
        image_embedder = LocalImageEmbedder(model_id=args.image_model)
        summary["images"] = ingest_images(books, args.domain, image_embedder, client)
        image_dim = image_embedder.dim

    # 指纹：增量校验，只核对本次实际灌库的侧
    partial: Dict[str, Any] = {"embedding_url": args.embedding_url}
    if do_text:
        partial["text_model"] = args.model
        partial["text_dim"] = text_dim
    if do_images:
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
