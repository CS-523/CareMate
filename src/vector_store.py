#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4.1 向量库：Chroma 持久化存储 + collection schema + 模型指纹管理。

多库分离（对应方案 4.1）：
    - text_chunks：文本块，1024 维，cosine
    - images：图片，768 维，cosine
    - video_segments：预留（暂无视频数据，不创建）

模型指纹：同一向量目录只能对应固定的 embedding 模型/维度/服务地址，
更换模型必须 --rebuild，避免向量维度混用。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
STORE_DIR = REPO_ROOT / "data" / "vector_store"
CHROMA_DIR = STORE_DIR / "chroma"
FINGERPRINT_PATH = STORE_DIR / "embedding_fingerprint.json"

TEXT_COLLECTION = "text_chunks"
IMAGE_COLLECTION = "images"
VIDEO_COLLECTION = "video_segments"  # 仅预留名称

UPSERT_BATCH = 200
UPSERT_MAX_RETRIES = 6


# --------------------------------------------------------------------------- #
# collection 元数据字段定义（文档即 schema）
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CollectionSpec:
    name: str
    dim: int
    description: str
    metadata_fields: List[str]


TEXT_SPEC = CollectionSpec(
    name=TEXT_COLLECTION,
    dim=1024,
    description="书籍/网页/视频字幕文本块",
    metadata_fields=[
        "source",        # 原始文件相对路径
        "source_type",   # pdf / epub / web
        "parse_backend", # pymupdf / mineru-vlm / epub
        "domain",        # fish / flower
        "book",          # 书名
        "chapter_path",  # 章节路径，" > " 拼接
        "pages",         # 页码，"," 拼接
        "char_count",
        "token_est",
        "image_refs",    # 关联图片文件名，";" 拼接
    ],
)

IMAGE_SPEC = CollectionSpec(
    name=IMAGE_COLLECTION,
    dim=768,
    description="书籍图鉴/正文配图",
    metadata_fields=[
        "file",          # 图片相对仓库的路径
        "source_book",
        "domain",
        "caption",       # 图注
        "context",       # 关联正文（截断）
        "page",
    ],
)

VIDEO_SPEC = CollectionSpec(
    name=VIDEO_COLLECTION,
    dim=1024,
    description="教学视频分段（字幕/摘要+关键帧+时间戳）",
    metadata_fields=[
        "source",
        "source_type",   # video
        "domain",        # fish / flower
        "title",
        "bvid",
        "url",           # 带 ?t= 秒数的时间戳直达链接
        "start_sec",
        "end_sec",
        "timestamp",     # MM:SS-MM:SS
        "keyframe_path",
        "uploader",
    ],
)


# --------------------------------------------------------------------------- #
# 模型指纹
# --------------------------------------------------------------------------- #

def expected_fingerprint(
    text_model: str,
    text_dim: int,
    image_model: str,
    image_dim: int,
    embedding_url: str,
) -> Dict[str, Any]:
    return {
        "text_model": text_model,
        "text_dim": int(text_dim),
        "image_model": image_model,
        "image_dim": int(image_dim),
        "embedding_url": embedding_url,
    }


def verify_fingerprint(expected: Dict[str, Any]) -> None:
    """增量校验/写入指纹：只校验本次实际灌库的部分。

    - 指纹不存在则初始化，未灌库的侧保留占位 "(not built)"。
    - 已构建侧的模型/维度/地址不一致则拒绝并提示重建；
      占位值 "(not built)" 视为尚未构建，直接补全。
    """
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    if FINGERPRINT_PATH.exists():
        current = json.loads(FINGERPRINT_PATH.read_text(encoding="utf-8"))
    else:
        current = {
            "text_model": "(not built)",
            "text_dim": 0,
            "image_model": "(not built)",
            "image_dim": 0,
            "embedding_url": "",
        }

    diff = {
        key: (current.get(key), expected[key])
        for key in expected
        if current.get(key) not in (None, "(not built)", 0, "")
        and current.get(key) != expected[key]
    }
    if diff:
        details = "\n".join(f"  {k}: 现有 {v0}，本次 {v1}" for k, (v0, v1) in diff.items())
        raise RuntimeError(
            "向量库与本次 embedding 配置不一致：\n" + details +
            "\n请加 --rebuild 删除旧库后重新灌库（换模型后必须全部重新向量化）。"
        )

    current.update(expected)
    if "built_at" not in current:
        current["built_at"] = _now()
    FINGERPRINT_PATH.write_text(
        json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def reset_store() -> None:
    """删库重建：删除 chroma 目录与指纹。"""
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    if FINGERPRINT_PATH.exists():
        FINGERPRINT_PATH.unlink()
    STORE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Chroma 客户端与 collection
# --------------------------------------------------------------------------- #

def get_client(store_path: Path = CHROMA_DIR):
    import chromadb

    store_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(store_path))


def get_collection(client, spec: CollectionSpec):
    return client.get_or_create_collection(
        name=spec.name,
        metadata={
            "hnsw:space": "cosine",
            "description": spec.description,
        },
    )


def existing_collection_names(client) -> List[str]:
    try:
        return [c.name for c in client.list_collections()]
    except Exception:  # noqa: BLE001 - 兼容不同版本返回形态
        return []


def upsert_batched(
    collection,
    ids: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    metadatas: Sequence[Dict[str, Any]],
    documents: Optional[Sequence[str]] = None,
    batch_size: int = UPSERT_BATCH,
) -> None:
    import time as _time

    def _do_upsert(payload: Dict[str, Any]) -> None:
        # Chroma 1.5.x 的 compaction/log 为异步过程，偶发 InternalError，
        # 等待 compaction 完成后重试即可恢复
        for attempt in range(UPSERT_MAX_RETRIES):
            try:
                collection.upsert(**payload)
                return
            except Exception as exc:  # noqa: BLE001
                name = type(exc).__name__
                message = str(exc)
                transient = name in ("InternalError", "OperationalError") or any(
                    k in message for k in ("compaction", "compactor", "log store")
                )
                if not transient or attempt == UPSERT_MAX_RETRIES - 1:
                    raise
                _time.sleep(4 * (attempt + 1))

    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        payload: Dict[str, Any] = {
            "ids": list(ids[start:end]),
            "embeddings": [list(v) for v in embeddings[start:end]],
            "metadatas": list(metadatas[start:end]),
        }
        if documents is not None:
            payload["documents"] = list(documents[start:end])
        _do_upsert(payload)


def query_topk(collection, query_embedding: Sequence[float], topk: int = 3):
    return collection.query(
        query_embeddings=[list(query_embedding)],
        n_results=topk,
        include=["documents", "metadatas", "distances"],
    )


# --------------------------------------------------------------------------- #
# metadata 清洗：Chroma 只接受 str/int/float/bool/None
# --------------------------------------------------------------------------- #

MAX_CONTEXT_CHARS = 800
MAX_IMAGE_REFS = 8


def clean_text_metadata(chunk: Dict[str, Any]) -> Dict[str, Any]:
    images = chunk.get("images") or []
    image_refs = []
    for img in images:
        ref = img.get("file", "") if isinstance(img, dict) else str(img)
        if ref:
            image_refs.append(Path(ref).name)

    pages = chunk.get("pages") or []
    if isinstance(pages, (list, tuple)):
        pages_str = ",".join(map(str, pages))
    else:
        pages_str = str(pages)
    chapter_path = chunk.get("chapter_path") or []
    if isinstance(chapter_path, (list, tuple)):
        chapter_str = " > ".join(map(str, chapter_path))
    else:
        chapter_str = str(chapter_path)

    metadata = {
        "source": chunk.get("source", ""),
        "source_type": chunk.get("source_type", ""),
        "parse_backend": chunk.get("parse_backend", ""),
        "domain": chunk.get("domain", ""),
        "book": chunk.get("book", ""),
        "chapter_path": chapter_str,
        "pages": pages_str,
        "char_count": int(chunk.get("char_count", 0) or 0),
        "token_est": int(chunk.get("token_est", 0) or 0),
        "image_refs": ";".join(image_refs[:MAX_IMAGE_REFS]),
    }
    if chunk.get("url"):
        metadata["url"] = str(chunk["url"])
    if chunk.get("post_type"):
        metadata["post_type"] = str(chunk["post_type"])
    if chunk.get("quality_score") is not None:
        metadata["quality_score"] = float(chunk["quality_score"])
    return _sanitize_values(metadata)


def clean_video_metadata(seg: Dict[str, Any]) -> Dict[str, Any]:
    metadata = {
        "source": seg.get("source", ""),
        "source_type": "video",
        "domain": seg.get("domain", ""),
        "title": seg.get("title", ""),
        "bvid": seg.get("bvid", ""),
        "url": seg.get("url", ""),
        "start_sec": int(seg.get("start_sec", 0) or 0),
        "end_sec": int(seg.get("end_sec", 0) or 0),
        "timestamp": seg.get("timestamp", ""),
        "keyframe_path": seg.get("keyframe_path", ""),
        "uploader": seg.get("uploader", ""),
    }
    return _sanitize_values(metadata)


def clean_image_metadata(entry: Dict[str, Any]) -> Dict[str, Any]:
    page = entry.get("page")
    metadata = {
        "file": entry.get("file", ""),
        "source_book": entry.get("source_book", ""),
        "domain": entry.get("domain", ""),
        "caption": entry.get("caption", ""),
        "context": (entry.get("context", "") or "")[:MAX_CONTEXT_CHARS],
        "page": int(page) if isinstance(page, (int, float)) else None,
    }
    return _sanitize_values(metadata)


def _sanitize_values(metadata: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


def _now() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
