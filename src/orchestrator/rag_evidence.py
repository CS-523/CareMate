# -*- coding: utf-8 -*-
"""确定性 RAG 证据收集（DeterministicRAGStrategy 与 Gradio 共用）。

把"系统先查知识库、按最高相关度判定是否覆盖"的确定性逻辑从 Gradio 入口
搬到编排层，供任意入口复用。逻辑与迁移前的 ``script/gradio_app.py`` 逐字
一致，仅调整模块归属与 import。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..rag_retriever import (
    RAGRetriever,
    TEXT_STRONG_SCORE,
    VectorStoreUnavailable,
    is_confident_coverage,
    pack_evidence_hits,
)

# 每条回答最多内嵌几张图鉴；Chinese-CLIP 余弦分下限，低于视为噪声不展示
IMAGE_DISPLAY_K = 3
IMAGE_DISPLAY_MIN_SCORE = 0.35
# 确定性文本检索默认召回条数（可通过运行时配置热更新）
DEFAULT_TEXT_TOP_K = 4


def collect_display_images(hits: List[Any]) -> List[Dict[str, Any]]:
    """从图片检索命中中筛出可在对话区渲染的图鉴：分数达标、文件存在、按路径去重。"""
    display: List[Dict[str, Any]] = []
    seen = set()
    for hit in hits:
        if hit.score < IMAGE_DISPLAY_MIN_SCORE:
            continue
        path = hit.image_path
        if not path or path in seen or not Path(path).exists():
            continue
        seen.add(path)
        caption = (hit.metadata.get("caption") or "").strip()
        if len(caption) > 40:
            caption = caption[:40] + "…"
        display.append({
            "path": path,
            "caption": caption or "相关图鉴",
            "cite": hit.citation(),
            "score": hit.score,
        })
        if len(display) >= IMAGE_DISPLAY_K:
            break
    return display


def gather_text_evidence(
    question: str,
    domain: Optional[str],
) -> Tuple[str, List[str], bool]:
    """文本提问前的确定性知识库检索。

    返回（证据文本，来源引用，知识库是否高置信覆盖）。
    covered=False 时证据文本会显式标注，调用方据此决定是否联网。
    """
    citations: List[str] = []
    retriever = RAGRetriever.shared()
    try:
        search_fn = getattr(retriever, "hybrid_search_text", None) or retriever.search_text
        hits = search_fn(question, k=DEFAULT_TEXT_TOP_K, domain=domain)
    except VectorStoreUnavailable as exc:
        return (f"【知识库暂不可用：{exc}】", citations, False)
    except Exception as exc:  # noqa: BLE001 - NFS 下偶发旧句柄失效，重置单例重试一次
        try:
            RAGRetriever._shared = None
            retriever = RAGRetriever.shared()
            search_fn = getattr(retriever, "hybrid_search_text", None) or retriever.search_text
            hits = search_fn(question, k=DEFAULT_TEXT_TOP_K, domain=domain)
        except VectorStoreUnavailable as exc2:
            return (f"【知识库暂不可用：{exc2}】", citations, False)
        except Exception:
            return (f"【知识库检索异常：{type(exc).__name__}: {exc}】", citations, False)
    if not hits:
        return "【知识库中未检索到相关内容】", citations, False

    top = hits[0].score
    covered = is_confident_coverage(hits, question)
    if covered:
        head = (f"【知识库检索结果】已高置信命中（最高相关度 {top:.2f}，"
                f"阈值 {TEXT_STRONG_SCORE:.2f}）：")
        candidates = [h for h in hits if h.score >= TEXT_STRONG_SCORE] or hits[:3]
        shown = pack_evidence_hits(candidates, max_chars=2400)
    else:
        head = (f"【知识库检索结果】未高置信命中（最高相关度仅 {top:.2f}，"
                f"阈值 {TEXT_STRONG_SCORE:.2f}），知识库可能未覆盖该问题。"
                "请判断下列片段是否真正回答了问题：只是别的物种/疾病或泛泛沾边时，"
                "请联网搜索，不要直接据此下结论。")
        shown = pack_evidence_hits(hits[:3], max_chars=1800)

    blocks = [head]
    for i, hit in enumerate(shown, 1):
        cite = hit.citation()
        citations.append(cite)
        blocks.append(f"\n[{i}] 相关度 {hit.score:.2f}｜{cite}\n{hit.text}")
    return "\n".join(blocks), citations, covered
