# -*- coding: utf-8 -*-
"""视觉/图鉴相关能力（DeterministicRAGStrategy 与 Gradio 共用）。

- ``vlm_describe_image``：调用 swift deploy 的 Qwen3-VL 端点客观描述图片；
- ``pick_image_query``：让 LLM 从问题中抽出具体品种名，用于配品种图鉴；
- ``search_display_images``：以文搜图并过滤出可展示图鉴；
- ``gather_image_evidence``：VLM 描述 + 相似图片证据。

逻辑与迁移前的 ``script/gradio_app.py`` 逐字一致，仅调整模块归属与 import。
"""

from __future__ import annotations

import base64
import mimetypes
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from ..rag_retriever import RAGRetriever, VectorStoreUnavailable
from ..react_agent import ChatLLM, LLMFn, ModelCandidate, _DEFAULT_CANDIDATES
from .rag_evidence import IMAGE_DISPLAY_K, collect_display_images


def _vlm_candidates() -> List[ModelCandidate]:
    """VLM 候选端点：主用环境变量配置（默认 8001），自动追加默认主备中的其余候选。

    与 :class:`ChatLLM` 的 ``8001 → 8000`` 主备切换保持一致，主端点连接失败/
    模型未加载/5xx 时自动降级到备用端点。
    """
    primary = ModelCandidate(
        name=os.getenv("VLM_DESCRIBE_MODEL", "Qwen3-VL-4B-Instruct"),
        base_url=os.getenv("VLM_DESCRIBE_BASE_URL", "http://localhost:8001/v1"),
    )
    candidates = [primary]
    for name, url in _DEFAULT_CANDIDATES:
        if name != primary.name or url != primary.base_url:
            candidates.append(ModelCandidate(name=name, base_url=url))
    return candidates


def vlm_describe_image(image_path: str) -> str:
    """调用 swift deploy 的 Qwen3-VL 端点描述图片，聚焦症状/品种等可观察细节。

    复用 :class:`ChatLLM` 的主备候选自动故障切换，与主问答 LLM 端点策略一致。
    """
    mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    llm = ChatLLM(models=_vlm_candidates(), max_tokens=512, timeout=90)
    prompt = (
        "请仔细观察这张图片，优先客观描述可观察到的形态与环境特征，不要直接把猜测品种当成定论：\n"
        "1. 如果是观赏鱼/水族：依次描述体型轮廓（如长条形/侧扁/圆盘状）、头部与口器"
        "（如是否下位吸盘嘴；微小口须若看不清请写“未见明显长须/不易分辨”，切勿武断写“绝对无须”）、体色与斑纹、各鱼鳍形态、所处环境"
        "（如淡水草缸/沉木/贴壁/底层还是中上层），以及体表异常（白点/白膜/溃烂/发黑/出血等）；"
        "仅在有把握时在最后附 1~2 个候选品种（不确定请标注“仅供参考，需结合特征核实”）。\n"
        "2. 如果是植物/花草：依次描述株型、叶片形状/质地/叶脉颜色、花朵或茎干形态，以及"
        "黄叶/斑点/腐烂/虫痕等异常；候选品种不确定时同样标注“仅供参考”。\n"
        "只描述客观可见内容，不要给出治疗或养护方案。"
    )
    return llm([{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ],
    }]).strip()


def pick_image_query(question: str, llm: Optional[LLMFn] = None) -> Optional[str]:
    """提取一个最值得配书籍图鉴的具体观赏鱼/植物品种名。

    疾病治疗、水质/饲养操作、泛称（鱼/花/水草/乌龟）等没有具体品种时返回 None，
    避免用整句去 CLIP 匹配到错位的品种图（如问白点病却配出"红白鹦鹉"）。
    任何异常都安全降级为不配图。

    优先复用调用方（编排策略）传入的 ``llm``，未传入时才自建轻量客户端。
    """
    try:
        llm = llm or ChatLLM(max_tokens=40, timeout=40)
        system = (
            "你只做一件事：判断用户问题是否围绕某个【具体的观赏鱼或花草植物品种】，"
            "且配一张该品种的图鉴图片会有帮助。\n"
            "- 若是，只输出该品种最通用的中文名称，不要加任何解释、标点或“图”字，"
            "例如：七彩神仙鱼、红绿灯鱼、地图鱼、绿萝、虎尾兰。\n"
            "- 若问题是疾病治疗、水质、饲养操作、泛称（如鱼/花/水草/乌龟），"
            "或看不出具体品种，只输出一个字：无"
        )
        raw = llm([
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]).strip()
    except Exception:  # noqa: BLE001 - 配图是附加能力，失败不影响问答
        return None
    first = raw.splitlines()[0].strip().strip("：: 　\"'“”‘’")
    first = re.sub(r"[，。！？、,.!?；;（）()\s]+", "", first)
    first = re.sub(r"(图鉴|图片?$|的图)", "", first)
    if not first or first in {"无", "没有", "无品种", "NONE", "None"} or len(first) > 20:
        return None
    return first


def search_display_images(query: str, domain: Optional[str]) -> List[Dict[str, Any]]:
    """以文搜图并过滤出可展示图鉴；图片库不可用时静默返回空列表。"""
    try:
        hits = RAGRetriever.shared().search_images_by_text(
            query, k=IMAGE_DISPLAY_K, domain=domain
        )
    except Exception:  # noqa: BLE001 - 配图是锦上添花，任何异常都不阻断问答
        return []
    return collect_display_images(hits)


def gather_image_evidence(
    image_desc: str,
    user_question: str,
    domain: Optional[str],
    image_path: Optional[str] = None,
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """返回（图片证据文本，来源引用，可在对话区展示的相似图鉴）。

    优先使用本地图片经 Chinese-CLIP 直接「以图搜图」匹配书籍图鉴，
    不可用时回退为基于视觉描述文本的以文搜图。
    """
    citations: List[str] = []
    display_images: List[Dict[str, Any]] = []
    blocks = [f"【图片识别结果】{image_desc}"]
    retriever = RAGRetriever.shared()
    try:
        image_hits: List[Any] = []
        if image_path and hasattr(retriever, "search_images_by_image"):
            try:
                raw_hits = retriever.search_images_by_image(
                    image_path, k=IMAGE_DISPLAY_K, domain=domain
                )
                if isinstance(raw_hits, list):
                    image_hits = raw_hits
            except Exception:
                image_hits = []
        if not image_hits:
            image_hits = retriever.search_images_by_text(
                f"{image_desc} {user_question}".strip(), k=IMAGE_DISPLAY_K, domain=domain
            )
        display_images = collect_display_images(image_hits)
        if image_hits:
            blocks.append(f"\n【相似病例/图鉴图片（{len(image_hits)} 张）】")
            for hit in image_hits:
                caption = hit.metadata.get("caption") or "(无图注)"
                context = hit.metadata.get("context") or ""
                cite = hit.citation()
                citations.append(cite)
                blocks.append(f"- {caption}｜{cite}"
                              + (f"\n  关联正文：{context}" if context else ""))
    except VectorStoreUnavailable as exc:
        blocks.append(f"\n（图片库暂未就绪：{exc}，请主要依据图片识别结果分析）")
    return "\n".join(blocks), citations, display_images
