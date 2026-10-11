# -*- coding: utf-8 -*-
"""方案 4.2 的最小检索封装：直接对接 4.1 建好的 Chroma 向量库。

设计说明
--------
4.1 实际实现（``src/embedding_client.py``）固定：

- 持久化路径：``data/vector_store/chroma/``
- 两个 collection：``text_chunks``（Qwen3-Embedding，1024 维）、``images``（Chinese-CLIP，768 维）
- 编码器：``RemoteTextEmbedder``（swift deploy 8002，文本）与
  ``LocalImageEmbedder``（Chinese-CLIP，图文统一空间）

本模块只做"编码 → 向量检索 → 带来源的结果组装"，不重复实现建库逻辑；
混合检索（BM25）与 Rerank 属于 4.2 后续工作，在此预留 ``hybrid_search_text`` 入口。
所有重依赖（chromadb / embedding_client）延迟导入：库未建好时给出明确提示，
不影响 Agent、Gradio 等其他模块启动。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import os

REPO_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = REPO_ROOT / "data" / "vector_store" / "chroma"

TEXT_COLLECTION = "text_chunks"
IMAGE_COLLECTION = "images"

# 文本检索相关度（cosine）分档：用于自动判断"知识库是否真正覆盖"
# - >= STRONG：高置信命中，可直接作为回答依据
# - WEAK ~ STRONG：弱相关，可能只是沾边（别的物种/别的疾病），需 Agent 判断
# - < WEAK：基本不相关
TEXT_STRONG_SCORE = 0.75
TEXT_WEAK_SCORE = 0.55


class VectorStoreUnavailable(RuntimeError):
    """向量库尚未建立或依赖未安装。"""


@dataclass
class RetrievalHit:
    """单条检索结果。"""

    score: float
    text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 图片结果专用：解析出的本地图片绝对路径（找不到文件时为空）
    image_path: str = ""

    def citation(self) -> str:
        """生成人类可读的来源引用。"""
        m = self.metadata
        if "book" in m:
            chapter = m.get("chapter_path") or ""
            if isinstance(chapter, (list, tuple)):
                chapter = " > ".join(str(x) for x in chapter if x)
            pages = m.get("pages") or ""
            if isinstance(pages, (list, tuple)):
                pages = ",".join(str(x) for x in pages if x)
            parts = [f"《{m.get('book')}》"]
            if chapter:
                parts.append(str(chapter))
            if pages:
                parts.append(f"第 {pages} 页")
            return " · ".join(parts)
        if "source_book" in m:
            page = m.get("page")
            return f"《{m.get('source_book')}》图片" + (f" · 第 {page} 页" if page else "")
        return m.get("url", "")


def _as_vector_list(result: Any) -> List[List[float]]:
    """把编码器输出归一为 [[float, ...], ...]；兼容 ndarray / dict({'dense':...}) / list。"""
    if isinstance(result, dict):
        result = result.get("dense", result)
    try:
        import numpy as np

        arr = np.asarray(result, dtype="float32")
    except Exception:  # noqa: BLE001
        arr = result
    if arr is None:
        raise ValueError("编码器未返回向量")
    vectors = arr.tolist()
    if vectors and not isinstance(vectors[0], list):
        vectors = [vectors]
    return vectors


def _resolve_image_path(metadata: Dict[str, Any]) -> str:
    """根据 images 库 metadata 尝试定位本地图片文件。"""
    book = metadata.get("source_book") or ""
    rel = metadata.get("file") or ""
    if not book or not rel:
        return ""
    processed = REPO_ROOT / "data" / "processed"
    candidates = list(processed.glob(f"*{Path(str(book)).name}*"))
    rel_name = Path(str(rel)).name
    for base in candidates:
        direct = base / str(rel)
        if direct.is_file():
            return str(direct)
        hit = next(iter(base.rglob(rel_name)), None)
        if hit is not None:
            return str(hit)
    return ""


class RAGRetriever:
    """向量库检索器（进程内单例复用编码器与 Chroma 客户端）。

    Parameters
    ----------
    domain:
        默认领域过滤（"fish" / "flower"）；调用方法时可临时覆盖。``None`` 表示不区分。
    """

    _shared: Optional["RAGRetriever"] = None

    def __init__(self, domain: Optional[str] = None) -> None:
        self.default_domain = domain
        self._client = None
        self._text_coll = None
        self._image_coll = None
        self._text_embedder = None
        self._image_embedder = None

    @classmethod
    def shared(cls, domain: Optional[str] = None) -> "RAGRetriever":
        """全局共享实例（编码器加载昂贵，避免每次提问重新加载模型）。"""
        if cls._shared is None:
            cls._shared = cls(domain=domain)
        return cls._shared

    # ------------------------------------------------------------------ #
    # 延迟初始化
    # ------------------------------------------------------------------ #
    def _ensure_store(self) -> None:
        if self._client is not None:
            return
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreUnavailable(
                "未安装 chromadb，请在 swift 环境执行：pip install chromadb"
            ) from exc
        if not CHROMA_DIR.exists():
            raise VectorStoreUnavailable(
                f"向量库目录不存在：{CHROMA_DIR}。请先运行 "
                "script/build_vector_store.py 完成建库灌库（方案 4.1）"
            )
        self._client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        # chromadb 新版本 list_collections() 返回 Collection 对象（不可哈希），
        # 直接取 name 即可，兼容旧版返回字符串名称的情况
        existing = self._client.list_collections()
        names = {getattr(c, "name", str(c)) for c in existing}
        if TEXT_COLLECTION not in names:
            raise VectorStoreUnavailable(
                f"collection {TEXT_COLLECTION!r} 不存在，向量库可能还在构建中"
            )
        self._text_coll = self._client.get_collection(TEXT_COLLECTION)
        if IMAGE_COLLECTION in names:
            self._image_coll = self._client.get_collection(IMAGE_COLLECTION)

    def _ensure_text_embedder(self) -> Any:
        if self._text_embedder is None:
            try:
                from src.embedding_client import RemoteTextEmbedder
            except ImportError as exc:
                raise VectorStoreUnavailable(
                    "找不到 src/embedding_client.py（方案 4.1 建设中），请等待向量库模块完成"
                ) from exc
            # 地址可用 --embedding-url 环境变量覆盖（与部署脚本保持一致）
            self._text_embedder = RemoteTextEmbedder(
                base_url=os.getenv("EMBEDDING_BASE_URL", "http://localhost:8002/v1"),
                model=os.getenv("EMBEDDING_MODEL", "Qwen3-Embedding-0.6B"),
            )
        return self._text_embedder

    def _ensure_image_embedder(self) -> Any:
        if self._image_embedder is None:
            from src.embedding_client import LocalImageEmbedder

            self._image_embedder = LocalImageEmbedder()
        return self._image_embedder

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def search_text(
        self,
        query: str,
        k: int = 5,
        domain: Optional[str] = "__default__",
    ) -> List[RetrievalHit]:
        """文本向量检索，返回 ``RetrievalHit`` 列表（按相关度排序）。"""
        self._ensure_store()
        embedder = self._ensure_text_embedder()
        from src.embedding_client import DEFAULT_QUERY_INSTRUCTION
        vector = _as_vector_list(
            embedder.encode([query], instruction=DEFAULT_QUERY_INSTRUCTION)
        )[0]

        where = self._domain_where(domain)
        res = self._text_coll.query(
            query_embeddings=[vector],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return self._to_hits(res)

    def search_images_by_text(
        self,
        query: str,
        k: int = 5,
        domain: Optional[str] = "__default__",
    ) -> List[RetrievalHit]:
        """用中文文本经 Chinese-CLIP 检索图片库（找相似症状图/品种图鉴）。"""
        self._ensure_store()
        if self._image_coll is None:
            raise VectorStoreUnavailable(
                f"collection {IMAGE_COLLECTION!r} 不存在，图片库可能还在构建中"
            )
        embedder = self._ensure_image_embedder()
        vector = _as_vector_list(embedder.encode_texts([query]))[0]

        where = self._domain_where(domain)
        res = self._image_coll.query(
            query_embeddings=[vector],
            n_results=k,
            where=where,
            include=["metadatas", "distances"],
        )
        hits = self._to_hits(res, text_key="caption")
        for hit in hits:
            hit.image_path = _resolve_image_path(hit.metadata)
        return hits

    def hybrid_search_text(
        self,
        query: str,
        k: int = 5,
        domain: Optional[str] = "__default__",
    ) -> List[RetrievalHit]:
        """BM25 + 向量混合检索（4.2 后续）。

        当前 BGE-M3 sparse / BM25 与 Rerank 尚未接入，先等价于向量检索，
        调用方无需在后续升级时改动。
        """
        return self.search_text(query, k=k, domain=domain)

    # ------------------------------------------------------------------ #
    # 工具方法
    # ------------------------------------------------------------------ #
    def _domain_where(self, domain: Optional[str]) -> Optional[Dict[str, Any]]:
        if domain == "__default__":
            domain = self.default_domain
        if domain:
            return {"domain": domain}
        return None

    @staticmethod
    def _to_hits(res: Dict[str, Any], text_key: str = "text") -> List[RetrievalHit]:
        ids0 = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        hits: List[RetrievalHit] = []
        for i, _id in enumerate(ids0):
            meta = metas[i] or {}
            text = docs[i] if i < len(docs) and docs[i] else meta.get(text_key, "")
            distance = float(dists[i]) if i < len(dists) else 0.0
            # Chroma 默认余弦/L2 距离：距离越小越相关，相似度仅作展示
            score = max(0.0, 1.0 - distance)
            hits.append(RetrievalHit(score=score, text=text or "", metadata=dict(meta)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def counts(self) -> Dict[str, int]:
        """返回两个 collection 的条数（供界面/脚本确认库状态）。"""
        self._ensure_store()
        counts = {TEXT_COLLECTION: self._text_coll.count()}
        if self._image_coll is not None:
            counts[IMAGE_COLLECTION] = self._image_coll.count()
        return counts


# --------------------------------------------------------------------------- #
# 面向 Agent 的文本工具：普通函数 + docstring，可直接放进 ReActAgent(tools=[...])
# --------------------------------------------------------------------------- #


def rag_search_text(question: str, domain: str = "") -> str:
    """从本地知识库（7 本养鱼养花书籍）检索与问题最相关的资料片段。

    参数 question 为要检索的问题；domain 为领域过滤，"fish"=只查养鱼书籍、
    "flower"=只查养花书籍，留空表示两个领域都查。
    返回若干资料片段，每条末尾标注书名/章节/页码，回答时必须引用这些来源。
    工具会自动按相关度判断覆盖情况：若没有高置信命中（最高相关度偏低），
    会明确提示"知识库可能未覆盖"，此时应再用 web_search/web_deep_search 联网补充。
    """
    retriever = RAGRetriever.shared()
    try:
        hits = retriever.search_text(question, k=5, domain=domain or None)
    except VectorStoreUnavailable as exc:
        return f"本地知识库暂不可用：{exc}"
    if not hits:
        return (f"知识库中没有检索到与 {question!r} 相关的内容"
                "（可改用 web_search / web_deep_search 联网搜索）。")

    top_score = hits[0].score
    strong = [h for h in hits if h.score >= TEXT_STRONG_SCORE]
    weak = [h for h in hits if TEXT_WEAK_SCORE <= h.score < TEXT_STRONG_SCORE]

    # 没有高置信命中：自动识别为"知识库可能未覆盖"，提示 Agent 判断后联网
    if not strong:
        lines = [
            f"知识库中【没有高置信命中】，最高相关度仅 {top_score:.2f}"
            f"（高置信阈值 {TEXT_STRONG_SCORE:.2f}）。",
            "请判断下面的片段是否真正回答了用户问题：若只是别的物种、别的疾病"
            "或泛泛沾边（例如问乌龟却查到龙鱼），说明知识库未覆盖，"
            "应改用 web_search/web_deep_search 联网搜索，不要直接拿这些片段下结论。",
        ]
        shown = (weak or hits)[:3]
        lines.append(f"\n以下是仅有的弱相关片段（{len(shown)} 条，仅供判断）：")
        for i, hit in enumerate(shown, 1):
            lines.append(f"\n[{i}] 相关度 {hit.score:.2f}｜{hit.citation()}")
            lines.append(hit.text)
        return "\n".join(lines)

    lines = [f"从知识库检索到 {len(strong)} 条高相关资料："]
    for i, hit in enumerate(strong, 1):
        lines.append(f"\n[{i}] 相关度 {hit.score:.2f}｜{hit.citation()}")
        lines.append(hit.text)
    if weak:
        lines.append(f"\n（另有 {len(weak)} 条弱相关片段，相关度 "
                     f"{weak[0].score:.2f}~，已省略）")
    return "\n".join(lines)


def rag_search_image(query: str, domain: str = "") -> str:
    """用文字描述检索知识库中的相关图片（鱼病症状图、品种图鉴、植物病害图）。

    参数 query 为对目标图片的中文描述，如"鱼身上长白色小点""叶片发黄有黑斑"；
    domain 为 "fish"/"flower" 或留空。
    返回匹配图片的图注、关联正文与来源；可与 rag_search_text 的结果交叉验证。
    """
    retriever = RAGRetriever.shared()
    try:
        hits = retriever.search_images_by_text(query, k=4, domain=domain or None)
    except VectorStoreUnavailable as exc:
        return f"图片库暂不可用：{exc}"
    if not hits:
        return "图片库中没有检索到相关图片。"
    lines = [f"从图片库检索到 {len(hits)} 张相关图片："]
    for i, hit in enumerate(hits, 1):
        caption = hit.metadata.get("caption") or "(无图注)"
        context = hit.metadata.get("context") or ""
        lines.append(f"\n[{i}] {caption}｜{hit.citation()}")
        if context:
            lines.append(f"关联正文：{context}")
        if hit.image_path:
            lines.append(f"本地文件：{hit.image_path}")
    return "\n".join(lines)


RAG_TOOLS = [rag_search_text, rag_search_image]


if __name__ == "__main__":
    # 冒烟：python -m src.rag_retriever
    try:
        r = RAGRetriever.shared()
        print("库状态：", r.counts())
        for q in ("金鱼白点病怎么治疗", "绿萝叶子发黄怎么办"):
            print(f"\n=== {q} ===")
            for hit in r.search_text(q, k=3):
                print(f"[{hit.score:.2f}] {hit.citation()}\n{hit.text[:150]}")
    except VectorStoreUnavailable as e:
        print("向量库未就绪：", e)
