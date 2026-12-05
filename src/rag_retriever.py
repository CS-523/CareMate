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

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import os
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = REPO_ROOT / "data" / "vector_store" / "chroma"

TEXT_COLLECTION = "text_chunks"
IMAGE_COLLECTION = "images"
VIDEO_COLLECTION = "video_segments"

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
    # 混合检索与精排分项分值（保留默认 0.0 兼容纯向量检索及测试桩）
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0

    def citation(self) -> str:
        """生成人类可读的来源引用。"""
        m = self.metadata
        if m.get("source_type") == "video" or "bvid" in m:
            title = m.get("title") or "教学视频"
            ts = m.get("timestamp") or ""
            url = m.get("url") or ""
            parts = [f"《{title}》"]
            if ts:
                parts.append(str(ts))
            if url:
                parts.append(str(url))
            return " · ".join(parts)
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
            if m.get("url"):
                parts.append(str(m.get("url")))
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


# --------------------------------------------------------------------------- #
# 中文分词、BM25 稀疏检索、查询改写与精排
# --------------------------------------------------------------------------- #

_STOPWORDS = frozenset({
    "的", "了", "呢", "吗", "啊", "吧", "呀", "和", "与", "或", "及", "在",
    "是", "有", "我", "你", "他", "它", "这", "那", "什么", "怎么", "如何",
    "为什么", "哪些", "多少", "请问", "帮我", "看看", "一下", "可以", "应该",
    "需要", "怎么办", "怎么治", "怎么处理", "如何解决", "求救", "求助",
})

_QUERY_NOISE_RE = re.compile(
    r"^(请问一下|请问|帮我看看|麻烦问下|求助|求救|想知道|我想问)[，,：:\s]*|"
    r"[，,：:\s]*(怎么办|怎么治疗|怎么治|怎么处理|如何解决|如何治疗|有什么办法|好不好|行吗|对吗)[？?！!。.\s]*$"
)

DEFAULT_SYNONYMS_PATH = Path(__file__).resolve().parent / "retrieval_synonyms.json"

# 兜底内置词表：仅当外部 JSON 不存在或解析失败时启用
_FALLBACK_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "白点病": ("小瓜虫", "白点"),
    "小瓜虫": ("白点病",),
    "水霉病": ("白毛病", "水霉"),
    "白毛病": ("水霉病",),
    "烂尾": ("烂鳍", "细菌性烂尾"),
    "烂鳍": ("烂尾",),
}

_SYNONYMS_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "data": None}
_SYNONYMS_LOCK = threading.Lock()


def load_domain_synonyms(path: Optional[Path] = None) -> Dict[str, Tuple[str, ...]]:
    """从外部 JSON 文件加载同义词扩展表（按 mtime 自动热更新）。

    支持三种结构混用：
    1. ``groups``: ``[["白点病", "小瓜虫"], ...]`` 双向等价组；
    2. ``synonyms``: ``{"白点病": ["白点"]}`` 单向扩展；
    3. 顶层直接为 ``{"词": ["别名1", ...]}`` 字典。
    """
    env_path = os.getenv("RETRIEVAL_SYNONYMS_PATH", "").strip()
    target = Path(path) if path is not None else (Path(env_path) if env_path else DEFAULT_SYNONYMS_PATH)
    try:
        stat = target.stat()
        mtime = stat.st_mtime_ns
    except OSError:
        return _FALLBACK_SYNONYMS

    with _SYNONYMS_LOCK:
        if (
            _SYNONYMS_CACHE["path"] == str(target)
            and _SYNONYMS_CACHE["mtime"] == mtime
            and _SYNONYMS_CACHE["data"] is not None
        ):
            return _SYNONYMS_CACHE["data"]

        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return _FALLBACK_SYNONYMS

        merged: Dict[str, List[str]] = defaultdict(list)

        def _add(src: str, alias: str) -> None:
            s = str(src).strip()
            a = str(alias).strip()
            if s and a and s != a and a not in merged[s]:
                merged[s].append(a)

        if isinstance(raw, dict):
            for group in raw.get("groups") or []:
                if isinstance(group, list):
                    for term in group:
                        for other in group:
                            _add(term, other)
            syn_map = raw.get("synonyms") if "synonyms" in raw else (
                raw if "groups" not in raw else {}
            )
            if isinstance(syn_map, dict):
                for term, aliases in syn_map.items():
                    if term in ("description", "groups", "synonyms"):
                        continue
                    if isinstance(aliases, (list, tuple)):
                        for alias in aliases:
                            _add(term, alias)

        frozen = {k: tuple(v) for k, v in merged.items() if v}
        _SYNONYMS_CACHE["path"] = str(target)
        _SYNONYMS_CACHE["mtime"] = mtime
        _SYNONYMS_CACHE["data"] = frozen
        return frozen


def tokenize_zh(text: str) -> List[str]:
    """中文检索分词：优先 jieba.cut_for_search，缺失时退回字符二元组 + 英文词。"""
    if not text:
        return []
    tokens: List[str] = []
    try:
        import jieba  # type: ignore

        jieba.setLogLevel(20)
        for tok in jieba.cut_for_search(text):
            t = tok.strip().lower()
            if not t or t in _STOPWORDS:
                continue
            if re.fullmatch(r"[\W_]+", t):
                continue
            tokens.append(t)
    except Exception:  # noqa: BLE001
        for seg in re.findall(r"[a-z0-9.+-]+|[\u4e00-\u9fff]+", text.lower()):
            if seg.isascii():
                if seg not in _STOPWORDS:
                    tokens.append(seg)
            elif len(seg) <= 2:
                if seg not in _STOPWORDS:
                    tokens.append(seg)
            else:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def rewrite_retrieval_query(query: str, use_llm: Optional[bool] = None) -> Tuple[str, str]:
    """检索侧查询改写：返回 (核心向量查询, 扩展后的 BM25 查询)。

    - 先做零延迟规则清洗（去掉口语客套与疑问尾缀），避免稀释向量与 BM25 权重；
    - 结合领域同义词表扩展 BM25 查询词，提升药名/鱼种/病名等专有名词召回；
    - 若开启 ``ENABLE_QUERY_REWRITE=1``（或显式 ``use_llm=True``），再调轻量 LLM 补充关键词。
    """
    raw = (query or "").strip()
    if not raw:
        return "", ""
    core = _QUERY_NOISE_RE.sub("", raw).strip(" ？?！!。，,")
    if len(core) < 2:
        core = raw

    extras: List[str] = []
    synonyms = load_domain_synonyms()
    for term, aliases in synonyms.items():
        if term in core or term in raw:
            for alias in aliases:
                if alias not in core and alias not in extras:
                    extras.append(alias)

    if use_llm is None:
        use_llm = os.getenv("ENABLE_QUERY_REWRITE", "0").strip() in ("1", "true", "True")
    if use_llm:
        try:
            from src.react_agent import ChatLLM

            llm = ChatLLM(max_tokens=48, timeout=8.0)
            prompt = (
                "请从下面养鱼/养花问题中提取 3-6 个适合书籍检索的核心关键词或常见别名，"
                "用空格分隔，只输出关键词本身：\n" + core
            )
            out = (llm([{"role": "user", "content": prompt}]) or "").strip()
            for tok in re.split(r"[\s,，、;；]+", out):
                if 2 <= len(tok) <= 12 and tok not in core and tok not in extras:
                    extras.append(tok)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM 查询改写失败，回退规则改写: %s", exc)

    bm25_query = core if not extras else f"{core} " + " ".join(extras)
    return core, bm25_query


class _BM25Index:
    """进程内纯 Python BM25Okapi 倒排索引（支持按 domain 过滤）。"""

    def __init__(
        self,
        ids: Sequence[str],
        docs: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.ids = list(ids)
        self.docs = list(docs)
        self.metadatas = [dict(m or {}) for m in metadatas]
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.docs)
        self.doc_len: List[int] = []
        self.doc_tf: List[Counter[str]] = []
        self.inverted: Dict[str, List[int]] = defaultdict(list)

        df: Counter[str] = Counter()
        total_len = 0
        for idx, (doc, meta) in enumerate(zip(self.docs, self.metadatas)):
            # 把书名/章节标题拼入可检索词项，提升专有名词与章节标题命中率
            chapter = meta.get("chapter_path") or ""
            if isinstance(chapter, (list, tuple)):
                chapter = " ".join(str(x) for x in chapter if x)
            full = f"{chapter} {doc}".strip()
            toks = tokenize_zh(full)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            dl = len(toks)
            self.doc_len.append(dl)
            total_len += dl
            for term in tf:
                df[term] += 1
                self.inverted[term].append(idx)

        self.avgdl = (total_len / self.n_docs) if self.n_docs else 1.0
        self.idf: Dict[str, float] = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(
        self,
        query: str,
        k: int = 20,
        domain: Optional[str] = None,
    ) -> List[Tuple[int, float]]:
        if self.n_docs == 0:
            return []
        q_tokens = tokenize_zh(query)
        if not q_tokens:
            return []

        scores: Dict[int, float] = defaultdict(float)
        for term in q_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx in self.inverted.get(term, ()):
                meta = self.metadatas[idx]
                if meta.get("enabled", True) is False:
                    continue
                if domain and meta.get("domain") != domain:
                    continue
                tf = self.doc_tf[idx][term]
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / (denom or 1.0)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]


class _TextReranker:
    """可插拔精排器：优先远程 Rerank 服务 / 本地 BGE-Reranker，默认多信号精排。"""

    def __init__(self) -> None:
        self._hf_tokenizer = None
        self._hf_model = None
        self._hf_device = "cpu"
        self._hf_failed = False

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-min(x, 30.0)))
        ex = math.exp(max(x, -30.0))
        return ex / (1.0 + ex)

    def _remote_rerank(
        self, query: str, docs: List[str], base_url: str
    ) -> Optional[List[float]]:
        url = base_url.rstrip("/")
        if not url.endswith("/rerank"):
            url = url + "/rerank"
        payload = json.dumps(
            {
                "model": os.getenv("RERANKER_MODEL", "bge-reranker-v2-m3"),
                "query": query,
                "documents": docs,
                "top_n": len(docs),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            host = (urllib.parse.urlparse(url).hostname or "").lower()
            if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                resp_ctx = opener.open(req, timeout=15.0)
            else:
                resp_ctx = urllib.request.urlopen(req, timeout=15.0)
            with resp_ctx as resp:
                data = json.loads(resp.read().decode("utf-8"))
            results = data.get("results") or data.get("data") or []
            scores = [0.0] * len(docs)
            for item in results:
                idx = int(item.get("index", -1))
                if 0 <= idx < len(docs):
                    raw_s = float(item.get("relevance_score", item.get("score", 0.0)))
                    scores[idx] = raw_s if 0.0 <= raw_s <= 1.0 else self._sigmoid(raw_s)
            return scores
        except Exception:  # noqa: BLE001
            return None

    def _local_bge_rerank(
        self, query: str, docs: List[str], model_name: str
    ) -> Optional[List[float]]:
        if self._hf_failed:
            return None
        try:
            import torch
            if self._hf_model is None:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._hf_model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self._hf_device = "cuda" if torch.cuda.is_available() else "cpu"
                self._hf_model.to(self._hf_device).eval()

            pairs = [(query, d[:1000]) for d in docs]
            inputs = self._hf_tokenizer(
                pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self._hf_device)
            with torch.no_grad():
                logits = self._hf_model(**inputs).logits.view(-1).float().cpu().tolist()
            return [self._sigmoid(float(x)) for x in logits]
        except Exception:  # noqa: BLE001
            self._hf_failed = True
            return None

    def rerank(self, query: str, core_query: str, hits: List[RetrievalHit]) -> List[RetrievalHit]:
        if not hits:
            return hits
        docs = [h.text for h in hits]
        external_scores: Optional[List[float]] = None

        remote_url = os.getenv("RERANKER_BASE_URL", "").strip()
        if remote_url:
            external_scores = self._remote_rerank(query, docs, remote_url)
        elif os.getenv("BGE_RERANKER_MODEL", "").strip():
            external_scores = self._local_bge_rerank(
                query, docs, os.getenv("BGE_RERANKER_MODEL", "").strip()
            )

        q_tokens = set(tokenize_zh(core_query or query))
        for idx, hit in enumerate(hits):
            chapter = hit.metadata.get("chapter_path") or ""
            if isinstance(chapter, (list, tuple)):
                chapter = " ".join(str(x) for x in chapter if x)
            haystack = f"{chapter}\n{hit.text}".lower()
            if q_tokens:
                matched = sum(1 for t in q_tokens if t in haystack)
                term_cov = matched / len(q_tokens)
            else:
                term_cov = 0.0
            exact_phrase = (
                0.08 if core_query and len(core_query) >= 2 and core_query.lower() in haystack else 0.0
            )
            bm25_norm = hit.bm25_score / (hit.bm25_score + 4.0) if hit.bm25_score > 0 else 0.0

            if external_scores is not None:
                ext = external_scores[idx]
                hit.rerank_score = round(ext, 4)
                # 融合外部分数与向量/词面信号，避免量纲漂移
                combined = 0.65 * ext + 0.25 * hit.dense_score + 0.10 * bm25_norm
            elif hit.dense_score > 0:
                combined = (
                    0.72 * hit.dense_score
                    + 0.16 * bm25_norm
                    + 0.12 * term_cov
                    + exact_phrase
                )
                hit.rerank_score = round(min(1.0, combined), 4)
            else:
                # 仅由 BM25 召回（未进入向量 Top-K）：采用独立稀疏融合公式，避免 dense=0 压低强精确命中
                combined = min(0.85, 0.55 * bm25_norm + 0.35 * term_cov + exact_phrase)
                hit.rerank_score = round(min(1.0, combined), 4)

            hit.score = round(min(1.0, max(0.0, combined)), 4)

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits


def is_confident_coverage(hits: List[RetrievalHit], query: str = "") -> bool:
    """极简覆盖度判定：仅以最高分是否达到 TEXT_STRONG_SCORE 作为参考信号。"""
    if not hits:
        return False
    return hits[0].score >= TEXT_STRONG_SCORE


def pack_evidence_hits(
    hits: List[RetrievalHit], max_chars: int = 2400
) -> List[RetrievalHit]:
    """上下文动态截断：按总字符预算打包高排序片段，至少保留第 1 条。"""
    if not hits or max_chars <= 0:
        return list(hits)
    packed: List[RetrievalHit] = []
    used = 0
    for idx, hit in enumerate(hits):
        text = (hit.text or "").strip()
        if not text:
            continue
        remaining = max_chars - used
        if idx == 0 and len(text) > max_chars:
            clipped = _clip_cleanly(text, max_chars)
            packed.append(
                RetrievalHit(
                    score=hit.score,
                    text=clipped,
                    metadata=hit.metadata,
                    image_path=hit.image_path,
                    dense_score=hit.dense_score,
                    bm25_score=hit.bm25_score,
                    rerank_score=hit.rerank_score,
                )
            )
            break
        if len(text) <= remaining:
            packed.append(hit)
            used += len(text)
        elif remaining >= 160:
            clipped = _clip_cleanly(text, remaining)
            packed.append(
                RetrievalHit(
                    score=hit.score,
                    text=clipped,
                    metadata=hit.metadata,
                    image_path=hit.image_path,
                    dense_score=hit.dense_score,
                    bm25_score=hit.bm25_score,
                    rerank_score=hit.rerank_score,
                )
            )
            break
        else:
            break
    return packed


def _clip_cleanly(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    sub = text[:limit]
    for sep in ("。", "！", "？", "\n", "；"):
        pos = sub.rfind(sep)
        if pos >= int(limit * 0.55):
            return sub[: pos + 1] + "…"
    return sub.rstrip() + "…"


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
        self._video_coll = None
        self._text_embedder = None
        self._image_embedder = None
        self._bm25: Optional[_BM25Index] = None
        self._bm25_count: int = -1
        self._bm25_lock = threading.Lock()
        self._reranker = _TextReranker()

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
        if VIDEO_COLLECTION in names:
            self._video_coll = self._client.get_collection(VIDEO_COLLECTION)

    def _refresh_optional_collection(self, attr_name: str, coll_name: str) -> None:
        if self._client is not None and getattr(self, attr_name) is None:
            try:
                setattr(self, attr_name, self._client.get_collection(coll_name))
            except Exception:  # noqa: BLE001 - collection 仍未创建时忽略
                pass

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

    def invalidate_bm25(self) -> None:
        """清空进程内 BM25 索引缓存，使新增/修改/删除的文档立即生效。"""
        with self._bm25_lock:
            self._bm25 = None
            self._bm25_count = -1

    @staticmethod
    def _oversample_k(coll: Any, k: int) -> int:
        try:
            raw_total = coll.count()
            total = raw_total if isinstance(raw_total, int) else 0
        except Exception:  # noqa: BLE001
            total = 0
        if total <= 0:
            return max(k, 1)
        return max(1, min(total, max(k * 2, k + 5)))

    @staticmethod
    def _filter_enabled(hits: List[RetrievalHit], k: int) -> List[RetrievalHit]:
        return [h for h in hits if h.metadata.get("enabled", True) is not False][:k]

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
        fetch_k = self._oversample_k(self._text_coll, k)
        res = self._text_coll.query(
            query_embeddings=[vector],
            n_results=fetch_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return self._filter_enabled(self._to_hits(res), k)

    def _query_image_collection(
        self,
        vector: List[float],
        k: int = 5,
        domain: Optional[str] = "__default__",
    ) -> List[RetrievalHit]:
        where = self._domain_where(domain)
        fetch_k = self._oversample_k(self._image_coll, k)
        res = self._image_coll.query(
            query_embeddings=[vector],
            n_results=fetch_k,
            where=where,
            include=["metadatas", "distances"],
        )
        hits = self._filter_enabled(self._to_hits(res, text_key="caption"), k)
        for hit in hits:
            hit.image_path = _resolve_image_path(hit.metadata)
        return hits

    def search_images_by_text(
        self,
        query: str,
        k: int = 5,
        domain: Optional[str] = "__default__",
    ) -> List[RetrievalHit]:
        """用中文文本经 Chinese-CLIP 检索图片库（找相似症状图/品种图鉴）。"""
        self._ensure_store()
        self._refresh_optional_collection("_image_coll", IMAGE_COLLECTION)
        if self._image_coll is None:
            raise VectorStoreUnavailable(
                f"collection {IMAGE_COLLECTION!r} 不存在，图片库可能还在构建中"
            )
        embedder = self._ensure_image_embedder()
        vector = _as_vector_list(embedder.encode_texts([query]))[0]
        return self._query_image_collection(vector, k=k, domain=domain)

    def search_images_by_image(
        self,
        image_path: str,
        k: int = 5,
        domain: Optional[str] = "__default__",
    ) -> List[RetrievalHit]:
        """用本地图片经 Chinese-CLIP 直接以图搜图（匹配 Chroma images 书籍图鉴）。"""
        self._ensure_store()
        self._refresh_optional_collection("_image_coll", IMAGE_COLLECTION)
        if self._image_coll is None:
            raise VectorStoreUnavailable(
                f"collection {IMAGE_COLLECTION!r} 不存在，图片库可能还在构建中"
            )
        embedder = self._ensure_image_embedder()
        vector = _as_vector_list(embedder.encode_images([image_path]))[0]
        return self._query_image_collection(vector, k=k, domain=domain)

    def _ensure_bm25(self) -> Optional[_BM25Index]:
        self._ensure_store()
        if self._text_coll is None:
            return None
        current_count = self._text_coll.count()
        with self._bm25_lock:
            if self._bm25 is not None and self._bm25_count == current_count:
                return self._bm25
            raw = self._text_coll.get(include=["documents", "metadatas"])
            ids = raw.get("ids") or []
            docs = raw.get("documents") or []
            metas = raw.get("metadatas") or []
            self._bm25 = _BM25Index(ids, docs, metas)
            self._bm25_count = current_count
            return self._bm25

    def hybrid_search_text(
        self,
        query: str,
        k: int = 5,
        domain: Optional[str] = "__default__",
        rrf_k: int = 60,
    ) -> List[RetrievalHit]:
        """BM25 + 向量混合召回（RRF 融合）+ 查询改写 + 精排。"""
        self._ensure_store()
        core_query, bm25_query = rewrite_retrieval_query(query)
        resolved_domain = self.default_domain if domain == "__default__" else domain
        recall_k = max(k * 4, 20)

        # 1) 稠密向量召回
        dense_hits = self.search_text(core_query or query, k=recall_k, domain=domain)

        # 2) BM25 稀疏召回
        bm25_index = self._ensure_bm25()
        bm25_ranked = (
            bm25_index.search(bm25_query or query, k=recall_k, domain=resolved_domain)
            if bm25_index is not None
            else []
        )

        # 3) RRF 融合去重
        pool: Dict[str, Dict[str, Any]] = {}

        def _hit_key(meta: Dict[str, Any], text: str) -> str:
            return f"{meta.get('book', '')}|{meta.get('pages', '')}|{text[:80]}"

        for rank, hit in enumerate(dense_hits, 1):
            key = _hit_key(hit.metadata, hit.text)
            entry = pool.setdefault(
                key,
                {
                    "hit": RetrievalHit(
                        score=hit.score,
                        text=hit.text,
                        metadata=dict(hit.metadata),
                        dense_score=hit.score,
                    ),
                    "rrf": 0.0,
                },
            )
            entry["hit"].dense_score = max(entry["hit"].dense_score, hit.score)
            entry["rrf"] += 1.0 / (rrf_k + rank)

        if bm25_index is not None:
            for rank, (doc_idx, bm25_score) in enumerate(bm25_ranked, 1):
                doc_text = bm25_index.docs[doc_idx] or ""
                meta = bm25_index.metadatas[doc_idx]
                key = _hit_key(meta, doc_text)
                entry = pool.setdefault(
                    key,
                    {
                        "hit": RetrievalHit(
                            score=0.0,
                            text=doc_text,
                            metadata=dict(meta),
                            dense_score=0.0,
                        ),
                        "rrf": 0.0,
                    },
                )
                entry["hit"].bm25_score = max(entry["hit"].bm25_score, bm25_score)
                entry["rrf"] += 0.8 / (rrf_k + rank)

        # 按 RRF 分数初排截断候选集送入精排
        merged = sorted(pool.values(), key=lambda x: x["rrf"], reverse=True)
        candidates = [item["hit"] for item in merged[: max(k * 3, 12)]]

        # 4) 精排
        reranked = self._reranker.rerank(query, core_query, candidates)
        return reranked[:k]

    def search_video(
        self,
        query: str,
        k: int = 4,
        domain: Optional[str] = "__default__",
    ) -> List[RetrievalHit]:
        """检索教学视频分段（video_segments collection）。"""
        self._ensure_store()
        self._refresh_optional_collection("_video_coll", VIDEO_COLLECTION)
        if self._video_coll is None or self._video_coll.count() == 0:
            raise VectorStoreUnavailable(
                f"collection {VIDEO_COLLECTION!r} 尚未建库或为空，请先运行 script/process_videos.py"
            )
        embedder = self._ensure_text_embedder()
        from src.embedding_client import DEFAULT_QUERY_INSTRUCTION

        core_query, _ = rewrite_retrieval_query(query)
        vector = _as_vector_list(
            embedder.encode([core_query or query], instruction=DEFAULT_QUERY_INSTRUCTION)
        )[0]
        where = self._domain_where(domain)
        fetch_k = self._oversample_k(self._video_coll, k)
        res = self._video_coll.query(
            query_embeddings=[vector],
            n_results=fetch_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return self._filter_enabled(self._to_hits(res), k)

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
        """返回各 collection 的条数（供界面/脚本确认库状态）。"""
        self._ensure_store()
        self._refresh_optional_collection("_image_coll", IMAGE_COLLECTION)
        self._refresh_optional_collection("_video_coll", VIDEO_COLLECTION)
        counts = {TEXT_COLLECTION: self._text_coll.count()}
        if self._image_coll is not None:
            counts[IMAGE_COLLECTION] = self._image_coll.count()
        if self._video_coll is not None:
            counts[VIDEO_COLLECTION] = self._video_coll.count()
        return counts


# --------------------------------------------------------------------------- #
# 面向 Agent 的文本工具：普通函数 + docstring，可直接放进 ReActAgent(tools=[...])
# --------------------------------------------------------------------------- #


def rag_search_text(question: str, domain: str = "") -> str:
    """从本地知识库（书籍与清洗入库的网页资料）检索与问题最相关的资料片段。

    参数 question 为要检索的问题；domain 为领域过滤，"fish"=只查养鱼资料、
    "flower"=只查养花资料，留空表示两个领域都查。
    返回若干资料片段，每条末尾标注书名/章节/页码或来源，回答时必须引用这些来源。
    """
    retriever = RAGRetriever.shared()
    try:
        hits = retriever.hybrid_search_text(question, k=6, domain=domain or None)
    except VectorStoreUnavailable as exc:
        return f"本地知识库暂不可用：{exc}"
    if not hits:
        return (f"知识库中没有检索到与 {question!r} 相关的内容"
                "（可改用 web_search / web_deep_search 联网搜索）。")

    top_score = hits[0].score
    covered = is_confident_coverage(hits, question)
    strong = [h for h in hits if h.score >= TEXT_STRONG_SCORE]
    weak = [h for h in hits if TEXT_WEAK_SCORE <= h.score < TEXT_STRONG_SCORE]

    # 没有高置信命中：自动识别为"知识库可能未覆盖"，提示 Agent 判断后联网
    if not covered:
        lines = [
            f"知识库最高相关度为 {top_score:.2f}（参考阈值 {TEXT_STRONG_SCORE:.2f}）。",
            "请自行判断下面的原始片段是否真正回答了用户问题：若只是别的物种、别的疾病"
            "或泛泛沾边（例如问乌龟却查到龙鱼），应改用 web_search/web_deep_search 联网搜索，不要直接据此下结论。",
        ]
        shown = pack_evidence_hits(hits[:5], max_chars=5000)
        lines.append(f"\n以下是检索到的片段（{len(shown)} 条）：")
        for i, hit in enumerate(shown, 1):
            lines.append(f"\n[{i}] 相关度 {hit.score:.2f}｜{hit.citation()}")
            lines.append(hit.text)
        return "\n".join(lines)

    selected = pack_evidence_hits(hits[:6], max_chars=5000)
    lines = [f"从知识库检索到 {len(selected)} 条高相关资料："]
    for i, hit in enumerate(selected, 1):
        lines.append(f"\n[{i}] 相关度 {hit.score:.2f}｜{hit.citation()}")
        lines.append(hit.text)
    if weak and strong:
        lines.append(f"\n（另有 {len(weak)} 条弱相关片段，相关度 "
                     f"{weak[0].score:.2f}~，已省略）")
    return "\n".join(lines)


def rag_search_video(query: str, domain: str = "") -> str:
    """检索教学视频片段（字幕+关键帧描述+时间戳）。"""
    retriever = RAGRetriever.shared()
    try:
        hits = retriever.search_video(query, k=4, domain=domain or None)
    except VectorStoreUnavailable:
        return (
            "视频知识库尚未入库视频片段（可运行 script/process_videos.py 灌入 B 站教学视频）。"
            "当前可改用 web_deep_search 联网检索相关图文/视频教程；"
            "若已从 search_text 查到书籍资料，应优先引用书籍结论。"
        )
    if not hits:
        return "视频知识库中没有检索到与该问题相关的视频片段，可改用 web_deep_search 联网检索。"

    selected = pack_evidence_hits(hits, max_chars=1800)
    lines = [f"从视频知识库检索到 {len(selected)} 条相关教学片段："]
    for i, hit in enumerate(selected, 1):
        lines.append(f"\n[{i}] 相关度 {hit.score:.2f}｜{hit.citation()}")
        lines.append(hit.text)
        kf = hit.metadata.get("keyframe_path")
        if kf:
            lines.append(f"关键帧：{kf}")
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


RAG_TOOLS = [rag_search_text, rag_search_image, rag_search_video]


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
