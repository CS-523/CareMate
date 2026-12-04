#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.2.4 网页搜索（在线补充数据源，全文抓取 + 过滤）。

对应方案文档《多模态 RAG-Agent 智能养护助手方案.md》3.2.4 节：

    用户提问 → 查询改写 → 多引擎搜索（SearXNG / DuckDuckGo / Tavily）
            → 标题摘要初筛 → 并发全文抓取（同域名限速、超时重试）
            → 正文提取（trafilatura，BeautifulSoup 兜底）
            → 多层内容过滤（广告 / 相关性 / 质量 / 去重 / 时效 / 安全）
            → 图片下载（可挂 VLM 描述，同 3.2.2）
            → 语义分块（≤ 512 token，保留来源 URL 与抓取时间）
            → 质量打分 → 两级缓存（默认文件缓存 7 天，可换 Redis）
            → 高质量内容标记为知识库沉淀候选

搜索源容错顺序（与方案一致）：
    SearXNG（自建，SEARXNG_URL 指定，默认 http://localhost:8080）
      → DuckDuckGo（ddgs 库，免密钥）
      → 内置 360→Bing（src.agent_tools，本机网络实测可用，保证开箱即用）
    Tavily（环境变量 TAVILY_API_KEY，prefer_tavily=True 时用于高质量场景，
    它直接返回清洗后的正文，可省去抓取）

依赖安装（swift conda 环境，Python 3.10）：
    pip install trafilatura ddgs                 # 必需
    pip install tavily-python                    # 可选：Tavily 高质量搜索（需免费 Key）
    pip install redis                            # 可选：用 Redis 替代文件缓存
    pip install playwright                       # 可选：JS 渲染页面兜底（本期未自动启用）

用法：
    python script/web_search_pipeline.py "七彩神仙鱼水霉病治疗"
    python script/web_search_pipeline.py "水草缸褐藻怎么去除" --max-pages 5
    python script/web_search_pipeline.py "..." --json          # 只打印 JSON
    python script/web_search_pipeline.py --url https://... --query "白点病"

作为模块给 main.py 的多智能体调用：
    from script.web_search_pipeline import run_pipeline, format_for_agent
    result = run_pipeline("金鱼白点病治疗", max_pages=5)
    observation = format_for_agent(result)      # 直接作为工具返回文本
或直接把 src.agent_tools.web_deep_search 注册给 ReActAgent（已加入 ALL_TOOLS）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import requests

# 允许从 script/ 下复用 src.agent_tools 的内置搜索引擎
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# --------------------------------------------------------------------------- #
# 配置参数（方案 3.2.4 规定的默认值，集中放在这里便于统一调整）
# --------------------------------------------------------------------------- #

DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "web_cache"

SEARCH_TIMEOUT = 15           # 搜索接口超时（秒，经代理访问 DuckDuckGo 需放宽）
FETCH_TIMEOUT = 10            # 网页抓取超时（秒），方案要求 10 秒
FETCH_RETRIES = 1             # 失败重试次数，方案要求重试 1 次
CONCURRENCY = 4               # 全文抓取并发数，方案要求 3~5
DOMAIN_INTERVAL = 2.5         # 同一域名两次请求最小间隔（秒），方案要求 2~3
TOP_CANDIDATES = 8            # 初筛保留的候选 URL 数，方案要求 5~10
MAX_PAGINATION_PAGES = 3      # 单篇多页文章默认抓取页数（方案硬上限 10）
HARD_PAGE_CAP = 10            # 方案规定：单篇文章最多抓 10 页
MIN_TEXT_LEN = 100            # 正文少于 100 字丢弃（仅过滤空页/导航页）
AD_RATIO_LIMIT = 0.80         # 放宽广告占比阈值，避免误杀带侧边栏的正常文章
MAX_IMAGES_PER_PAGE = 5       # 单篇文章最多保留 5 张图片
MIN_IMAGE_BYTES = 2 * 1024    # 小于 2KB 的图片视为装饰图
MAX_CHUNK_TOKENS = 512        # 分块单块 token 上限，同 3.2.1
CACHE_TTL_DAYS = 7            # 临时缓存有效期，方案要求 7 天
SEARCH_CACHE_TTL_DAYS = 1     # 搜索结果列表缓存 1 天
OLD_YEARS = 5                 # 发布超过 5 年标注为旧内容
SEDIMENT_HITS = 3             # 被不同问题命中 >=3 次才成为沉淀候选
SEDIMENT_SCORE = 70.0         # 且质量分 > 70
MIN_KEEP_SCORE = 15.0         # 极简相关性底线：仅拦截完全不相关的垃圾页（如漫画/广告页）

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": _UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 反爬验证页特征（同 src.agent_tools）
_BLOCK_MARKERS = ("访问异常", "安全验证", "antispider", "/check/", "captcha", "请输入验证码")

# token 估算：优先 tiktoken（swift 环境已装），否则中文按 1 字 ≈ 1 token 粗估
try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except Exception:  # noqa: BLE001
    def count_tokens(text: str) -> int:
        cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
        other = len(text) - cjk
        return cjk + max(1, other // 4)


# --------------------------------------------------------------------------- #
# 统一数据结构（搜索条目 / 图片 / 分块 / 网页文档 / 流水线结果）
# --------------------------------------------------------------------------- #

@dataclass
class SearchItem:
    title: str
    url: str
    snippet: str = ""
    provider: str = ""        # searxng / ddgs / tavily / builtin
    content: str = ""         # Tavily 已提取的正文（可免抓取）


@dataclass
class ImageInfo:
    src_url: str
    local_path: str = ""
    description: str = ""     # VLM 生成的图片描述


@dataclass
class Chunk:
    text: str
    index: int
    tokens: int
    source_url: str = ""
    title: str = ""
    published_at: str = ""
    fetched_at: str = ""


@dataclass
class WebDocument:
    url: str
    final_url: str
    title: str
    provider: str
    text: str
    chunks: List[Chunk] = field(default_factory=list)
    images: List[ImageInfo] = field(default_factory=list)
    snippet: str = ""
    relevance: float = 0.0    # 相关性 0~100
    quality: float = 0.0      # 内容质量 0~100
    credibility: float = 0.0  # 来源可信度 0~100
    score: float = 0.0        # 加权综合分 0~100
    published_at: str = ""
    is_old: bool = False
    warnings: List[str] = field(default_factory=list)
    ad_ratio: float = 0.0
    fetched_at: str = ""
    used_cache: bool = False
    dropped_reason: str = ""


@dataclass
class PipelineResult:
    query: str
    rewritten_queries: List[str]
    search_items: List[SearchItem]
    documents: List[WebDocument]
    providers_used: List[str]
    provider_errors: Dict[str, str]
    created_at: str
    dropped: List[WebDocument] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    sediment_candidates: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 查询改写：领域同义词扩展（确定性规则，零依赖）；可挂 LLM 改写函数
# --------------------------------------------------------------------------- #

# 养鱼养花常见同义词/俗称 → 专业术语（方案 3.2 中要求术语对齐）
SYNONYMS: Dict[str, List[str]] = {
    "白点病": ["小瓜虫病"],
    "水霉病": ["白毛病", "肤霉病"],
    "烂尾病": ["尾鳍腐烂"],
    "黑毛藻": ["刷状藻"],
    "褐藻": ["矽藻", "硅藻"],
    "硝化细菌": ["硝化菌"],
    "绿萝": ["黄金葛"],
    "白粉病": ["白粉菌"],
    "根腐病": ["烂根"],
    "红蜘蛛": ["叶螨"],
}

# 通用意图后缀，仅在原问题较短时补一条，避免搜索词过度发散
_INTENT_SUFFIXES = ("养护方法", "治疗处理方法")
_GENERIC_WORDS = re.compile(r"(请问|一下|怎么|怎样|如何|怎么办|为什么|是什么|吗|呢|啊|的|了|\?)")


def rewrite_queries(query: str, rewriter: Optional[Callable[[str], List[str]]] = None) -> List[str]:
    """把用户问题扩展成多组搜索词，最多返回 3 条（含原问题）。

    规则扩展：命中同义词表时替换/追加专业术语说法；
    若提供 ``rewriter``（如用 LLM 做查询改写），优先采用它的结果。
    """
    query = query.strip()
    queries: List[str] = [query]

    if rewriter is not None:
        try:
            extra = [q.strip() for q in rewriter(query) if q and q.strip()]
            queries.extend(extra)
        except Exception:  # noqa: BLE001 - 改写失败不影响主流程
            pass

    for word, alts in SYNONYMS.items():
        if word in query:
            for alt in alts:
                variant = query.replace(word, alt)
                if variant not in queries:
                    queries.append(variant)

    # 短问题（<=12 字）补一条意图后缀，长问题直接搜原话更准
    if len(query) <= 12:
        suffix = "治疗" if any(k in query for k in ("病", "虫", "藻", "烂")) else "养护"
        variant = f"{query} {suffix}方法"
        if variant not in queries:
            queries.append(variant)

    # 去重保序，最多 3 条，控制搜索与抓取成本
    seen = set()
    unique = [q for q in queries if not (q in seen or seen.add(q))]
    return unique[:3]


# --------------------------------------------------------------------------- #
# URL 规范化与去重
# --------------------------------------------------------------------------- #

_TRACKING_PARAM_RE = re.compile(r"^(utm_|spm|from$|source$|ref$|ref_|fr$|share_)")


def normalize_url(url: str) -> str:
    """去掉 fragment 与跟踪参数（utm_*/spm 等），用于结果合并去重。"""
    try:
        parts = urlparse(url.strip())
    except ValueError:
        return url
    if not parts.scheme:
        return url
    query = "&".join(
        f"{k}={v}"
        for k, v in (pair.split("=", 1) for pair in parts.query.split("&") if pair)
        if not _TRACKING_PARAM_RE.match(k.lower())
    )
    path = parts.path.rstrip("/") or "/"
    return urlunparse(
        (parts.scheme, parts.hostname or parts.netloc, path, parts.params, query, "")
    )


# --------------------------------------------------------------------------- #
# 搜索源：SearXNG / DuckDuckGo / Tavily / 内置 360→Bing
# --------------------------------------------------------------------------- #

def _search_searxng(query: str, max_results: int, base_url: str) -> List[SearchItem]:
    """自建 SearXNG 元搜索，需在 settings.yml 启用 search.formats: [html, json]。"""
    resp = requests.get(
        base_url.rstrip("/") + "/search",
        params={
            "q": query,
            "format": "json",
            "language": "zh-CN",
            "engines": "google,bing,baidu",
        },
        headers=_HEADERS,
        timeout=SEARCH_TIMEOUT,
    )
    resp.raise_for_status()
    items = []
    for r in resp.json().get("results", [])[:max_results]:
        items.append(
            SearchItem(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("content", ""),
                provider="searxng",
            )
        )
    return items


def _search_ddgs(query: str, max_results: int) -> List[SearchItem]:
    """DuckDuckGo（ddgs 库，免密钥）。经代理访问时偶发超时/限流，重试 1 次。"""
    from ddgs import DDGS

    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
                rows = list(ddgs.text(query, region="cn-cn", max_results=max_results))
            break
        except Exception as exc:  # noqa: BLE001 - 重试一次后交给上层降级
            last_exc = exc
            if attempt == 0:
                time.sleep(1.5)
    else:
        raise last_exc  # type: ignore[misc]
    return [
        SearchItem(
            title=r.get("title", ""),
            url=r.get("href", ""),
            snippet=r.get("body", ""),
            provider="ddgs",
        )
        for r in rows
    ]


def _search_tavily(query: str, max_results: int, api_key: str) -> List[SearchItem]:
    """Tavily：面向 RAG 的搜索，content 字段直接给清洗后的正文。"""
    from tavily import TavilyClient

    client = TavilyClient(api_key=api_key)
    data = client.search(query, max_results=max_results, search_depth="basic")
    items = []
    for r in data.get("results", []):
        items.append(
            SearchItem(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=(r.get("content", "") or "")[:300],
                provider="tavily",
                content=r.get("content", ""),
            )
        )
    return items


def _search_builtin(query: str, max_results: int) -> List[SearchItem]:
    """内置 360→cn.bing→www.bing 多源兜底（本服务器网络实测可用）。"""
    from src.agent_tools import _web_search  # 延迟导入，避免循环依赖

    rows = _web_search(query, max_results=max_results)
    return [
        SearchItem(title=t, url=u, snippet=s, provider="builtin")
        for t, u, s in rows
    ]


def search_one_query(
    query: str,
    max_results: int = 8,
    prefer_tavily: bool = False,
    cache: Optional["BaseCache"] = None,
    disabled_providers: Optional[set] = None,
) -> Tuple[List[SearchItem], List[str], Dict[str, str]]:
    """按方案容错顺序搜索单个查询词。

    返回 (结果列表, 实际命中的搜索源, 各源错误信息)。
    SearXNG/DDGS 失败或结果过少时自动降级；Tavily 有 Key 且 prefer_tavily
    时优先使用；内置 360→Bing 作为最终兜底。
    """
    errors: Dict[str, str] = {}
    used: List[str] = []
    merged: List[SearchItem] = []

    cache_key = f"search::{normalize_query_text(query)}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached:
            items = [SearchItem(**x) for x in cached]
            return items, [f"{items[0].provider}(cache)" if items else "cache"], errors

    tavily_key = os.environ.get("TAVILY_API_KEY", "")
    searxng_url = os.environ.get("SEARXNG_URL", "http://localhost:8080")

    ordered: List[Tuple[str, Callable[[], List[SearchItem]]]] = []
    if tavily_key and prefer_tavily:
        ordered.append(("tavily", lambda: _search_tavily(query, max_results, tavily_key)))
    ordered.append(("searxng", lambda: _search_searxng(query, max_results, searxng_url)))
    # 国内直连 DuckDuckGo 被墙：仅在配置了代理或显式 DDGS_ALLOW_DIRECT=1 时启用，
    # 否则跳过，避免每次搜索白白等待两轮超时
    proxy_set = bool(
        os.environ.get("http_proxy")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("HTTPS_PROXY")
    )
    ddgs_enabled = proxy_set or os.environ.get("DDGS_ALLOW_DIRECT") == "1"
    if ddgs_enabled:
        ordered.append(("ddgs", lambda: _search_ddgs(query, max_results)))
    if tavily_key and not prefer_tavily:
        ordered.append(("tavily", lambda: _search_tavily(query, max_results, tavily_key)))
    ordered.append(("builtin", lambda: _search_builtin(query, max_results)))

    enough = max(4, max_results - 1)
    for name, fn in ordered:
        if disabled_providers and name in disabled_providers:
            continue
        try:
            items = fn()
        except Exception as exc:  # noqa: BLE001 - 单源失败降级即可
            errors[name] = f"{type(exc).__name__}: {str(exc)[:100]}"
            continue
        if not items:
            errors[name] = "返回 0 条结果"
            continue
        used.append(name)
        merged.extend(items)
        if len(merged) >= enough:
            break

    # URL 规范化去重，保序
    deduped: List[SearchItem] = []
    seen_urls = set()
    for item in merged:
        key = normalize_url(item.url)
        if not key or key in seen_urls:
            continue
        seen_urls.add(key)
        deduped.append(item)

    # 只有当 Tavily/SearXNG/ddgs 等"好源"真正命中时才写缓存；
    # 仅 builtin（360/Bing）兜底的结果不缓存，避免一次偶发降级污染 1 天
    good_providers = {"tavily", "searxng", "ddgs"}
    if cache is not None and deduped and any(p in good_providers for p in used):
        cache.set(cache_key, [asdict(x) for x in deduped], ttl_days=SEARCH_CACHE_TTL_DAYS)
    return deduped[:max_results], used, errors


def normalize_query_text(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


# --------------------------------------------------------------------------- #
# 初筛：标题 + 摘要过滤广告与无关结果，保留 Top-N 候选
# --------------------------------------------------------------------------- #

# 标题/摘要中的强广告信号（电商聚合、纯导购）
_AD_TITLE_RE = re.compile(
    r"(批发|厂家直销|价格表|多少钱一只|报价|加盟|代理|广告$|拼多多|优惠券|包邮|现货供应)"
)


def initial_screen(items: List[SearchItem], query: str, top_n: int = TOP_CANDIDATES) -> List[SearchItem]:
    """根据标题+摘要做初筛：去强广告结果，按相关性粗排保留 Top-N。"""
    kept: List[SearchItem] = []
    for item in items:
        if not item.url.startswith(("http://", "https://")):
            continue
        if _AD_TITLE_RE.search(item.title):
            continue
        kept.append(item)

    terms = query_terms(query)
    kept.sort(
        key=lambda x: _term_overlap(terms, x.title) * 2 + _term_overlap(terms, x.snippet),
        reverse=True,
    )
    return kept[:top_n]


# --------------------------------------------------------------------------- #
# 相关性打分：查询词切分（中文二元 + 英文词），覆盖度 + 标题命中
# --------------------------------------------------------------------------- #

def query_terms(query: str) -> List[str]:
    """把查询切成匹配用的词项：英文/数字整词 + 中文相邻两字组合。"""
    cleaned = _GENERIC_WORDS.sub(" ", query)
    terms = re.findall(r"[a-zA-Z0-9]{2,}", cleaned)
    cjk = "".join(re.findall(r"[一-鿿]", cleaned))
    terms.extend(cjk[i : i + 2] for i in range(len(cjk) - 1))
    # 单字关键词也保留（如“藻”“鱼”），避免短问题无 bigram
    terms.extend(re.findall(r"[一-鿿]", cleaned))
    return list(dict.fromkeys(terms))


def _term_overlap(terms: List[str], text: str) -> float:
    if not terms or not text:
        return 0.0
    hits = sum(1 for t in terms if t in text)
    return hits / len(terms)


def relevance_score(query: str, title: str, text: str) -> float:
    """相关性 0~100：正文词项覆盖占 70%，标题命中占 30%。"""
    terms = query_terms(query)
    if not terms:
        return 0.0
    body = _term_overlap(terms, text)
    title_hit = _term_overlap(terms, title)
    return round(min(1.0, body * 0.7 + title_hit * 0.3) * 100, 1)


# --------------------------------------------------------------------------- #
# 礼貌并发抓取器：线程池 + 同域名限速 + 重试 + 反爬识别
# --------------------------------------------------------------------------- #

class PoliteCrawler:
    def __init__(self, concurrency: int = CONCURRENCY) -> None:
        self._semaphore = threading.Semaphore(concurrency)
        self._domain_lock = threading.Lock()
        self._last_fetch: Dict[str, float] = {}

    def _wait_domain(self, domain: str) -> None:
        with self._domain_lock:
            last = self._last_fetch.get(domain, 0.0)
            wait = DOMAIN_INTERVAL - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            self._last_fetch[domain] = time.monotonic()

    def get(
        self, url: str, timeout: float = FETCH_TIMEOUT, retries: int = FETCH_RETRIES
    ) -> Tuple[str, str, str]:
        """抓取页面，返回 (final_url, html, 错误信息)；错误信息为空表示成功。

        自动跟随搜索引擎的 JS ``window.location`` / meta refresh 中转页
        （360 的 so.com/link 等），最多 3 跳。
        """
        from src.agent_tools import _find_html_redirect  # 复用现成的跳转识别

        current = url
        for hop in range(4):
            with self._semaphore:
                domain = urlparse(current).netloc
                last_error = ""
                html = ""
                final_url = current
                for attempt in range(retries + 1):
                    self._wait_domain(domain)
                    try:
                        resp = requests.get(
                            current, headers=_HEADERS, timeout=timeout, allow_redirects=True
                        )
                        if resp.status_code in (401, 403, 405, 503):
                            return resp.url, "", f"HTTP {resp.status_code}（疑似反爬，不强行抓取）"
                        resp.raise_for_status()
                        if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
                            resp.encoding = resp.apparent_encoding or "utf-8"
                        html = resp.text
                        final_url = resp.url
                        break
                    except requests.RequestException as exc:
                        last_error = f"{type(exc).__name__}: {str(exc)[:100]}"
                        if attempt < retries:
                            time.sleep(1.5)
                else:
                    return current, "", last_error

            if any(m in html for m in _BLOCK_MARKERS) and len(html) < 8000:
                return final_url, "", "返回反爬验证页"

            # 小页面才可能是纯跳转页；识别到就继续跟下一跳
            redirect = _find_html_redirect(html, final_url) if len(html) < 4000 else ""
            if redirect and hop < 3:
                current = redirect
                continue
            return final_url, html, ""
        return current, "", "重定向跳数过多"


# --------------------------------------------------------------------------- #
# 正文提取：trafilatura 为主，BeautifulSoup 兜底
# --------------------------------------------------------------------------- #

def _extract_with_trafilatura(html: str, url: str) -> Tuple[str, str, str]:
    """返回 (标题, 正文, 发布日期)；提取不到时正文为空串。"""
    import trafilatura

    text = trafilatura.extract(
        html,
        url=url,
        output_format="txt",  # trafilatura 2.x 起 "text" 改为 "txt"
        include_comments=False,
        include_tables=True,
        # 注：trafilatura 2.x 的 favor_precision 对导航较多的页面会直接返回空，
        # 实测默认平衡模式提取效果最好，故不再开启。
    ) or ""

    title, published = "", ""
    try:
        meta = trafilatura.extract_metadata(html)
        if meta is not None:
            title = meta.title or ""
            published = meta.date or ""
    except Exception:  # noqa: BLE001
        pass
    return title, text.strip(), published[:10] if published else ""


def _extract_with_bs4(html: str) -> str:
    """trafilatura 失败时的兜底：取 article/正文容器，去脚本导航。"""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    container = soup.find("article")
    if container is None:
        for css_id in ("article", "content", "main-content", "post", "entry"):
            container = soup.find(id=re.compile(css_id, re.I)) or soup.find(
                class_=re.compile(css_id, re.I)
            )
            if container:
                break
    target = container or soup
    lines = [ln.strip() for ln in target.get_text("\n").splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _find_next_page(html: str, base_url: str, fetched: set) -> Optional[str]:
    """识别分页链接（文字为 下一页/下页/Next/»），返回同路径下的绝对 URL。"""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    base_parts = urlparse(base_url)
    for a in soup.find_all("a", href=True):
        label = a.get_text(strip=True).lower()
        if label not in ("下一页", "下页", "next", "»", ">", "›"):
            continue
        target = urljoin(base_url, a["href"])
        parts = urlparse(target)
        if parts.netloc != base_parts.netloc:
            continue
        key = normalize_url(target)
        if key in fetched:
            continue
        # 分页链接通常路径相同（仅翻页参数不同），或路径中带 page
        if parts.path == base_parts.path or "page" in (parts.path + parts.query).lower():
            return target
    return None


# --------------------------------------------------------------------------- #
# 广告 / 质量 / 时效 / 安全 过滤规则
# --------------------------------------------------------------------------- #

_AD_PARA_RE = re.compile(
    r"(点击链接|点击购买|立即购买|加微信|微信号|二维码|淘宝店|天猫店|网店|网店地址|"
    r"批发|促销|优惠|下单|包邮|货到付款|咨询热线|联系电话|价格表|代理加盟|领取优惠券)"
)

# 高风险/明显错误的用药操作：页面出现时标注安全警示
_DANGER_RE = re.compile(
    r"(敌敌畏|甲胺磷|甲拌磷|对硫磷|氧化乐果|六六六|毒鼠强|"
    r"食盐.*治疗|高锰酸钾.*全缸|整缸.*泼洒甲醛|开水烫根灌根)"
)


def filter_ad_paragraphs(text: str) -> Tuple[str, float, List[str]]:
    """移除广告营销段落，返回 (清洗后文本, 广告字符占比, 命中的广告词)。"""
    paragraphs = text.split("\n")
    clean: List[str] = []
    ad_chars = 0
    hit_words = set()
    for p in paragraphs:
        words = _AD_PARA_RE.findall(p)
        if len(words) >= 2:  # 同一段落命中 >=2 个营销词才算广告，避免误杀
            ad_chars += len(p)
            hit_words.update(words)
        else:
            clean.append(p)
    total = sum(len(p) for p in paragraphs) or 1
    return "\n".join(clean), ad_chars / total, sorted(hit_words)[:6]


def quality_score(text: str) -> float:
    """内容质量 0~100：信息密度 + 段落完整度 + 有效段落比例。"""
    if not text:
        return 0.0
    paragraphs = [p for p in text.split("\n") if p.strip()]
    informative = sum(
        1 for p in paragraphs if len(re.findall(r"[一-鿿a-zA-Z0-9]", p)) / max(1, len(p)) > 0.55
    )
    density = informative / max(1, len(paragraphs))
    avg_len = min(1.0, sum(len(p) for p in paragraphs) / max(1, len(paragraphs)) / 80)
    length = min(1.0, len(text) / 1500)
    return round((0.5 * density + 0.3 * avg_len + 0.2 * length) * 100, 1)


def is_stale(published_at: str) -> bool:
    """发布时间超过 OLD_YEARS 年视为旧内容；无法解析日期不算旧。"""
    if not published_at:
        return False
    m = re.search(r"(20\d{2}|19\d{2})", published_at)
    if not m:
        return False
    try:
        age = datetime.now().year - int(m.group(1))
    except ValueError:
        return False
    return age > OLD_YEARS


# --------------------------------------------------------------------------- #
# 来源可信度：域名白名单打分（可自行扩展）
# --------------------------------------------------------------------------- #

_TRUSTED_DOMAINS = {
    "baike.baidu.com": 88,
    "zhidao.baidu.com": 74,
    "jingyan.baidu.com": 72,
    "zhihu.com": 74,
    "yu.znds.com": 80,
    "bbs.tropica.cn": 80,
    "www.iyanghua.com": 76,
    "iyanghua.com": 76,
    "mlcscs.com": 70,
    "www.360doc.com": 62,
}
_LOW_TRUST_DOMAINS = {"taobao.com", "jd.com", "pinduoduo.com", "1688.com"}


def credibility_score(url: str) -> float:
    host = urlparse(url).netloc.lower()
    for domain, score in _TRUSTED_DOMAINS.items():
        if host == domain or host.endswith("." + domain):
            return float(score)
    if any(host.endswith("." + d) or host == d for d in _LOW_TRUST_DOMAINS):
        return 40.0
    if host.endswith((".edu.cn", ".gov.cn", ".ac.cn")):
        return 82.0
    return 60.0


# --------------------------------------------------------------------------- #
# 语义分块：段落累积，单块不超过 512 token，保留来源元数据
# --------------------------------------------------------------------------- #

def chunk_document(doc: WebDocument) -> List[Chunk]:
    chunks: List[Chunk] = []
    buf: List[str] = []
    buf_tokens = 0
    index = 0

    def flush() -> None:
        nonlocal buf, buf_tokens, index
        if not buf:
            return
        text = "\n".join(buf).strip()
        chunks.append(
            Chunk(
                text=text,
                index=index,
                tokens=buf_tokens,
                source_url=doc.final_url or doc.url,
                title=doc.title,
                published_at=doc.published_at,
                fetched_at=doc.fetched_at,
            )
        )
        index += 1
        buf, buf_tokens = [], 0

    # 图片描述作为带标记的段落，随相邻文本一起分块注入上下文
    paragraphs = list(doc.text.split("\n"))
    for img in doc.images:
        if img.description:
            paragraphs.append(f"[图片描述] {img.description}")

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        tokens = count_tokens(para)
        if tokens > MAX_CHUNK_TOKENS:  # 超长段落硬切，避免单块超限
            flush()
            for i in range(0, len(para), 350):
                piece = para[i : i + 350]
                chunks.append(
                    Chunk(
                        text=piece,
                        index=index,
                        tokens=count_tokens(piece),
                        source_url=doc.final_url or doc.url,
                        title=doc.title,
                        published_at=doc.published_at,
                        fetched_at=doc.fetched_at,
                    )
                )
                index += 1
            continue
        if buf_tokens + tokens > MAX_CHUNK_TOKENS:
            flush()
        buf.append(para)
        buf_tokens += tokens
    flush()
    return chunks


# --------------------------------------------------------------------------- #
# 图片收集与下载（过滤装饰图/广告图，可挂 VLM 描述，同 3.2.2）
# --------------------------------------------------------------------------- #

_IMG_SKIP_RE = re.compile(
    r"(logo|icon|sprite|avatar|ad/|ads?/|banner|qrcode|二维码|loading|blank|spacer|emoji|gif$)",
    re.IGNORECASE,
)
_IMG_PRIORITY_RE = re.compile(r"(upload|allimg|attachment|content|article|image)", re.IGNORECASE)


def collect_image_urls(html: str, base_url: str, limit: int = MAX_IMAGES_PER_PAGE) -> List[str]:
    """从正文中收集候选图片 URL，过滤装饰图标与广告位，按相关优先级排序。"""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    candidates: List[Tuple[int, str]] = []
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src") or ""
        src = urljoin(base_url, src.strip())
        if not src.startswith(("http://", "https://")):
            continue
        if _IMG_SKIP_RE.search(src):
            continue
        try:
            width = int(img.get("width", "0") or 0)
            height = int(img.get("height", "0") or 0)
        except ValueError:
            width = height = 0
        if (width and width < 80) or (height and height < 80):
            continue
        priority = 2 if _IMG_PRIORITY_RE.search(src) else 1
        candidates.append((priority, src))

    candidates.sort(key=lambda x: x[0], reverse=True)
    seen = set()
    result = []
    for _, src in candidates:
        if src in seen:
            continue
        seen.add(src)
        result.append(src)
        if len(result) >= limit:
            break
    return result


def download_images(
    urls: List[str],
    image_dir: Path,
    describer: Optional[Callable[[str], str]] = None,
) -> List[ImageInfo]:
    """下载图片并校验大小/类型；describer 为 VLM 描述钩子（入参本地路径）。"""
    image_dir.mkdir(parents=True, exist_ok=True)
    infos: List[ImageInfo] = []
    for src in urls:
        try:
            resp = requests.get(src, headers=_HEADERS, timeout=FETCH_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException:
            continue
        ctype = resp.headers.get("Content-Type", "")
        if "image" not in ctype or len(resp.content) < MIN_IMAGE_BYTES:
            continue
        ext = ".jpg"
        m = re.search(r"image/(\w+)", ctype)
        if m and m.group(1).lower() in ("jpeg", "jpg", "png", "webp"):
            ext = "." + ("jpg" if m.group(1).lower() == "jpeg" else m.group(1).lower())
        name = hashlib.sha1(src.encode("utf-8")).hexdigest()[:16] + ext
        local_path = image_dir / name
        if not local_path.exists():
            local_path.write_bytes(resp.content)
        info = ImageInfo(src_url=src, local_path=str(local_path))
        if describer is not None:
            try:
                info.description = describer(str(local_path))
            except Exception:  # noqa: BLE001 - VLM 失败保留图片即可
                pass
        infos.append(info)
    return infos


# --------------------------------------------------------------------------- #
# 近似去重：字符 5-gram Jaccard（无额外依赖；需要更强可换 MinHash）
# --------------------------------------------------------------------------- #

def _shingles(text: str, n: int = 5) -> set:
    compact = re.sub(r"\s+", "", text)
    return {compact[i : i + n] for i in range(max(0, len(compact) - n + 1))}


def dedup_documents(docs: List[WebDocument], threshold: float = 0.55) -> List[WebDocument]:
    """近似重复页面只保留综合分更高的一个。"""
    kept: List[Tuple[WebDocument, set]] = []
    for doc in sorted(docs, key=lambda d: d.score, reverse=True):
        sig = _shingles(doc.text[:3000])
        is_dup = False
        for _, other_sig in kept:
            union = sig | other_sig
            if union and len(sig & other_sig) / len(union) > threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append((doc, sig))
    return [d for d, _ in kept]


# --------------------------------------------------------------------------- #
# 缓存：默认文件缓存（7 天）；设置 WEB_CACHE_REDIS_URL 后自动用 Redis
# --------------------------------------------------------------------------- #

class BaseCache:
    def get(self, key: str):  # pragma: no cover - 接口
        raise NotImplementedError

    def set(self, key: str, value, ttl_days: int = CACHE_TTL_DAYS):  # pragma: no cover
        raise NotImplementedError


class FileCache(BaseCache):
    """JSON 文件缓存：data/web_cache/<命名空间>/<sha1>.json，懒清理过期项。"""

    def __init__(self, root: Path = DEFAULT_CACHE_DIR) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        ns, _, name = key.partition("::")
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()
        directory = self.root / ns
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{digest}.json"

    def get(self, key: str):
        path = self._path(key)
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if record.get("expire_at", 0) < time.time():
            path.unlink(missing_ok=True)
            return None
        return record.get("value")

    def set(self, key: str, value, ttl_days: int = CACHE_TTL_DAYS) -> None:
        path = self._path(key)
        record = {
            "expire_at": time.time() + ttl_days * 86400,
            "value": value,
        }
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


class RedisCache(BaseCache):
    """Redis 缓存（需 pip install redis 并设置 WEB_CACHE_REDIS_URL）。"""

    def __init__(self, url: str) -> None:
        import redis  # 延迟导入

        self._client = redis.Redis.from_url(url, decode_responses=True)

    def get(self, key: str):
        raw = self._client.get(key)
        return json.loads(raw) if raw else None

    def set(self, key: str, value, ttl_days: int = CACHE_TTL_DAYS) -> None:
        self._client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl_days * 86400)


def make_cache(enabled: bool = True) -> Optional[BaseCache]:
    if not enabled:
        return None
    redis_url = os.environ.get("WEB_CACHE_REDIS_URL", "")
    if redis_url:
        try:
            return RedisCache(redis_url)
        except Exception:  # noqa: BLE001 - Redis 不可用退回文件缓存
            pass
    return FileCache()


def document_to_cache(doc: WebDocument) -> dict:
    return asdict(doc)


def document_from_cache(data: dict) -> WebDocument:
    data["chunks"] = [Chunk(**c) for c in data.get("chunks", [])]
    data["images"] = [ImageInfo(**i) for i in data.get("images", [])]
    return WebDocument(**data)


# --------------------------------------------------------------------------- #
# 单页处理：抓取 → 提取 → 过滤 → 图片 → 打分 → 分块
# --------------------------------------------------------------------------- #

def process_page(
    item: SearchItem,
    query: str,
    crawler: PoliteCrawler,
    cache: Optional[BaseCache] = None,
    image_dir: Path = DEFAULT_CACHE_DIR / "images",
    process_images: bool = True,
    image_describer: Optional[Callable[[str], str]] = None,
    max_pagination_pages: int = 1,
) -> WebDocument:
    """处理一个候选 URL。任何环节失败都会在 dropped_reason 中说明，不抛异常。"""
    fetched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    page_key = f"pages::{normalize_url(item.url)}"

    if cache is not None:
        cached = cache.get(page_key)
        if cached:
            doc = document_from_cache(cached)
            doc.used_cache = True
            # 相关性随当前问题重新计算（同一页服务不同问题）
            doc.relevance = relevance_score(query, doc.title, doc.text)
            doc.score = combine_score(doc)
            doc.chunks = chunk_document(doc)
            return doc

    # Tavily 已返回正文时直接使用，免抓取
    if item.provider == "tavily" and len(item.content) >= MIN_TEXT_LEN:
        final_url, html, error = item.url, "", ""
        prefetched = item.content
    else:
        final_url, html, error = crawler.get(item.url)
        prefetched = ""

    if error and not prefetched:
        return WebDocument(
            url=item.url,
            final_url=item.url,
            title=item.title,
            provider=item.provider,
            text="",
            snippet=item.snippet,
            fetched_at=fetched_at,
            dropped_reason=error,
        )

    title, text, published = _extract_with_trafilatura(html or "", final_url)

    # 多页文章：按“下一页”链接补抓合并（方案：单篇最多 10 页）
    page_count = 1
    fetched_pages = {normalize_url(item.url)}
    while html and page_count < min(max_pagination_pages, HARD_PAGE_CAP):
        next_url = _find_next_page(html, final_url, fetched_pages)
        if not next_url:
            break
        next_final, next_html, next_error = crawler.get(next_url)
        if next_error or not next_html:
            break
        _, next_text, _ = _extract_with_trafilatura(next_html, next_final)
        text = f"{text}\n{next_text}".strip()
        html = next_html
        fetched_pages.add(normalize_url(next_url))
        page_count += 1

    if len(text) < MIN_TEXT_LEN:
        text = _extract_with_bs4(html) if html else prefetched
    if not title:
        title = item.title

    if len(text) < MIN_TEXT_LEN:
        return WebDocument(
            url=item.url,
            final_url=final_url,
            title=title,
            provider=item.provider,
            text=text,
            snippet=item.snippet,
            fetched_at=fetched_at,
            dropped_reason=f"正文不足 {MIN_TEXT_LEN} 字（{len(text)} 字）",
        )

    # 多层过滤
    text, ad_ratio, ad_words = filter_ad_paragraphs(text)
    relevance = relevance_score(query, title, text)
    quality = quality_score(text)
    credibility = credibility_score(final_url)
    stale = is_stale(published)

    warnings: List[str] = []
    if ad_ratio > AD_RATIO_LIMIT:
        return WebDocument(
            url=item.url,
            final_url=final_url,
            title=title,
            provider=item.provider,
            text=text,
            ad_ratio=ad_ratio,
            fetched_at=fetched_at,
            dropped_reason=f"广告占比 {ad_ratio:.0%}，丢弃整页",
        )
    if ad_words:
        warnings.append("含营销内容（已过滤段落）")
    if stale:
        warnings.append(f"发布于 {published}，内容可能已过时")
    if _DANGER_RE.search(text):
        warnings.append("【安全警示】含高风险用药/操作描述，切勿照搬")

    doc = WebDocument(
        url=item.url,
        final_url=final_url,
        title=title,
        provider=item.provider,
        text=text,
        snippet=item.snippet,
        relevance=relevance,
        quality=quality,
        credibility=credibility,
        published_at=published,
        is_old=stale,
        warnings=warnings,
        ad_ratio=ad_ratio,
        fetched_at=fetched_at,
    )

    # 图片：下载正文图，挂 VLM 描述（同 3.2.2）
    if process_images and html:
        img_urls = collect_image_urls(html, final_url)
        doc.images = download_images(img_urls, image_dir, describer=image_describer)

    doc.score = combine_score(doc)
    doc.chunks = chunk_document(doc)

    if cache is not None:
        cache.set(page_key, document_to_cache(doc))
    return doc


def combine_score(doc: WebDocument) -> float:
    """综合分：相关性 50% + 内容质量 30% + 来源可信度 20%；旧内容降权。"""
    score = 0.5 * doc.relevance + 0.3 * doc.quality + 0.2 * doc.credibility
    if doc.is_old:
        score *= 0.85
    return round(min(100.0, score), 1)


# --------------------------------------------------------------------------- #
# 知识沉淀：命中次数统计，>=3 次且高分 → 沉淀候选
# --------------------------------------------------------------------------- #

def _update_hit_counter(cache_dir: Path, doc: WebDocument, query: str, result: PipelineResult) -> None:
    hits_path = cache_dir / "hit_counts.json"
    try:
        counts = json.loads(hits_path.read_text(encoding="utf-8")) if hits_path.exists() else {}
    except json.JSONDecodeError:
        counts = {}
    key = normalize_url(doc.final_url or doc.url)
    record = counts.get(key, {"hits": 0, "queries": [], "best_score": 0.0})
    record["hits"] += 1
    if query not in record["queries"]:
        record["queries"].append(query)
    record["best_score"] = max(record["best_score"], doc.score)
    counts[key] = record
    hits_path.write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")

    if record["hits"] >= SEDIMENT_HITS and record["best_score"] >= SEDIMENT_SCORE:
        if key not in result.sediment_candidates:
            result.sediment_candidates.append(key)


# --------------------------------------------------------------------------- #
# 顶层编排
# --------------------------------------------------------------------------- #

def run_pipeline(
    query: str,
    max_candidates: int = TOP_CANDIDATES,
    max_pages: int = 5,
    concurrency: int = CONCURRENCY,
    use_cache: bool = True,
    process_images: bool = True,
    image_describer: Optional[Callable[[str], str]] = None,
    query_rewriter: Optional[Callable[[str], List[str]]] = None,
    prefer_tavily: bool = False,
    min_score: float = MIN_KEEP_SCORE,
    max_pagination_pages: int = MAX_PAGINATION_PAGES,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> PipelineResult:
    """3.2.4 网页搜索完整流水线，返回结构化 :class:`PipelineResult`。

    参数说明
    --------
    query : 用户原始问题
    max_candidates : 初筛保留的候选 URL 数（5~10）
    max_pages : 最终最多处理几个页面（5~10）
    concurrency : 抓取并发数（3~5）
    use_cache : 是否启用 7 天临时缓存
    process_images : 是否下载正文图片（最多 5 张）
    image_describer : VLM 图片描述钩子，签名 (本地图片路径) -> 描述文本
    query_rewriter : 自定义（如 LLM）查询改写钩子，签名 (原问题) -> 搜索词列表
    prefer_tavily : 有 TAVILY_API_KEY 时是否优先 Tavily（复杂研究类问题）
    min_score : 综合分低于该值的页面不保留
    max_pagination_pages : 多页文章最多抓几页（硬上限 10）
    """
    started = time.monotonic()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = make_cache(use_cache)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    queries = rewrite_queries(query, rewriter=query_rewriter)

    # 查询级结果缓存：相同问题 7 天内直接复用（页面内相关性会随问题重算）
    pipeline_key = f"pipeline::{normalize_query_text(query)}"
    if cache is not None:
        cached = cache.get(pipeline_key)
        if cached:
            docs = [document_from_cache(d) for d in cached.get("documents", [])]
            dropped_docs = [document_from_cache(d) for d in cached.get("dropped", [])]
            items = [SearchItem(**i) for i in cached.get("search_items", [])]
            return PipelineResult(
                query=query,
                rewritten_queries=cached.get("rewritten_queries", queries),
                search_items=items,
                documents=docs,
                providers_used=cached.get("providers_used", []),
                provider_errors={},
                created_at=created_at,
                dropped=dropped_docs,
                elapsed_seconds=round(time.monotonic() - started, 2),
            )

    # 多组搜索词分别请求，合并去重；同一次运行内失败过的搜索源不再重复等待
    all_items: List[SearchItem] = []
    providers_used: List[str] = []
    provider_errors: Dict[str, str] = {}
    dead_providers: set = set()
    seen_urls = set()
    for q in queries:
        items, used, errors = search_one_query(
            q,
            max_results=max_candidates,
            prefer_tavily=prefer_tavily,
            cache=cache,
            disabled_providers=dead_providers,
        )
        # 内置 360→Bing 是最终兜底，即便偶发失败也不熔断
        dead_providers.update(k for k in errors if k != "builtin")
        for name in used:
            if name not in providers_used:
                providers_used.append(name)
        provider_errors.update(errors)
        for item in items:
            key = normalize_url(item.url)
            if key not in seen_urls:
                seen_urls.add(key)
                all_items.append(item)

    candidates = initial_screen(all_items, query, top_n=max_candidates)[:max_pages]

    # 并发全文抓取与处理
    crawler = PoliteCrawler(concurrency=concurrency)
    threads: Dict[str, WebDocument] = {}
    worker_lock = threading.Lock()

    def _worker(item: SearchItem) -> None:
        doc = process_page(
            item,
            query,
            crawler,
            cache=cache,
            image_dir=cache_dir / "images",
            process_images=process_images,
            image_describer=image_describer,
            max_pagination_pages=max_pagination_pages,
        )
        with worker_lock:
            threads[normalize_url(item.url)] = doc

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(_worker, candidates))

    documents = [threads[normalize_url(item.url)] for item in candidates if normalize_url(item.url) in threads]

    # 过滤被丢弃/低分页面，再做近似去重，按综合分排序
    valid = [d for d in documents if not d.dropped_reason and d.score >= min_score]
    dropped = [d for d in documents if d.dropped_reason or d.score < min_score]
    valid = dedup_documents(valid)
    valid.sort(key=lambda d: d.score, reverse=True)

    result = PipelineResult(
        query=query,
        rewritten_queries=queries,
        search_items=all_items,
        documents=valid,
        providers_used=providers_used,
        provider_errors=provider_errors,
        created_at=created_at,
        dropped=dropped,
        elapsed_seconds=round(time.monotonic() - started, 2),
    )

    for doc in valid:
        _update_hit_counter(cache_dir, doc, query, result)

    if cache is not None:
        cache.set(
            pipeline_key,
            {
                "rewritten_queries": queries,
                "providers_used": providers_used,
                "search_items": [asdict(i) for i in all_items],
                "documents": [document_to_cache(d) for d in valid],
                "dropped": [document_to_cache(d) for d in dropped],
            },
        )
    return result


# --------------------------------------------------------------------------- #
# 注入 Agent 上下文的文本格式化（带来源链接；抓不到全文时降级为搜索摘要）
# --------------------------------------------------------------------------- #

def format_for_agent(result: PipelineResult, max_chars: int = 1800) -> str:
    """把流水线结果整理成给 Agent 的观察文本，标注来源与警示。

    有合格全文时按综合分展示分块；整页抓取失败时按方案降级为搜索摘要。
    """
    header = f"联网检索：{result.query}（搜索源：{'、'.join(result.providers_used) or '无'}）"

    if not result.documents:
        lines = [header, "未能抓取到合格全文，以下为搜索摘要："]
        for i, item in enumerate(result.search_items[:6], 1):
            lines.append(f"\n{i}. {item.title}\n   链接：{item.url}")
            if item.snippet:
                lines.append(f"   摘要：{item.snippet[:160]}")
        used = len("\n".join(lines))
        if used > max_chars:
            lines = lines[:1] + [f"（结果过长，共 {used} 字符，建议缩小关键词再搜）"]
        return "\n".join(lines)

    lines = [header, f"共保留 {len(result.documents)} 篇高质量网页："]
    budget = max_chars - 100
    per_page = max(300, budget // min(len(result.documents), 3))

    for i, doc in enumerate(result.documents[:3], 1):
        block = [
            f"\n{i}. {doc.title}（综合分 {doc.score}，来源 {doc.provider}）",
            f"   链接：{doc.final_url or doc.url}",
        ]
        if doc.published_at:
            block.append(f"   发布时间：{doc.published_at}")
        if doc.warnings:
            block.append("   提示：" + "；".join(doc.warnings))
        body = "\n".join(c.text for c in doc.chunks[:2])
        if len(body) > per_page:
            body = body[:per_page] + "…"
        block.append(body)
        lines.extend(block)

    if len(result.documents) > 3:
        lines.append(
            "\n另有 " + "、".join(f"{d.title}({d.url})" for d in result.documents[3:5])
        )
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n…（内容已截断）"
    return text


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _save_run(result: PipelineResult, cache_dir: Path) -> Tuple[Path, Path]:
    run_dir = cache_dir / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    report = asdict(result)
    (run_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (run_dir / "documents.jsonl").open("w", encoding="utf-8") as f:
        for doc in result.documents:
            f.write(json.dumps(document_to_cache(doc), ensure_ascii=False) + "\n")

    md_path = run_dir / "result.md"
    md_path.write_text(format_for_agent(result, max_chars=8000), encoding="utf-8")
    return run_dir, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="3.2.4 网页搜索（全文抓取 + 过滤）流水线")
    parser.add_argument("query", nargs="?", default="", help="搜索问题/关键词")
    parser.add_argument("--url", default="", help="直接处理指定 URL（query 作为位置参数用于相关性校验）")
    parser.add_argument("--max-pages", type=int, default=5, help="最多处理几个页面（默认 5）")
    parser.add_argument("--max-candidates", type=int, default=TOP_CANDIDATES, help="初筛候选数（默认 8）")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY, help="抓取并发数（默认 4）")
    parser.add_argument("--no-images", action="store_true", help="不下载正文图片")
    parser.add_argument("--no-cache", action="store_true", help="不使用缓存")
    parser.add_argument("--prefer-tavily", action="store_true", help="优先使用 Tavily（需 TAVILY_API_KEY）")
    parser.add_argument("--json", action="store_true", help="只向标准输出打印 JSON")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    if not args.query and not args.url:
        parser.error("请提供搜索问题，或用 --url 指定页面")

    if args.url:
        item = SearchItem(title="", url=args.url, provider="direct")
        started = time.monotonic()
        describer = None
        if not args.no_images:
            def describer(path: str) -> str:
                try:
                    from src.orchestrator.vision import vlm_describe_image
                    return (vlm_describe_image(path) or "").strip()
                except Exception:  # noqa: BLE001
                    return ""

        crawler = PoliteCrawler(concurrency=1)
        doc = process_page(
            item,
            args.query or args.url,
            crawler,
            cache=make_cache(not args.no_cache),
            image_dir=args.cache_dir / "images",
            process_images=not args.no_images,
            image_describer=describer,
        )
        result = PipelineResult(
            query=args.query or args.url,
            rewritten_queries=[],
            search_items=[item],
            documents=[doc] if not doc.dropped_reason else [],
            providers_used=["direct"],
            provider_errors={} if not doc.dropped_reason else {"direct": doc.dropped_reason},
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            elapsed_seconds=round(time.monotonic() - started, 2),
        )
    else:
        describer = None
        if not args.no_images:
            def describer(path: str) -> str:
                try:
                    from src.orchestrator.vision import vlm_describe_image
                    return (vlm_describe_image(path) or "").strip()
                except Exception:  # noqa: BLE001
                    return ""

        result = run_pipeline(
            args.query,
            max_candidates=args.max_candidates,
            max_pages=args.max_pages,
            concurrency=args.concurrency,
            use_cache=not args.no_cache,
            process_images=not args.no_images,
            image_describer=describer,
            prefer_tavily=args.prefer_tavily,
            cache_dir=args.cache_dir,
        )

    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0 if result.documents or result.search_items else 1

    run_dir, md_path = _save_run(result, args.cache_dir)
    print(format_for_agent(result, max_chars=4000))
    print(f"\n---\n耗时 {result.elapsed_seconds}s；完整结果已保存：{run_dir}")
    if result.sediment_candidates:
        print("知识库沉淀候选：")
        for url in result.sediment_candidates:
            print(" -", url)
    if not result.documents:
        print("（没有合格页面；可换关键词重试，或部署 SearXNG / 配置 TAVILY_API_KEY 提升效果）")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
