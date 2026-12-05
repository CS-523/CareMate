# -*- coding: utf-8 -*-
"""给 ReAct Agent 使用的一组开箱即用工具。

全部基于 Python 标准库实现，不引入额外依赖；联网接口均选用免密钥的公开数据源：

- :func:`web_search` / :func:`read_webpage`：浏览器能力（360 → cn.bing → www.bing 多源
  自动兜底，检测反爬验证页，支持读取网页正文）
- :func:`web_deep_search`：3.2.4 网页深度搜索（SearXNG/DDGS/Tavily + 内置多源容错，
  并发全文抓取并做广告/相关性/质量/去重/安全过滤，延迟加载，需 trafilatura、ddgs）
- :func:`lookup_baike`：百度百科词条权威摘要（免密钥开放接口，人物/电影/植物/概念等实体）
- :func:`get_weather`：城市天气预报（Open-Meteo，自动地理编码，支持中文城市名）
- :func:`plant_care_guide`：花草养护知识（百科概述 + 自动组织"浇水/光照/施肥"关键词搜索）

直接传入 ``ReActAgent(tools=[...])`` 即可，模型靠函数名与 docstring 决定何时调用。
"""

from __future__ import annotations

import html as html_lib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import List, Optional, Tuple

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
_TIMEOUT = 15
_FETCH_LIMIT_BYTES = 512 * 1024   # read_webpage 最多下载 512KB
# 单页正文字符上限：与 react_agent._OBSERVATION_MAX_CHARS（6000）对齐，
# 避免 Observation 二次截断把末尾内容白白丢弃
_TEXT_LIMIT = 6000

# 搜索请求的最小间隔（秒），降低被反爬封禁的概率
_LAST_SEARCH_TS = 0.0
_SEARCH_INTERVAL = 0.8
_THROTTLE_LOCK = threading.Lock()


def _throttle() -> None:
    global _LAST_SEARCH_TS
    # 加锁保证多线程并发联网时节流间隔仍然生效，避免竞态导致限流失效
    with _THROTTLE_LOCK:
        wait = _SEARCH_INTERVAL - (time.monotonic() - _LAST_SEARCH_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_SEARCH_TS = time.monotonic()

# --------------------------------------------------------------------------- #
# HTTP 基础
# --------------------------------------------------------------------------- #


def _http_get(url: str, timeout: float = _TIMEOUT) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL 必须以 http:// 或 https:// 开头")
    # 超时按请求传递，不用 socket.setdefaulttimeout（会污染整个进程的全局默认超时）
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept-Language": "zh-CN,zh;q=0.9"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(_FETCH_LIMIT_BYTES)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}：{url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"网络请求失败：{exc.reason}") from exc


def _decode(raw: bytes, content_type: str = "") -> str:
    encoding = "utf-8"
    m = re.search(r"charset=([\w-]+)", content_type, re.IGNORECASE)
    if m:
        encoding = m.group(1)
    try:
        return raw.decode(encoding, "ignore")
    except LookupError:
        return raw.decode("utf-8", "ignore")


# --------------------------------------------------------------------------- #
# 浏览器：网页搜索
# --------------------------------------------------------------------------- #


def _strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", "", fragment)
    text = html_lib.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


# 各搜索引擎反爬/验证页特征
_BLOCK_MARKERS = ("访问异常", "安全验证", "antispider", "/check/", "captcha", "请输入验证码")


def _bing_search(query: str, max_results: int = 5, host: str = "cn.bing.com") -> List[Tuple[str, str, str]]:
    """Bing 搜索（兜底源），返回 [(标题, 链接, 摘要), ...]"""
    url = (
        f"https://{host}/search?"
        + urllib.parse.urlencode({"q": query, "setlang": "zh-CN", "mkt": "zh-CN"})
    )
    _throttle()
    page_text = _http_get(url).decode("utf-8", "ignore")
    if any(marker in page_text for marker in _BLOCK_MARKERS) and "b_algo" not in page_text:
        raise RuntimeError(f"{host} 返回了反爬验证页")

    results: List[Tuple[str, str, str]] = []
    for block in re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', page_text, re.DOTALL):
        h2 = re.search(r"<h2[^>]*>(.*?)</h2>", block, re.DOTALL)
        link = re.search(r'<a[^>]+href="(https?://[^"]+)"', h2.group(1) if h2 else block)
        if not link:
            continue
        title = _strip_tags(h2.group(1)) if h2 else ""
        snippet = ""
        snip_match = re.search(
            r'<p[^>]*class="[^"]*b_lineclamp[^"]*"[^>]*>(.*?)</p>', block, re.DOTALL
        )
        if not snip_match:
            snip_match = re.search(r"<p[^>]*>(.*?)</p>", block, re.DOTALL)
        if snip_match:
            snippet = _strip_tags(snip_match.group(1))
        if title:
            results.append((title, link.group(1), snippet))
        if len(results) >= max_results:
            break
    return results


def _so360_search(query: str, max_results: int = 5) -> List[Tuple[str, str, str]]:
    """360 搜索（主力源），返回 [(标题, 链接, 摘要), ...]；反爬时抛 RuntimeError。"""
    url = "https://www.so.com/s?" + urllib.parse.urlencode({"q": query})
    _throttle()
    page_text = _http_get(url).decode("utf-8", "ignore")
    if any(marker in page_text for marker in _BLOCK_MARKERS):
        raise RuntimeError("360 搜索返回了反爬验证页")

    results: List[Tuple[str, str, str]] = []
    for block in re.findall(r'<li class="res-list[^"]*"[^>]*>(.*?)</li>', page_text, re.DOTALL):
        h3 = re.search(r"<h3[^>]*>(.*?)</h3>", block, re.DOTALL)
        link = re.search(r'<a[^>]+href="(https?://[^"]+)"', h3.group(1) if h3 else block)
        if not link:
            continue
        title = _strip_tags(h3.group(1)) if h3 else ""
        if not title:  # 首块常为"相关新闻"聚合，无标题，跳过
            continue
        snippet = ""
        snip_match = re.search(
            r'<p[^>]*class="[^"]*res-desc[^"]*"[^>]*>(.*?)</p>', block, re.DOTALL
        )
        if not snip_match:
            snip_match = re.search(r"<p[^>]*>(.*?)</p>", block, re.DOTALL)
        if snip_match:
            snippet = _strip_tags(snip_match.group(1))
        results.append((title, link.group(1), snippet))
        if len(results) >= max_results:
            break
    return results


def _web_search(query: str, max_results: int = 5) -> List[Tuple[str, str, str]]:
    """按 360 → cn.bing → www.bing 依次尝试；反爬/失败/结果过少时自动换源。

    360 首次被反爬时等待 2 秒重试一次（多数为短时频控）。
    """
    try:
        results = _so360_search(query, max_results)
        if len(results) < 2:
            raise RuntimeError("360 结果过少")
        return results
    except RuntimeError:
        time.sleep(2)

    for host in ("cn.bing.com", "www.bing.com"):
        try:
            results = _bing_search(query, max_results, host=host)
            if results:
                return results
        except RuntimeError:
            continue

    # 所有源都失败后，再给 360 一次冷却后的重试机会
    time.sleep(3)
    try:
        return _so360_search(query, max_results)
    except RuntimeError:
        return []


def _unified_search(query: str, max_results: int = 5) -> Tuple[List[Tuple[str, str, str]], str]:
    """统一搜索入口：优先走流水线多源（Tavily/SearXNG/ddgs，带缓存），
    任何异常再退回内置 360/Bing，保证离线环境行为不变。

    返回 ([(标题, 链接, 摘要), ...], 搜索源描述)。
    """
    try:
        from script.web_search_pipeline import make_cache, search_one_query

        items, used, _errors = search_one_query(
            query, max_results=max_results, cache=make_cache()
        )
        if items:
            return (
                [(item.title, item.url, item.snippet or "") for item in items[:max_results]],
                ",".join(used),
            )
    except Exception:  # noqa: BLE001 - 流水线不可用时静默退回内置源
        pass
    return _web_search(query, max_results), "builtin-360/bing"


def web_search(query: str, max_results: int = 5) -> str:
    """联网搜索网页，返回多条结果（标题、链接、摘要）。

    适用于需要最新信息或开放域知识的问题，例如 "最近的新闻"、"某产品的官网"。
    参数 query 为搜索关键词；max_results 为返回条数（1~8，默认 5）。
    拿到链接后如需全文，再调用 read_webpage。
    """
    max_results = max(1, min(int(max_results), 8))

    results, source = _unified_search(query, max_results)
    if not results:
        return (
            f"没有搜索到与 {query!r} 相关的结果（搜索引擎可能暂时限流）。"
            "可换一组关键词重试；如果是查某个具体名词（人物/电影/植物/概念），改用 lookup_baike。"
        )
    lines = [f"关键词：{query}，共 {len(results)} 条结果（搜索源：{source}）："]
    for i, (title, link, snippet) in enumerate(results, 1):
        lines.append(f"\n{i}. {title}\n   链接：{link}")
        if snippet:
            lines.append(f"   摘要：{snippet}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 浏览器：读取网页正文
# --------------------------------------------------------------------------- #


class _TextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "head", "header", "footer", "nav"}
    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: List[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs):
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str):
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str):
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        merged = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in merged.splitlines()]
        return "\n".join(line for line in lines if line)


_JS_REDIRECT_RE = re.compile(
    r"window\.location(?:\.replace)?\s*\(\s*[\"']([^\"']+)[\"']", re.IGNORECASE
)
_META_REFRESH_RE = re.compile(
    r'<meta[^>]+http-equiv=["\']?refresh["\']?[^>]*content=["\'][^"\']*?url=([^"\'>\s]+)',
    re.IGNORECASE,
)


def _find_html_redirect(page: str, base_url: str) -> str:
    """识别 JS location / meta refresh 跳转页，返回绝对 URL；没有则返回空串。"""
    for pattern in (_JS_REDIRECT_RE, _META_REFRESH_RE):
        m = pattern.search(page[:4000])
        if m:
            target = m.group(1).strip().rstrip("'\"")
            target = urllib.parse.urljoin(base_url, target)
            if target != base_url:
                return target
    return ""


_MEDIA_IMG_RE = re.compile(
    r"<img\b[^>]*>", re.IGNORECASE
)
_MEDIA_VID_RE = re.compile(
    r"<(?:video|source|iframe)\b[^>]*>", re.IGNORECASE
)
_ATTR_RE = re.compile(
    r"""([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"""
)
_NOISE_IMG_RE = re.compile(
    r"(logo|icon|avatar|emoji|spacer|pixel|tracking|badge|banner|button|loading|\.svg(?:\?|$))",
    re.IGNORECASE,
)


def _parse_attrs(tag_html: str) -> dict:
    attrs = {}
    for m in _ATTR_RE.finditer(tag_html):
        key = m.group(1).lower()
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else m.group(4))
        attrs[key] = html_lib.unescape(val or "").strip()
    return attrs


def _extract_media_notes(page: str, base_url: str, max_imgs: int = 5, max_vids: int = 3) -> str:
    """从网页 HTML 中抽取有效配图（URL + alt 图注）与嵌入视频链接。"""
    imgs: List[str] = []
    seen_imgs = set()
    for m in _MEDIA_IMG_RE.finditer(page):
        attrs = _parse_attrs(m.group(0))
        src = attrs.get("data-src") or attrs.get("data-original") or attrs.get("src") or ""
        if not src or src.startswith("data:"):
            continue
        abs_url = urllib.parse.urljoin(base_url, src)
        if not abs_url.startswith(("http://", "https://")) or _NOISE_IMG_RE.search(abs_url):
            continue
        if abs_url in seen_imgs:
            continue
        seen_imgs.add(abs_url)
        alt = re.sub(r"\s+", " ", attrs.get("alt") or attrs.get("title") or "").strip()[:60]
        imgs.append(f"- {alt + '：' if alt else ''}{abs_url}")
        if len(imgs) >= max_imgs:
            break

    vids: List[str] = []
    seen_vids = set()
    for m in _MEDIA_VID_RE.finditer(page):
        attrs = _parse_attrs(m.group(0))
        src = attrs.get("src") or attrs.get("data-src") or ""
        if not src or src.startswith("data:"):
            continue
        abs_url = urllib.parse.urljoin(base_url, src)
        if not abs_url.startswith(("http://", "https://")):
            continue
        is_video_src = any(
            k in abs_url.lower()
            for k in (".mp4", ".m3u8", ".webm", "bilibili.com", "youku.com", "qq.com", "youtube.com", "video")
        )
        if not is_video_src or abs_url in seen_vids:
            continue
        seen_vids.add(abs_url)
        title = re.sub(r"\s+", " ", attrs.get("title") or "").strip()[:60]
        vids.append(f"- {title + '：' if title else ''}{abs_url}")
        if len(vids) >= max_vids:
            break

    parts: List[str] = []
    if imgs:
        parts.append("[网页配图]\n" + "\n".join(imgs))
    if vids:
        parts.append("[网页视频]\n" + "\n".join(vids))
    return "\n\n".join(parts)


def _fetch_text(url: str, _hops: int = 0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept-Language": "zh-CN,zh;q=0.9"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read(_FETCH_LIMIT_BYTES)
            final_url = resp.geturl()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}：{url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"网络请求失败：{exc.reason}") from exc

    page = _decode(raw, content_type)
    text = ""
    try:
        import trafilatura

        extracted = trafilatura.extract(page, url=final_url, include_comments=False)
        if extracted and len(extracted.strip()) >= 50:
            text = extracted.strip()
    except Exception:
        pass
    if not text:
        extractor = _TextExtractor()
        extractor.feed(page)
        text = extractor.text()

    # 正文为空时，可能是搜索引擎的 JS/meta 跳转页，最多跟随 2 跳，防止连环跳转
    if len(text.strip()) < 50 and _hops < 2:
        target = _find_html_redirect(page, final_url)
        if target:
            return _fetch_text(target, _hops + 1)
    media_notes = _extract_media_notes(page, final_url)
    if media_notes:
        if text:
            # 为媒体摘要预留空间，避免纯文本超长把图片/视频信息顶掉
            max_body = max(600, _TEXT_LIMIT - len(media_notes) - 40)
            if len(text) > max_body:
                text = text[:max_body] + "\n...（正文已精简）"
            text = f"{text}\n\n{media_notes}"
        else:
            text = media_notes
    return text


def read_webpage(url: str) -> str:
    """读取指定网址的网页正文（自动去除 HTML 标签与脚本），纯文本返回。

    参数 url 为完整网址（http/https）。适合在 web_search 拿到链接后阅读全文；
    搜索引擎的 JS/meta 中转跳转可自动跟随一跳。
    正文较长时只返回前 2000 字符（与 Observation 上限对齐）。
    """
    text = _fetch_text(url)
    if not text and "baike.baidu.com/item/" in url:
        try:
            seg = urllib.parse.urlparse(url).path.split("/item/", 1)[1].split("/", 1)[0]
            kw = urllib.parse.unquote(seg).strip()
            if kw:
                return lookup_baike(kw)
        except Exception:
            pass
    if len(text) > _TEXT_LIMIT:
        # 为截断提示预留空间，保证最终输出不超过 _TEXT_LIMIT，
        # 避免 react_agent 的 Observation 截断把提示语一并切掉
        note = f"\n...（网页正文已截断，共 {len(text)} 字符）"
        text = text[: _TEXT_LIMIT - len(note)] + note
    return text or "已读取页面，但未提取到有效正文（可能是登录墙或纯脚本页面）。"


# --------------------------------------------------------------------------- #
# 天气预报（Open-Meteo，免密钥）
# --------------------------------------------------------------------------- #

# WMO 天气代码 -> 中文描述（Open-Meteo 官方代码表）
_WMO = {
    0: "晴", 1: "大致晴朗", 2: "局部多云", 3: "阴",
    45: "雾", 48: "冻雾",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    56: "冻毛毛雨", 57: "强冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "强阵雪",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}


def get_weather(city: str, days: int = 3) -> str:
    """查询城市当前天气与未来几天的预报。

    参数 city 为城市名称（中文或英文均可，如 "北京"、"上海"）；
    days 为总共返回的天数（1~7，默认 3）：days=1 只返回当前实况；
    只要问到"明天/后天/未来/周末/要不要带伞"，days 必须 >= 2，
    例如问明天传 2、问后三天传 4。
    返回气温、湿度、风力、降水概率等。
    """
    days = max(1, min(int(days), 7))

    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": city, "count": 1, "language": "zh", "format": "json"})
    )
    geo_raw = _http_get(geo_url, timeout=10)
    geo = json.loads(geo_raw.decode("utf-8", "ignore"))
    places = geo.get("results") or []
    if not places:
        return f"没有找到城市 {city!r}，请换一个更常见的城市名（如 北京 / 上海 / 广州）。"
    place = places[0]
    lat, lon = place["latitude"], place["longitude"]
    full_name = place.get("name", city)
    if place.get("admin1") and place["admin1"] != full_name:
        full_name += f"（{place['admin1']}）"
    if place.get("country"):
        full_name += f"，{place['country']}"

    forecast_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "Asia/Shanghai",
                "forecast_days": days,
            }
        )
    )
    data = json.loads(_http_get(forecast_url).decode("utf-8", "ignore"))
    cur = data["current"]
    daily = data["daily"]

    lines = [
        f"【{full_name}】天气（来源 Open-Meteo，当地时间 {cur['time'].replace('T', ' ')}）",
        f"当前：{_WMO.get(cur['weather_code'], '未知')}，"
        f"气温 {cur['temperature_2m']}℃，相对湿度 {cur['relative_humidity_2m']}%，"
        f"风速 {cur['wind_speed_10m']} km/h。",
    ]
    if days > 1:
        lines.append(f"未来 {days - 1} 天预报：")
        for i in range(1, days):
            lines.append(
                f"- {daily['time'][i]}：{_WMO.get(daily['weather_code'][i], '未知')}，"
                f"{daily['temperature_2m_min'][i]}~{daily['temperature_2m_max'][i]}℃，"
                f"最大降水概率 {daily['precipitation_probability_max'][i]}%"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 百度百科词条（免密钥开放接口，结构化、比搜索引擎稳定）
# --------------------------------------------------------------------------- #


def lookup_baike(keyword: str) -> str:
    """查询百度百科词条的权威摘要，适合问"某个人物/电影/植物/地名/概念是什么、介绍一下"。

    参数 keyword 为词条名，如 "一眉道人"、"林正英"、"绿萝"、"量子纠缠"。
    返回词条概述（没有该词条时会明确提示，可改用 web_search）。
    """
    url = (
        "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi?scope=103&format=json"
        "&appid=379020&bk_key=%s&bk_length=2000" % urllib.parse.quote(keyword)
    )
    data = json.loads(_http_get(url, timeout=10).decode("utf-8", "ignore"))
    if not data.get("id") or not data.get("title"):
        return f"百度百科没有收录 {keyword!r} 词条，可换用 web_search 搜索或换个更通用的名称。"

    title = data["title"]
    desc = data.get("desc") or ""
    abstract = _strip_tags(data.get("abstract", ""))
    link = "https://baike.baidu.com/item/" + urllib.parse.quote(title)
    lines = [f"【{title}】" + (f"（{desc}）" if desc else "")]
    card_items = []
    for c in data.get("card") or []:
        cname = _strip_tags(str(c.get("name") or "")).strip()
        cval = "、".join(_strip_tags(str(v)) for v in (c.get("value") or []) if v)
        if cname and cval:
            card_items.append(f"{cname}: {cval}")
    if card_items:
        lines.append("基本信息：" + " | ".join(card_items[:12]))
    if abstract:
        lines.append(abstract)
    if data.get("image"):
        lines.append(f"百科配图：{data['image']}")
    lines.append(f"来源：{link}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 花草养护知识
# --------------------------------------------------------------------------- #


def _baike_card(keyword: str) -> Optional[dict]:
    """查百科词条；命中返回 dict，未收录返回 None。"""
    url = (
        "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi?scope=103&format=json"
        "&appid=379020&bk_key=%s&bk_length=1000" % urllib.parse.quote(keyword)
    )
    data = json.loads(_http_get(url, timeout=10).decode("utf-8", "ignore"))
    if data.get("id") and data.get("title"):
        return data
    return None


def plant_care_guide(plant: str) -> str:
    """检索某种花草/绿植的养护方法（浇水、光照、温度、施肥、繁殖等）。

    参数 plant 为植物名称，如 "绿萝"、"月季"、"多肉"、"发财树"。
    返回百科基础资料与网上的养护经验摘要、来源链接；
    若需要某篇文章全文，可再用 read_webpage 读取链接。
    """
    lines = [f"【{plant}】养护知识："]

    # 1) 百科基础资料（形态/习性等权威概述，接口稳定不受搜索反爬影响）
    try:
        card = _baike_card(plant)
    except RuntimeError:
        card = None
    if card:
        abstract = _strip_tags(card.get("abstract", ""))
        if abstract:
            lines.append(f"\n百科概述（{card['title']}）：{abstract}")

    # 2) 联网检索养护经验（与 web_search 共用统一多源检索与缓存）
    query = f"{plant} 的养护方法 浇水 光照 施肥 注意事项"
    results, _source = _unified_search(query, max_results=5)
    if results:
        lines.append("\n网上养护经验：")
        for i, (title, link, snippet) in enumerate(results, 1):
            lines.append(f"\n{i}. {title}\n   链接：{link}")
            if snippet:
                lines.append(f"   要点：{snippet}")
        lines.append("\n如需某篇资料的完整内容，可把链接交给 read_webpage 读取。")
    elif not card:
        return f"没有检索到 {plant!r} 的养护资料，请确认植物名称（如 绿萝、月季、吊兰）。"
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 3.2.4 网页深度搜索（全文抓取 + 过滤流水线，延迟加载，不破坏本模块零依赖）
# --------------------------------------------------------------------------- #


def _web_image_describer(image_path: str) -> str:
    """为网页抓取的正文配图生成 VLM 描述；VLM 不可用时静默降级返回空串。"""
    try:
        from src.orchestrator.vision import vlm_describe_image

        return (vlm_describe_image(image_path) or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def web_deep_search(query: str, max_pages: int = 3) -> str:
    """联网深度搜索并抓取网页全文：自动完成搜索→初筛→并发抓取→清洗过滤→分块打分。

    参数 query 为搜索问题；max_pages 为最多处理的页面数（1~5，默认 3）。
    与 web_search 的区别：web_search 只给标题、链接和摘要；本工具返回抓取并
    清洗过滤后的正文要点，每条都标注来源链接与发布时间，适合知识库内容不足、
    需要最新网络资料或多源交叉验证时使用。
    需要先安装依赖（swift 环境）：pip install trafilatura ddgs。
    """
    import sys as _sys
    from pathlib import Path as _Path

    repo_root = _Path(__file__).resolve().parent.parent
    if str(repo_root) not in _sys.path:
        _sys.path.insert(0, str(repo_root))
    try:
        from script.web_search_pipeline import format_for_agent, run_pipeline
        # 依赖（trafilatura/ddgs）可能在 run_pipeline 执行内部才被导入，
        # 执行期缺包也要给模型友好提示，而不是暴露原始异常让它误判为可自行安装
        result = run_pipeline(
            query,
            max_pages=max(1, min(int(max_pages), 5)),
            process_images=False,
            image_describer=_web_image_describer,
        )
    except ImportError as exc:
        return (
            "网页深度搜索依赖未安装，请在 swift 环境执行：\n"
            "  pip install trafilatura ddgs\n"
            f"（导入失败：{exc}）。你无法自行安装任何软件；请直接改用 web_search "
            "获取链接与摘要，或基于已有资料用 Final Answer 回答。"
        )
    return format_for_agent(result)


ALL_TOOLS = [web_search, read_webpage, web_deep_search, lookup_baike, get_weather, plant_care_guide]
