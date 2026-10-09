#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.2.1 书籍（PDF / EPUB）处理流水线。

对应方案文档《多模态 RAG-Agent 智能养护助手方案.md》3.2.1 节：

    PDF/EPUB → 文本块 + 图片提取 → 图文关联（图片附近文字作为描述上下文）
            → 结构化分块（按章节/小节保留层级，单块 ≤ 512 token）

处理对象：data/fish、data/flower 下的全部 .pdf / .epub 书籍。
输出位置：data/processed/<书名>/
    ├── full.md          结构化 Markdown（标题层级 + 正文 + 图片引用）
    ├── chunks.jsonl     分块结果（每行一个 chunk，含章节路径/图片/页码）
    ├── meta.json        本书统计信息（页数、字符数、图片数、是否扫描版…）
    └── images/          提取出的全部图片（图注/关联正文随 chunk 保存）

扫描版 PDF：自动检测（正文文字极少）。提供 MinerU Token（环境变量
MINERU_API_TOKEN，或仓库根目录 .mineru_token 文件，已加入 .gitignore）后
自动走方案 3.2.1.1 的 MinerU 云端精准解析 API（vlm + is_ocr）；超过 200 页
的书自动拆成 ≤200 页分片同批提交、解析后按顺序合并页码。无 Token 时只在
报告中标记，提示后续补 OCR，不产生低质量文本。

用法：
    /remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py
    # 仅处理某几本：
    /remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py --books 怎样养鱼
    # 强制重跑（默认跳过已有 meta.json 的书）：
    /remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

import requests

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT_DIR = DEFAULT_DATA_DIR / "processed"

MAX_TOKENS = 512          # 方案要求：单块不超过 512 token
MIN_IMAGE_BYTES = 2 * 1024   # 小于 2KB 的多半是 logo/分隔符，丢弃
MIN_IMAGE_SIDE_PT = 50       # PDF 中宽或高小于 50pt 的图片丢弃
MIN_IMAGE_SIDE_PX = 60       # EPUB/MinerU 图片短边小于 60px 丢弃
MAX_IMAGE_RATIO = 10         # 长宽比超过 10 的横幅/竖条丢弃
SCANNED_SAMPLE_PAGES = 20
SCANNED_CHAR_THRESHOLD = 80  # 采样页平均少于 80 个非空字符 => 疑似扫描版

# 标题正则
RE_CHAPTER = re.compile(r"^第[0-9零一二三四五六七八九十百千]+[章篇部]")
RE_SECTION = re.compile(r"^(第[0-9零一二三四五六七八九十百千]+节|[0-9一二三四五六七八九十]+[、.．])")
RE_SUBSECTION = re.compile(r"^\d+(?:\.\d+){1,3}(?=[\s、.．\u4e00-\u9fa5])")
RE_END_PUNCT = re.compile(r"[。！？；：，、,.!?;:]$")
RE_PURE_DIGIT = re.compile(r"^[\d\s.\-—_第页/]+$")
RE_MD_IMAGE = re.compile(r"^!\[(.*?)\]\((.*?)\)\s*$")

DOMAIN_MAP = {"fish": "养鱼", "flower": "养花"}

# token 估算：优先 tiktoken（swift 环境已装），否则中文按 1 字 ≈ 1 token 粗估
try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except Exception:  # noqa: BLE001
    def count_tokens(text: str) -> int:
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cjk
        return cjk + max(1, other // 4)


# --------------------------------------------------------------------------- #
# 统一中间表示：无论 PDF / EPUB / MinerU，先转成有序 item 流，再统一分块
# --------------------------------------------------------------------------- #

@dataclass
class Item:
    kind: str                         # "heading" | "text" | "image"
    page: Optional[int] = None        # 1-based 页码（PDF），EPUB 为 None
    # heading
    level: int = 0
    title: str = ""
    # text
    text: str = ""
    # image
    image_name: str = ""              # 最终写入 out/images 的文件名
    caption: str = ""                 # 图注（最近的短文本）
    context: str = ""                 # 关联正文（图片附近文字）


@dataclass
class BookResult:
    source: Path
    domain: str                       # fish / flower
    title: str
    out_dir: Path
    items: List[Item] = field(default_factory=list)
    pages: Optional[int] = None
    chars: int = 0
    scanned: bool = False
    parse_backend: str = ""           # pymupdf / epub / mineru
    skipped_images: int = 0           # 尺寸/字节数不达标的小图
    duplicate_images: int = 0         # 内容哈希重复的装饰图
    seen_hashes: Dict[str, str] = field(default_factory=dict)
    image_seq: int = 0                # 全书图片全局序号（跨分片必须唯一）
    notes: List[str] = field(default_factory=list)

    def alloc_image_seq(self) -> int:
        self.image_seq += 1
        return self.image_seq

    def register_image(self, blob: bytes, name: str, img_dir: Path,
                       min_side_px: int = MIN_IMAGE_SIDE_PX) -> Optional[str]:
        """图片统一入库：字节数/像素尺寸过滤 + md5 去重。

        返回最终文件名；被过滤或重复时返回 None（重复图不挂到分块上）。
        """
        if len(blob) < MIN_IMAGE_BYTES:
            self.skipped_images += 1
            return None
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(blob))
            w, h = im.size
            if min(w, h) < min_side_px or max(w, h) / max(min(w, h), 1) > MAX_IMAGE_RATIO:
                self.skipped_images += 1
                return None
        except Exception:  # noqa: BLE001  解码不了（如 JPX）不拦，交给下游
            pass
        digest = hashlib.md5(blob).hexdigest()
        if digest in self.seen_hashes:
            self.duplicate_images += 1
            return None
        self.seen_hashes[digest] = name
        (img_dir / name).write_bytes(blob)
        return name


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #

def sanitize_filename(name: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|\s]+", "_", name.strip()).strip("_")
    if not name:
        return "untitled"
    # 文件系统单文件名上限 255 字节，中文 UTF-8 占 3 字节，截到 70 个字符留余量
    if len(name) > 70:
        name = name[:70]
    return name


def split_sentences(text: str) -> List[str]:
    """按中英文句读切句，切分点保留在句子末尾。"""
    parts = re.split(r"(?<=[。！？!?；;])", text)
    return [p.strip() for p in parts if p.strip()]


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".pdf", ".epub"}


def find_books(data_dir: Path) -> List[Tuple[Path, str]]:
    books: List[Tuple[Path, str]] = []
    for domain in ("fish", "flower"):
        d = data_dir / domain
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in {".pdf", ".epub"}:
                books.append((p, domain))
    return books


# --------------------------------------------------------------------------- #
# PDF 解析（PyMuPDF，原生 PDF 走这条；扫描版转 MinerU）
# --------------------------------------------------------------------------- #

def _line_text(line: Dict[str, Any]) -> str:
    return "".join(span["text"] for span in line.get("spans", [])).strip()


def _line_size(line: Dict[str, Any]) -> float:
    sizes = [round(float(s["size"]), 1) for s in line.get("spans", []) if s.get("text", "").strip()]
    return max(sizes) if sizes else 0.0


def _line_bold(line: Dict[str, Any]) -> bool:
    for s in line.get("spans", []):
        font = s.get("font", "").lower()
        if (int(s.get("flags", 0)) & 16) or any(k in font for k in ("bold", "black", "heiti", "songti-bold")):
            return True
    return False


def _looks_like_heading(text: str, size: float, body_size: float, bold: bool) -> Tuple[bool, int]:
    """返回 (是否标题, 推测层级)。命中 TOC 时会用 TOC 的精确层级覆盖。"""
    if not text or len(text) > 40 or RE_END_PUNCT.search(text) or RE_PURE_DIGIT.match(text):
        return False, 0
    if RE_CHAPTER.match(text):
        return True, 1
    if RE_SECTION.match(text):
        return True, 2
    if RE_SUBSECTION.match(text):
        return True, 3
    big = size >= body_size + 1.2
    if (big and len(text) <= 30) or (bold and size >= body_size and len(text) <= 20):
        return True, 2 if big and size >= body_size + 3 else 3
    return False, 0


def _norm_title(t: str) -> str:
    return re.sub(r"\s+", "", t)


def _rect_distance(a: Tuple[float, float, float, float],
                   b: Tuple[float, float, float, float]) -> float:
    """两个矩形的最小间距（相交/包含时为 0）。"""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    dx = max(0.0, max(bx0, ax0) - min(bx1, ax1))
    dy = max(0.0, max(by0, ay0) - min(by1, ay1))
    return (dx * dx + dy * dy) ** 0.5


def detect_scanned(doc) -> bool:
    n = doc.page_count
    if n == 0:
        return False
    step = max(1, n // SCANNED_SAMPLE_PAGES)
    pages = list(range(0, n, step))[:SCANNED_SAMPLE_PAGES]
    low = 0
    for i in pages:
        text = re.sub(r"\s", "", doc.load_page(i).get_text("text"))
        if len(text) < SCANNED_CHAR_THRESHOLD:
            low += 1
    return low / len(pages) >= 0.6


def extract_pdf_local(path: Path, result: BookResult, img_dir: Path) -> None:
    import fitz  # PyMuPDF

    doc = fitz.open(path)
    result.pages = doc.page_count
    result.parse_backend = "pymupdf"

    if detect_scanned(doc):
        result.scanned = True
        doc.close()
        return

    # TOC：[[level, title, page], ...]
    toc = doc.get_toc(simple=True)
    toc_by_page: Dict[int, List[Tuple[int, str]]] = {}
    for level, title, page in toc:
        toc_by_page.setdefault(page, []).append((level, title.strip()))

    # 统计正文字号（取众数）+ 收集页眉页脚候选
    size_counter: Counter = Counter()
    edge_texts: Counter = Counter()
    sample_step = max(1, doc.page_count // 30)
    for pno in range(0, doc.page_count, sample_step):
        page = doc.load_page(pno)
        ph = page.rect.height
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                t = _line_text(line)
                if not t:
                    continue
                size_counter[_line_size(line)] += 1
                x0, y0, x1, y1 = line["bbox"]
                if len(t) <= 24 and (y0 < ph * 0.06 or y1 > ph * 0.94):
                    edge_texts[re.sub(r"\s+", "", t)] += 1
    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.5
    repeat_threshold = max(5, int(doc.page_count * 0.25))
    drop_texts = {t for t, c in edge_texts.items() if c >= repeat_threshold}

    saved_xrefs: Dict[int, str] = {}   # xref -> 图片文件名（去重装饰图）
    image_seq = 0

    def join_lines(texts: List[str]) -> str:
        """同一段落内的换行拼接：中文之间直接相连，含英文/数字时补空格。"""
        out = texts[0]
        for nxt in texts[1:]:
            if out and out[-1].isascii() and out[-1].isalnum() and \
                    nxt and nxt[0].isascii() and nxt[0].isalnum():
                out += " "
            out += nxt
        return out

    for pno in range(doc.page_count):
        page = doc.load_page(pno)
        data = page.get_text("dict")

        # 文本行（供图文关联使用）：(bbox, text)
        all_lines: List[Tuple[Tuple[float, float, float, float], str]] = []
        # 段落块（PyMuPDF block 即一个自然段落）：(bbox, [(text,size,bold), ...])
        blocks_in: List[Tuple[Tuple[float, float, float, float],
                              List[Tuple[str, float, bool]]]] = []
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            kept_lines: List[Tuple[str, float, bool]] = []
            for line in block.get("lines", []):
                t = _line_text(line)
                if not t:
                    continue
                compact = re.sub(r"\s+", "", t)
                if RE_PURE_DIGIT.match(compact) or compact in drop_texts:
                    continue
                kept_lines.append((t, _line_size(line), _line_bold(line)))
                all_lines.append((tuple(line["bbox"]), t))
            if kept_lines:
                blocks_in.append((tuple(block["bbox"]), kept_lines))

        # 本页图片（带 bbox）
        page_images: List[Tuple[Tuple[float, float, float, float], int]] = []
        for info in page.get_image_info(xrefs=True):
            xref = int(info.get("xref", 0))
            bbox = tuple(info.get("bbox", (0, 0, 0, 0)))
            if xref <= 0:
                continue
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if w < MIN_IMAGE_SIDE_PT or h < MIN_IMAGE_SIDE_PT:
                result.skipped_images += 1
                continue
            if w >= page.rect.width * 0.95 and h >= page.rect.height * 0.95:
                result.skipped_images += 1  # 整页底图
                continue
            page_images.append((bbox, xref))

        # 段落块 + 图片按阅读顺序混排（按 12pt 横向带、再按 x）
        elements: List[Tuple[float, float, str, Any]] = []
        for bbox, kept in blocks_in:
            elements.append((bbox[1], bbox[0], "block", (bbox, kept)))
        for bbox, xref in page_images:
            elements.append((bbox[1], bbox[0], "image", (bbox, xref)))
        elements.sort(key=lambda e: (round(e[0] / 12), e[1]))

        # TOC 标题在本页的匹配状态
        pending = list(toc_by_page.get(pno + 1, []))
        matched: set = set()

        def image_context(bbox):
            """图文关联：优先图片正下方的短文本（图注），外加最近的正文。"""
            caption, context = "", ""
            best_cap_d, best_ctx_d = 1e9, 1e9
            for lb, lt in all_lines:
                d = _rect_distance(bbox, lb)
                vertical_below = lb[1] >= bbox[3] - 2 and not (lb[2] < bbox[0] or lb[0] > bbox[2])
                if vertical_below and d < best_cap_d and len(lt) <= 60:
                    best_cap_d, caption = d, lt
                if d < best_ctx_d:
                    best_ctx_d, context = d, lt
            if best_cap_d > 40:
                caption = ""
            if best_ctx_d > 120:
                context = caption
            elif caption and context == caption:
                # 再找一个不同的正文块
                for lb, lt in all_lines:
                    if lt != caption and _rect_distance(bbox, lb) < 120:
                        context = lt
                        break
            return caption, context

        def save_image(xref: int) -> Optional[str]:
            nonlocal image_seq
            if xref in saved_xrefs:
                return saved_xrefs[xref]
            try:
                meta = doc.extract_image(xref)
            except Exception:  # noqa: BLE001
                result.skipped_images += 1
                return None
            blob = meta.get("image", b"")
            image_seq += 1
            ext = meta.get("ext", "png").split(".")[-1]
            name = f"{sanitize_filename(result.title)}_p{pno + 1:04d}_{image_seq:03d}.{ext}"
            # register_image 内部完成字节数/尺寸/重复图过滤
            registered = result.register_image(blob, name, img_dir)
            if registered is None:
                saved_xrefs[xref] = None  # 缓存失败结果，避免重复解码
                return None
            saved_xrefs[xref] = registered
            return registered

        for _y, _x, kind, payload in elements:
            if kind == "block":
                bbox, kept = payload
                first_text, first_size, first_bold = kept[0]
                para_text = join_lines([t for t, _s, _b in kept])
                # 标题判断：整块只有一行，或每行都像标题且总长度短
                if len(kept) == 1:
                    ok, lvl = _looks_like_heading(first_text, first_size,
                                                  body_size, first_bold)
                elif len(para_text) <= 40 and all(
                        _looks_like_heading(t, s, body_size, b)[0]
                        for t, s, b in kept):
                    ok = True
                    lvl = _looks_like_heading(first_text, first_size,
                                              body_size, first_bold)[1]
                else:
                    ok, lvl = False, 0
                # 与 TOC 对齐：标题文字包含/被包含于 TOC 标题时用 TOC 层级
                level, heading_text, is_heading = lvl, first_text, ok
                for idx, (toc_level, toc_title) in enumerate(pending):
                    if idx in matched:
                        continue
                    nt, nc = _norm_title(toc_title), _norm_title(first_text)
                    if nt and (nt in nc or nc in nt) and min(len(nt), len(nc)) >= 3:
                        level, heading_text, is_heading = toc_level, toc_title, True
                        matched.add(idx)
                        break
                if is_heading:
                    result.items.append(Item(kind="heading", page=pno + 1,
                                             level=level, title=heading_text.strip()))
                else:
                    result.items.append(Item(kind="text", page=pno + 1, text=para_text))
                    result.chars += len(para_text)
            else:
                bbox, xref = payload
                name = save_image(xref)
                if name is None:
                    continue
                caption, context = image_context(bbox)
                result.items.append(Item(kind="image", page=pno + 1,
                                         image_name=name, caption=caption, context=context))

        # 本页未匹配到的 TOC 条目按顺序补到页尾（保证章节路径不丢）
        for idx, (toc_level, toc_title) in enumerate(pending):
            if idx not in matched:
                result.items.append(Item(kind="heading", page=pno + 1,
                                         level=toc_level, title=toc_title))

    doc.close()


# --------------------------------------------------------------------------- #
# MinerU 云端精准解析 API（方案 3.2.1.1，扫描版专用）
# --------------------------------------------------------------------------- #

MINERU_BASE = "https://mineru.net/api/v4"


def _http_request(method: str, url: str, *, max_retries: int = 5, **kwargs):
    """带指数退避的 HTTP 请求：容忍 DNS 抖动/连接超时/5xx/429。"""
    timeout = kwargs.pop("timeout", 60)
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.request(method, url, timeout=timeout, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            last_exc = exc
            wait = min(10 * (2 ** attempt), 120)
            print(f"    [网络重试 {attempt + 1}/{max_retries}] {exc.__class__.__name__}，"
                  f"{wait}s 后重试 …")
            time.sleep(wait)
    raise RuntimeError(f"请求 {url} 连续 {max_retries} 次失败: {last_exc}")


MINERU_MAX_PAGES = 200   # 精准解析 API 单文件硬上限 200 页


def split_pdf_for_mineru(path: Path, parts_dir: Path,
                         max_pages: int = MINERU_MAX_PAGES
                         ) -> List[Tuple[Path, int]]:
    """把超过 200 页的 PDF 切成多个分片，返回 [(分片路径, 起始页0-based), ...]。"""
    import fitz

    parts_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(path)
    total = doc.page_count
    parts: List[Tuple[Path, int]] = []
    stem = sanitize_filename(path.stem)
    start = 0
    idx = 0
    while start < total:
        idx += 1
        end = min(start + max_pages, total)
        part_path = parts_dir / f"{stem}_part{idx}.pdf"
        if not part_path.exists():
            sub = fitz.open()
            sub.insert_pdf(doc, from_page=start, to_page=end - 1)
            sub.save(part_path, deflate=True, garbage=3)
            sub.close()
        parts.append((part_path, start))
        start = end
    doc.close()
    return parts


def mineru_parse_pdf(path: Path, result: BookResult, raw_dir: Path, token: str) -> None:
    def headers():
        return {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

    data_id = f"book_{result.domain}_{sanitize_filename(path.stem)[:40]}"

    # 超过 200 页：本地拆成多个分片，同批次提交，解析后按顺序合并（页码加偏移）
    import fitz
    page_total = fitz.open(path).page_count
    cleanup_parts = False
    if page_total <= MINERU_MAX_PAGES:
        parts: List[Tuple[Path, int]] = [(path, 0)]
    else:
        print(f"    共 {page_total} 页，超过单文件 {MINERU_MAX_PAGES} 页上限，本地拆书中 …")
        parts = split_pdf_for_mineru(path, result.out_dir / "parts")
        cleanup_parts = True

    files_meta = [{"name": p.name, "data_id": f"{data_id}_part{i + 1}"}
                  for i, (p, _off) in enumerate(parts)]
    resp = _http_request(
        "POST",
        f"{MINERU_BASE}/file-urls/batch",
        headers=headers(),
        json={
            "files": files_meta,
            "model_version": "vlm",      # 图鉴/图文混排必须 vlm
            "is_ocr": True,              # 扫描版必须开 OCR
            "language": "ch",
            "enable_table": True,
            "enable_formula": False,
        },
        timeout=60,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") not in (0, None):
        raise RuntimeError(f"MinerU 申请上传链接失败: {payload}")
    batch_id = payload["data"]["batch_id"]
    upload_urls = payload["data"]["file_urls"]

    for i, ((part_path, _off), upload_url) in enumerate(zip(parts, upload_urls)):
        size_mb = part_path.stat().st_size // 1024 // 1024
        print(f"    上传分片 {i + 1}/{len(parts)} {part_path.name} ({size_mb}MB) …")
        with open(part_path, "rb") as f:
            _http_request("PUT", upload_url, data=f, timeout=600)

    print(f"    等待解析 batch_id={batch_id}（{len(parts)} 个分片）…")
    done_map: Dict[str, Dict[str, Any]] = {}
    while True:
        try:
            r = _http_request("GET",
                              f"{MINERU_BASE}/extract-results/batch/{batch_id}",
                              headers=headers(), timeout=60,
                              max_retries=3).json()
        except RuntimeError:
            time.sleep(15)
            continue
        items = r.get("data", {}).get("extract_result", [])
        for it in items:
            state = it.get("state")
            if state == "failed":
                raise RuntimeError(f"MinerU 解析失败: {it.get('file_name')} "
                                   f"{it.get('err_msg')}")
            if state == "done":
                done_map[it["data_id"]] = it
        if len(done_map) == len(parts):
            break
        time.sleep(10)

    raw_dir.mkdir(parents=True, exist_ok=True)
    img_dir = result.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    for i, (meta, (_part_path, offset)) in enumerate(zip(files_meta, parts)):
        part_dir = raw_dir / f"part{i + 1}"
        part_dir.mkdir(parents=True, exist_ok=True)
        it = done_map[meta["data_id"]]
        zip_url = it["full_zip_url"]
        zip_path = part_dir / f"{meta['data_id']}.zip"
        with _http_request("GET", zip_url, timeout=600, stream=True) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                shutil.copyfileobj(r.raw, f)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(part_dir)
        zip_path.unlink(missing_ok=True)

        content_json = next(iter(part_dir.rglob("*_content_list.json")), None)
        if content_json is not None:
            _ingest_mineru_content_list(content_json, result, img_dir,
                                       page_offset=offset)
        else:
            full_md = next(iter(part_dir.rglob("full.md")), None)
            if full_md is None:
                raise RuntimeError(f"{meta['name']} 压缩包中未找到 full.md/content_list.json")
            _ingest_mineru_markdown(full_md, result, img_dir, page_offset=offset)
        print(f"    分片 {i + 1}/{len(parts)} 已合并（页 {offset + 1}–"
              f"{offset + _mineru_part_pages(part_dir)}）")

    if cleanup_parts:
        shutil.rmtree(result.out_dir / "parts", ignore_errors=True)
    result.parse_backend = "mineru-vlm"


def _mineru_part_pages(part_dir: Path) -> int:
    cj = next(iter(part_dir.rglob("*_content_list.json")), None)
    if cj is None:
        return 0
    records = json.loads(cj.read_text(encoding="utf-8"))
    pages = [r.get("page_idx") for r in records if isinstance(r.get("page_idx"), int)]
    return (max(pages) + 1) if pages else 0


def _mineru_copy_image(src: Path, img_dir: Path, result: BookResult, seq: int) -> Optional[str]:
    ext = src.suffix.lower() or ".jpg"
    name = f"{sanitize_filename(result.title)}_m{seq:03d}{ext}"
    return result.register_image(src.read_bytes(), name, img_dir)

def _mineru_neighbor_text(records: List[Dict[str, Any]], i: int,
                          direction: int, page, page_offset: int = 0) -> str:
    """按阅读顺序找图片前/后相邻的短文本（同页优先），用作图注/关联正文。"""
    best = ""
    for step in (1, 2, 3):
        j = i + direction * step
        if not (0 <= j < len(records)):
            break
        rec = records[j]
        if rec.get("type") != "text":
            continue
        t = (rec.get("text") or "").strip()
        if not t:
            continue
        rec_page_raw = rec.get("page_idx")
        rec_page = rec_page_raw + 1 + page_offset if isinstance(rec_page_raw, int) else None
        if rec_page != page:
            break
        return t
    return best


def _ingest_mineru_content_list(json_path: Path, result: BookResult, img_dir: Path,
                                page_offset: int = 0) -> None:
    records = json.loads(json_path.read_text(encoding="utf-8"))
    for i, rec in enumerate(records):
        raw_page = rec.get("page_idx")
        page = raw_page + 1 + page_offset if isinstance(raw_page, int) else None
        kind = rec.get("type")
        if kind == "text":
            text = (rec.get("text") or "").strip()
            if not text:
                continue
            level = rec.get("text_level")
            if level:
                result.items.append(Item(kind="heading", page=page, level=int(level), title=text))
            else:
                result.items.append(Item(kind="text", page=page, text=text))
                result.chars += len(text)
        elif kind == "image":
            rel = rec.get("img_path") or ""
            src = json_path.parent / rel
            if not src.is_file():
                result.skipped_images += 1
                continue
            name = _mineru_copy_image(src, img_dir, result,
                                      result.alloc_image_seq())
            if name is None:
                continue
            caption = " ".join(rec.get("img_caption") or []).strip()
            # content_list 无图注时，按阅读顺序取相邻文本：后面的短文本=图注，
            # 前面的正文=关联上下文（方案 3.2.1 的图文关联）
            context = ""
            if not caption:
                after = _mineru_neighbor_text(records, i, +1, page, page_offset)
                before = _mineru_neighbor_text(records, i, -1, page, page_offset)
                if after and len(after) <= 60:
                    caption = after
                    context = before or after
                else:
                    context = after or before
            else:
                context = (_mineru_neighbor_text(records, i, -1, page, page_offset)
                           or _mineru_neighbor_text(records, i, +1, page, page_offset)
                           or caption)
            result.items.append(Item(kind="image", page=page, image_name=name,
                                     caption=caption, context=context))
        elif kind == "table":
            # 表格的 html/markdown 文本保留下来（病害对照表/水质参数表是高价值内容）
            text = (rec.get("table_body") or rec.get("text") or "").strip()
            if text:
                result.items.append(Item(kind="text", page=page, text=text))
                result.chars += len(text)


def _ingest_mineru_markdown(md_path: Path, result: BookResult, img_dir: Path,
                            page_offset: int = 0) -> None:
    # full.md 不带页码标记，page_offset 仅用于接口一致，无法还原绝对页码
    last_caption = ""
    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_img = RE_MD_IMAGE.match(line)
        if m_img:
            src = md_path.parent / unquote(m_img.group(2))
            if not src.is_file():
                result.skipped_images += 1
                continue
            name = _mineru_copy_image(src, img_dir, result,
                                      result.alloc_image_seq())
            if name is None:
                continue
            result.items.append(Item(kind="image", image_name=name,
                                     caption=m_img.group(1) or last_caption,
                                     context=last_caption))
            last_caption = ""
            continue
        m_head = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m_head:
            result.items.append(Item(kind="heading", level=len(m_head.group(1)),
                                     title=m_head.group(2).strip()))
        else:
            text = line
            result.items.append(Item(kind="text", text=text))
            result.chars += len(text)
            last_caption = text if len(text) <= 60 else last_caption


# --------------------------------------------------------------------------- #
# EPUB 解析（ebooklib + BeautifulSoup）
# --------------------------------------------------------------------------- #

def extract_epub(path: Path, result: BookResult, img_dir: Path) -> None:
    from ebooklib import epub, ITEM_DOCUMENT, ITEM_IMAGE
    from bs4 import BeautifulSoup, Tag, NavigableString
    import warnings
    from bs4 import XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    book = epub.read_epub(path)
    result.parse_backend = "epub"
    dc_title = book.get_metadata("DC", "title")
    if dc_title:
        result.title = dc_title[0][0]

    image_items: Dict[str, Any] = {}
    for item in book.get_items_of_type(ITEM_IMAGE):
        image_items[item.file_name] = item
    # href 有时被 url-encode，补一份反查表
    image_items.update({unquote(k): v for k, v in list(image_items.items())})

    last_text = ""
    doc_base = ""

    # 叶子块标签：命中即作为一个文本/标题块输出，不再下钻
    LEAF_BLOCKS = {"p", "li", "blockquote", "figcaption", "td", "th", "dt", "dd"}
    CONTAINERS = {"div", "section", "article", "ul", "ol", "table", "tbody",
                  "thead", "tfoot", "tr", "dl", "figure", "header", "footer",
                  "main", "body", "html", "span", "a", "font", "center"}
    SKIP_TAGS = {"script", "style", "head", "br", "hr", "meta", "link", "title"}
    LEAF_OR_IMG = list(LEAF_BLOCKS | {"h1", "h2", "h3", "h4", "h5", "h6", "img", "image"})

    # class 名 → 标题层级（本书这类 EPUB 用 <p class="title2"> 表示标题）
    RE_CLS_LEVEL = re.compile(r"(?:subtitle|title|heading|head|h)([1-6])$", re.IGNORECASE)
    JUNK_ALT = {"alt", "image", "img", "图片", "图像", "photo", "picture"}

    def class_heading_level(el: Tag) -> Optional[int]:
        for cls in el.get("class") or []:
            m = RE_CLS_LEVEL.search(cls.lower())
            if m:
                return int(m.group(1))
            if any(k in cls.lower() for k in ("subtitle", "title", "heading", "chapter")):
                return 2
        return None

    def resolve_image(href: str) -> Optional[Any]:
        href = href.split("#")[0]
        # 文档常在 text/ 子目录，引用形如 ../images/xxx.jpeg，需按文档目录归一
        target = posixpath.normpath(posixpath.join(doc_base, href)) if doc_base else href
        return image_items.get(target) or image_items.get(unquote(target))

    def emit_image(el: Tag) -> None:
        nonlocal last_text
        href = el.get("src") or el.get("xlink:href") or ""
        img = resolve_image(href)
        if img is None:
            result.skipped_images += 1
            return
        seq = result.alloc_image_seq()
        ext = Path(img.file_name).suffix.lower() or ".jpg"
        name = f"{sanitize_filename(result.title)}_e{seq:03d}{ext}"
        blob = img.get_content()
        if result.register_image(blob, name, img_dir) is None:
            return
        caption = el.get("alt", "").strip()
        if caption.lower() in JUNK_ALT:
            caption = ""
        figure = el.find_parent("figure")
        if figure is not None and not caption:
            cap_el = figure.find("figcaption")
            if cap_el is not None:
                caption = cap_el.get_text(" ", strip=True)
        result.items.append(Item(kind="image", image_name=name,
                                 caption=caption, context=last_text or caption))

    def emit_text_block(el: Tag) -> None:
        nonlocal last_text
        # 块内图片先输出（顺序略有偏差，保证不丢图）
        for im in el.find_all(["img", "image"]):
            emit_image(im)
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if not text:
            return
        if el.name == "li":
            text = "• " + text
        cls_level = class_heading_level(el)
        # 显式 class 标题（哪怕以“？”结尾，如问答书名“1 什么是观赏鱼？”）
        if cls_level is not None and len(text) <= 60:
            result.items.append(Item(kind="heading", level=cls_level,
                                     title=text.replace("\u3000", " ").strip()))
        else:
            result.items.append(Item(kind="text", text=text))
            result.chars += len(text)
            if len(text) <= 60:
                last_text = text

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name or ""
            if name in SKIP_TAGS:
                continue
            if name in ("img", "image"):
                emit_image(child)
                continue
            if re.fullmatch(r"h[1-6]", name):
                title = re.sub(r"\s+", " ", child.get_text(" ", strip=True))
                title = title.replace("\u3000", " ").strip()
                if title:
                    result.items.append(Item(kind="heading", level=int(name[1]), title=title))
                continue
            if name in LEAF_BLOCKS:
                emit_text_block(child)
                continue
            # 容器：内部还有块/图片则继续下钻，否则作为普通文本块兜底
            if child.find(LEAF_OR_IMG):
                walk(child)
            else:
                emit_text_block(child)

    for item_id, _linear in book.spine:
        doc_item = book.get_item_with_id(item_id)
        if doc_item is None or doc_item.get_type() != ITEM_DOCUMENT:
            continue
        soup = BeautifulSoup(doc_item.get_content(), "lxml")
        last_text = ""
        doc_base = posixpath.dirname(doc_item.file_name)
        walk(soup)

    result.pages = len(book.spine)


# --------------------------------------------------------------------------- #
# 结构化分块（章节路径 + ≤512 token 语义段落）
# --------------------------------------------------------------------------- #

def write_full_md(result: BookResult) -> None:
    lines = [f"# {result.title}", ""]
    for it in result.items:
        if it.kind == "heading":
            level = min(max(it.level, 1), 6)
            lines += ["", "#" * level + " " + it.title, ""]
        elif it.kind == "text":
            lines += [it.text, ""]
        else:
            cap = it.caption or "图片"
            lines += [f"![{cap}](images/{it.image_name})", ""]
    (result.out_dir / "full.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def hard_split_text(text: str, limit: int) -> List[str]:
    """单句仍超限时按字符数二分硬切，保证每片 token ≤ limit。"""
    pieces: List[str] = []
    rest = text
    while count_tokens(rest) > limit:
        lo, hi = 1, len(rest)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count_tokens(rest[:mid]) <= limit:
                lo = mid
            else:
                hi = mid - 1
        pieces.append(rest[:lo])
        rest = rest[lo:]
    if rest:
        pieces.append(rest)
    return pieces


def chunk_items(result: BookResult, max_tokens: int = MAX_TOKENS) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    stack: List[Tuple[int, str]] = []

    paras: List[str] = []
    images: List[Item] = []
    pages: set = set()

    def flush() -> None:
        nonlocal paras, images, pages
        if not paras and not images:
            return
        idx = len(chunks) + 1
        text = "\n".join(paras)
        chunks.append({
            "chunk_id": f"{sanitize_filename(result.title)}_{idx:05d}",
            "source": str(result.source.relative_to(REPO_ROOT)),
            "source_type": result.source.suffix.lower().lstrip("."),
            "parse_backend": result.parse_backend,
            "domain": result.domain,
            "book": result.title,
            "chapter_path": [t for _lvl, t in stack],
            "text": text,
            "images": [{
                "file": f"images/{im.image_name}",
                "caption": im.caption,
                "context": im.context,
                "page": im.page,
            } for im in images],
            "pages": sorted(pages),
            "char_count": len(text),
            "token_est": count_tokens(text),
        })
        paras, images, pages = [], [], set()

    def add_paragraph(t: str, page: Optional[int]) -> None:
        """把一个自然段落放进当前块，超限时按句子重组，单句仍超长则硬切。"""
        nonlocal paras
        if count_tokens(t) <= max_tokens:
            if paras and count_tokens("\n".join(paras + [t])) > max_tokens:
                flush()
            paras.append(t)
            if page:
                pages.add(page)
            return
        flush()
        buf = ""
        for sent in split_sentences(t):
            if not buf:
                candidate = sent
            else:
                candidate = buf + sent
            if count_tokens(candidate) <= max_tokens:
                buf = candidate
            else:
                if buf:
                    paras.append(buf)
                    if page:
                        pages.add(page)
                    flush()
                if count_tokens(sent) <= max_tokens:
                    buf = sent
                else:
                    for piece in hard_split_text(sent, max_tokens):
                        paras.append(piece)
                        if page:
                            pages.add(page)
                        flush()
                    buf = ""
        if buf:
            paras.append(buf)
            if page:
                pages.add(page)

    for it in result.items:
        if it.kind == "heading":
            flush()
            while stack and stack[-1][0] >= it.level:
                stack.pop()
            stack.append((it.level, it.title))
        elif it.kind == "text":
            add_paragraph(it.text, it.page)
        else:  # image
            images.append(it)
            if it.page:
                pages.add(it.page)
            # 图片出现在正文之前（如章节首页的图鉴）：先独立成块
            if not paras:
                flush()
    flush()
    return chunks


# --------------------------------------------------------------------------- #
# 单本书的完整处理
# --------------------------------------------------------------------------- #

def process_book(path: Path, domain: str, out_root: Path, mineru_token: Optional[str],
                 force: bool) -> BookResult:
    title = path.stem
    out_dir = out_root / sanitize_filename(title)
    result = BookResult(source=path, domain=domain, title=title, out_dir=out_dir)
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not force:
        print(f"  [跳过] {path.name}（已存在 {meta_path.relative_to(REPO_ROOT)}，--force 可重跑）")
        result.notes.append("skipped-existing")
        return result

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    if force and img_dir.exists():
        shutil.rmtree(img_dir)   # 重跑时清掉旧图片，避免已过滤的图残留
    img_dir.mkdir(exist_ok=True)

    print(f"  解析 {path} …")
    if path.suffix.lower() == ".pdf":
        extract_pdf_local(path, result, img_dir)
        if result.scanned:
            if mineru_token:
                print("  检测为扫描版，改用 MinerU 云端精准解析 …")
                # 清理本地解析产生的空目录内容
                shutil.rmtree(img_dir)
                mineru_parse_pdf(path, result, out_dir / "mineru_raw", mineru_token)
            else:
                result.notes.append(
                    "扫描版 PDF：本地无文字层，未产出 chunks。请设置 MINERU_API_TOKEN 后重跑"
                    "（MinerU 云端精准解析 API：vlm + is_ocr=true），见 data/文件处理.md")
    else:
        extract_epub(path, result, img_dir)

    if result.items:
        write_full_md(result)
        chunks = chunk_items(result)
        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    else:
        chunks = []

    image_count = sum(1 for _ in img_dir.glob("*")) if img_dir.exists() else 0
    meta = {
        "source": str(path.relative_to(REPO_ROOT)),
        "domain": domain,
        "domain_cn": DOMAIN_MAP.get(domain, domain),
        "title": title,
        "format": path.suffix.lower().lstrip("."),
        "parse_backend": result.parse_backend,
        "scanned": result.scanned,
        "pages_or_sections": result.pages,
        "char_count": result.chars,
        "chunk_count": len(chunks) if result.items else 0,
        "image_count": image_count,
        "skipped_images": result.skipped_images,
        "duplicate_images": result.duplicate_images,
        "max_tokens_per_chunk": MAX_TOKENS,
        "notes": result.notes,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"    → {len(chunks) if result.items else 0} 个分块, {image_count} 张图片, "
          f"{result.chars} 字符")
    return result


# --------------------------------------------------------------------------- #
# 报告：data/文件处理.md
# --------------------------------------------------------------------------- #

def write_report(data_dir: Path, out_root: Path, metas: List[Dict[str, Any]]) -> Path:
    report = data_dir / "文件处理.md"
    lines: List[str] = []
    lines.append("# 书籍数据处理报告（方案 3.2.1：PDF / EPUB）")
    lines.append("")
    lines.append(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append(f"> 处理脚本：`script/process_books.py`  ")
    lines.append(f"> 输出目录：`data/processed/<书名>/`")
    lines.append("")
    lines.append("## 一、处理流水线")
    lines.append("")
    lines.append("```")
    lines.append("PDF（原生）  → PyMuPDF 版面块提取（文本 bbox + 图片 bbox）")
    lines.append("PDF（扫描版）→ 自动检测 → MinerU 云端精准解析 API（vlm, is_ocr=true）*")
    lines.append("               超 200 页自动拆成 ≤200 页分片，同批提交，结果按顺序合并页码")
    lines.append("EPUB         → ebooklib + BeautifulSoup 按 spine 顺序解析")
    lines.append("        ↓")
    lines.append("图文关联：按 bbox 距离找图片正下方短文本作为图注，最近正文作为关联上下文")
    lines.append("清洗：去页码/重复页眉页脚、过滤装饰小图、图片内容 md5 去重")
    lines.append("结构化分块：按章节层级切分，语义段落贪心合并，单块 ≤ 512 token")
    lines.append("        ↓")
    lines.append("full.md（人读）+ chunks.jsonl（入向量库）+ images/（图鉴图片）+ meta.json")
    lines.append("```")
    lines.append("")
    lines.append("\\* 扫描版走 MinerU 需要环境变量 `MINERU_API_TOKEN`（mineru.net API 管理页创建）；"
                 "未设置时该书本轮标记待 OCR，不产出低质量文本。")
    lines.append("")
    lines.append("## 二、各书处理结果")
    lines.append("")
    lines.append("| 书名 | 领域 | 格式 | 页数/文档数 | 解析方式 | 字符数 | 分块数 | 图片 | 状态 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for m in metas:
        if m.get("notes") == ["skipped-existing"]:
            continue
        if m["scanned"] and m["chunk_count"] == 0:
            status = "⚠️ 扫描版，待 MinerU OCR"
        elif m["scanned"]:
            status = "✅ 扫描版（MinerU OCR）"
        else:
            status = "✅ 完成"
        lines.append(
            f"| {m['title']} | {m['domain_cn']} | {m['format']} | "
            f"{m['pages_or_sections']} | {m['parse_backend']} | {m['char_count']} | "
            f"{m['chunk_count']} | {m['image_count']} | {status} |"
        )
    lines.append("")

    pending = [m for m in metas if m["scanned"] and m["chunk_count"] == 0]
    cn_nums = ["一", "二", "三", "四", "五", "六", "七", "八"]
    cn = 3   # 动态小节编号，避免省略小节时跳号
    if pending:
        lines.append(f"## {cn_nums[cn - 1]}、待补 OCR 的扫描版书籍")
        lines.append("")
        lines.append("以下书籍为纯图片扫描版，本地无法直接提取文字。按方案 3.2.1.1 执行：")
        lines.append("")
        lines.append("```bash")
        lines.append("# 方式一：环境变量（mineru.net/apiManage 创建 Token）")
        lines.append("export MINERU_API_TOKEN='你的Token'")
        lines.append("# 方式二：把 Token 写入仓库根目录 .mineru_token（已 gitignore，无需引号）")
        lines.append("echo '你的Token' > .mineru_token")
        lines.append("/remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py --force")
        lines.append("```")
        lines.append("")
        lines.append("脚本会自动：申请 OSS 上传链接 → PUT 上传 → 轮询 → 下载 Zip（"
                     "`full.md` + `*_content_list.json` + `images/`）→ 统一分块入库。")
        lines.append("关键参数已按方案固定：`model_version=vlm`、`is_ocr=true`、"
                     "`language=ch`、`enable_table=true`、`enable_formula=false`。")
        lines.append("")
        for m in pending:
            lines.append(f"- `{m['source']}`")
        lines.append("")
        cn += 1

    lines.append(f"## {cn_nums[cn - 1]}、输出文件说明")
    cn += 1
    lines.append("")
    lines.append("每本书一个目录 `data/processed/<书名>/`：")
    lines.append("")
    lines.append("| 文件 | 说明 |")
    lines.append("| --- | --- |")
    lines.append("| `full.md` | 结构化 Markdown，保留章节层级与图片位置，可直接人工核对 |")
    lines.append("| `chunks.jsonl` | 每行一个文本块，是后续 BGE-M3 向量化入 `text_chunks` 库的输入 |")
    lines.append("| `images/` | 提取的全部图片（图鉴/病害图），后续过 VLM 生成描述入图片向量库 |")
    lines.append("| `meta.json` | 页数、字符数、分块数、图片数、解析后端等统计信息 |")
    lines.append("| `mineru_raw/` | 仅扫描版：MinerU 原始 Zip 解压产物（含 bbox 坐标的 JSON） |")
    lines.append("")
    lines.append("`chunks.jsonl` 字段：")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps({
        "chunk_id": "怎样养鱼_00123",
        "source": "fish/怎样养鱼.pdf",
        "domain": "fish",
        "book": "怎样养鱼",
        "chapter_path": ["第三章 常见鱼病防治", "第一节 细菌性鱼病", "水霉病"],
        "text": "语义段落合并后的正文，token_est ≤ 512",
        "images": [{"file": "images/怎样养鱼_p0042_001.jpg",
                    "caption": "图3-2 水霉病症状",
                    "context": "病鱼体表长出白色棉絮状菌丝 …",
                    "page": 42}],
        "pages": [42],
        "char_count": 480,
        "token_est": 451,
    }, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append(f"## {cn_nums[cn - 1]}、后续工作（对应方案 3.2.1 剩余步骤）")
    cn += 1
    lines.append("")
    lines.append("1. **图鉴图片过 VLM**：用 Qwen2-VL-7B / InternVL2-8B 对 `images/` 批量生成描述，")
    lines.append("   与 chunk 中的 `caption`/`context` 合并后入图片向量库（CLIP）。")
    lines.append("2. **专业术语 OCR 纠错**：构建鱼种名/植物名/病害名/药剂名词表（500–2000 词），")
    lines.append("   对 OCR 文本做编辑距离 ≤ 2 的模糊匹配校正（如“硝化细茵→硝化细菌”）。")
    lines.append("3. **质量分级**：模糊/歪斜页降权；病害对照表、水质参数表等关键页人工校对。")
    lines.append("4. **验证标准**（方案 3.2.1.1）：随机抽 20 页人工检查，OCR 文本准确率 ≥ 90%，")
    lines.append("   图鉴页图文关联正确率 ≥ 95%。")
    lines.append("")
    lines.append(f"## {cn_nums[cn - 1]}、复跑命令")
    lines.append("")
    lines.append("```bash")
    lines.append("# 依赖（swift 环境）：pymupdf ebooklib beautifulsoup4 lxml requests tiktoken pillow")
    lines.append("/remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py")
    lines.append("```")
    lines.append("")
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="3.2.1 书籍（PDF/EPUB）处理流水线")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--books", nargs="*", default=[],
                        help="只处理书名包含这些关键词的书（默认全部）")
    parser.add_argument("--force", action="store_true", help="忽略已有 meta.json 强制重跑")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("MINERU_API_TOKEN")
    if not token:
        token_file = REPO_ROOT / ".mineru_token"
        if token_file.is_file():
            token = token_file.read_text(encoding="utf-8").strip()
    token = token or None

    books = find_books(args.data_dir)
    if args.books:
        kws = [k.lower() for k in args.books]
        books = [(p, d) for p, d in books if any(k in p.name.lower() for k in kws)]
    if not books:
        print(f"未在 {args.data_dir} 下找到 PDF/EPUB 书籍")
        return 1

    print(f"共发现 {len(books)} 本书：")
    metas: List[Dict[str, Any]] = []
    for path, domain in books:
        try:
            res = process_book(path, domain, args.out_dir, token, args.force)
        except Exception as exc:  # noqa: BLE001
            print(f"  [失败] {path.name}: {exc}")
            metas.append({
                "source": str(path.relative_to(REPO_ROOT)), "title": path.stem,
                "domain": domain, "domain_cn": DOMAIN_MAP.get(domain, domain),
                "format": path.suffix.lstrip("."), "parse_backend": "",
                "scanned": False, "pages_or_sections": None, "char_count": 0,
                "chunk_count": 0, "image_count": 0, "skipped_images": 0,
                "notes": [f"处理失败: {exc}"],
            })
            continue
        meta_file = res.out_dir / "meta.json"
        if meta_file.exists():
            metas.append(json.loads(meta_file.read_text(encoding="utf-8")))

    # 汇总 manifest
    all_metas = []
    for mf in sorted(args.out_dir.glob("*/meta.json")):
        all_metas.append(json.loads(mf.read_text(encoding="utf-8")))
    (args.out_dir / "manifest.json").write_text(
        json.dumps({"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "books": all_metas}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    report = write_report(args.data_dir, args.out_dir, metas)
    print(f"\n报告已生成：{report.relative_to(REPO_ROOT)}")
    print(f"汇总清单：{(args.out_dir / 'manifest.json').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
