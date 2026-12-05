#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CareMate 前后端分离 FastAPI 后端服务。

职责定位（纯 API 后端）：
  - 对接本地 `AgentRuntime`（`POST /api/chat/stream` SSE 流式问答）
  - 提供 Chroma 向量库状态与知识条目查询（`GET /api/health`, `GET /api/kb/items`）
  - 提供书籍图鉴安全静态访问（`GET /api/files/book-image`）
  - 提供 B 站视频检索/字幕分段/入库与贴吧社区检索（`/api/bilibili/*`, `/api/tieba/search`）
  - 提供新书籍上传落盘到 `data/{fish,flower}/`（`POST /api/kb/upload-book`）

启动方式（仓库根目录）：
  uvicorn script.fastapi_server:app --host 0.0.0.0 --port 7861

前后端分离与单端口启动说明：
  - 前后端代码完全隔离：`web/` 为独立 React 前端工程，`script/fastapi_server.py` 为纯 API 后端。
  - 若已打包 `web/dist`（`cd web && npm run build`），本服务默认自动托管静态产物，
    只需一条命令 `uvicorn script.fastapi_server:app --host 0.0.0.0 --port 7861` 即可同时访问前端与后端 API。
  - 若开发时单独启动 Vite/Express，也可设置 `CAREMATE_SERVE_WEB_DIST=0` 关闭静态托管。
  - 如需同时在本端口挂载原 Gradio 调试页（`/gradio`），可设置 `CAREMATE_MOUNT_GRADIO=1`。
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

_THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = _THIS_DIR if (_THIS_DIR / "src").is_dir() else _THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src.log_setup import configure_logging  # noqa: E402
from src.orchestrator import AgentRuntime, GRADIO_ENTRY  # noqa: E402
from src.rag_retriever import _resolve_image_path  # noqa: E402
from src.react_agent import ChatLLM, ModelCandidate, _DEFAULT_CANDIDATES  # noqa: E402

configure_logging()
logger = logging.getLogger(__name__)

DATA_ROOT = (REPO_ROOT / "data").resolve()
WEB_DIST_DIR = (REPO_ROOT / "web" / "dist").resolve()

GRADIO_MOUNTED = False
WEB_DIST_MOUNTED = False

app = FastAPI(title="CareMate API Server", version="2.0.0")

# 前后端分离：允许独立前端域名/端口跨域访问（不使用 cookie 凭证，仅使用自定义 Header）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 与 script/gradio_app.py 对齐的确定性 RAG + 联网兜底运行时
RUNTIME = AgentRuntime(
    ChatLLM(max_tokens=1024, timeout=120),
    config=GRADIO_ENTRY,
    enable_llm_router=False,
    max_history_messages=0,
)

RUNTIME_SETTINGS: Dict[str, Any] = {
    "llmEndpoint": "http://localhost:8001/v1",
    "llmModel": "Qwen3-VL-4B-Instruct",
    "vlmModel": "Qwen3-VL-4B-Instruct",
    "embeddingEndpoint": "http://localhost:8002/v1",
    "embeddingModel": "Qwen3-Embedding-0.6B",
    "clipModel": "Chinese-CLIP-ViT-L/14",
    "asrModelsRoot": "/remote-home/sunxiaoting/ybkong/cache/modelscope/models",
    "asrModel": "iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "vadModel": "iic--speech_fsmn_vad_zh-cn-16k-common-pytorch",
    "puncModel": "iic--punc_ct-transformer_cn-en-common-vocab471067-large",
    "textStrongScore": 0.75,
    "textWeakScore": 0.55,
    "topK": 5,
    "maxIterations": 6,
    "defaultChunkTokens": 512,
    "enableMineruOcr": False,
}

RUNTIME_SETTINGS_PATH = DATA_ROOT / "runtime_settings.json"
_SETTINGS_SECRET_KEYS = {"baiduApiKey", "baiduSecretKey", "baiduBearerToken"}

_BILI_ASR_CACHE: Dict[tuple, tuple[float, List[Dict[str, Any]]]] = {}
_BILI_ASR_CACHE_LOCK = threading.Lock()
_BILI_ASR_CACHE_TTL_SEC = 1800.0
_BILI_ASR_CACHE_MAX_ITEMS = 20


def _resolve_asr_models_root() -> Path:
    from script.process_videos import DEFAULT_MODELSCOPE_MODELS_DIR

    raw = str(RUNTIME_SETTINGS.get("asrModelsRoot") or "").strip()
    return Path(raw) if raw else DEFAULT_MODELSCOPE_MODELS_DIR


def _apply_runtime_settings(payload: Dict[str, Any]) -> None:
    """将运行时设置同步到环境变量、检索阈值与 AgentRuntime。"""
    from src import rag_retriever
    from src.orchestrator import rag_evidence

    if "baiduApiKey" in payload:
        ak_val = str(payload["baiduApiKey"] or "").strip()
        if ak_val:
            os.environ["BAIDU_API_KEY"] = ak_val
        else:
            os.environ.pop("BAIDU_API_KEY", None)
    if "baiduSecretKey" in payload:
        sk_val = str(payload["baiduSecretKey"] or "").strip()
        if sk_val:
            os.environ["BAIDU_SECRET_KEY"] = sk_val
        else:
            os.environ.pop("BAIDU_SECRET_KEY", None)
    if "baiduBearerToken" in payload:
        token_val = str(payload["baiduBearerToken"] or "").strip()
        if token_val:
            os.environ["BAIDU_IMAGE_BEARER_TOKEN"] = token_val
        else:
            os.environ.pop("BAIDU_IMAGE_BEARER_TOKEN", None)

    if "textStrongScore" in payload:
        strong = float(payload["textStrongScore"])
        rag_retriever.TEXT_STRONG_SCORE = strong
        rag_evidence.TEXT_STRONG_SCORE = strong
    if "textWeakScore" in payload:
        rag_retriever.TEXT_WEAK_SCORE = float(payload["textWeakScore"])
    if "topK" in payload:
        rag_evidence.DEFAULT_TEXT_TOP_K = max(1, min(15, int(payload["topK"])))
    if "maxIterations" in payload:
        max_iter = max(1, min(20, int(payload["maxIterations"])))
        RUNTIME._react.max_iterations = max_iter
    if "embeddingEndpoint" in payload or "embeddingModel" in payload:
        emb_endpoint = str(RUNTIME_SETTINGS.get("embeddingEndpoint") or "http://localhost:8002/v1").strip()
        emb_model = str(RUNTIME_SETTINGS.get("embeddingModel") or "Qwen3-Embedding-0.6B").strip()
        if emb_endpoint:
            os.environ["EMBEDDING_BASE_URL"] = emb_endpoint
        if emb_model:
            os.environ["EMBEDDING_MODEL"] = emb_model
        rag_retriever.RAGRetriever.shared()._text_embedder = None
    if "llmModel" in payload or "llmEndpoint" in payload:
        llm_model = str(RUNTIME_SETTINGS.get("llmModel") or "Qwen3-VL-4B-Instruct").strip()
        llm_endpoint = str(RUNTIME_SETTINGS.get("llmEndpoint") or "http://localhost:8001/v1").strip()
        if llm_model and llm_endpoint:
            candidates = [ModelCandidate(name=llm_model, base_url=llm_endpoint)]
            for name, url in _DEFAULT_CANDIDATES:
                if name != llm_model or url != llm_endpoint:
                    candidates.append(ModelCandidate(name=name, base_url=url))
            RUNTIME.llm = ChatLLM(
                models=candidates,
                max_tokens=1024,
                timeout=120,
            )
            RUNTIME.router.llm = RUNTIME.llm
    if "vlmModel" in payload:
        vlm_model = str(payload["vlmModel"] or "").strip()
        if vlm_model:
            os.environ["VLM_DESCRIBE_MODEL"] = vlm_model
    if "llmEndpoint" in payload:
        llm_endpoint = str(payload["llmEndpoint"] or "").strip()
        if llm_endpoint:
            os.environ["VLM_DESCRIBE_BASE_URL"] = llm_endpoint
    if "asrModelsRoot" in payload:
        asr_root = str(payload["asrModelsRoot"] or "").strip()
        if asr_root:
            os.environ["MODELSCOPE_CACHE_MODELS"] = asr_root
        else:
            os.environ.pop("MODELSCOPE_CACHE_MODELS", None)


def _load_persisted_settings() -> None:
    if not RUNTIME_SETTINGS_PATH.is_file():
        return
    try:
        saved = json.loads(RUNTIME_SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            safe_saved = {k: v for k, v in saved.items() if k not in _SETTINGS_SECRET_KEYS}
            RUNTIME_SETTINGS.update(safe_saved)
            _apply_runtime_settings(safe_saved)
    except Exception as exc:
        logger.warning("加载持久化设置失败: %s", exc)


def _save_persisted_settings() -> None:
    try:
        RUNTIME_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        safe_data = {k: v for k, v in RUNTIME_SETTINGS.items() if k not in _SETTINGS_SECRET_KEYS}
        RUNTIME_SETTINGS_PATH.write_text(
            json.dumps(safe_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("持久化设置失败: %s", exc)


_load_persisted_settings()


def _get_bili_subtitles_with_asr(
    bvid: str,
    subs: List[Dict[str, Any]],
    cookie: str = "",
) -> tuple[List[Dict[str, Any]], bool]:
    """若原 CC 字幕有效直接返回；否则复用短期缓存或执行一次离线 FunASR 转写。"""
    from script.process_videos import (
        has_meaningful_subtitles,
        transcribe_bilibili_with_funasr,
    )

    if has_meaningful_subtitles(subs):
        return subs, False

    models_root = _resolve_asr_models_root()
    asr_model = str(RUNTIME_SETTINGS.get("asrModel") or "")
    vad_model = str(RUNTIME_SETTINGS.get("vadModel") or "")
    punc_model = str(RUNTIME_SETTINGS.get("puncModel") or "")
    cache_key = (bvid, str(models_root), asr_model, vad_model, punc_model)

    now = time.monotonic()
    with _BILI_ASR_CACHE_LOCK:
        cached = _BILI_ASR_CACHE.get(cache_key)
        if cached and now - cached[0] < _BILI_ASR_CACHE_TTL_SEC:
            return [dict(item) for item in cached[1]], True

    try:
        asr_subs = transcribe_bilibili_with_funasr(
            bvid,
            cookie=cookie,
            models_root=models_root,
            asr_model_name=asr_model,
            vad_model_name=vad_model,
            punc_model_name=punc_model,
            release_vram=True,
        )
        if asr_subs:
            with _BILI_ASR_CACHE_LOCK:
                if len(_BILI_ASR_CACHE) >= _BILI_ASR_CACHE_MAX_ITEMS:
                    oldest_key = min(_BILI_ASR_CACHE, key=lambda k: _BILI_ASR_CACHE[k][0])
                    _BILI_ASR_CACHE.pop(oldest_key, None)
                _BILI_ASR_CACHE[cache_key] = (time.monotonic(), [dict(item) for item in asr_subs])
            return asr_subs, True
    except Exception as exc:
        logger.warning("离线 FunASR 转写 %s 失败，回退原字幕: %s", bvid, exc)
    return subs, False

_BILI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
}


def _sanitize_cookie(raw: Optional[str]) -> str:
    if not raw:
        return ""
    return re.sub(r"[\r\n\x00-\x1f\x7f]", "", raw).strip()[:4096]


def _bili_get_json(url: str, user_cookie: str = "", timeout: float = 12.0) -> Dict[str, Any]:
    headers = dict(_BILI_HEADERS)
    clean_cookie = _sanitize_cookie(user_cookie)
    if clean_cookie:
        headers["Cookie"] = clean_cookie
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def _fetch_bilibili_info_with_cookie(bvid: str, cookie: str = "") -> Dict[str, Any]:
    """线程安全地拉取 B 站视频元信息与 CC 字幕（不修改 process_videos 全局头）。"""
    clean_cookie = _sanitize_cookie(cookie)
    if not clean_cookie:
        from script.process_videos import fetch_bilibili_info_and_subtitles

        return fetch_bilibili_info_and_subtitles(bvid)

    view = _bili_get_json(
        f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}",
        user_cookie=clean_cookie,
    )
    if view.get("code") != 0:
        raise RuntimeError(f"获取 B 站视频信息失败：{view.get('message')}")
    data = view["data"]
    cid = data.get("cid")
    title = data.get("title", bvid)
    uploader = (data.get("owner") or {}).get("name", "")
    desc = data.get("desc", "")
    duration = int(data.get("duration", 0) or 0)

    subtitles: List[Dict[str, Any]] = []
    if cid:
        player = _bili_get_json(
            f"https://api.bilibili.com/x/player/v2?bvid={bvid}&cid={cid}",
            user_cookie=clean_cookie,
        )
        sub_list = ((player.get("data") or {}).get("subtitle") or {}).get("subtitles") or []
        if sub_list:
            sub_url = sub_list[0].get("subtitle_url", "")
            if sub_url.startswith("//"):
                sub_url = "https:" + sub_url
            if sub_url:
                sub_json = _bili_get_json(sub_url, user_cookie=clean_cookie)
                for item in sub_json.get("body") or []:
                    subtitles.append({
                        "start": float(item.get("from", 0.0)),
                        "end": float(item.get("to", 0.0)),
                        "text": str(item.get("content", "")).strip(),
                    })
    return {
        "bvid": bvid,
        "title": title,
        "uploader": uploader,
        "desc": desc,
        "duration": duration,
        "url": f"https://www.bilibili.com/video/{bvid}",
        "subtitles": subtitles,
    }


def _book_image_url(abs_or_rel_path: str) -> str:
    """将本地书籍图鉴路径转为受控 API 静态地址。"""
    if not abs_or_rel_path:
        return ""
    if abs_or_rel_path.startswith(("http://", "https://")):
        return abs_or_rel_path
    p = Path(abs_or_rel_path)
    p = (REPO_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    try:
        rel = p.relative_to(DATA_ROOT).as_posix()
        return f"/api/files/book-image?path={urllib.parse.quote(rel)}"
    except ValueError:
        return ""


class ChatStreamRequest(BaseModel):
    text: str
    session_id: str = "web-default"
    domain: str = "auto"  # auto | fish | flower
    allow_web: bool = True
    history_text: str = ""
    image_base64: Optional[str] = None


class BilibiliIngestRequest(BaseModel):
    bvid: str
    domain: str = "fish"
    window_sec: int = 60


class KbNoteCreateRequest(BaseModel):
    title: str
    content: str
    domain: str = "fish"
    collection: str = "crawled_notes"
    chapter: str = ""
    citation: str = ""
    source_label: str = "手动录入 / 诊断归档"
    chunk_tokens: int = 512


class KbItemToggleRequest(BaseModel):
    enabled: bool


@app.get("/api/files/book-image")
def serve_book_image(path: str = Query(...)):
    """安全返回 data/ 目录下的书籍图鉴图片（防路径穿越）。"""
    resolved = (DATA_ROOT / path).resolve()
    if not resolved.is_relative_to(DATA_ROOT) or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(resolved)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    stats = {"textChunks": 0, "images": 0, "videoSegments": 0, "crawledNotes": 0}
    try:
        from src import vector_store as vs

        client = vs.get_client()
        for key, col_name in [
            ("textChunks", vs.TEXT_COLLECTION),
            ("images", vs.IMAGE_COLLECTION),
            ("videoSegments", vs.VIDEO_COLLECTION),
        ]:
            try:
                stats[key] = client.get_collection(col_name).count()
            except Exception:
                stats[key] = 0
        try:
            text_col = client.get_collection(vs.TEXT_COLLECTION)
            crawled = text_col.get(where={"source_type": {"$in": ["web", "note"]}}, include=[])
            stats["crawledNotes"] = len(crawled.get("ids") or [])
        except Exception:
            stats["crawledNotes"] = 0
    except Exception:
        pass

    asr_pipeline: Dict[str, Any] = {"ready": False, "modelsRoot": "", "components": []}
    try:
        from script.process_videos import (
            _FUNASR_MODEL_DIRS,
            _resolve_local_model_dir,
        )

        models_root = _resolve_asr_models_root()
        comps = []
        all_ready = True
        for role_key, role_label, setting_key, default_folder in [
            ("asr", "主 ASR 模型（Paraformer-large）", "asrModel", _FUNASR_MODEL_DIRS["asr"]),
            ("vad", "语音切分（FSMN-VAD）", "vadModel", _FUNASR_MODEL_DIRS["vad"]),
            ("punc", "标点与时间戳恢复（CT-Punc）", "puncModel", _FUNASR_MODEL_DIRS["punc"]),
        ]:
            model_val = str(RUNTIME_SETTINGS.get(setting_key) or default_folder)
            try:
                resolved = _resolve_local_model_dir(models_root, model_val)
                exists = Path(resolved).is_dir()
            except Exception:
                exists = False
            if not exists:
                all_ready = False
            comps.append({
                "key": role_key,
                "label": role_label,
                "modelId": model_val,
                "ready": exists,
            })
        asr_pipeline = {
            "ready": all_ready,
            "modelsRoot": str(models_root),
            "components": comps,
        }
    except Exception:
        pass

    from src.orchestrator.baidu_vision import is_baidu_vision_configured

    return {
        "ok": True,
        "mode": "fastapi",
        "architecture": "decoupled",
        "gradioMounted": GRADIO_MOUNTED,
        "webDistMounted": WEB_DIST_MOUNTED,
        "stats": stats,
        "settings": RUNTIME_SETTINGS,
        "asrPipeline": asr_pipeline,
        "baiduVisionConfigured": is_baidu_vision_configured(),
    }


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    return RUNTIME_SETTINGS


@app.post("/api/settings")
def update_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    safe_payload = {k: v for k, v in payload.items() if k not in _SETTINGS_SECRET_KEYS}
    RUNTIME_SETTINGS.update(safe_payload)
    try:
        _apply_runtime_settings(payload)
        _save_persisted_settings()
    except Exception as exc:
        logger.warning("同步运行时参数失败: %s", exc)
    return {"ok": True, "settings": RUNTIME_SETTINGS}


def _probe_openai_endpoint(
    base_url: str,
    expected_models: List[tuple[str, str]],
    timeout: float = 4.0,
) -> Dict[str, Any]:
    """探测 OpenAI 兼容服务端点（/models）连通性与模型名是否存在。"""
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url:
        return {"ok": False, "latencyMs": 0, "error": "未填写服务地址", "availableModels": [], "missingModels": []}
    parsed = urllib.parse.urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"ok": False, "latencyMs": 0, "error": "服务地址需为 http:// 或 https://", "availableModels": [], "missingModels": []}

    models_url = f"{clean_url}/models"
    host = (parsed.hostname or "").lower()
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
        if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            resp_ctx = opener.open(req, timeout=timeout)
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=timeout)
        with resp_ctx as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        latency_ms = int((time.perf_counter() - t0) * 1000)
        data = json.loads(raw) if raw.strip() else {}
        items = data.get("data") if isinstance(data, dict) else []
        available = [
            str(m.get("id"))
            for m in (items or [])
            if isinstance(m, dict) and m.get("id")
        ]
        missing = [
            f"{label}（{name}）"
            for label, name in expected_models
            if name and available and name not in available
        ]
        return {
            "ok": True,
            "latencyMs": latency_ms,
            "availableModels": available[:20],
            "missingModels": missing,
        }
    except Exception as exc:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": False,
            "latencyMs": latency_ms,
            "error": str(exc),
            "availableModels": [],
            "missingModels": [],
        }


@app.post("/api/settings/test-endpoints")
def test_model_endpoints(payload: Dict[str, Any]) -> Dict[str, Any]:
    """检测 LLM / VLM 与 Embedding 端点的连通性及模型名称是否匹配。"""
    llm_res = _probe_openai_endpoint(
        str(payload.get("llmEndpoint") or ""),
        [
            ("主推理模型", str(payload.get("llmModel") or "").strip()),
            ("VLM 模型", str(payload.get("vlmModel") or "").strip()),
        ],
    )
    emb_res = _probe_openai_endpoint(
        str(payload.get("embeddingEndpoint") or ""),
        [("Embedding 模型", str(payload.get("embeddingModel") or "").strip())],
    )
    return {
        "ok": bool(llm_res["ok"] and emb_res["ok"]),
        "llm": llm_res,
        "embedding": emb_res,
    }


def _format_kb_record(col_key: str, rid: str, doc: Any, meta: Any) -> Dict[str, Any]:
    m = meta or {}
    dom = m.get("domain") if m.get("domain") in ("fish", "flower") else "fish"
    enabled = m.get("enabled", True) is not False
    is_custom = bool(
        m.get("is_custom")
        or m.get("source_type") in ("note", "txt", "md")
        or str(rid).startswith(("note_", "vid_"))
    )
    if col_key == "text_chunks":
        source_type = m.get("source_type") or ""
        is_web_or_note = source_type in ("web", "note")
        is_note = source_type == "note"
        book = m.get("book") or m.get("source") or ("自定义笔记" if is_note else ("网页笔记" if is_web_or_note else "本地书籍"))
        chap = m.get("chapter_path") or ""
        pages = m.get("pages") or ""
        return {
            "id": str(rid),
            "collection": "crawled_notes" if is_web_or_note else "text_chunks",
            "domain": dom,
            "title": (
                f"{book}{(' · ' + chap) if chap else ''}"
                if is_web_or_note
                else f"《{book}》{(' · ' + chap) if chap else ''}"
            ),
            "sourceLabel": (
                str(m.get("parse_backend") or "手动录入 / 诊断归档")
                if is_note
                else f"Chroma {'网页笔记' if is_web_or_note else 'text_chunks'} · {m.get('parse_backend') or ('web' if is_web_or_note else 'book')}"
            ),
            "citation": (
                str(m.get("citation_override") or f"{book} · {m.get('url') or ''}".strip(" ·"))
                if is_web_or_note
                else f"《{book}》{('· ' + chap) if chap else ''}{(' · 第 ' + str(pages) + ' 页') if pages else ''}"
            ),
            "url": m.get("url") or "",
            "content": str(doc or ""),
            "chunkTokens": int(m.get("token_est") or 0) or None,
            "enabled": enabled,
            "isCustom": is_custom,
            "createdAt": str(m.get("created_at") or "Chroma 已入库"),
        }
    if col_key == "video_segments":
        title = m.get("title") or m.get("bvid") or "教学视频分段"
        ts = m.get("timestamp") or ""
        return {
            "id": str(rid),
            "collection": "video_segments",
            "domain": dom,
            "title": f"{title}{('（' + ts + '）') if ts else ''}",
            "sourceLabel": f"B站视频分段 · {m.get('uploader') or 'video_segments'}",
            "citation": f"B站 {m.get('bvid') or ''} · {ts}",
            "bvid": m.get("bvid") or "",
            "timestampRange": ts,
            "url": m.get("url") or "",
            "content": str(doc or ""),
            "enabled": enabled,
            "isCustom": is_custom,
            "createdAt": str(m.get("created_at") or "Chroma 已入库"),
        }
    caption = m.get("caption") or "书籍图鉴"
    book = m.get("source_book") or "专业图鉴"
    resolved_img = _resolve_image_path(m) or str(m.get("file") or "")
    return {
        "id": str(rid),
        "collection": "images",
        "domain": dom,
        "title": caption,
        "sourceLabel": "书籍图鉴 · Chroma images",
        "citation": f"《{book}》· 第 {m.get('page') or '?'} 页",
        "imageUrl": _book_image_url(resolved_img),
        "content": str(m.get("context") or caption),
        "enabled": enabled,
        "isCustom": False,
        "createdAt": "Chroma 已入库",
    }


@app.get("/api/kb/items")
def list_kb_items(
    collection: str = Query(default="all"),
    domain: str = Query(default="auto"),
    q: str = Query(default=""),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=30, ge=1, le=200),
) -> Dict[str, Any]:
    """从 Chroma 向量库分页/检索书籍文本块、书籍图鉴、视频分段与网页笔记。"""
    records: List[Dict[str, Any]] = []
    total = 0
    query_text = q.strip().lower()
    dom_filter = domain if domain in ("fish", "flower") else None

    try:
        from src import vector_store as vs

        client = vs.get_client()
        col_specs = [
            (vs.TEXT_COLLECTION, "text_chunks"),
            (vs.VIDEO_COLLECTION, "video_segments"),
            (vs.IMAGE_COLLECTION, "images"),
        ]
        if collection == "crawled_notes":
            col_specs = [(vs.TEXT_COLLECTION, "text_chunks")]
        elif collection in ("text_chunks", "video_segments", "images"):
            col_specs = [(c_name, c_key) for c_name, c_key in col_specs if c_key == collection]

        def _build_where(c_key: str) -> Optional[Dict[str, Any]]:
            clauses: List[Dict[str, Any]] = []
            if dom_filter:
                clauses.append({"domain": dom_filter})
            if c_key == "text_chunks":
                if collection == "crawled_notes":
                    clauses.append({"source_type": {"$in": ["web", "note"]}})
                elif collection == "text_chunks":
                    clauses.append({"source_type": {"$nin": ["web", "note"]}})
            if not clauses:
                return None
            return clauses[0] if len(clauses) == 1 else {"$and": clauses}

        if query_text:
            tokens = [t for t in re.split(r"[\s·>》]+", query_text.replace("《", " ")) if t]
            matched_raw: List[tuple] = []
            for col_name, col_key in col_specs:
                try:
                    col = client.get_collection(col_name)
                    where = _build_where(col_key)
                    got = (
                        col.get(where=where, include=["documents", "metadatas"])
                        if where
                        else col.get(include=["documents", "metadatas"])
                    )
                    for rid, doc, meta in zip(
                        got.get("ids") or [],
                        got.get("documents") or [],
                        got.get("metadatas") or [],
                    ):
                        m = meta or {}
                        if col_key == "text_chunks" and collection == "text_chunks" and m.get("source_type") in ("web", "note"):
                            continue
                        hay_parts = [str(doc or "")]
                        for mk in ("book", "source", "chapter_path", "pages", "title", "bvid", "uploader", "caption", "source_book", "context", "page"):
                            if m.get(mk):
                                hay_parts.append(str(m.get(mk)))
                        if m.get("page"):
                            hay_parts.append(f"第 {m.get('page')} 页")
                        if m.get("pages"):
                            hay_parts.append(f"第 {m.get('pages')} 页")
                        hay = " ".join(hay_parts).lower()
                        if all(t in hay for t in tokens):
                            matched_raw.append((col_key, str(rid), doc, meta))
                except Exception:
                    continue
            total = len(matched_raw)
            records = [
                _format_kb_record(ck, rid, doc, meta)
                for ck, rid, doc, meta in matched_raw[offset : offset + limit]
            ]
        elif len(col_specs) == 1:
            col_name, col_key = col_specs[0]
            try:
                col = client.get_collection(col_name)
                where = _build_where(col_key)
                if where:
                    total = len((col.get(where=where, include=[]) or {}).get("ids") or [])
                    got = col.get(
                        where=where,
                        limit=limit,
                        offset=offset,
                        include=["documents", "metadatas"],
                    )
                else:
                    total = col.count()
                    got = col.get(
                        limit=limit,
                        offset=offset,
                        include=["documents", "metadatas"],
                    )
                for rid, doc, meta in zip(
                    got.get("ids") or [],
                    got.get("documents") or [],
                    got.get("metadatas") or [],
                ):
                    records.append(_format_kb_record(col_key, str(rid), doc, meta))
            except Exception as exc:
                logger.warning("读取 collection %s 失败: %s", col_name, exc)
        else:
            # collection == "all"：按集合顺序计算真实总数并连续分页切片
            remaining_offset = offset
            remaining_limit = limit
            for col_name, col_key in col_specs:
                try:
                    col = client.get_collection(col_name)
                    where = _build_where(col_key)
                    if where:
                        col_total = len((col.get(where=where, include=[]) or {}).get("ids") or [])
                    else:
                        col_total = col.count()
                    total += col_total
                    if remaining_limit <= 0 or remaining_offset >= col_total:
                        remaining_offset = max(0, remaining_offset - col_total)
                        continue
                    take = min(remaining_limit, col_total - remaining_offset)
                    got = (
                        col.get(
                            where=where,
                            limit=take,
                            offset=remaining_offset,
                            include=["documents", "metadatas"],
                        )
                        if where
                        else col.get(
                            limit=take,
                            offset=remaining_offset,
                            include=["documents", "metadatas"],
                        )
                    )
                    ids = got.get("ids") or []
                    docs = got.get("documents") or []
                    metas = got.get("metadatas") or []
                    for rid, doc, meta in zip(ids, docs, metas):
                        records.append(_format_kb_record(col_key, str(rid), doc, meta))
                    remaining_offset = 0
                    remaining_limit -= len(ids)
                except Exception:
                    continue
    except Exception as exc:
        logger.warning("读取 Chroma 知识库失败: %s", exc)

    return {
        "items": records,
        "total": total,
        "offset": offset,
        "limit": limit,
        "hasMore": offset + len(records) < total,
    }


@app.post("/api/preview/chat/stream")
def preview_chat_not_supported():
    """避免 SPA 兜底 GET 路由拦截 POST /api/preview/chat/stream 返回 405。"""
    raise HTTPException(
        status_code=404,
        detail="当前为 FastAPI 后端模式，不提供 /api/preview/chat/stream，请使用 /api/chat/stream。",
    )


@app.post("/api/chat/stream")
def chat_stream(req: ChatStreamRequest):
    """对接 AgentRuntime.run_deterministic_events 的标准 SSE 流式诊断接口。"""
    domain_map = {"auto": None, "fish": "fish", "flower": "flower"}
    domain_id = domain_map.get(req.domain, None)

    temp_img_path: Optional[str] = None
    if req.image_base64:
        header = ""
        b64_data = req.image_base64
        if "," in req.image_base64:
            header, b64_data = req.image_base64.split(",", 1)
        mime_match = re.search(r"image/([a-zA-Z0-9+.-]+)", header)
        fmt = (mime_match.group(1).lower() if mime_match else "jpeg")
        ext_map = {"jpeg": ".jpg", "jpg": ".jpg", "png": ".png", "webp": ".webp", "gif": ".gif"}
        img_ext = ext_map.get(fmt, ".jpg")
        try:
            raw_img_bytes = base64.b64decode(b64_data, validate=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="无效的 Base64 图片数据") from exc
        if len(raw_img_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="图片大小超过 15MB 限制")
        fd, temp_img_path = tempfile.mkstemp(suffix=img_ext)
        with os.fdopen(fd, "wb") as f:
            f.write(raw_img_bytes)

    def event_gen():
        t_start = time.perf_counter()
        try:
            for event in RUNTIME.run_deterministic_events(
                text=req.text,
                session_id=req.session_id,
                domain=domain_id,
                allow_web=req.allow_web,
                image_path=temp_img_path,
                history_text=req.history_text,
            ):
                if event.get("kind") == "status":
                    payload = {
                        "kind": "status",
                        "text": event.get("text", ""),
                        "citations": list(event.get("citations") or []),
                        "elapsedMs": int((time.perf_counter() - t_start) * 1000),
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                elif event.get("kind") == "result":
                    res = event["result"]
                    steps = list(getattr(res, "steps", []) or [])
                    mode_val = "fastapi_live"
                    if steps and isinstance(steps[0], dict):
                        raw_mode = steps[0].get("mode")
                        if raw_mode == "direct":
                            mode_val = "direct_rag"
                        elif raw_mode in ("web_react", "cautious"):
                            mode_val = raw_mode
                    for step in steps[1:]:
                        if isinstance(step, dict) and step.get("action"):
                            action = str(step.get("action"))
                            action_input = str(step.get("action_input") or "")[:100]
                            trace_payload = {
                                "kind": "status",
                                "text": f"④ 联网工具 {action}({action_input})",
                                "citations": list(res.citations or []),
                                "elapsedMs": int((time.perf_counter() - t_start) * 1000),
                            }
                            yield f"data: {json.dumps(trace_payload, ensure_ascii=False)}\n\n"
                    images = []
                    for i, im in enumerate(getattr(res, "display_images", []) or []):
                        if isinstance(im, dict):
                            raw_path = str(im.get("path", ""))
                            images.append({
                                "id": f"img_{i}",
                                "url": _book_image_url(raw_path),
                                "caption": str(im.get("caption", "书籍图鉴")),
                                "source": str(im.get("cite", "")),
                                "domain": req.domain if req.domain in ("fish", "flower") else "fish",
                                "score": float(im.get("score", 0.0)),
                            })
                    duration_ms = int((time.perf_counter() - t_start) * 1000)
                    payload = {
                        "kind": "result",
                        "result": {
                            "answer": res.answer,
                            "citations": list(res.citations or []),
                            "displayImages": images,
                            "safetyWarnings": list(getattr(res, "safety_warnings", []) or []),
                            "routeMode": mode_val,
                            "durationMs": duration_ms,
                        },
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err = {"kind": "error", "message": f"{type(exc).__name__}: {exc}"}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
        finally:
            if temp_img_path and Path(temp_img_path).exists():
                Path(temp_img_path).unlink(missing_ok=True)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/bilibili/search")
def bilibili_search(
    keyword: str = Query(...),
    order: str = Query(default="totalrank"),
    domain: str = Query(default="auto"),
    x_bili_cookie: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    allowed_order = order if order in ("totalrank", "click", "pubdate", "dm", "stow") else "totalrank"
    cookie = _sanitize_cookie(x_bili_cookie)
    if "buvid3=" not in cookie:
        try:
            spi = _bili_get_json("https://api.bilibili.com/x/frontend/finger/spi")
            b3 = (spi.get("data") or {}).get("b_3", "")
            if b3:
                cookie = f"buvid3={b3}; {cookie}" if cookie else f"buvid3={b3}"
        except Exception:
            pass
    url = (
        "https://api.bilibili.com/x/web-interface/search/type"
        f"?search_type=video&keyword={urllib.parse.quote(keyword)}&order={allowed_order}&page=1&page_size=12"
    )
    items: List[Dict[str, Any]] = []
    note = ""
    try:
        data = _bili_get_json(url, user_cookie=cookie)
        for r in (data.get("data") or {}).get("result") or []:
            bvid = str(r.get("bvid") or "")
            if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
                continue
            title = re.sub(r"<[^>]+>", "", str(r.get("title") or bvid))
            desc = re.sub(r"<[^>]+>", "", str(r.get("description") or ""))
            pic = str(r.get("pic") or "")
            if pic.startswith("//"):
                pic = "https:" + pic
            items.append({
                "id": f"bili_{bvid}",
                "platform": "bilibili",
                "platformLabel": "B站视频",
                "title": title,
                "url": f"https://www.bilibili.com/video/{bvid}",
                "author": str(r.get("author") or "B站UP主"),
                "snippet": desc,
                "domain": "flower" if domain == "flower" else "fish",
                "bvid": bvid,
                "duration": str(r.get("duration") or ""),
                "playCount": f"{int(r.get('play') or 0)}播放",
                "pic": pic if pic.startswith(("http://", "https://")) else None,
            })
    except Exception as exc:
        note = f"B站搜索接口暂不可用（{exc}），可填写可选 B站 Cookie 后重试。"
    return {"keyword": keyword, "channel": "bilibili_api", "note": note, "items": items}


@app.get("/api/bilibili/video/{bvid}")
def bilibili_video_detail(
    bvid: str,
    windowSec: int = Query(default=60, ge=20, le=180),
    x_bili_cookie: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
        raise HTTPException(status_code=400, detail="无效的 BV 号格式")
    from script.process_videos import (
        format_mmss,
        segment_subtitles,
    )

    cookie = _sanitize_cookie(x_bili_cookie)
    try:
        info = _fetch_bilibili_info_with_cookie(bvid, cookie=cookie)
        subs, used_asr = _get_bili_subtitles_with_asr(bvid, info["subtitles"], cookie=cookie)

        raw_segs = segment_subtitles(
            subs,
            bvid=info["bvid"],
            title=info["title"],
            domain="fish",
            base_url=info["url"],
            uploader=info["uploader"],
            desc=info["desc"],
            window_sec=windowSec,
        )
        segments = [
            {
                "segmentId": s["segment_id"],
                "startSec": s["start_sec"],
                "endSec": s["end_sec"],
                "timestamp": s["timestamp"],
                "deepUrl": s["url"],
                "text": s["text"],
            }
            for s in raw_segs
        ]
        source_label = "离线 FunASR 语音转写" if used_asr else "B站 CC 字幕"
        return {
            "bvid": info["bvid"],
            "title": info["title"],
            "uploader": info["uploader"],
            "desc": info["desc"],
            "durationLabel": format_mmss(info["duration"]),
            "playCount": "",
            "url": info["url"],
            "subtitleCount": len(subs),
            "subtitleStatus": f"已通过{source_label}获取 {len(subs)} 句字幕，切分为 {len(segments)} 段。",
            "segments": segments,
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/bilibili/verify")
def verify_bili(x_bili_cookie: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    try:
        nav = _bili_get_json(
            "https://api.bilibili.com/x/web-interface/nav",
            user_cookie=_sanitize_cookie(x_bili_cookie),
        )
        d = nav.get("data") or {}
        is_login = bool(d.get("isLogin"))
        uname = d.get("uname") if is_login else None
        return {
            "reachable": True,
            "isLogin": is_login,
            "uname": uname,
            "message": f"B站登录态有效（{uname}）" if is_login else "接口可连通（当前为匿名访客态）",
        }
    except Exception as exc:
        return {"reachable": False, "isLogin": False, "message": f"无法连通 B站接口：{exc}"}


@app.post("/api/bilibili/qrcode/generate")
def bilibili_qrcode_generate() -> Dict[str, Any]:
    """调用独立模块 script/bili_qr_login.py 生成 B站扫码登录二维码。"""
    from script.bili_qr_login import generate_qr_login

    try:
        return generate_qr_login()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"生成 B站登录二维码失败：{exc}") from exc


@app.get("/api/bilibili/qrcode/poll")
def bilibili_qrcode_poll(qrcodeKey: str = Query(...)) -> Dict[str, Any]:
    """调用独立模块 script/bili_qr_login.py 轮询 B站扫码登录状态。"""
    from script.bili_qr_login import poll_qr_login

    try:
        return poll_qr_login(qrcodeKey)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"轮询 B站扫码状态失败：{exc}") from exc


@app.get("/api/tieba/search")
def tieba_search(
    keyword: str = Query(...),
    platform: str = Query(default="all"),
    domain: str = Query(default="auto"),
) -> Dict[str, Any]:
    """复用仓库 script/web_search_pipeline.py 的 search_one_query 进行贴吧与专业社区检索。"""
    items: List[Dict[str, Any]] = []
    note = ""
    try:
        from script.web_search_pipeline import search_one_query

        if platform == "tieba":
            q = f"site:tieba.baidu.com {keyword}"
        else:
            dom_hint = "养花 园艺" if domain == "flower" else ("养鱼 水族" if domain == "fish" else "养鱼 养花")
            q = f"{keyword} {dom_hint} 贴吧"
        search_items, used_sources, errors = search_one_query(q, max_results=8)
        for i, r in enumerate(search_items or []):
            url = getattr(r, "url", "") or ""
            title = getattr(r, "title", "") or url
            snippet = getattr(r, "snippet", "") or ""
            provider = getattr(r, "provider", "web_search") or "web_search"
            if url and url.startswith(("http://", "https://")):
                items.append({
                    "id": f"web_{i}",
                    "platform": "tieba" if "tieba.baidu.com" in url else "forum",
                    "platformLabel": "百度贴吧" if "tieba.baidu.com" in url else "专业社区",
                    "title": title,
                    "url": url,
                    "author": provider,
                    "snippet": snippet,
                    "domain": "flower" if domain == "flower" else "fish",
                })
        if not items and errors:
            note = "；".join(f"{k}: {v}" for k, v in errors.items())
    except Exception as exc:
        logger.warning("贴吧/社区检索失败: %s", exc)
        note = str(exc)
    return {"keyword": keyword, "platform": platform, "note": note, "items": items}


@app.post("/api/bilibili/ingest")
def ingest_bilibili_video(
    req: BilibiliIngestRequest,
    x_bili_cookie: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """拉取字幕分段并灌入 Chroma video_segments。"""
    if not re.fullmatch(r"BV[0-9A-Za-z]{10}", req.bvid):
        raise HTTPException(status_code=400, detail="无效的 BV 号")
    from script.process_videos import (
        DEFAULT_VIDEOS_DIR,
        save_segments,
        segment_subtitles,
    )

    safe_domain = "flower" if req.domain == "flower" else "fish"
    cookie = _sanitize_cookie(x_bili_cookie)
    try:
        info = _fetch_bilibili_info_with_cookie(req.bvid, cookie=cookie)
        subs, _used_asr = _get_bili_subtitles_with_asr(req.bvid, info["subtitles"], cookie=cookie)

        segments = segment_subtitles(
            subs,
            bvid=info["bvid"],
            title=info["title"],
            domain=safe_domain,
            base_url=info["url"],
            uploader=info["uploader"],
            desc=info["desc"],
            window_sec=req.window_sec,
        )
        out_path = save_segments(segments, DEFAULT_VIDEOS_DIR / info["bvid"])
        ingested_chroma = False
        chroma_message = ""
        try:
            from script.build_vector_store import ingest_videos
            from src import vector_store as vs
            from src.embedding_client import RemoteTextEmbedder

            client = vs.get_client()
            embedder = RemoteTextEmbedder(
                base_url=RUNTIME_SETTINGS["embeddingEndpoint"],
                model=RUNTIME_SETTINGS["embeddingModel"],
            )
            res = ingest_videos(DEFAULT_VIDEOS_DIR, safe_domain, embedder, client)
            ingested_chroma = True
            chroma_message = f"已入库 {res.get('upserted', 0)} 条新分段"
        except Exception as exc:
            ingested_chroma = False
            chroma_message = f"分段 JSONL 已保存，但向量入库未完成：{exc}"

        return {
            "ok": True,
            "bvid": info["bvid"],
            "title": info["title"],
            "chunksCreated": len(segments),
            "ingestedChroma": ingested_chroma,
            "outputPath": str(out_path),
            "message": chroma_message,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


_KB_JOBS: Dict[str, Dict[str, Any]] = {}
_KB_JOBS_LOCK = threading.Lock()
_KB_JOBS_MAX = 50


def _resolve_chroma_collection_name(collection: str) -> str:
    from src import vector_store as vs

    mapping = {
        "text_chunks": vs.TEXT_COLLECTION,
        "crawled_notes": vs.TEXT_COLLECTION,
        "video_segments": vs.VIDEO_COLLECTION,
        "images": vs.IMAGE_COLLECTION,
    }
    if collection not in mapping:
        raise HTTPException(status_code=400, detail=f"不支持的知识库集合：{collection}")
    return mapping[collection]


def _split_text_for_kb(raw_text: str, max_chars: int = 800) -> List[str]:
    cleaned = (raw_text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: List[str] = []
    buf = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            for i in range(0, len(para), max_chars):
                seg = para[i : i + max_chars].strip()
                if seg:
                    chunks.append(seg)
            continue
        if buf and len(buf) + 2 + len(para) > max_chars:
            chunks.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks


def _ingest_plain_text_chunks(
    *,
    title: str,
    content: str,
    domain: str,
    collection_key: str,
    source_path: str,
    source_type: str,
    parse_backend: str,
    chapter: str = "",
    citation_override: str = "",
    chunk_tokens: int = 512,
) -> List[Dict[str, Any]]:
    from src import vector_store as vs
    from src.embedding_client import RemoteTextEmbedder
    from src.rag_retriever import RAGRetriever

    safe_domain = "flower" if domain == "flower" else "fish"
    max_chars = max(240, min(2000, int(chunk_tokens) * 2))
    parts = _split_text_for_kb(content, max_chars=max_chars)
    if not parts:
        raise HTTPException(status_code=400, detail="内容为空，无法入库")

    embedder = RemoteTextEmbedder(
        base_url=str(RUNTIME_SETTINGS.get("embeddingEndpoint") or "http://localhost:8002/v1"),
        model=str(RUNTIME_SETTINGS.get("embeddingModel") or "Qwen3-Embedding-0.6B"),
    )
    embedder.health_check()
    vs.verify_fingerprint({
        "embedding_url": embedder.base_url,
        "text_model": embedder.model,
        "text_dim": embedder.dim,
    })

    vectors = embedder.encode(parts)
    client = vs.get_client()
    col = vs.get_collection(client, vs.TEXT_SPEC)

    now_day = time.strftime("%Y-%m-%d")
    now_ms = int(time.time() * 1000)
    ids: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    formatted: List[Dict[str, Any]] = []
    prefix = "note_" if collection_key == "crawled_notes" else "doc_"
    for idx, part in enumerate(parts):
        rid = prefix + hashlib.sha1(f"{title}:{now_ms}:{idx}:{part[:40]}".encode("utf-8")).hexdigest()[:20]
        meta = vs.clean_text_metadata({
            "source": source_path,
            "source_type": source_type,
            "parse_backend": parse_backend,
            "domain": safe_domain,
            "book": title,
            "chapter_path": [chapter] if chapter else [],
            "pages": [idx + 1] if len(parts) > 1 else [],
            "char_count": len(part),
            "token_est": max(1, round(len(part) / 1.8)),
        })
        meta["enabled"] = True
        meta["is_custom"] = True
        meta["created_at"] = now_day
        if citation_override:
            meta["citation_override"] = citation_override
        ids.append(rid)
        metadatas.append(meta)
        formatted.append(_format_kb_record("text_chunks", rid, part, meta))

    vs.upsert_batched(col, ids, vectors, metadatas, documents=parts)
    RAGRetriever.shared().invalidate_bm25()
    return formatted


def _record_kb_job(job: Dict[str, Any]) -> None:
    with _KB_JOBS_LOCK:
        _KB_JOBS[job["id"]] = dict(job)
        if len(_KB_JOBS) > _KB_JOBS_MAX:
            oldest = next(iter(_KB_JOBS))
            _KB_JOBS.pop(oldest, None)


def _update_kb_job(job_id: str, **updates: Any) -> None:
    with _KB_JOBS_LOCK:
        if job_id in _KB_JOBS:
            _KB_JOBS[job_id].update(updates)


def _run_book_ingest_job(
    job_id: str,
    book_path: Path,
    safe_domain: str,
    use_ocr: bool,
) -> None:
    """后台异步执行 PDF/EPUB 拆书与 Chroma 向量入库。"""
    try:
        stem = book_path.stem
        cmd = [
            sys.executable,
            str(REPO_ROOT / "script" / "process_books.py"),
            "--books",
            stem,
            "--force",
        ]
        env = dict(os.environ)
        if not use_ocr:
            env.pop("MINERU_API_TOKEN", None)
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"process_books.py 退出码 {proc.returncode}: {(proc.stdout or '')[-300:]}")

        book_out_dir = REPO_ROOT / "data" / "processed" / stem
        chunks_path = book_out_dir / "chunks.jsonl"
        if not chunks_path.is_file():
            raise RuntimeError(
                "书籍解析未产出有效分块（若为扫描版 PDF，请配置 MINERU_API_TOKEN 并开启 OCR 后重试）"
            )

        from script.build_vector_store import ingest_images, ingest_text
        from src import vector_store as vs
        from src.embedding_client import LocalImageEmbedder, RemoteTextEmbedder
        from src.rag_retriever import RAGRetriever

        embedder = RemoteTextEmbedder(
            base_url=str(RUNTIME_SETTINGS.get("embeddingEndpoint") or "http://localhost:8002/v1"),
            model=str(RUNTIME_SETTINGS.get("embeddingModel") or "Qwen3-Embedding-0.6B"),
        )
        embedder.health_check()
        vs.verify_fingerprint({
            "embedding_url": embedder.base_url,
            "text_model": embedder.model,
            "text_dim": embedder.dim,
        })
        client = vs.get_client()
        books = [(stem, book_out_dir)]
        text_res = ingest_text(books, safe_domain, embedder, client)
        img_upserted = 0
        try:
            image_embedder = LocalImageEmbedder()
            img_res = ingest_images(books, safe_domain, image_embedder, client)
            img_upserted = int(img_res.get("upserted", 0))
        except Exception as img_exc:
            logger.warning("书籍图片入库跳过（%s）: %s", stem, img_exc)

        RAGRetriever.shared().invalidate_bm25()
        upserted = int(text_res.get("upserted", 0))
        _update_kb_job(
            job_id,
            status="completed",
            chunksCreated=upserted,
            message=f"拆书与向量入库完成：新增文本 {upserted} 块、图片 {img_upserted} 张。",
        )
    except Exception as exc:
        logger.warning("后台书籍入库失败 (%s): %s", book_path.name, exc)
        _update_kb_job(
            job_id,
            status="failed",
            message=f"后台拆书入库失败：{exc}",
        )


@app.post("/api/kb/notes")
def create_kb_note(req: KbNoteCreateRequest) -> Dict[str, Any]:
    """将对话归档、手动粘贴文本直接编码写入 Chroma text_chunks。"""
    title = (req.title or "").strip() or "自定义养护笔记"
    content = (req.content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="笔记内容不能为空")
    col_key = "text_chunks" if req.collection == "text_chunks" else "crawled_notes"
    source_type = "txt" if col_key == "text_chunks" else "note"
    try:
        items = _ingest_plain_text_chunks(
            title=title,
            content=content,
            domain=req.domain,
            collection_key=col_key,
            source_path=f"manual://{title}",
            source_type=source_type,
            parse_backend=req.source_label or "手动录入 / 诊断归档",
            chapter=(req.chapter or "").strip(),
            citation_override=(req.citation or "").strip(),
            chunk_tokens=req.chunk_tokens,
        )
        return {
            "ok": True,
            "chunksCreated": len(items),
            "items": items,
            "message": f"已真实编码写入 Chroma（{len(items)} 条）。",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"向量入库失败：{exc}") from exc


@app.patch("/api/kb/items/{collection}/{item_id}")
def toggle_kb_item(
    collection: str,
    item_id: str,
    req: KbItemToggleRequest,
) -> Dict[str, Any]:
    """更新 Chroma 条目 metadata.enabled，使停用/启用真实作用于检索。"""
    from src import vector_store as vs
    from src.rag_retriever import RAGRetriever

    col_name = _resolve_chroma_collection_name(collection)
    client = vs.get_client()
    try:
        col = client.get_collection(col_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"集合 {col_name} 不存在") from exc

    got = col.get(ids=[item_id], include=["metadatas"])
    ids = got.get("ids") or []
    if not ids:
        raise HTTPException(status_code=404, detail=f"未找到条目 {item_id}")

    metas = got.get("metadatas") or [{}]
    meta = dict(metas[0] or {})
    meta["enabled"] = bool(req.enabled)
    col.update(ids=[item_id], metadatas=[meta])
    if col_name == vs.TEXT_COLLECTION:
        RAGRetriever.shared().invalidate_bm25()
    return {
        "ok": True,
        "id": item_id,
        "collection": collection,
        "enabled": bool(req.enabled),
    }


@app.delete("/api/kb/items/{collection}/{item_id}")
def delete_kb_item(collection: str, item_id: str) -> Dict[str, Any]:
    """从 Chroma 真实删除指定知识库条目。"""
    from src import vector_store as vs
    from src.rag_retriever import RAGRetriever

    col_name = _resolve_chroma_collection_name(collection)
    client = vs.get_client()
    try:
        col = client.get_collection(col_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"集合 {col_name} 不存在") from exc

    got = col.get(ids=[item_id], include=[])
    if not (got.get("ids") or []):
        raise HTTPException(status_code=404, detail=f"未找到条目 {item_id}")

    col.delete(ids=[item_id])
    if col_name == vs.TEXT_COLLECTION:
        RAGRetriever.shared().invalidate_bm25()
    return {"ok": True, "id": item_id, "collection": collection}


@app.get("/api/kb/jobs")
def list_kb_jobs() -> Dict[str, Any]:
    with _KB_JOBS_LOCK:
        jobs = list(reversed(list(_KB_JOBS.values())))
    return {"items": jobs}


@app.get("/api/kb/jobs/{job_id}")
def get_kb_job(job_id: str) -> Dict[str, Any]:
    with _KB_JOBS_LOCK:
        job = _KB_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


@app.post("/api/kb/upload-book")
async def upload_book(
    file: UploadFile = File(...),
    domain: str = Form("fish"),
    chunk_tokens: int = Form(512),
    use_ocr: bool = Form(False),
) -> Dict[str, Any]:
    """接收前端上传的新书籍：TXT/MD/SRT 立即入库，PDF/EPUB 落盘并后台异步拆书灌入 Chroma。"""
    safe_domain = "flower" if domain == "flower" else "fish"
    raw_dir = (DATA_ROOT / safe_domain).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "uploaded_book.txt").name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in {".pdf", ".epub", ".txt", ".md", ".srt"}:
        raise HTTPException(
            status_code=400,
            detail="仅支持 PDF / EPUB / TXT / MD / SRT 格式文件",
        )
    content = await file.read()
    if len(content) > 200 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="文件大小超过 200MB 限制")
    dest = (raw_dir / safe_name).resolve()
    if not dest.is_relative_to(raw_dir):
        raise HTTPException(status_code=400, detail="非法文件名")
    if dest.exists():
        stem = Path(safe_name).stem
        safe_name = f"{stem}_{int(time.time())}{suffix}"
        dest = (raw_dir / safe_name).resolve()
    dest.write_bytes(content)

    kind = suffix.lstrip(".")
    job_id = f"job_{int(time.time() * 1000)}"
    created_hms = time.strftime("%H:%M:%S")
    try:
        rel_saved = str(dest.relative_to(REPO_ROOT))
    except ValueError:
        rel_saved = str(dest)

    if suffix in {".txt", ".md"}:
        text = content.decode("utf-8", errors="ignore")
        try:
            items = _ingest_plain_text_chunks(
                title=dest.stem,
                content=text,
                domain=safe_domain,
                collection_key="text_chunks",
                source_path=rel_saved,
                source_type=kind,
                parse_backend=f"upload-{kind}",
                chunk_tokens=chunk_tokens,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"文本向量入库失败：{exc}") from exc
        job = {
            "id": job_id,
            "name": safe_name,
            "kind": kind,
            "domain": safe_domain,
            "chunkSize": chunk_tokens,
            "useOcr": use_ocr,
            "status": "completed",
            "chunksCreated": len(items),
            "message": f"已完成切分并真实写入 Chroma（{len(items)} 条）。",
            "createdAt": created_hms,
        }
        _record_kb_job(job)
        return {
            "ok": True,
            "status": "completed",
            "filename": safe_name,
            "savedTo": str(dest),
            "domain": safe_domain,
            "chunksCreated": len(items),
            "items": items,
            "job": job,
            "message": job["message"],
        }

    if suffix == ".srt":
        try:
            from script.build_vector_store import ingest_videos
            from script.process_videos import (
                DEFAULT_VIDEOS_DIR,
                parse_srt,
                save_segments,
                segment_subtitles,
            )
            from src import vector_store as vs
            from src.embedding_client import RemoteTextEmbedder

            subs = parse_srt(dest)
            segments = segment_subtitles(
                subs,
                bvid=dest.stem,
                title=dest.stem,
                domain=safe_domain,
                base_url="",
                window_sec=int(RUNTIME_SETTINGS.get("enableVideoWindowSec", 60) or 60),
            )
            if not segments:
                raise HTTPException(status_code=400, detail="SRT 字幕未能切分出有效分段")
            save_segments(segments, DEFAULT_VIDEOS_DIR / dest.stem)
            embedder = RemoteTextEmbedder(
                base_url=str(RUNTIME_SETTINGS.get("embeddingEndpoint") or "http://localhost:8002/v1"),
                model=str(RUNTIME_SETTINGS.get("embeddingModel") or "Qwen3-Embedding-0.6B"),
            )
            client = vs.get_client()
            res = ingest_videos(DEFAULT_VIDEOS_DIR, safe_domain, embedder, client)
            items = [
                _format_kb_record("video_segments", seg["segment_id"], seg["text"], vs.clean_video_metadata(seg))
                for seg in segments
            ]
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"SRT 字幕入库失败：{exc}") from exc
        job = {
            "id": job_id,
            "name": safe_name,
            "kind": "srt",
            "domain": safe_domain,
            "chunkSize": chunk_tokens,
            "useOcr": False,
            "status": "completed",
            "chunksCreated": int(res.get("upserted", len(items))),
            "message": f"SRT 字幕已切分为 {len(segments)} 段并写入 Chroma video_segments。",
            "createdAt": created_hms,
        }
        _record_kb_job(job)
        return {
            "ok": True,
            "status": "completed",
            "filename": safe_name,
            "savedTo": str(dest),
            "domain": safe_domain,
            "chunksCreated": len(items),
            "items": items,
            "job": job,
            "message": job["message"],
        }

    # PDF / EPUB：落盘后立即启动后台异步拆书 + 灌库线程
    job = {
        "id": job_id,
        "name": safe_name,
        "kind": kind,
        "domain": safe_domain,
        "chunkSize": chunk_tokens,
        "useOcr": use_ocr,
        "status": "processing",
        "chunksCreated": 0,
        "message": f"已保存至 {rel_saved}，后台正在执行拆书解析与向量入库…",
        "createdAt": created_hms,
    }
    _record_kb_job(job)
    worker = threading.Thread(
        target=_run_book_ingest_job,
        args=(job_id, dest, safe_domain, use_ocr),
        daemon=True,
    )
    worker.start()

    return {
        "ok": True,
        "status": "processing",
        "filename": safe_name,
        "savedTo": str(dest),
        "domain": safe_domain,
        "chunkTokens": chunk_tokens,
        "useOcr": use_ocr,
        "job": job,
        "message": job["message"],
    }


# 可选兼容挂载（前后端分离模式下默认关闭，按需通过环境变量开启）
if os.getenv("CAREMATE_MOUNT_GRADIO", "").strip() == "1":
    try:
        import gradio as gr
        from script.gradio_app import build_ui

        demo = build_ui()
        app = gr.mount_gradio_app(app, demo, path="/gradio")
        GRADIO_MOUNTED = True
    except Exception as exc:
        logger.warning("挂载 /gradio 失败: %s", exc)
        GRADIO_MOUNTED = False

if os.getenv("CAREMATE_SERVE_WEB_DIST", "1").strip() != "0" and WEB_DIST_DIR.exists():
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web_assets")
    src_assets_dir = WEB_DIST_DIR / "src" / "assets"
    if src_assets_dir.exists():
        app.mount("/src/assets", StaticFiles(directory=str(src_assets_dir)), name="web_src_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith(("api/", "gradio")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (WEB_DIST_DIR / full_path).resolve()
        if candidate.is_relative_to(WEB_DIST_DIR) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(WEB_DIST_DIR / "index.html")

    WEB_DIST_MOUNTED = True


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "7861")),
    )
