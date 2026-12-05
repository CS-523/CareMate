#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4.1 向量库的两个 Embedding 编码器封装。

1. :class:`RemoteTextEmbedder`：调用 swift deploy 部署的 Qwen3-Embedding 服务
   （OpenAI 兼容的 ``/v1/embeddings``）。该服务单条/请求，内部用线程池并发，
   带指数退避重试；灌库 7000+ 文本块时使用。

2. :class:`LocalImageEmbedder`：进程内加载 Chinese-CLIP-ViT-L/14，
   图片与查询文本编码到同一 768 维空间；模型统一从 **ModelScope** 下载
   （modelscope.snapshot_download，缓存 ~/.cache/modelscope）。
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import List, Optional, Sequence
from urllib.parse import urlparse


# Qwen3-Embedding 官方推荐的检索查询指令（仅查询侧使用；灌库文档不加指令）
DEFAULT_QUERY_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


# --------------------------------------------------------------------------- #
# 远程文本编码器：Qwen3-Embedding（swift deploy，HTTP）
# --------------------------------------------------------------------------- #

class RemoteTextEmbedder:
    """通过 OpenAI 兼容接口批量获取文本向量（多线程并发 + 重试）。"""

    def __init__(
        self,
        base_url: str = "http://localhost:8002/v1",
        model: str = "Qwen3-Embedding-0.6B",
        concurrency: int = 16,
        max_retries: int = 4,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.timeout = timeout
        self._client = None
        self._dim: Optional[int] = None

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI

            host = (urlparse(self.base_url).hostname or "").lower()
            http_client = (
                httpx.Client(trust_env=False, timeout=self.timeout)
                if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
                else None
            )
            self._client = OpenAI(
                api_key=os.environ.get("EMBEDDING_API_KEY", "EMPTY"),
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,  # 重试由本类统一控制（配合并发与退避）
                http_client=http_client,
            )
        return self._client

    def health_check(self) -> None:
        """探活：服务不可达时抛出带部署提示的异常。"""
        client = self._get_client()
        try:
            client.models.list()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"无法连接 Embedding 服务 {self.base_url}（{type(exc).__name__}）。\n"
                "请先部署：\n"
                "  CUDA_VISIBLE_DEVICES=1 swift deploy \\\n"
                f"    --model {self.model} --task_type embedding \\\n"
                "    --infer_backend pt --host 0.0.0.0 --port 8002\n"
                "或用 --embedding-url 指定已部署的地址。"
            ) from exc

    @property
    def dim(self) -> int:
        if self._dim is None:
            vec = self.encode(["维度探测"])
            self._dim = len(vec[0])
        return self._dim

    def _encode_one(self, text: str) -> List[float]:
        client = self._get_client()
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = client.embeddings.create(model=self.model, input=text)
                return list(resp.data[0].embedding)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                # 429/5xx/网络错误退避重试；其余错误直接抛
                message = str(exc)
                retryable = any(k in message for k in ("429", "500", "502", "503", "504"))
                if not retryable and attempt == 0:
                    # 连接类异常 openai 会包成 APITimeoutError/APIConnectionError
                    name = type(exc).__name__
                    retryable = "Timeout" in name or "Connection" in name
                if not retryable:
                    break
                time.sleep(min(0.5 * (2 ** attempt), 8.0))
        raise RuntimeError(f"文本编码失败：{text[:40]!r} -> {last_error}")

    def encode(
        self,
        texts: Sequence[str],
        instruction: Optional[str] = None,
        progress_every: int = 200,
    ) -> List[List[float]]:
        """批量编码，返回与 ``texts`` 同序的向量列表。

        instruction 非空时按 Qwen3 规范拼在每条文本前（仅查询用）。
        """
        if not texts:
            return []
        prepared = [f"{instruction}\n{t}" if instruction else t for t in texts]
        results: List[Optional[List[float]]] = [None] * len(prepared)
        done = 0
        lock = threading.Lock()

        from concurrent.futures import ThreadPoolExecutor

        def _work(index: int, text: str) -> None:
            nonlocal done
            results[index] = self._encode_one(text)
            with lock:
                done += 1
                if progress_every and done % progress_every == 0:
                    print(f"  已编码 {done}/{len(prepared)}")

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            list(pool.map(_work, range(len(prepared)), prepared))
        return [r for r in results if r is not None]


# --------------------------------------------------------------------------- #
# 本地图片编码器：Chinese-CLIP（ModelScope 下载，进程内 GPU 推理）
# --------------------------------------------------------------------------- #

def _resolve_modelscope_path(model_id: str) -> str:
    """解析模型到本地快照目录：优先本地缓存（离线可用），再走网络下载。"""
    # 1) 直接按 ModelScope 缓存布局找：$MODELSCOPE_CACHE/models/<org>--<name>/snapshots/<rev>
    cache_root = os.environ.get("MODELSCOPE_CACHE", os.path.expanduser("~/.cache/modelscope"))
    slug = model_id.replace("/", "--")
    snapshots_dir = os.path.join(cache_root, "models", slug, "snapshots")
    if os.path.isdir(snapshots_dir):
        revs = sorted(os.listdir(snapshots_dir), reverse=True)
        for rev in revs:
            rev_dir = os.path.join(snapshots_dir, rev)
            # 快照目录下必须有权重文件才算完整缓存
            if os.path.isdir(rev_dir) and any(
                f.endswith((".bin", ".pt", ".safetensors"))
                for f in os.listdir(rev_dir)
            ):
                return rev_dir

    # 2) 走 ModelScope（先尝试离线模式，再在线下载）
    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "需要 modelscope 来下载图片模型，请先安装：pip install modelscope"
        ) from exc
    try:
        return snapshot_download(model_id, local_files_only=True)
    except TypeError:
        # 老版本 modelscope 无 local_files_only 参数
        return snapshot_download(model_id)


def _pick_freest_gpu() -> Optional[int]:
    """用 nvidia-smi 选当前显存占用最少的 GPU；失败返回 None（沿用默认）。"""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            timeout=10,
            text=True,
        )
    except Exception:  # noqa: BLE001
        return None
    cards = []
    for line in output.strip().splitlines():
        try:
            idx, used = line.strip().split(",")
            cards.append((int(used), int(idx)))
        except ValueError:
            continue
    if not cards:
        return None
    return min(cards)[1]


class LocalImageEmbedder:
    """Chinese-CLIP-ViT-L/14 图片/文本编码器，768 维，进程内推理。"""

    def __init__(
        self,
        model_id: str = "AI-ModelScope/chinese-clip-vit-large-patch14",
        device: Optional[str] = None,
        batch_size: int = 32,
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self._device = device
        self._model = None
        self._processor = None

    @property
    def device(self) -> str:
        if self._device is None:
            if not _cuda_available():
                self._device = "cpu"
            elif os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
                # CUDA_VISIBLE_DEVICES 已将可见 GPU 重映射为 0 起步，不能直接用 nvidia-smi 物理卡号
                self._device = "cuda:0"
            else:
                import torch

                gpu = _pick_freest_gpu()
                if gpu is not None and gpu < torch.cuda.device_count():
                    self._device = f"cuda:{gpu}"
                else:
                    self._device = "cuda:0"
        return self._device

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        # 统一从 ModelScope 取模型；本地路径或已缓存快照直接加载
        local_path = self.model_id
        if not os.path.isdir(local_path):
            print(f"从 ModelScope 加载图片模型 {self.model_id} → {self.device}")
            local_path = _resolve_modelscope_path(self.model_id)

        self._model = ChineseCLIPModel.from_pretrained(
            local_path, torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32
        ).to(self.device).eval()
        self._processor = ChineseCLIPProcessor.from_pretrained(local_path)

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        return int(self._model.config.projection_dim)

    def encode_images(self, image_paths: Sequence[str]) -> List[List[float]]:
        """批量编码本地图片；不可读图片抛异常由调用方计数跳过。"""
        import torch
        from PIL import Image

        if not image_paths:
            return []
        self._ensure_loaded()
        vectors: List[List[float]] = []

        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = list(image_paths[start : start + self.batch_size])
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self._processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                embeds = self._model.get_image_features(**inputs)
            vectors.extend(_to_float_lists(embeds))
            if (start // self.batch_size + 1) % 10 == 0:
                print(f"  已编码图片 {min(start + self.batch_size, len(image_paths))}/{len(image_paths)}")
        return vectors

    def encode_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """编码文本（图片检索的查询侧；图注文本也可使用）。"""
        import torch

        if not texts:
            return []
        self._ensure_loaded()
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            inputs = self._processor(text=batch, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                # transformers 4.57 的 get_text_features 因 pooler=None 有缺陷，
                # 直接取文本最后一层 [ CLS ]（位置 0）再过投影层，与其文档语义一致
                text_outputs = self._model.text_model(**inputs)
                cls_state = text_outputs.last_hidden_state[:, 0, :]
                embeds = self._model.text_projection(cls_state)
            vectors.extend(_to_float_lists(embeds))
        return vectors

    def encode_query(self, text: str) -> List[float]:
        return self.encode_texts([text])[0]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _to_float_lists(tensor) -> List[List[float]]:
    return [list(map(float, row)) for row in tensor.detach().cpu().tolist()]
