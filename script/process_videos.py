#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B 站 / 本地教学视频处理流水线：拉取字幕或解析本地字幕 → 时间窗口分段 → 可选关键帧 VLM 描述 → 灌入 video_segments。

用法：
    # 1) 处理单个 B 站视频（拉取 CC 字幕并分段，同时灌库）
    python script/process_videos.py --bvid BV1xx411c7mD --domain fish --ingest

    # 2) 处理本地字幕 JSON/SRT 文件（不依赖网络）
    python script/process_videos.py --srt demo.srt --title "金鱼白点病防治" --domain fish --bvid BVdemo001 --ingest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_VIDEOS_DIR = REPO_ROOT / "data" / "processed_videos"

_BILI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/",
}


def format_mmss(sec: float) -> str:
    total = max(0, int(sec))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _http_json(url: str, timeout: float = 15.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers=_BILI_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_bilibili_info_and_subtitles(bvid: str) -> Dict[str, Any]:
    """通过 B 站公开接口获取视频元信息与 CC 字幕列表。"""
    view = _http_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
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
        player = _http_json(f"https://api.bilibili.com/x/player/v2?bvid={bvid}&cid={cid}")
        sub_list = ((player.get("data") or {}).get("subtitle") or {}).get("subtitles") or []
        if sub_list:
            sub_url = sub_list[0].get("subtitle_url", "")
            if sub_url.startswith("//"):
                sub_url = "https:" + sub_url
            if sub_url:
                sub_json = _http_json(sub_url)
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


def parse_srt(srt_path: Path) -> List[Dict[str, Any]]:
    """解析标准 SRT 字幕文件为 [{start, end, text}, ...]。"""
    raw = srt_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    items: List[Dict[str, Any]] = []
    ts_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
    )

    def _to_sec(h: str, m: str, s: str, ms: str) -> float:
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = ts_re.search(lines[0]) or ts_re.search(lines[1])
        if not m:
            continue
        ts_idx = 0 if ts_re.search(lines[0]) else 1
        text = " ".join(lines[ts_idx + 1 :]).strip()
        if not text:
            continue
        items.append({
            "start": _to_sec(*m.groups()[:4]),
            "end": _to_sec(*m.groups()[4:]),
            "text": text,
        })
    return items


def segment_subtitles(
    subtitles: List[Dict[str, Any]],
    *,
    bvid: str,
    title: str,
    domain: str,
    base_url: str,
    uploader: str = "",
    desc: str = "",
    window_sec: int = 60,
    overlap_sec: int = 10,
) -> List[Dict[str, Any]]:
    """把逐句字幕合并为约 window_sec 秒的检索分段，附带时间戳直达链接。"""
    if not subtitles:
        if not desc:
            return []
        seg_id = "vid_" + hashlib.sha1(f"{bvid}#0".encode("utf-8")).hexdigest()[:20]
        return [{
            "segment_id": seg_id,
            "bvid": bvid,
            "title": title,
            "domain": domain,
            "uploader": uploader,
            "source": base_url,
            "url": base_url,
            "start_sec": 0,
            "end_sec": 0,
            "timestamp": "00:00-00:00",
            "keyframe_path": "",
            "text": f"【{title}】\n{desc}".strip(),
        }]

    segments: List[Dict[str, Any]] = []
    n = len(subtitles)
    i = 0
    step_anchor = 0
    while i < n:
        win_start = subtitles[i]["start"]
        win_end_limit = win_start + window_sec
        texts: List[str] = []
        actual_end = subtitles[i]["end"]
        j = i
        while j < n and subtitles[j]["start"] <= win_end_limit:
            t = (subtitles[j].get("text") or "").strip()
            if t:
                texts.append(t)
            actual_end = max(actual_end, subtitles[j]["end"])
            j += 1

        joined = " ".join(texts).strip()
        if joined:
            start_i = int(win_start)
            end_i = max(start_i, int(actual_end))
            ts_label = f"{format_mmss(start_i)}-{format_mmss(end_i)}"
            sep = "&" if "?" in base_url else "?"
            deep_url = f"{base_url}{sep}t={start_i}" if base_url else ""
            seg_id = "vid_" + hashlib.sha1(
                f"{bvid}#{start_i}#{end_i}".encode("utf-8")
            ).hexdigest()[:20]
            segments.append({
                "segment_id": seg_id,
                "bvid": bvid,
                "title": title,
                "domain": domain,
                "uploader": uploader,
                "source": base_url or bvid,
                "url": deep_url,
                "start_sec": start_i,
                "end_sec": end_i,
                "timestamp": ts_label,
                "keyframe_path": "",
                "text": f"【{title}｜{ts_label}】{joined}",
            })

        if j >= n:
            break
        next_start = max(win_start + 1.0, actual_end - overlap_sec)
        while step_anchor < n and subtitles[step_anchor]["start"] < next_start:
            step_anchor += 1
        i = max(i + 1, min(step_anchor, j))
    return segments


def attach_keyframes_with_vlm(
    segments: List[Dict[str, Any]],
    video_path: Path,
    out_dir: Path,
    use_vlm: bool = True,
) -> None:
    """若提供本地视频文件且系统有 ffmpeg，按分段中点抽帧并用 VLM 生成画面描述。"""
    if not video_path or not video_path.exists():
        return
    kf_dir = out_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    for seg in segments:
        mid = max(0, (int(seg["start_sec"]) + int(seg["end_sec"])) // 2)
        kf_file = kf_dir / f"kf_{mid}.jpg"
        if not kf_file.exists():
            cmd = [
                "ffmpeg", "-y", "-ss", str(mid), "-i", str(video_path),
                "-frames:v", "1", "-q:v", "3", str(kf_file),
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode != 0 or not kf_file.exists():
                continue
        seg["keyframe_path"] = str(kf_file)
        if use_vlm:
            try:
                from src.orchestrator.vision import vlm_describe_image
                desc = (vlm_describe_image(str(kf_file)) or "").strip()
                if desc:
                    seg["text"] = f"{seg['text']}\n[画面要点] {desc}"
            except Exception:  # noqa: BLE001
                pass


def save_segments(segments: List[Dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "segments.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for seg in segments:
            f.write(json.dumps(seg, ensure_ascii=False) + "\n")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="B 站/本地教学视频处理与 video_segments 灌库")
    parser.add_argument("--bvid", default="", help="B 站 BV 号，如 BV1xx411c7mD")
    parser.add_argument("--srt", type=Path, default=None, help="本地 SRT 字幕路径")
    parser.add_argument("--video", type=Path, default=None, help="可选本地视频路径（用于抽关键帧）")
    parser.add_argument("--title", default="", help="视频标题（本地字幕模式必填）")
    parser.add_argument("--domain", choices=["fish", "flower"], required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    parser.add_argument("--window-sec", type=int, default=60)
    parser.add_argument("--ingest", action="store_true", help="处理后立即灌入 Chroma video_segments")
    parser.add_argument("--embedding-url", default="http://localhost:8002/v1")
    parser.add_argument("--model", default="Qwen3-Embedding-0.6B")
    args = parser.parse_args()

    if args.srt:
        bvid = args.bvid or args.srt.stem
        title = args.title or args.srt.stem
        subs = parse_srt(args.srt)
        base_url = f"https://www.bilibili.com/video/{bvid}" if args.bvid else ""
        segments = segment_subtitles(
            subs, bvid=bvid, title=title, domain=args.domain,
            base_url=base_url, window_sec=args.window_sec,
        )
    elif args.bvid:
        info = fetch_bilibili_info_and_subtitles(args.bvid)
        bvid = info["bvid"]
        segments = segment_subtitles(
            info["subtitles"],
            bvid=bvid,
            title=args.title or info["title"],
            domain=args.domain,
            base_url=info["url"],
            uploader=info["uploader"],
            desc=info["desc"],
            window_sec=args.window_sec,
        )
    else:
        parser.error("请至少提供 --bvid 或 --srt")
        return 2

    vid_dir = args.out_dir / bvid
    if args.video:
        attach_keyframes_with_vlm(segments, args.video, vid_dir)
    out_path = save_segments(segments, vid_dir)
    print(f"已生成 {len(segments)} 条视频分段：{out_path}")

    if args.ingest and segments:
        from script.build_vector_store import ingest_videos
        from src.embedding_client import RemoteTextEmbedder
        from src import vector_store as vs

        client = vs.get_client()
        embedder = RemoteTextEmbedder(base_url=args.embedding_url, model=args.model)
        summary = ingest_videos(args.out_dir, args.domain, embedder, client)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
