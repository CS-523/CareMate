# -*- coding: utf-8 -*-
"""Gradio 对话界面：多模态 RAG + Agent 智能养护助手（薄入口）。

阶段三起，注册/工具授权/检索分流/策略调度/上下文绑定全部由编排层统一的
:class:`~src.orchestrator.AgentRuntime` 收口（与 CLI 共用核心业务编排）。
本文件只负责：

- 入口适配：界面领域选项 → 领域 id（``_DOMAIN_MAP``）；
- 交互：把 Runtime 的纯 dict 状态事件转成 Gradio 的流式 yield；
- 渲染：文字答案 + 书籍图鉴画廊、来源侧边栏、上传图片消息拆分与异常兜底。

启动
----
    /remote-home/LLM/miniconda3/envs/swift/bin/python script/gradio_app.py
    # 自定义端口：... --port 7861
浏览器打开 http://<服务器IP>:7860
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr  # noqa: E402

from src.log_setup import configure_logging  # noqa: E402
from src.react_agent import ChatLLM  # noqa: E402
from src.orchestrator import AgentRuntime, GRADIO_ENTRY  # noqa: E402

_LOGGER = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 入口适配：领域选项映射 + Gradio 运行时（最小工具授权 + 确定性分流策略）
# --------------------------------------------------------------------------- #

# 界面领域选项 → 注册中心领域 id；"自动"为 None（general 兜底，不过滤）
_DOMAIN_MAP = {"自动": None, "养鱼": "fish", "养花": "flower"}
_DEFAULT_SOURCES_MD = "_发送问题后，这里会展示本次检索命中的书籍来源或网页链接。_"


def _build_runtime() -> AgentRuntime:
    """构造 Gradio 入口运行时：最小工具授权 + 确定性分流（不启用 LLM 路由/记忆）。"""
    return AgentRuntime(
        ChatLLM(max_tokens=1024, timeout=120),
        config=GRADIO_ENTRY,
        enable_llm_router=False,
        max_history_messages=0,
    )


_RUNTIME = _build_runtime()


# --------------------------------------------------------------------------- #
# 对话区内嵌书籍图鉴：launch 授权目录与消息渲染（纯 UI 关注点）
# --------------------------------------------------------------------------- #

PROCESSED_ROOT = REPO_ROOT / "data" / "processed"  # 书籍图片根目录，供 launch 授权访问


def _gallery_items(images: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """把检索到的书籍图鉴转成 Gradio Gallery 的 (路径, 图注) 列表。"""
    items: List[Tuple[str, str]] = []
    for i, im in enumerate(images, 1):
        caption = (
            f"图鉴 {i}｜{im['caption']}｜{im['cite']}"
            f"（相似度 {im['score']:.2f}）"
        )
        items.append((im["path"], caption))
    return items


def _assistant_messages(
    answer: str,
    images: List[Dict[str, Any]],
    safety_warnings: List[str] = (),
) -> List[Dict[str, Any]]:
    """组装助手文字回答；高风险场景在文首露出安全提示，命中图鉴时在文末附目录。"""
    text = answer or ""
    if safety_warnings:
        text = (
            "⚠️ **安全提示**\n"
            + "\n".join(f"- {rule}" for rule in safety_warnings)
            + "\n\n---\n\n"
            + text
        )
    if images:
        notes = [
            f"{i}. {im['caption']} — {im['cite']}（相似度 {im['score']:.2f}）"
            for i, im in enumerate(images, 1)
        ]
        text = (
            f"{text}\n\n---\n📷 **已匹配 {len(images)} 张相关书籍图鉴**"
            "（详见右侧「相关书籍图鉴」栏，点击可放大）：\n"
            + "\n".join(notes)
        )
    return [{"role": "assistant", "content": text}]


# --------------------------------------------------------------------------- #
# 多轮历史处理（界面历史 → 纯文本上下文；业务记忆归 Runtime/UI 各自所有）
# --------------------------------------------------------------------------- #


def _history_text(history: List[Dict[str, Any]]) -> str:
    """把界面历史转成纯文本对话上下文（图片消息只保留占位，不读图）。"""
    lines: List[str] = []
    for msg in history[:-1]:  # 最后一条是刚加入的当前问题（文字）
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, dict) and "path" in content:
            # 用户上传的图 / 助手附的书籍图鉴：仅用户图保留占位
            text = "[用户上传了图片]" if role == "user" else ""
        else:
            text = str(content or "")
        if not text.strip():
            continue
        prefix = "用户" if role == "user" else "助手"
        lines.append(f"{prefix}：{text}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Gradio 事件：参数适配 → 调 Runtime → 把事件/结果渲染成界面更新
# --------------------------------------------------------------------------- #


def respond(
    message: str,
    history: Optional[List[Dict[str, Any]]],
    image: Optional[str],
    allow_web: bool,
    domain_label: str,
    request: Optional[gr.Request] = None,
):
    history = list(history or [])
    message = (message or "").strip()
    if not message and not image:
        yield (
            history,
            gr.update(),
            gr.update(),
            "请输入问题或上传图片后再发送。",
            gr.update(),
            gr.update(),
            gr.update(interactive=True),
            gr.update(interactive=False),
        )
        return
    if not message:
        message = "请帮我诊断这张图片。"

    domain = _DOMAIN_MAP.get(domain_label)
    session_id = getattr(request, "session_hash", None) or "gradio"

    # 1) 界面先展示用户消息（messages 格式一条消息只支持单个文本或单个文件，
    #    上传图片时拆成"图片 + 文字"两条用户消息，文字放最后以便历史拼接）
    if image:
        user_messages: List[Dict[str, Any]] = [
            {"role": "user", "content": {"path": image, "alt_text": "用户上传图片"}},
            {"role": "user", "content": message},
        ]
    else:
        user_messages = [{"role": "user", "content": message}]

    base_history = history + user_messages
    pending_msg = {"role": "assistant", "content": "⏳ 正在分析，请稍候 …"}

    # 立即清空输入框与图片、锁定发送按钮、启用停止按钮，并在对话区展示处理中占位
    yield (
        base_history + [pending_msg],
        "",
        None,
        "正在分析，请稍候 …",
        gr.update(),
        gr.update(value=[], visible=False),
        gr.update(interactive=False),
        gr.update(interactive=True),
    )

    # 2) 业务编排全部交给 Runtime；这里只做参数适配、历史文本化与异常兜底
    history_text = _history_text(base_history)
    result = None
    try:
        for event in _RUNTIME.run_deterministic_events(
            text=message,
            session_id=session_id,
            domain=domain,
            allow_web=allow_web,
            image_path=image,
            history_text=history_text,
        ):
            # 3) 状态事件 → 界面流式提示；末尾结果事件 → 渲染答案与图鉴
            if event.get("kind") == "status":
                status_text = event["text"]
                yield (
                    base_history + [{"role": "assistant", "content": f"⏳ {status_text}"}],
                    gr.update(),
                    gr.update(),
                    status_text,
                    _format_citations(event["citations"]),
                    gr.update(),
                    gr.update(interactive=False),
                    gr.update(interactive=True),
                )
            elif event.get("kind") == "result":
                result = event["result"]
    except Exception as exc:  # noqa: BLE001 - 向界面返回可读错误，避免状态卡死
        _LOGGER.exception("Gradio 问答处理失败")
        err_msg = (
            f"抱歉，处理请求时发生异常：`{type(exc).__name__}: {exc}`\n\n"
            "请确认本地大模型与向量库服务已启动，或稍后重试。"
        )
        yield (
            base_history + [{"role": "assistant", "content": err_msg}],
            gr.update(),
            gr.update(),
            f"请求失败：{type(exc).__name__}",
            gr.update(),
            gr.update(value=[], visible=False),
            gr.update(interactive=True),
            gr.update(interactive=False),
        )
        return

    if result is None:
        yield (
            base_history + [{"role": "assistant", "content": "抱歉，未能生成有效回答，请稍后重试。"}],
            gr.update(),
            gr.update(),
            "未获取到结果，请重试。",
            gr.update(),
            gr.update(value=[], visible=False),
            gr.update(interactive=True),
            gr.update(interactive=False),
        )
        return

    final_history = base_history + _assistant_messages(
        result.answer, result.display_images, result.safety_warnings
    )
    gallery_items = _gallery_items(result.display_images)
    tail = f"（另附 {len(gallery_items)} 张书籍图鉴）" if gallery_items else ""
    yield (
        final_history,
        gr.update(),
        gr.update(),
        f"完成。{tail}",
        _format_citations(result.citations),
        gr.update(value=gallery_items, visible=bool(gallery_items)),
        gr.update(interactive=True),
        gr.update(interactive=False),
    )


def _format_citations(citations: List[str]) -> str:
    if not citations:
        return "_本次未产生直接检索来源（Agent 可能在回答中引用了其他来源）。_"
    lines = ["**本次直接检索来源：**"]
    seen = set()
    for c in citations:
        if c not in seen:
            seen.add(c)
            lines.append(f"- {c}")
    return "\n".join(lines)


def clear_all():
    return (
        [],
        "",
        None,
        "就绪。",
        _DEFAULT_SOURCES_MD,
        gr.update(value=[], visible=False),
        gr.update(interactive=True),
        gr.update(interactive=False),
    )


def stop_generation():
    return "已停止生成。", gr.update(interactive=True), gr.update(interactive=False)


# --------------------------------------------------------------------------- #
# 界面
# --------------------------------------------------------------------------- #

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="多模态 RAG + Agent 智能养护助手", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🐟🌸 多模态 RAG + Agent 智能养护助手\n"
            "支持**文字提问**和**上传病鱼/病花图片诊断**，可多轮追问。"
            "答案基于 7 本养鱼养花书籍知识库，标注书名·章节·页码来源；"
            "书籍能回答的问题会在右侧**附上相关图鉴图片**。"
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="对话",
                    type="messages",
                    height=520,
                    show_copy_button=True,
                )
                msg_box = gr.Textbox(
                    placeholder="描述你的问题，例如：七彩神仙鱼发黑缩鳍拒食怎么办？（Enter 发送）",
                    show_label=False,
                    autofocus=True,
                )
                with gr.Row():
                    submit_btn = gr.Button("发送", variant="primary", scale=2)
                    stop_btn = gr.Button("停止", variant="stop", scale=1, interactive=False)
                    clear_btn = gr.Button("清空对话", scale=1)
            with gr.Column(scale=1):
                domain_radio = gr.Radio(
                    choices=["自动", "养鱼", "养花"],
                    value="自动",
                    label="领域",
                    info="图片检索时可限定领域",
                )
                web_checkbox = gr.Checkbox(
                    value=False,
                    label="允许联网搜索",
                    info="知识库不足时联网抓取（速度更慢）",
                )
                image_input = gr.Image(
                    type="filepath",
                    label="上传图片（可选）",
                    sources=["upload", "clipboard"],
                    height=190,
                )
                status_box = gr.Textbox(
                    label="状态",
                    value="就绪。",
                    lines=2,
                    interactive=False,
                )
                sources_box = gr.Markdown(_DEFAULT_SOURCES_MD)
                gallery = gr.Gallery(
                    label="相关书籍图鉴",
                    columns=2,
                    height=280,
                    object_fit="contain",
                    visible=False,
                )

        gr.Examples(
            label="示例问题（点击填入）",
            examples=[
                ["七彩神仙鱼发黑缩鳍拒食怎么办？", None, False, "养鱼"],
                ["绿萝叶子发黄怎么处理？", None, False, "养花"],
                ["100升水体的鱼缸下盐千分之三需要多少克盐？", None, False, "养鱼"],
                ["蝴蝶兰花期后怎么修剪和养护？", None, True, "养花"],
            ],
            inputs=[msg_box, image_input, web_checkbox, domain_radio],
        )

        outputs = [
            chatbot,
            msg_box,
            image_input,
            status_box,
            sources_box,
            gallery,
            submit_btn,
            stop_btn,
        ]
        inputs = [msg_box, chatbot, image_input, web_checkbox, domain_radio]

        submit_event = submit_btn.click(respond, inputs=inputs, outputs=outputs)
        enter_event = msg_box.submit(respond, inputs=inputs, outputs=outputs)
        stop_btn.click(
            stop_generation,
            outputs=[status_box, submit_btn, stop_btn],
            cancels=[submit_event, enter_event],
        )
        clear_btn.click(
            clear_all,
            outputs=outputs,
            cancels=[submit_event, enter_event],
        )
    return demo


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Gradio 对话界面")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="生成 gradio 公网分享链接")
    args = parser.parse_args()
    demo = build_ui()
    demo.queue(default_concurrency_limit=2)
    demo.launch(server_name=args.host, server_port=args.port,
                share=args.share, show_api=False,
                allowed_paths=[str(PROCESSED_ROOT)])


if __name__ == "__main__":
    main()
