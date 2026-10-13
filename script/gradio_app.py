# -*- coding: utf-8 -*-
"""Gradio 对话界面：多模态 RAG + Agent 智能养护助手（薄入口）。

阶段三起，注册/工具授权/检索分流/策略调度/上下文绑定全部由编排层统一的
:class:`~src.orchestrator.AgentRuntime` 收口（与 CLI 共用核心业务编排）。
本文件只负责：

- 入口适配：界面领域选项 → 领域 id（``_DOMAIN_MAP``）；
- 交互：把 Runtime 的纯 dict 状态事件转成 Gradio 的流式 yield；
- 渲染：文字答案 + 书籍图鉴消息组装、来源侧边栏、上传图片消息拆分。

启动
----
    /remote-home/LLM/miniconda3/envs/swift/bin/python script/gradio_app.py
    # 自定义端口：... --port 7861
浏览器打开 http://<服务器IP>:7860
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr  # noqa: E402

from src.log_setup import configure_logging  # noqa: E402
from src.react_agent import ChatLLM  # noqa: E402
from src.orchestrator import AgentRuntime, GRADIO_ENTRY  # noqa: E402

# --------------------------------------------------------------------------- #
# 入口适配：领域选项映射 + Gradio 运行时（最小工具授权 + 确定性分流策略）
# --------------------------------------------------------------------------- #

# 界面领域选项 → 注册中心领域 id；"自动"为 None（general 兜底，不过滤）
_DOMAIN_MAP = {"自动": None, "养鱼": "fish", "养花": "flower"}


def _domain_ids(domain_label: str) -> List[str]:
    """纯 UI 适配：界面选项 → 领域 id 列表（不触碰注册中心）。"""
    domain_id = _DOMAIN_MAP.get(domain_label)
    return [domain_id] if domain_id else []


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


def _assistant_messages(answer: str, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """文字答案 + 图鉴图片组装成多条 assistant 消息。

    Gradio 5.50 的 messages 格式中一条消息只支持单个 str 或单个 FileMessage，
    因此图片每条单独成消息，图注/书名/相似度放进 alt_text。
    """
    messages: List[Dict[str, Any]] = [{"role": "assistant", "content": answer}]
    for i, im in enumerate(images, 1):
        alt = (f"相关图鉴 {i}｜{im['caption']}｜{im['cite']}"
               f"（图文相似度 {im['score']:.2f}）")
        messages.append({
            "role": "assistant",
            "content": {"path": im["path"], "alt_text": alt},
        })
    return messages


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
    history: List[Dict[str, Any]],
    image: Optional[str],
    allow_web: bool,
    domain_label: str,
):
    message = (message or "").strip()
    if not message and not image:
        yield history, "请输入问题或上传图片后再发送。", ""
        return
    if not message:
        message = "请帮我诊断这张图片。"

    domain = _DOMAIN_MAP.get(domain_label)

    # 1) 界面先展示用户消息（messages 格式一条消息只支持单个文本或单个文件，
    #    上传图片时拆成"图片 + 文字"两条用户消息，文字放最后以便历史拼接）
    if image:
        user_messages: List[Dict[str, Any]] = [
            {"role": "user", "content": {"path": image, "alt_text": "用户上传图片"}},
            {"role": "user", "content": message},
        ]
    else:
        user_messages = [{"role": "user", "content": message}]
    history = history + user_messages
    yield history, "正在分析，请稍候 …", ""

    # 2) 业务编排全部交给 Runtime；这里只做参数适配与历史文本化
    history_text = _history_text(history)
    result = None
    for event in _RUNTIME.run_deterministic_events(
        text=message,
        session_id="gradio",
        domain=domain,
        allow_web=allow_web,
        image_path=image,
        history_text=history_text,
    ):
        # 3) 状态事件 → 界面流式提示；末尾结果事件 → 渲染答案与图鉴
        if event.get("kind") == "status":
            yield history, event["text"], _format_citations(event["citations"])
        elif event.get("kind") == "result":
            result = event["result"]

    history = history + _assistant_messages(result.answer, result.display_images)
    tail = f"（另附 {len(result.display_images)} 张书籍图鉴）" if result.display_images else ""
    yield history, f"完成。{tail}", _format_citations(result.citations)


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
    return [], None, "", ""


# --------------------------------------------------------------------------- #
# 界面
# --------------------------------------------------------------------------- #

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="多模态 RAG + Agent 智能养护助手", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🐟🌸 多模态 RAG + Agent 智能养护助手\n"
            "支持**文字提问**和**上传病鱼/病花图片诊断**，可多轮追问。"
            "答案基于 7 本养鱼养花书籍知识库，标注书名·章节·页码来源；"
            "书籍能回答的问题会在答案下**附上相关图鉴图片**。"
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="对话",
                    type="messages",
                    height=520,
                )
                with gr.Row():
                    msg_box = gr.Textbox(
                        scale=4,
                        placeholder="描述你的问题，例如：七彩神仙鱼发黑缩鳍拒食怎么办？",
                        show_label=False,
                        autofocus=True,
                    )
                    image_input = gr.Image(
                        type="filepath",
                        label="上传图片（可选）",
                        height=80,
                    )
                with gr.Row():
                    submit_btn = gr.Button("发送", variant="primary", scale=2)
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
                status_box = gr.Textbox(label="状态", value="就绪。", lines=2)
                sources_box = gr.Markdown()

        submit_event = submit_btn.click(
            respond,
            inputs=[msg_box, chatbot, image_input, web_checkbox, domain_radio],
            outputs=[chatbot, status_box, sources_box],
        ).then(
            lambda: ("", None),
            outputs=[msg_box, image_input],
        )
        msg_box.submit(
            respond,
            inputs=[msg_box, chatbot, image_input, web_checkbox, domain_radio],
            outputs=[chatbot, status_box, sources_box],
        ).then(
            lambda: ("", None),
            outputs=[msg_box, image_input],
        )
        clear_btn.click(
            clear_all,
            outputs=[chatbot, image_input, status_box, sources_box],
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
