# -*- coding: utf-8 -*-
"""Gradio 对话界面：多模态 RAG + Agent 智能养护助手。

功能
----
- 多轮文字问答（界面保留完整对话历史，随提问带给 Agent）
- 图片上传：先由 VLM（Qwen3-VL，swift deploy 端点）描述图片，
  再用描述到向量库检索文本与相似图片（方案 4.2 的跨模态路线），
  证据连同问题交给 Agent 诊断
- Agent 工具：经编排层注册中心按"领域 + 入口白名单"统一下发
  （本地知识库 search_text / search_image + 计算器）；
  勾选"允许联网搜索"后追加 web_search / web_deep_search / read_webpage / 百科，
  诚信与安全规则与 CLI 共用 src.agent_policy / domains 同一来源
- 答案带来源引用（书名·章节·页码），侧边栏展示本次直接检索到的资料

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
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr  # noqa: E402

from src.log_setup import configure_logging  # noqa: E402
from src.react_agent import ChatLLM, ReActAgent  # noqa: E402
from src.orchestrator.rag_answer import build_web_react_agent  # noqa: E402
from src.orchestrator.strategies import DeterministicRAGStrategy  # noqa: E402
from src.orchestrator.builtin_tools import register_builtin_tools  # noqa: E402
from src.orchestrator.domains import register_all_domains  # noqa: E402
from src.orchestrator.prompts import BASE_SYSTEM_PROMPT  # noqa: E402
from src.orchestrator.registry import (  # noqa: E402
    CATEGORY_CALCULATE,
    add_tool,
    build_domain_bundle,
)
from src.orchestrator.schema import AgentRequest, RouteDecision  # noqa: E402

# --------------------------------------------------------------------------- #
# Agent 构建：工具/领域 prompt/安全规则统一走编排层注册中心（按域 + 入口白名单）
# --------------------------------------------------------------------------- #

# Gradio 入口的最小工具授权：其余注册工具（get_weather / plant_care_guide /
# search_video 等）一律不下发给网页
_GRADIO_BASE_TOOLS = {"search_text", "search_image", "calculator"}
_GRADIO_WEB_TOOLS = {
    "web_search", "web_deep_search", "read_webpage", "lookup_baike",
}

_AGENT_CACHE: Dict[Tuple[str, bool], ReActAgent] = {}
_REGISTRY_READY = False


def _calculator(expression: str) -> str:
    """计算数学表达式，如 "(3+4)*2"。仅支持数字与 + - * / ( )。"""
    import re

    if not re.fullmatch(r"[\d\s+\-*/().eE]+", expression):
        raise ValueError("表达式包含非法字符")
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307


def _ensure_registry() -> None:
    """幂等初始化编排层注册中心（领域 + 内置工具），并登记网页专用计算器。"""
    global _REGISTRY_READY
    if _REGISTRY_READY:
        return
    register_all_domains()
    register_builtin_tools()
    # 计算器只在网页进程注册；CLI CareAgent 不 import 本文件，天然拿不到它
    add_tool(_calculator, name="calculator", category=CATEGORY_CALCULATE)
    _REGISTRY_READY = True


def _domain_ids(domain_label: str) -> List[str]:
    """界面领域选项 → 注册中心领域 id；"自动"给空列表（general 兜底，不过滤）。"""
    domain_id = _DOMAIN_MAP.get(domain_label)
    return [domain_id] if domain_id else []


def _build_entry_bundle(domain_label: str, allow_web: bool):
    """按"领域 + Gradio 入口白名单"从注册中心组装 prompt/工具/安全规则。"""
    _ensure_registry()
    allowlist = set(_GRADIO_BASE_TOOLS)
    if allow_web:
        allowlist |= _GRADIO_WEB_TOOLS
    return build_domain_bundle(
        _domain_ids(domain_label),
        base_prompt=BASE_SYSTEM_PROMPT,
        tool_allowlist=allowlist,
    )


def get_agent(domain_label: str = "自动", allow_web: bool = True) -> ReActAgent:
    """联网兜底 Agent（缓存复用）；构造逻辑收口在 rag_answer.build_web_react_agent。"""
    key = (domain_label, allow_web)
    if key not in _AGENT_CACHE:
        bundle = _build_entry_bundle(domain_label, allow_web)
        _AGENT_CACHE[key] = build_web_react_agent(bundle)
    return _AGENT_CACHE[key]


# --------------------------------------------------------------------------- #
# 对话区内嵌书籍图鉴（检索/筛选逻辑已迁至 src.orchestrator，此处仅保留
# launch 授权目录与消息渲染两个纯 UI 关注点）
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
# 多轮历史处理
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
# Gradio 事件
# --------------------------------------------------------------------------- #

_DOMAIN_MAP = {"自动": None, "养鱼": "fish", "养花": "flower"}

# 确定性检索分流策略（模块级单例；检索器/联网 Agent 各自另有共享单例与缓存）
_STRATEGY = DeterministicRAGStrategy()
_LLM = ChatLLM(max_tokens=1024, timeout=120)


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

    # 2) 组装请求与领域 bundle；具体检索/分流/配图/联网全部走确定性策略
    request = AgentRequest(text=message, session_id="gradio")
    bundle = _build_entry_bundle(domain_label, allow_web)
    # 联网分支才惰性构造（内部按 (领域, 联网) 缓存复用）；未联网时不创建
    web_agent_factory = (lambda: get_agent(domain_label, True)) if allow_web else None
    history_text = _history_text(history)
    decision_domains = [domain] if domain else []

    # 3) 逐事件消费策略：状态事件转成界面流式提示，末尾事件携带最终结果
    result = None
    for event in _STRATEGY.run_events(
        request=request,
        decision=RouteDecision(domains=decision_domains),
        bundle=bundle,
        llm=_LLM,
        allow_web=allow_web,
        image_path=image,
        domain=domain,
        history_text=history_text,
        web_agent_factory=web_agent_factory,
    ):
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
