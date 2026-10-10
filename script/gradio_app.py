# -*- coding: utf-8 -*-
"""Gradio 对话界面：多模态 RAG + Agent 智能养护助手。

功能
----
- 多轮文字问答（界面保留完整对话历史，随提问带给 Agent）
- 图片上传：先由 VLM（Qwen3-VL，swift deploy 端点）描述图片，
  再用描述到向量库检索文本与相似图片（方案 4.2 的跨模态路线），
  证据连同问题交给 Agent 诊断
- Agent 工具：本地知识库检索（rag_search_text / rag_search_image）+ 计算器；
  勾选"允许联网搜索"后追加 web_search / web_deep_search / 百科等在线工具
- 答案带来源引用（书名·章节·页码），侧边栏展示本次直接检索到的资料

启动
----
    /remote-home/LLM/miniconda3/envs/swift/bin/python script/gradio_app.py
    # 自定义端口：... --port 7861
浏览器打开 http://<服务器IP>:7860
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr  # noqa: E402

from src.log_setup import configure_logging  # noqa: E402
from src.react_agent import ChatLLM, ReActAgent  # noqa: E402
from src.rag_retriever import (  # noqa: E402
    RAGRetriever,
    VectorStoreUnavailable,
)

# --------------------------------------------------------------------------- #
# Agent 构建（工具集按"是否联网"区分，缓存复用）
# --------------------------------------------------------------------------- #

_AGENT_CACHE: Dict[bool, ReActAgent] = {}


def _calculator(expression: str) -> str:
    """计算数学表达式，如 "(3+4)*2"。仅支持数字与 + - * / ( )。"""
    import re

    if not re.fullmatch(r"[\d\s+\-*/().eE]+", expression):
        raise ValueError("表达式包含非法字符")
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307


def get_agent(allow_web: bool) -> ReActAgent:
    if allow_web not in _AGENT_CACHE:
        # 延迟导入：RAG 工具始终可用（库未建好时工具内部会友好提示）
        from src.rag_retriever import RAG_TOOLS
        from src.agent_tools import (
            web_search,
            web_deep_search,
            read_webpage,
            lookup_baike,
        )

        tools = list(RAG_TOOLS) + [_calculator]
        if allow_web:
            tools += [web_search, web_deep_search, read_webpage, lookup_baike]
        llm = ChatLLM(max_tokens=1024, timeout=120)
        _AGENT_CACHE[allow_web] = ReActAgent(
            llm,
            tools=tools,
            max_iterations=6,
            verbose=True,
        )
    return _AGENT_CACHE[allow_web]


# --------------------------------------------------------------------------- #
# 图片：VLM 描述（OpenAI 兼容 vision 接口，base64）
# --------------------------------------------------------------------------- #


def _vlm_describe_image(image_path: str) -> str:
    """调用 swift deploy 的 Qwen3-VL 端点描述图片，聚焦症状/品种等可观察细节。"""
    from openai import OpenAI

    base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    model = os.getenv("VLM_DESCRIBE_MODEL", "Qwen3-VL-2B-Instruct")
    mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
                    base_url=base_url, timeout=90)
    prompt = (
        "请仔细观察这张图片。如果是观赏鱼，描述：鱼种（若可判断）、体表异常"
        "（白点/白膜/溃烂/发黑/出血等）、鱼鳍与游动状态；如果是植物，描述："
        "植物种类（若可判断）、叶片/茎/根的异常（发黄/斑点/腐烂/虫痕等）。"
        "只描述客观可见内容，不要给出治疗方案。"
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }],
        temperature=0.0,
        max_tokens=512,
    )
    return completion.choices[0].message.content.strip()


# --------------------------------------------------------------------------- #
# 证据组装：图片描述 → 向量库检索文本与图片
# --------------------------------------------------------------------------- #


def _gather_image_evidence(
    image_desc: str,
    user_question: str,
    domain: Optional[str],
) -> Tuple[str, List[str]]:
    """返回（证据文本，来源引用列表）。库未就绪时只返回图片描述。"""
    citations: List[str] = []
    blocks = [f"【图片识别结果】{image_desc}"]
    retriever = RAGRetriever.shared()
    try:
        query = f"{image_desc} {user_question}".strip()
        text_hits = retriever.search_text(query, k=4, domain=domain)
        if text_hits:
            blocks.append(f"\n【知识库中相关资料（{len(text_hits)} 条）】")
            for i, hit in enumerate(text_hits, 1):
                cite = hit.citation()
                citations.append(cite)
                blocks.append(f"\n[{i}] {cite}\n{hit.text}")
        image_hits = retriever.search_images_by_text(image_desc, k=3, domain=domain)
        if image_hits:
            blocks.append(f"\n【相似病例/图鉴图片（{len(image_hits)} 张）】")
            for hit in image_hits:
                caption = hit.metadata.get("caption") or "(无图注)"
                context = hit.metadata.get("context") or ""
                cite = hit.citation()
                citations.append(cite)
                blocks.append(f"- {caption}｜{cite}"
                              + (f"\n  关联正文：{context}" if context else ""))
    except VectorStoreUnavailable as exc:
        blocks.append(f"\n（知识库暂未就绪：{exc}，请主要依据图片识别结果分析）")
    return "\n".join(blocks), citations


# --------------------------------------------------------------------------- #
# 多轮历史处理
# --------------------------------------------------------------------------- #


def _history_text(history: List[Dict[str, Any]]) -> str:
    """把界面历史转成纯文本对话上下文（图片只取文字部分）。"""
    lines: List[str] = []
    for msg in history[:-1]:  # 最后一条是刚加入的当前问题
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content if p.get("type") == "text"]
            text = " ".join(p for p in parts if p)
            has_image = any(p.get("type") == "image_path" for p in content)
            if has_image:
                text = f"[用户上传了图片] {text}"
        else:
            text = str(content or "")
        if not text.strip():
            continue
        prefix = "用户" if role == "user" else "助手"
        lines.append(f"{prefix}：{text}")
    return "\n".join(lines)


def _build_query(
    question: str,
    history: List[Dict[str, Any]],
    evidence: str = "",
) -> str:
    """组装交给 Agent 的最终问题：历史上下文 + 图片证据 + 当前问题。"""
    pieces: List[str] = []
    history_text = _history_text(history)
    if history_text.strip():
        pieces.append(f"对话历史（供你理解上下文，不要重复回答旧问题）：\n{history_text}")
    if evidence:
        pieces.append(evidence)
    pieces.append(f"用户当前问题：{question}\n\n"
                  "请基于以上资料给出可执行的诊断与处理步骤，关键论断必须标注来源；"
                  "涉及用药/翻缸/换土等操作要提示风险。")
    return "\n".join(pieces)


# --------------------------------------------------------------------------- #
# Gradio 事件
# --------------------------------------------------------------------------- #

_DOMAIN_MAP = {"自动": None, "养鱼": "fish", "养花": "flower"}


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

    # 1) 界面先展示用户消息（图片用 image_path 部件，可直接在对话区显示）
    user_content: Any = message
    if image:
        user_content = [
            {"type": "image_path", "path": image},
            {"type": "text", "text": message},
        ]
    history = history + [{"role": "user", "content": user_content}]
    yield history, "正在分析，请稍候 …", ""

    # 2) 图片：VLM 描述 + 知识库证据
    evidence = ""
    citations: List[str] = []
    if image:
        try:
            yield history, "① 视觉模型正在识别图片 …", ""
            desc = _vlm_describe_image(image)
            yield history, "② 正在用识别结果检索知识库 …", ""
            evidence, citations = _gather_image_evidence(desc, message, domain)
        except Exception as exc:  # noqa: BLE001 - VLM 故障不阻断文字问答
            evidence = (f"【图片识别失败】视觉模型暂时不可用（{type(exc).__name__}: {exc}），"
                        "请仅凭文字资料分析，或稍后重试图片诊断。")

    # 3) Agent 推理
    yield history, "③ Agent 正在检索推理 …", _format_citations(citations)
    agent = get_agent(allow_web)
    query = _build_query(message, history, evidence)
    answer = agent.run(query)

    history = history + [{"role": "assistant", "content": answer}]
    yield history, "完成。", _format_citations(citations)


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
            "答案基于 7 本养鱼养花书籍知识库，标注书名·章节·页码来源。"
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
                share=args.share, show_api=False)


if __name__ == "__main__":
    main()
