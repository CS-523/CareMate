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
import base64
import mimetypes
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr  # noqa: E402

from src.log_setup import configure_logging  # noqa: E402
from src.react_agent import ChatLLM, ReActAgent, Tool  # noqa: E402
from src.rag_retriever import (  # noqa: E402
    RAGRetriever,
    VectorStoreUnavailable,
    TEXT_STRONG_SCORE,
)
from src.agent_policy import evidence_integrity_rules  # noqa: E402
from src.orchestrator.builtin_tools import register_builtin_tools  # noqa: E402
from src.orchestrator.domains import register_all_domains  # noqa: E402
from src.orchestrator.prompts import (  # noqa: E402
    BASE_SYSTEM_PROMPT,
    compose_system_prompt,
)
from src.orchestrator.registry import (  # noqa: E402
    CATEGORY_CALCULATE,
    add_tool,
    build_domain_bundle,
)
from src.orchestrator.schema import RequestContextData, bind_context  # noqa: E402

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

# 联网兜底专用前言：本地已确定性检索且未命中，引导走联网、勿重复本地检索
_WEB_FALLBACK_PREAMBLE = (
    "【本轮情况】系统已先用本地书籍知识库做过确定性检索，确认未高置信命中；"
    "随问题附上的只是弱相关片段，不要据此直接下结论，也不要再调用 "
    "search_text / search_image 重复本地检索。\n"
    "请优先使用 web_search / web_deep_search 联网查询权威资料，"
    "需要时用 read_webpage 深读原文，给出可执行步骤。"
)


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


def _calculator(expression: str) -> str:
    """计算数学表达式，如 "(3+4)*2"。仅支持数字与 + - * / ( )。"""
    import re

    if not re.fullmatch(r"[\d\s+\-*/().eE]+", expression):
        raise ValueError("表达式包含非法字符")
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307


def get_agent(domain_label: str = "自动", allow_web: bool = True) -> ReActAgent:
    """联网兜底 Agent：工具/领域 prompt/安全规则全部来自注册中心 bundle。"""
    key = (domain_label, allow_web)
    if key not in _AGENT_CACHE:
        bundle = _build_entry_bundle(domain_label, allow_web)
        # 用注册中心的名称/描述构造 Tool，避免引擎从函数 __name__ 重新推断
        tools = [
            Tool(name=spec.name, description=spec.description, func=spec.func)
            for spec in bundle.tools
        ]
        system_prompt = compose_system_prompt(bundle)
        if allow_web:
            system_prompt = _WEB_FALLBACK_PREAMBLE + "\n\n" + system_prompt
        # 搜索/检索类工具合计最多 3 次，避免反复换词空转
        limits = {r"^(search_text|search_image|web_search|web_deep_search)$": 3}
        llm = ChatLLM(max_tokens=1024, timeout=120)
        _AGENT_CACHE[key] = ReActAgent(
            llm,
            tools=tools,
            max_iterations=6,
            verbose=True,
            system_prompt=system_prompt,
            tool_call_limits=limits,
        )
    return _AGENT_CACHE[key]


# --------------------------------------------------------------------------- #
# 图片：VLM 描述（OpenAI 兼容 vision 接口，base64）
# --------------------------------------------------------------------------- #


def _vlm_describe_image(image_path: str) -> str:
    """调用 swift deploy 的 Qwen3-VL 端点描述图片，聚焦症状/品种等可观察细节。"""
    from openai import OpenAI

    base_url = os.getenv("VLM_DESCRIBE_BASE_URL", "http://localhost:8001/v1")
    model = os.getenv("VLM_DESCRIBE_MODEL", "Qwen3-VL-4B-Instruct")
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
# 对话区内嵌书籍图鉴图片
# --------------------------------------------------------------------------- #

IMAGE_DISPLAY_K = 3          # 每条回答最多内嵌几张图鉴
IMAGE_DISPLAY_MIN_SCORE = 0.35  # Chinese-CLIP 余弦分下限，低于视为噪声不展示
PROCESSED_ROOT = REPO_ROOT / "data" / "processed"  # 书籍图片根目录，供 launch 授权访问


def _collect_display_images(hits: List[Any]) -> List[Dict[str, Any]]:
    """从图片检索命中中筛出可在对话区渲染的图鉴：分数达标、文件存在、按路径去重。"""
    display: List[Dict[str, Any]] = []
    seen = set()
    for hit in hits:
        if hit.score < IMAGE_DISPLAY_MIN_SCORE:
            continue
        path = hit.image_path
        if not path or path in seen or not Path(path).exists():
            continue
        seen.add(path)
        caption = (hit.metadata.get("caption") or "").strip()
        if len(caption) > 40:
            caption = caption[:40] + "…"
        display.append({
            "path": path,
            "caption": caption or "相关图鉴",
            "cite": hit.citation(),
            "score": hit.score,
        })
        if len(display) >= IMAGE_DISPLAY_K:
            break
    return display


def _search_display_images(query: str, domain: Optional[str]) -> List[Dict[str, Any]]:
    """以文搜图并过滤出可展示图鉴；图片库不可用时静默返回空列表。"""
    try:
        hits = RAGRetriever.shared().search_images_by_text(
            query, k=IMAGE_DISPLAY_K, domain=domain
        )
    except Exception:  # noqa: BLE001 - 配图是锦上添花，任何异常都不阻断问答
        return []
    return _collect_display_images(hits)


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
# 证据组装：系统自动"先查知识库"，并按相关度自动判断覆盖情况（不依赖模型自觉）
# --------------------------------------------------------------------------- #


def _gather_text_evidence(
    question: str,
    domain: Optional[str],
) -> Tuple[str, List[str], bool]:
    """文本提问前的确定性知识库检索。

    返回（证据文本，来源引用，知识库是否高置信覆盖）。
    covered=False 时证据文本会显式标注，Agent 据此决定是否联网。
    """
    citations: List[str] = []
    retriever = RAGRetriever.shared()
    try:
        hits = retriever.search_text(question, k=4, domain=domain)
    except VectorStoreUnavailable as exc:
        return (f"【知识库暂不可用：{exc}】", citations, False)
    if not hits:
        return "【知识库中未检索到相关内容】", citations, False

    top = hits[0].score
    covered = top >= TEXT_STRONG_SCORE
    if covered:
        head = (f"【知识库检索结果】已高置信命中（最高相关度 {top:.2f}，"
                f"阈值 {TEXT_STRONG_SCORE:.2f}）：")
        shown = [h for h in hits if h.score >= TEXT_STRONG_SCORE] or hits[:3]
    else:
        head = (f"【知识库检索结果】未高置信命中（最高相关度仅 {top:.2f}，"
                f"阈值 {TEXT_STRONG_SCORE:.2f}），知识库可能未覆盖该问题。"
                "请判断下列片段是否真正回答了问题：只是别的物种/疾病或泛泛沾边时，"
                "请联网搜索，不要直接据此下结论。")
        shown = hits[:3]

    blocks = [head]
    for i, hit in enumerate(shown, 1):
        cite = hit.citation()
        citations.append(cite)
        blocks.append(f"\n[{i}] 相关度 {hit.score:.2f}｜{cite}\n{hit.text}")
    return "\n".join(blocks), citations, covered


def _gather_image_evidence(
    image_desc: str,
    user_question: str,
    domain: Optional[str],
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """返回（图片证据文本，来源引用，可在对话区展示的相似图鉴）。

    文本知识库检索由 _gather_text_evidence 统一完成，此处只负责
    VLM 图片描述 + 相似图片检索，避免重复检索。
    """
    citations: List[str] = []
    display_images: List[Dict[str, Any]] = []
    blocks = [f"【图片识别结果】{image_desc}"]
    retriever = RAGRetriever.shared()
    try:
        image_hits = retriever.search_images_by_text(
            f"{image_desc} {user_question}".strip(), k=IMAGE_DISPLAY_K, domain=domain
        )
        display_images = _collect_display_images(image_hits)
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
        blocks.append(f"\n（图片库暂未就绪：{exc}，请主要依据图片识别结果分析）")
    return "\n".join(blocks), citations, display_images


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


def _direct_answer(
    question: str,
    evidence: str,
    low_confidence: bool = False,
    web_available: bool = False,
) -> str:
    """不走 ReAct 循环：直接让 LLM 基于已检索证据生成回答。

    low_confidence=True 表示知识库未高置信覆盖，要求模型谨慎处理、
    不得套用不相关资料；诚信约束统一取自 src.agent_policy（与 CLI/引擎同源）。
    web_available 控制"查不到"话术（是否已提供联网途径）；空回答自动重试一次。
    """
    llm = ChatLLM(max_tokens=1024, timeout=120)
    system_parts = [
        "你是养鱼养花智能养护助手。以下是系统从本地书籍知识库检索到的资料。"
    ]
    if low_confidence:
        system_parts.append(
            "注意：这些资料相关度较低，可能并未真正覆盖用户问题"
            "（例如物种/疾病不同），只有资料确实对症时才可以引用。\n"
            + evidence_integrity_rules(web_available=web_available)
        )
    system_parts.append(
        "请基于资料回答用户问题：给出可执行步骤，关键论断用括号标注书名来源；"
        "资料中没有的内容不要编造。直接输出回答正文。"
    )
    system = "\n".join(system_parts)
    user = f"参考资料：\n{evidence}\n\n用户问题：{question}"
    for _ in range(2):
        raw = llm([
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]).strip()
        # 兼容模型偶尔自己加的 Final Answer 前缀
        m = re.search(r"Final Answer\s*:\s*", raw)
        ans = raw[m.end():].strip() if m else raw
        if ans:
            return ans
    return "抱歉，暂时无法生成有效回答，请稍后重试或换个问法。"


def _pick_image_query(question: str) -> Optional[str]:
    """提取一个最值得配书籍图鉴的具体观赏鱼/植物品种名。

    疾病治疗、水质/饲养操作、泛称（鱼/花/水草/乌龟）等没有具体品种时返回 None，
    避免用整句去 CLIP 匹配到错位的品种图（如问白点病却配出"红白鹦鹉"）。
    任何异常都安全降级为不配图。
    """
    try:
        llm = ChatLLM(max_tokens=40, timeout=40)
        system = (
            "你只做一件事：判断用户问题是否围绕某个【具体的观赏鱼或花草植物品种】，"
            "且配一张该品种的图鉴图片会有帮助。\n"
            "- 若是，只输出该品种最通用的中文名称，不要加任何解释、标点或“图”字，"
            "例如：七彩神仙鱼、红绿灯鱼、地图鱼、绿萝、虎尾兰。\n"
            "- 若问题是疾病治疗、水质、饲养操作、泛称（如鱼/花/水草/乌龟），"
            "或看不出具体品种，只输出一个字：无"
        )
        raw = llm([
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]).strip()
    except Exception:  # noqa: BLE001 - 配图是附加能力，失败不影响问答
        return None
    first = raw.splitlines()[0].strip().strip("：: 　\"'“”‘’")
    first = re.sub(r"[，。！？、,.!?；;（）()\s]+", "", first)
    first = re.sub(r"(图鉴|图片?$|的图)", "", first)
    if not first or first in {"无", "没有", "无品种", "NONE", "None"} or len(first) > 20:
        return None
    return first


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

    # 2) 系统自动先查文本知识库（确定性步骤，不依赖模型是否想查）
    evidence_parts: List[str] = []
    citations: List[str] = []
    display_images: List[Dict[str, Any]] = []
    yield history, "① 正在检索本地知识库 …", ""
    text_evidence, text_cites, covered = _gather_text_evidence(message, domain)
    evidence_parts.append(text_evidence)
    citations.extend(text_cites)

    # 3) 图片：VLM 描述 + 相似图片
    if image:
        try:
            yield history, "② 视觉模型正在识别图片 …", _format_citations(citations)
            desc = _vlm_describe_image(image)
            yield history, "正在检索相似图片 …", _format_citations(citations)
            image_evidence, image_cites, display_images = _gather_image_evidence(
                desc, message, domain
            )
            evidence_parts.append(image_evidence)
            citations.extend(image_cites)
        except Exception as exc:  # noqa: BLE001 - VLM 故障不阻断文字问答
            evidence_parts.append(
                f"【图片识别失败】视觉模型暂时不可用（{type(exc).__name__}: {exc}），"
                "请仅凭文字资料分析，或稍后重试图片诊断。"
            )

    # 4) 按知识库覆盖情况确定性路由（不依赖模型自觉）
    evidence = "\n\n".join(p for p in evidence_parts if p)
    if covered:
        # 文字提问且书籍命中时，先让模型抽出具体品种名再配同领域图鉴，
        # 避免用整句（尤其疾病/操作类问题）匹配到错位品种图；上传图的配图已在第 3 步取得
        if not image:
            yield history, "③ 正在选取相关图鉴图片 …", _format_citations(citations)
            image_query = _pick_image_query(message)
            if image_query:
                display_images = _search_display_images(image_query, domain)
        yield history, "④ 正在基于知识库资料生成回答 …", _format_citations(citations)
        answer = _direct_answer(message, evidence)
    elif allow_web:
        yield history, "③ 知识库未覆盖，Agent 正在联网检索 …", _format_citations(citations)
        bundle = _build_entry_bundle(domain_label, True)
        agent = get_agent(domain_label, True)
        # 绑定请求上下文：注册中心的 search_text/search_image 据此按所选领域过滤
        ctx = RequestContextData(
            session_id="gradio",
            domains=[spec.id for spec in bundle.specs],
            search_domains=bundle.search_domains,
        )
        with bind_context(ctx):
            answer = agent.run(_build_query(message, history, evidence))
    else:
        yield history, "③ 知识库未覆盖，基于现有资料谨慎作答 …", _format_citations(citations)
        answer = _direct_answer(message, evidence, low_confidence=True)

    history = history + _assistant_messages(answer, display_images)
    tail = f"（另附 {len(display_images)} 张书籍图鉴）" if display_images else ""
    yield history, f"完成。{tail}", _format_citations(citations)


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
