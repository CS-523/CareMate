# -*- coding: utf-8 -*-
"""确定性 RAG 的"作答"环节与联网 Agent 构造（DeterministicRAGStrategy 共用）。

- ``direct_answer``：不走 ReAct，直接让 LLM 基于已检索证据生成回答；
- ``build_web_react_agent``：知识库未覆盖时，按领域 bundle 构造联网 ReActAgent。

逻辑与迁移前的 ``script/gradio_app.py`` 逐字一致（诚信规则此前已收口到
``src.agent_policy``），此处仅做模块归属调整。
"""

from __future__ import annotations

import re
from typing import List, Optional

from ..agent_policy import evidence_integrity_rules
from ..react_agent import ChatLLM, LLMFn, ReActAgent, Tool
from .prompts import compose_system_prompt
from .registry import DomainBundle

# 联网兜底专用前言：本地已预先检索，由模型自行判断是否足够或需要联网补充
WEB_FALLBACK_PREAMBLE = (
    "【本轮情况】系统已先用本地书籍知识库做过初步检索并附在下方；"
    "请先评估本地检索结果与图片识别信息是否足以准确回答用户问题："
    "若已充分覆盖且特征吻合，可直接给出 Final Answer，无需多余工具调用；"
    "若本地资料未覆盖、仅弱相关或与客观特征矛盾，请联网核实（不要重复调用 search_text）："
    "查询具体物种/品种/概念时优先调用 lookup_baike，需要饲养或治疗经验时再用 web_search / web_deep_search。\n"
    "【识图核对原则】图片识别候选名仅供参考，切勿盲从排名第一的候选；"
    "若检索到的物种特征与图片客观描述存在冲突，必须推翻冲突候选并换用客观形态特征词重新检索，严禁强行圆场。"
)

# 搜索/检索类工具合计调用上限，避免小模型反复换词空转
_SEARCH_LIMITS = {r"^(search_text|search_image|web_search|web_deep_search)$": 3}


_MAX_HISTORY_CHARS = 4000


def _clip_history(history_text: str, max_chars: int = _MAX_HISTORY_CHARS) -> str:
    """过长的多轮历史只保留最近的完整行，避免挤占检索证据上下文。"""
    text = (history_text or "").strip()
    if len(text) <= max_chars:
        return text
    kept: List[str] = []
    total = 0
    for line in reversed(text.splitlines()):
        added = len(line) + (1 if kept else 0)
        if total + added > max_chars and kept:
            break
        kept.append(line)
        total += added
    return "\n".join(reversed(kept))


def _history_to_messages(history_text: str) -> List[dict]:
    """把 '用户：.../助手：...' 历史文本拆成标准的 OpenAI 多轮消息列表。"""
    clipped = _clip_history(history_text)
    if not clipped:
        return []
    msgs: List[dict] = []
    for line in clipped.splitlines():
        if line.startswith("用户："):
            msgs.append({"role": "user", "content": line[3:].strip()})
        elif line.startswith("助手："):
            msgs.append({"role": "assistant", "content": line[3:].strip()})
        elif msgs:
            msgs[-1]["content"] = f"{msgs[-1]['content']}\n{line}".strip()
        else:
            msgs.append({"role": "user", "content": line.strip()})
    return msgs


def direct_answer(
    question: str,
    evidence: str,
    low_confidence: bool = False,
    web_available: bool = False,
    llm: Optional[LLMFn] = None,
    history_text: str = "",
) -> str:
    """不走 ReAct 循环：直接让 LLM 基于已检索证据生成回答。

    low_confidence=True 表示知识库未高置信覆盖，要求模型谨慎处理、
    不得套用不相关资料；诚信约束统一取自 src.agent_policy（与 CLI/引擎同源）。
    web_available 控制"查不到"话术（是否已提供联网途径）；空回答自动重试一次。
    """
    llm = llm or ChatLLM(max_tokens=1024, timeout=120)
    system_parts = [
        "你是养鱼养花智能养护助手。以下是系统为当前这一轮问题检索到的资料。"
    ]
    if low_confidence:
        system_parts.append(
            "注意：这些资料相关度较低，可能并未真正覆盖用户问题"
            "（例如物种/疾病不同），只有资料确实对症时才可以引用。\n"
            + evidence_integrity_rules(web_available=web_available)
        )
    if "【百度图像识别结果" in (evidence or ""):
        system_parts.append(
            "请基于本轮参考资料回答当前用户问题：给出可执行步骤，关键论断用括号标注书名或百科来源；"
            "资料中包含【百度图像识别结果】时，请将所有候选物种作为参考并与图片客观形态特征、书籍资料交叉印证；"
            "若某候选物种的特征与图片可见特征存在明显冲突，应以客观特征为准并推翻冲突候选，不要强行附和。"
            "资料中没有的内容不要编造。直接输出回答正文。"
        )
    else:
        system_parts.append(
            "请基于本轮参考资料回答当前用户问题：给出可执行步骤，关键论断用括号标注书名来源；"
            "资料中没有的内容不要编造。直接输出回答正文。"
        )
    system = "\n".join(system_parts)

    user_parts: List[str] = []
    clipped_history = _clip_history(history_text)
    if clipped_history:
        user_parts.append(
            "对话历史（仅作背景记忆与指代参考；若本轮上传了新图片或提出新对象，"
            f"请勿把旧轮次的物种结论套用到本轮）：\n{clipped_history}"
        )
    user_parts.append(f"【本轮最新检索与识图资料】（回答当前问题请以此为准）：\n{evidence}")
    user_parts.append(f"【当前用户问题】：{question}")
    user = "\n\n".join(user_parts)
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


def build_web_react_agent(
    bundle: DomainBundle,
    *,
    llm: Optional[LLMFn] = None,
) -> ReActAgent:
    """按领域 bundle 构造联网兜底 ReActAgent。

    工具/领域 prompt/安全规则全部来自注册中心 bundle（阶段一口径），
    system 前置联网兜底前言。纯函数，不做缓存；调用方可自行缓存复用。
    """
    tools = [
        Tool(name=spec.name, description=spec.description, func=spec.func)
        for spec in bundle.tools
    ]
    system_prompt = (
        WEB_FALLBACK_PREAMBLE + "\n\n" + compose_system_prompt(bundle)
    )
    llm = llm or ChatLLM(max_tokens=1024, timeout=120)
    return ReActAgent(
        llm,
        tools=tools,
        max_iterations=6,
        verbose=True,
        system_prompt=system_prompt,
        tool_call_limits=dict(_SEARCH_LIMITS),
    )
