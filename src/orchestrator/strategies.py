# -*- coding: utf-8 -*-
"""编排策略。

阶段 A 只提供 :class:`ReActStrategy`——直接驱动现有 ``ReActAgent`` 的
Thought/Action/Observation 循环，注入组装好的领域 system prompt、工具集与会话历史。

阶段 B 将在此新增 ``PlanExecuteReflectStrategy``（Plan → 逐子问题执行 →
Synthesize → Reflect），并在 :class:`~src.orchestrator.CareAgent` 中按
复杂度/风险等级选择；策略接口保持一致，新增策略不改门面调用方式。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Protocol

from ..react_agent import LLMFn, ReActAgent, Tool
from .memory import ConversationMemory, UserProfile
from .prompts import CHITCHAT_SYSTEM_PROMPT, compose_system_prompt
from .registry import DomainBundle, RISK_SENSITIVE
from .schema import (
    AgentRequest,
    AgentResult,
    INTENT_CHITCHAT,
    RISK_HIGH,
    RouteDecision,
)

# 《书名》 · 章节 · 第 N 页 形态的引用（章节/页码段可有可无）
_BOOK_CITATION_RE = re.compile(r"《[^》\n]+》(?:\s*·\s*[^\n《]+)?")
_URL_RE = re.compile(r"https?://[^\s)）\]]+")

# 搜索/检索工具族（read_webpage 是读全文，不计入），框架级合计调用上限
_SEARCH_FAMILY_RE = r"^(search_text|search_image|search_video|web_search|web_deep_search)$"
_SEARCH_BUDGET = 3


class Strategy(Protocol):
    """编排策略统一接口（阶段 B 的 Plan-Execute 实现同一协议）。"""

    def run(
        self,
        *,
        request: AgentRequest,
        decision: RouteDecision,
        bundle: DomainBundle,
        memory: ConversationMemory,
        profile: UserProfile,
        llm: LLMFn,
    ) -> AgentResult:
        ...


def _extract_citations(answer: str, steps: List[Dict[str, Any]]) -> List[str]:
    """从工具观测与最终答案中抽取书籍引用 / URL，去重保序。"""
    haystack_parts = [str(step.get("observation", "")) for step in steps]
    haystack_parts.append(answer)
    haystack = "\n".join(haystack_parts)

    citations: List[str] = []
    for match in _BOOK_CITATION_RE.findall(haystack):
        citation = re.sub(r"\s+", " ", match).strip(" ·")
        if citation and citation not in citations:
            citations.append(citation)
    for url in _URL_RE.findall(haystack):
        if url not in citations:
            citations.append(url)
    return citations[:10]


class ReActStrategy:
    """单循环 ReAct 策略：简单问答、寒暄与工具数较少的请求。"""

    def __init__(self, *, max_iterations: int = 6) -> None:
        self.max_iterations = max_iterations

    def run(
        self,
        *,
        request: AgentRequest,
        decision: RouteDecision,
        bundle: DomainBundle,
        memory: ConversationMemory,
        profile: UserProfile,
        llm: LLMFn,
        verbose: bool = False,
    ) -> AgentResult:
        # 寒暄/无关问题：不进 ReAct、不挂工具，直接回答（避免小模型无效联网）
        if decision.intent == INTENT_CHITCHAT:
            messages = [{"role": "system", "content": CHITCHAT_SYSTEM_PROMPT}]
            messages.extend(memory.openai_history())
            messages.append({"role": "user", "content": f"Question: {request.text}"})
            answer = llm(messages).strip()
            if verbose:
                print(f"[chitchat 直答] {answer}", flush=True)
            return AgentResult(
                answer=answer,
                domains=[s.id for s in bundle.specs],
                route=decision,
                steps=[{"type": "chitchat_direct"}],
            )

        system_prompt = compose_system_prompt(
            bundle, profile_text=profile.render(), decision=decision
        )
        # 用注册中心的名称/描述构造 Tool，避免 ReActAgent 从函数 __name__ 重新推断
        tools = [
            Tool(name=spec.name, description=spec.description, func=spec.func)
            for spec in bundle.tools
        ]
        agent = ReActAgent(
            llm,
            tools=tools,
            max_iterations=self.max_iterations,
            verbose=verbose,
            system_prompt=system_prompt,
            tool_call_limits={_SEARCH_FAMILY_RE: _SEARCH_BUDGET},
        )

        answer = agent.run(request.text, history=memory.openai_history())
        steps = list(agent.trace)

        citations = _extract_citations(answer, steps)

        safety_warnings: List[str] = []
        sensitive_tools = {spec.name for spec in bundle.tools if spec.risk == RISK_SENSITIVE}
        used_sensitive = any(step.get("action") in sensitive_tools for step in steps)
        if decision.risk == RISK_HIGH or used_sensitive:
            for rule in bundle.safety_rules.values():
                if rule not in safety_warnings:
                    safety_warnings.append(rule)

        return AgentResult(
            answer=answer,
            domains=[s.id for s in bundle.specs],
            route=decision,
            citations=citations,
            safety_warnings=safety_warnings,
            steps=steps,
        )
