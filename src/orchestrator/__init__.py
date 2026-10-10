# -*- coding: utf-8 -*-
"""Agent 编排层（方案第五章）。

阶段 A 提供统一门面 :class:`CareAgent`：

    请求 → 意图识别/领域路由 → 按领域组装 prompt 与工具集
         → 会话记忆注入 → ReAct 执行 → 带来源引用与安全提示的结构化结果

设计目标是“编排器只认接口、不认具体领域”：新增领域（如草缸造景）只需在
``domains.py`` 增加一个 ``DomainSpec``，新增工具只需在 ``builtin_tools.py``
注册一个函数，本文件与策略代码均无需改动。

    agent = build_care_agent()
    result = agent.respond("金鱼白点病怎么治疗？", session_id="u1")
    print(result.answer, result.citations)
"""

from __future__ import annotations

from typing import Any, Optional, Union

from ..react_agent import ChatLLM, LLMFn
from .builtin_tools import register_builtin_tools
from .domains import register_all_domains
from .memory import MemoryStore, UserProfile, ConversationMemory, make_summarizer
from .prompts import BASE_SYSTEM_PROMPT
from .registry import build_domain_bundle
from .router import IntentRouter
from .schema import (
    AgentRequest,
    AgentResult,
    RequestContextData,
    RouteDecision,
    bind_context,
)
from .strategies import ReActStrategy

__all__ = [
    "CareAgent",
    "build_care_agent",
    "AgentRequest",
    "AgentResult",
    "RouteDecision",
]


class CareAgent:
    """编排层门面：路由 → 组装 → 执行 → 记忆回写。

    Parameters
    ----------
    llm:
        Agent 主推理 LLM（OpenAI 风格可调用对象）；``None`` 时使用
        :class:`~src.react_agent.ChatLLM` 默认主备端点。
    router_llm:
        意图识别/路由专用 LLM（方案六的“小模型路由”）；``None`` 时复用 ``llm``。
    enable_llm_router:
        是否启用 LLM 路由；``False`` 时只走关键词规则（离线/测试用）。
    max_iterations / max_history_messages:
        ReAct 单轮最大迭代数 / 会话记忆滑窗条数。
    """

    def __init__(
        self,
        llm: Optional[LLMFn] = None,
        *,
        router_llm: Optional[LLMFn] = None,
        enable_llm_router: bool = True,
        max_iterations: int = 8,
        max_history_messages: int = 10,
        verbose: bool = False,
    ) -> None:
        register_all_domains()
        register_builtin_tools()

        self.llm: LLMFn = llm or ChatLLM(max_tokens=768, timeout=120, verbose=verbose)
        self.verbose = verbose
        self.router = IntentRouter(router_llm or self.llm, use_llm=enable_llm_router)
        summarizer = make_summarizer(self.llm) if max_history_messages > 0 else None
        self.memories = MemoryStore(
            max_messages=max_history_messages, summarizer=summarizer
        )
        self.strategy = ReActStrategy(max_iterations=max_iterations)

    # ------------------------------------------------------------------ #
    def respond(
        self,
        request: Union[AgentRequest, str],
        *,
        session_id: Optional[str] = None,
    ) -> AgentResult:
        """处理一次请求，返回 :class:`AgentResult`。"""
        req = AgentRequest.of(request, session_id=session_id)
        if not req.text.strip():
            raise ValueError("请求文本不能为空")

        memory: ConversationMemory = self.memories.memory(req.session_id)
        profile: UserProfile = self.memories.profile(req.session_id)

        decision = self.router.route(
            req.text, recent_texts=memory.recent_user_texts()
        )
        bundle = build_domain_bundle(decision.domains, base_prompt=BASE_SYSTEM_PROMPT)

        ctx = RequestContextData(
            session_id=req.session_id,
            domains=[s.id for s in bundle.specs],
            search_domains=bundle.search_domains,
            images=list(req.images),
        )
        with bind_context(ctx):
            result = self.strategy.run(
                request=req,
                decision=decision,
                bundle=bundle,
                memory=memory,
                profile=profile,
                llm=self.llm,
                verbose=self.verbose,
            )

        # 记忆与档案在本轮执行后回写，历史里不会混入当前问题
        memory.add_user(req.text)
        memory.add_assistant(result.answer)
        profile.remember(decision.entities)
        return result

    def chat(self, text: str, session_id: str = "default") -> str:
        """便捷方法：只取答案文本（CLI/Gradio 多轮对话用同一个 session_id）。"""
        return self.respond(text, session_id=session_id).answer


def build_care_agent(
    llm: Optional[LLMFn] = None,
    *,
    enable_llm_router: bool = True,
    max_iterations: int = 8,
    verbose: bool = False,
    **kwargs: Any,
) -> CareAgent:
    """构造一个开箱即用的 :class:`CareAgent`。"""
    return CareAgent(
        llm,
        enable_llm_router=enable_llm_router,
        max_iterations=max_iterations,
        verbose=verbose,
        **kwargs,
    )
