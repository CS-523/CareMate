# -*- coding: utf-8 -*-
"""统一 Agent 运行时（阶段三）。

CLI 与 Gradio 两个入口共用同一个 :class:`AgentRuntime`，Runtime 收口
所有"与具体入口无关"的公共关注点：

- 注册中心初始化（领域 + 内置工具）与入口级工具授权（:class:`EntryConfig`）；
- 统一构造 LLM、会话记忆、意图路由；
- 按入口配置与激活领域组装 :class:`~src.orchestrator.registry.DomainBundle`；
- 绑定请求级上下文（``bind_context``，注册中心工具据此按领域过滤）；
- 策略调度：CLI 走 :class:`ReActStrategy`（路由 + 记忆 + 后处理），
  Gradio 走 :class:`DeterministicRAGStrategy`（确定性检索分流，事件流）；
- 联网兜底 Agent 的构造与缓存。

入口代码（``main.py`` / ``script/gradio_app.py``）只负责参数适配、交互与
结果渲染，不再直接拼装 bundle、上下文或策略。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from ..react_agent import ChatLLM, LLMFn
from .builtin_tools import register_builtin_tools
from .domains import register_all_domains
from .memory import ConversationMemory, MemoryStore, UserProfile, make_summarizer
from .prompts import BASE_SYSTEM_PROMPT
from .rag_answer import build_web_react_agent
from .registry import (
    CATEGORY_CALCULATE,
    DomainBundle,
    add_tool,
    build_domain_bundle,
)
from .router import IntentRouter
from .schema import (
    AgentRequest,
    AgentResult,
    RequestContextData,
    RouteDecision,
    bind_context,
)
from .strategies import DeterministicRAGStrategy, ReActStrategy

__all__ = [
    "AgentRuntime",
    "EntryConfig",
    "CLI_ENTRY",
    "GRADIO_ENTRY",
    "build_care_agent",
    "calculator",
]


def calculator(expression: str) -> str:
    """计算数学表达式，如 "(3+4)*2"。仅支持数字与 + - * / ( )。"""
    import re

    if not re.fullmatch(r"[\d\s+\-*/().eE]+", expression):
        raise ValueError("表达式包含非法字符")
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - 受限字符集


@dataclass(frozen=True)
class EntryConfig:
    """入口级配置：决定工具授权范围与默认迭代预算。

    Attributes:
        name: 入口名（调试用）。
        tool_allowlist: 工具白名单；``None`` 表示不做入口裁剪（CLI 全量授权）。
        web_tools: 勾选联网时在白名单基础上追加的工具（仅对白名单入口有意义）。
        register_calculator: 是否在本进程注册网页专用 calculator。
        max_iterations: ReAct 默认最大迭代数。
    """

    name: str
    tool_allowlist: Optional[frozenset] = None
    web_tools: frozenset = frozenset()
    register_calculator: bool = False
    max_iterations: int = 8


# CLI：不做入口裁剪，沿用注册中心全量工具（含 search_video/get_weather）
CLI_ENTRY = EntryConfig(name="cli")

# Gradio：最小授权三件套；联网时追加四个联网/阅读工具；明确排除天气/养护指南/视频
GRADIO_BASE_TOOLS = frozenset({"search_text", "search_image", "calculator"})
GRADIO_WEB_TOOLS = frozenset({
    "web_search", "web_deep_search", "read_webpage", "lookup_baike",
})
GRADIO_ENTRY = EntryConfig(
    name="gradio",
    tool_allowlist=GRADIO_BASE_TOOLS,
    web_tools=GRADIO_WEB_TOOLS,
    register_calculator=True,
    max_iterations=6,
)


class AgentRuntime:
    """两入口共用的运行时：公共配置 → 组装 → 策略调度 →（记忆）回写。

    Parameters
    ----------
    llm:
        Agent 主推理 LLM；``None`` 时使用 :class:`ChatLLM` 默认主备端点。
    config:
        入口配置（:data:`CLI_ENTRY` / :data:`GRADIO_ENTRY`）。
    router_llm / enable_llm_router / max_history_messages / verbose:
        与原 :class:`CareAgent` 保持一致；确定性分流路径不使用路由与记忆。
    """

    def __init__(
        self,
        llm: Optional[LLMFn] = None,
        *,
        config: EntryConfig = CLI_ENTRY,
        router_llm: Optional[LLMFn] = None,
        enable_llm_router: bool = True,
        max_iterations: Optional[int] = None,
        max_history_messages: int = 10,
        verbose: bool = False,
    ) -> None:
        register_all_domains()
        register_builtin_tools()
        # 网页计算器仅在 gradio 入口进程注册；CLI 全量授权但不含它
        if config.register_calculator:
            add_tool(calculator, name="calculator", category=CATEGORY_CALCULATE)

        self.config = config
        self.llm: LLMFn = llm or ChatLLM(max_tokens=768, timeout=120, verbose=verbose)
        self.verbose = verbose
        self.router = IntentRouter(router_llm or self.llm, use_llm=enable_llm_router)
        summarizer = make_summarizer(self.llm) if max_history_messages > 0 else None
        self.memories = MemoryStore(
            max_messages=max_history_messages, summarizer=summarizer
        )
        iterations = config.max_iterations if max_iterations is None else max_iterations
        self._react = ReActStrategy(max_iterations=iterations)
        self._rag = DeterministicRAGStrategy()
        # 联网兜底配置按"激活领域元组"缓存不可变 DomainBundle；每次请求构造独立
        # ReActAgent，避免并发请求共享 agent.trace 等可变状态
        self._web_bundles: Dict[Tuple[str, ...], DomainBundle] = {}

    # ------------------------------------------------------------------ #
    # 公共组装
    # ------------------------------------------------------------------ #
    def build_bundle(
        self, domain_ids: List[str], *, include_web: bool = False
    ) -> DomainBundle:
        """按入口白名单 + 激活领域组装 bundle。

        ``include_web=True`` 时在白名单入口追加联网工具（用于构造联网 Agent）。
        """
        allowlist = self.config.tool_allowlist
        if include_web and allowlist is not None and self.config.web_tools:
            allowlist = allowlist | self.config.web_tools
        return build_domain_bundle(
            list(domain_ids),
            base_prompt=BASE_SYSTEM_PROMPT,
            tool_allowlist=allowlist,
        )

    def _context(
        self, session_id: str, bundle: DomainBundle, request: AgentRequest
    ) -> RequestContextData:
        return RequestContextData(
            session_id=session_id,
            domains=[spec.id for spec in bundle.specs],
            search_domains=bundle.search_domains,
            images=list(request.images),
        )

    def _get_web_agent(self, domain_ids: Tuple[str, ...]) -> Any:
        """联网兜底 Agent（bundle 按领域缓存，Agent 实例按请求新建以保证并发安全）。"""
        if domain_ids not in self._web_bundles:
            self._web_bundles[domain_ids] = self.build_bundle(
                list(domain_ids), include_web=True
            )
        agent = build_web_react_agent(self._web_bundles[domain_ids], llm=self.llm)
        if hasattr(agent, "max_iterations"):
            agent.max_iterations = self._react.max_iterations
        return agent

    # ------------------------------------------------------------------ #
    # CLI 路径：意图路由 → ReAct 策略 → 记忆/档案回写
    # ------------------------------------------------------------------ #
    def respond(
        self,
        request: Union[AgentRequest, str],
        *,
        session_id: Optional[str] = None,
    ) -> AgentResult:
        """处理一次请求（路由 + ReAct），返回 :class:`AgentResult`。"""
        req = AgentRequest.of(request, session_id=session_id)
        if not req.text.strip():
            raise ValueError("请求文本不能为空")

        memory: ConversationMemory = self.memories.memory(req.session_id)
        profile: UserProfile = self.memories.profile(req.session_id)

        decision = self.router.route(
            req.text, recent_texts=memory.recent_user_texts()
        )
        bundle = self.build_bundle(decision.domains)

        with bind_context(self._context(req.session_id, bundle, req)):
            result = self._react.run(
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
        """便捷方法：只取答案文本（CLI 多轮对话用同一个 session_id）。"""
        return self.respond(text, session_id=session_id).answer

    # ------------------------------------------------------------------ #
    # Gradio 路径：确定性检索分流（事件流，业务层不感知 UI/yield）
    # ------------------------------------------------------------------ #
    def run_deterministic_events(
        self,
        *,
        text: str,
        session_id: str = "gradio",
        domain: Optional[str] = None,
        allow_web: bool = False,
        image_path: Optional[str] = None,
        history_text: str = "",
    ) -> Iterator[Dict[str, Any]]:
        """运行确定性分流策略，逐事件产出状态，末尾产出结果。

        事件为纯 dict（``{"kind":"status",...}`` / ``{"kind":"result",...}``），
        不依赖任何 UI 对象；入口侧自行把状态事件转成界面流式更新。
        """
        domain_ids = [domain] if domain else []
        bundle = self.build_bundle(domain_ids, include_web=allow_web)
        req = AgentRequest(text=text, session_id=session_id)
        rule_decision = IntentRouter(llm=None, use_llm=False).route(text)
        decision = RouteDecision(
            domains=list(domain_ids) if domain_ids else list(rule_decision.domains),
            intent=rule_decision.intent,
            complexity=rule_decision.complexity,
            risk=rule_decision.risk,
            confidence=rule_decision.confidence,
            source="rule",
            rationale=rule_decision.rationale,
        )
        web_factory = (
            (lambda: self._get_web_agent(tuple(domain_ids))) if allow_web else None
        )

        # 注意：不能在生成器里用 `with bind_context(...)` 包住 yield —— Gradio 经
        # anyio 线程池逐次 next() 驱动本生成器，set/reset 可能落在不同线程的
        # contextvars.Context，导致 "Token was created in a different Context"。
        # 确定性检索的 domain 均显式传参；只有联网 Agent 的注册工具需要上下文，
        # 由策略在 agent.run() 这一同步调用内部紧贴绑定（不跨 yield）。
        yield from self._rag.run_events(
            request=req,
            decision=decision,
            bundle=bundle,
            llm=self.llm,
            allow_web=allow_web,
            image_path=image_path,
            domain=domain,
            history_text=history_text,
            web_agent_factory=web_factory,
        )


def build_care_agent(
    llm: Optional[LLMFn] = None,
    *,
    enable_llm_router: bool = True,
    max_iterations: int = 8,
    verbose: bool = False,
    **kwargs: Any,
) -> AgentRuntime:
    """构造一个开箱即用的 CLI :class:`AgentRuntime`（兼容旧 CareAgent 工厂）。"""
    return AgentRuntime(
        llm,
        config=CLI_ENTRY,
        enable_llm_router=enable_llm_router,
        max_iterations=max_iterations,
        verbose=verbose,
        **kwargs,
    )
