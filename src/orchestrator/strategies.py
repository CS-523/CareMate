# -*- coding: utf-8 -*-
"""编排策略。

阶段 A 只提供 :class:`ReActStrategy`——直接驱动现有 ``ReActAgent`` 的
Thought/Action/Observation 循环，注入组装好的领域 system prompt、工具集与会话历史。

阶段 B 将在此新增 ``PlanExecuteReflectStrategy``（Plan → 逐子问题执行 →
Synthesize → Reflect），并在 :class:`~src.orchestrator.CareAgent` 中按
复杂度/风险等级选择；策略接口保持一致，新增策略不改门面调用方式。
"""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Dict, List, Optional, Protocol

from ..react_agent import LLMFn, ReActAgent, Tool
from .baidu_vision import identify_species_baidu, is_baidu_vision_configured
from .memory import ConversationMemory, UserProfile
from .prompts import CHITCHAT_SYSTEM_PROMPT, compose_system_prompt
from .rag_answer import build_web_react_agent, direct_answer
from .rag_evidence import (
    gather_text_evidence,
)
from .registry import DomainBundle, RISK_SENSITIVE, get_domain
from .schema import (
    AgentRequest,
    AgentResult,
    INTENT_CHITCHAT,
    RISK_HIGH,
    RequestContextData,
    RouteDecision,
    bind_context,
)
from .vision import (
    gather_image_evidence,
    pick_image_query,
    search_display_images,
    vlm_describe_image,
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


def _collect_safety_warnings(
    decision: RouteDecision,
    bundle: DomainBundle,
    steps: List[Dict[str, Any]],
) -> List[str]:
    """高风险路由或实际调用了敏感工具时，统一收集领域安全提示。

    所有编排策略共用本函数，保证安全警告跨策略一致露出。
    """
    sensitive_tools = {spec.name for spec in bundle.tools if spec.risk == RISK_SENSITIVE}
    used_sensitive = any(step.get("action") in sensitive_tools for step in steps)
    if decision.risk != RISK_HIGH and not used_sensitive:
        return []
    warnings: List[str] = []
    for rule in bundle.safety_rules.values():
        if rule not in warnings:
            warnings.append(rule)
    if not warnings:
        for did in decision.domains:
            spec = get_domain(did)
            if spec:
                for rule in spec.safety_rules.values():
                    if rule not in warnings:
                        warnings.append(rule)
    return warnings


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
        safety_warnings = _collect_safety_warnings(decision, bundle, steps)

        return AgentResult(
            answer=answer,
            domains=[s.id for s in bundle.specs],
            route=decision,
            citations=citations,
            safety_warnings=safety_warnings,
            steps=steps,
        )


def build_user_query(question: str, history_text: str = "", evidence: str = "") -> str:
    """组装交给联网 Agent 的最终问题：历史上下文 + 证据 + 当前问题。"""
    pieces: List[str] = []
    if history_text.strip():
        pieces.append(f"对话历史（供你理解上下文，不要重复回答旧问题）：\n{history_text}")
    if evidence:
        pieces.append(evidence)
    pieces.append(
        f"用户当前问题：{question}\n\n"
        "请基于以上资料给出可执行的诊断与处理步骤，关键论断必须标注来源；"
        "涉及用药/翻缸/换土等操作要提示风险。"
    )
    return "\n".join(pieces)


_GENERIC_IMAGE_PROMPTS = frozenset({
    "请帮我诊断这张图片。",
    "请帮我诊断这张图片",
    "请诊断这张图片",
    "帮我看看这张图片",
    "看看这张图",
    "看图",
})


def _build_image_text_query(question: str, image_desc: str) -> str:
    """结合用户文字与 VLM 图片描述构造文本知识库检索 query。

    用户只上传图片未打字时，入口会填通用占位文案（如“请帮我诊断这张图片。”），
    此时直接以 VLM 客观描述检索，避免通用模板稀释检索向量。
    """
    q = (question or "").strip()
    desc = (image_desc or "").strip()
    if not desc:
        return q
    if not q or q in _GENERIC_IMAGE_PROMPTS:
        return desc
    return f"{q}\n{desc}"


class DeterministicRAGStrategy:
    """确定性检索分流策略（原 Gradio 内联流程，阶段二迁入编排层）。

    步骤：
    1) 若本轮带图片：先由 VLM 客观描述症状/品种，再将描述与用户问题一并
       用于文本知识库和相似图鉴检索；VLM 故障降级为仅按文字检索，不阻断问答；
    2) 系统做确定性文本检索，按最高相关度（``TEXT_STRONG_SCORE``=0.75）
       判定知识库是否覆盖；
    3) 覆盖 → 直接据证据生成（不调任何工具）；未覆盖且允许联网 → ReAct 联网；
       未覆盖且不联网 → 基于弱证据谨慎作答；
    4) 纯文字提问且覆盖时，先抽具体品种名再配品种图鉴。

    与 :class:`ReActStrategy` 共用同一 ``run(...)`` 关键字主参数，额外通过
    可选 kwargs 接收图片/联网/状态回调，CareAgent 门面不调用也不受影响。
    """

    def run_events(  # noqa: PLR0913 - 与策略接口对齐，附加入口相关参数
        self,
        *,
        request: AgentRequest,
        decision: RouteDecision,
        bundle: DomainBundle,
        memory: Optional[ConversationMemory] = None,
        profile: Optional[UserProfile] = None,
        llm: LLMFn,
        # —— 确定性 RAG 专用可选参数 ——
        allow_web: bool = False,
        image_path: Optional[str] = None,
        domain: Optional[str] = None,
        history_text: str = "",
        web_agent_factory: Optional[Callable[[], ReActAgent]] = None,
    ):
        """生成器：先产出若干 ``{"kind":"status","text","citations"}`` 事件，
        最后产出一个 ``{"kind":"result","result": AgentResult}``。

        Gradio 逐事件转成流式 yield；CLI/测试可用 :meth:`run` 取最终结果。
        ``web_agent_factory`` 仅在真正进入联网分支时惰性调用（便于复用缓存 Agent）。
        """
        def status(text: str, cites: List[str]) -> Dict[str, Any]:
            return {"kind": "status", "text": text, "citations": list(cites)}

        citations: List[str] = []
        display_images: List[Dict[str, Any]] = []
        evidence_parts: List[str] = []
        agent: Optional[ReActAgent] = None

        # 1) 图片：先做 VLM 客观描述（若开启联网且配置了百度识图，则同步调用百度动植物识别定种）
        image_desc = ""
        if image_path:
            if allow_web and is_baidu_vision_configured():
                try:
                    yield status("① 正在调用百度公网图像识别定种 …", citations)
                    baidu_res = identify_species_baidu(image_path, domain=domain)
                    if baidu_res.get("ok") and baidu_res.get("summary"):
                        evidence_parts.append(baidu_res["summary"])
                        for c in baidu_res.get("citations") or []:
                            if c not in citations:
                                citations.append(c)
                except Exception as exc:  # noqa: BLE001 - 公网识图故障不阻断本地流程
                    evidence_parts.append(f"（百度图像识别暂不可用：{exc}）")

            try:
                yield status("① 视觉模型正在识别图片 …", citations)
                image_desc = (vlm_describe_image(image_path) or "").strip()
            except Exception as exc:  # noqa: BLE001 - VLM 故障不阻断文字问答
                evidence_parts.append(
                    f"【图片识别失败】视觉模型暂时不可用（{type(exc).__name__}: {exc}），"
                    "请仅凭文字资料分析，或稍后重试图片诊断。"
                )

        # 2) 确定性文本知识库检索（有图且 VLM 成功时融合视觉描述检索）
        text_step_label = (
            "② 正在检索本地知识库 …" if image_path else "① 正在检索本地知识库 …"
        )
        yield status(text_step_label, citations)
        text_query = (
            _build_image_text_query(request.text, image_desc)
            if image_desc
            else request.text
        )
        text_evidence, text_cites, covered = gather_text_evidence(text_query, domain)
        evidence_parts.append(text_evidence)
        citations.extend(text_cites)

        # 3) 相似图鉴检索（仅 VLM 成功时执行）
        if image_desc:
            try:
                yield status("正在检索相似图片 …", citations)
                if "image_path" in inspect.signature(gather_image_evidence).parameters:
                    image_evidence, image_cites, display_images = gather_image_evidence(
                        image_desc, request.text, domain, image_path=image_path
                    )
                else:
                    image_evidence, image_cites, display_images = gather_image_evidence(
                        image_desc, request.text, domain
                    )
                evidence_parts.append(image_evidence)
                citations.extend(image_cites)
            except Exception as exc:  # noqa: BLE001 - 相似图检索异常不阻断文字问答
                evidence_parts.append(
                    f"【图片识别结果】{image_desc}\n"
                    f"（相似图片检索失败：{type(exc).__name__}: {exc}）"
                )

        evidence = "\n\n".join(p for p in evidence_parts if p)

        # 3) 分流：联网模式下交由 Agent 自主判断本地资料是否足够或需联网补充；离线模式按覆盖度生成
        if allow_web:
            if not image_path and covered:
                yield status("③ 正在选取相关图鉴图片 …", citations)
                image_query = pick_image_query(request.text, llm=llm)
                if image_query:
                    display_images = search_display_images(image_query, domain)
            yield status("③ 正在交由 Agent 综合评估资料并决定是否联网 …", citations)
            if web_agent_factory is not None:
                agent = web_agent_factory()
            else:
                agent = build_web_react_agent(bundle, llm=llm)
            query = build_user_query(request.text, history_text, evidence)
            # 仅在这一同步调用内绑定请求上下文（不可跨 yield，否则 Gradio/anyio
            # 跨线程驱动生成器时 contextvar token 无法 reset）；注册中心的
            # search_text/search_image 据此按所选领域过滤
            ctx = RequestContextData(
                session_id=request.session_id,
                domains=[spec.id for spec in bundle.specs],
                search_domains=bundle.search_domains,
            )
            with bind_context(ctx):
                answer = agent.run(query)
            mode = "web_react"
        elif covered:
            if not image_path:
                yield status("③ 正在选取相关图鉴图片 …", citations)
                image_query = pick_image_query(request.text, llm=llm)
                if image_query:
                    display_images = search_display_images(image_query, domain)
            yield status("④ 正在基于知识库资料生成回答 …", citations)
            answer = direct_answer(
                request.text, evidence, history_text=history_text, llm=llm
            )
            mode = "direct"
        else:
            yield status("③ 知识库未覆盖，基于现有资料谨慎作答 …", citations)
            answer = direct_answer(
                request.text,
                evidence,
                low_confidence=True,
                history_text=history_text,
                llm=llm,
            )
            mode = "cautious"

        steps: List[Dict[str, Any]] = [{
            "type": "deterministic_rag",
            "mode": mode,
            "covered": covered,
            "image": bool(image_path),
        }]
        if mode == "web_react":
            steps.extend(list(getattr(agent, "trace", [])))
            for cite in _extract_citations(answer, steps):
                if cite not in citations:
                    citations.append(cite)

        result = AgentResult(
            answer=answer,
            domains=[spec.id for spec in bundle.specs],
            route=decision,
            citations=citations,
            safety_warnings=_collect_safety_warnings(decision, bundle, steps),
            steps=steps,
            display_images=display_images,
        )
        yield {"kind": "result", "result": result}

    def run(self, **kwargs) -> AgentResult:
        """同步执行并只返回最终 :class:`AgentResult`（CLI/测试用，丢弃状态事件）。"""
        result: Optional[AgentResult] = None
        for event in self.run_events(**kwargs):
            if event.get("kind") == "result":
                result = event["result"]
        assert result is not None, "DeterministicRAGStrategy 未产出结果"
        return result
