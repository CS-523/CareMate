# -*- coding: utf-8 -*-
"""编排层数据结构：多模态消息、请求/响应、路由决策、请求级上下文。

阶段 A 只走文本；``ImagePart`` 与 list[Part] 形式的多模态 content 为
阶段 C（图片诊断）预留，结构与 OpenAI Chat Completions 完全兼容，``ChatLLM``
可原样透传，纯文本路径不受任何影响。
"""

from __future__ import annotations

import contextlib
import contextvars
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Union

# --------------------------------------------------------------------------- #
# 枚举常量（用字符串常量，不引入 enum，方便直接与 JSON 互转）
# --------------------------------------------------------------------------- #

INTENT_CHITCHAT = "chitchat"      # 寒暄 / 与养护无关
INTENT_QA = "qa"                  # 知识问答
INTENT_DIAGNOSE = "diagnose"      # 症状诊断
INTENT_PLAN = "plan"              # 求方案 / 操作步骤
INTENT_CALCULATE = "calculate"    # 用量 / 剂量计算
INTENTS = (INTENT_CHITCHAT, INTENT_QA, INTENT_DIAGNOSE, INTENT_PLAN, INTENT_CALCULATE)

COMPLEXITY_SIMPLE = "simple"
COMPLEXITY_COMPLEX = "complex"

RISK_NORMAL = "normal"
RISK_HIGH = "high"

# 兜底领域 id；一次请求最多激活的领域数（1 主域 + 1 辅域）
GENERAL_DOMAIN = "general"
MAX_DOMAINS = 2


# --------------------------------------------------------------------------- #
# 多模态消息
# --------------------------------------------------------------------------- #


@dataclass
class TextPart:
    """文本片段。"""

    text: str

    def to_openai(self) -> Dict[str, str]:
        return {"type": "text", "text": self.text}


@dataclass
class ImagePart:
    """图片片段。``url`` 支持 http(s) 链接或 ``data:image/...;base64,`` 内嵌。"""

    url: str
    detail: str = "auto"

    def to_openai(self) -> Dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": self.url, "detail": self.detail}}


Part = Union[TextPart, ImagePart]
Content = Union[str, List[Part]]


@dataclass
class AgentMessage:
    """一条对话消息；阶段 A 只用字符串 content。"""

    role: str  # system / user / assistant
    content: Content

    def to_llm(self) -> Dict[str, Any]:
        if isinstance(self.content, str):
            return {"role": self.role, "content": self.content}
        return {"role": self.role, "content": [p.to_openai() for p in self.content]}


# --------------------------------------------------------------------------- #
# 请求 / 路由决策 / 响应
# --------------------------------------------------------------------------- #


@dataclass
class AgentRequest:
    """一次用户请求。

    Attributes:
        text: 用户文本。
        session_id: 会话 id，相同 id 共享多轮记忆与用户档案；默认每次新会话。
        images: 本轮上传的图片附件（阶段 C 使用，阶段 A 恒为空）。
    """

    text: str
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    images: List[ImagePart] = field(default_factory=list)

    @classmethod
    def of(cls, value: Union["AgentRequest", str], session_id: Optional[str] = None) -> "AgentRequest":
        """把裸字符串规整成 ``AgentRequest``。"""
        if isinstance(value, AgentRequest):
            return value
        return cls(text=str(value), session_id=session_id or uuid.uuid4().hex)


@dataclass
class RouteDecision:
    """路由结果。

    Attributes:
        domains: 激活领域 id 列表，主域在前，至多 ``MAX_DOMAINS`` 个；
            不含 general（组装时自动补）。
        intent / complexity / risk: 见模块级常量。
        entities: 抽出的实体（鱼种、缸尺寸、植物品种、症状等）。
        confidence: 0~1，低置信度时编排层会提示模型先澄清。
        source: 决策来源 ``rule`` / ``llm`` / ``fallback``。
        rationale: 可解释的路由理由（调试/评估用）。
    """

    domains: List[str]
    intent: str = INTENT_QA
    complexity: str = COMPLEXITY_SIMPLE
    risk: str = RISK_NORMAL
    entities: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "fallback"
    rationale: str = ""


@dataclass
class AgentResult:
    """编排层最终输出（结构化轨迹供方案第七章评估与后续轨迹微调解用）。"""

    answer: str
    domains: List[str]
    route: Optional[RouteDecision] = None
    citations: List[str] = field(default_factory=list)
    safety_warnings: List[str] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    plan: Any = None
    reflection_rounds: int = 0
    # 可在对话区渲染的书籍图鉴（DeterministicRAGStrategy 产出）；
    # 每项形如 {"path","caption","cite","score"}，纯文本 ReAct 路径恒为空
    display_images: List[Dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 请求级上下文（contextvars）
# --------------------------------------------------------------------------- #


@dataclass
class RequestContextData:
    """一次请求内对工具可见的上下文。

    工具签名对模型保持简洁（如 ``search_text(question)``），当前激活领域、
    本轮图片附件等由该上下文隐式注入；显式传入的同名参数仍可覆盖。
    """

    session_id: str
    domains: List[str]
    search_domains: List[str] = field(default_factory=list)
    images: List[ImagePart] = field(default_factory=list)


_CURRENT: "contextvars.ContextVar[Optional[RequestContextData]]" = contextvars.ContextVar(
    "care_agent_request_context", default=None
)


def get_current_context() -> Optional[RequestContextData]:
    """获取当前请求上下文（工具内部使用）；不在请求中时返回 ``None``。"""
    return _CURRENT.get()


@contextlib.contextmanager
def bind_context(data: RequestContextData) -> Iterator[None]:
    """在单次请求执行期间绑定上下文，退出时自动恢复。"""
    token = _CURRENT.set(data)
    try:
        yield
    finally:
        _CURRENT.reset(token)
