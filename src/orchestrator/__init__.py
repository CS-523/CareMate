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

from .runtime import (
    AgentRuntime,
    CLI_ENTRY,
    GRADIO_ENTRY,
    EntryConfig,
    build_care_agent,
)
from .schema import (
    AgentRequest,
    AgentResult,
    RouteDecision,
)

# 兼容别名：阶段三起统一门面为 AgentRuntime，旧名 CareAgent 继续可用
CareAgent = AgentRuntime

__all__ = [
    "AgentRuntime",
    "CareAgent",
    "build_care_agent",
    "EntryConfig",
    "CLI_ENTRY",
    "GRADIO_ENTRY",
    "AgentRequest",
    "AgentResult",
    "RouteDecision",
]
