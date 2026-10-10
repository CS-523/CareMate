# -*- coding: utf-8 -*-
"""多轮对话记忆与用户档案（方案 5.4 个性化适配的前置组件）。

- :class:`ConversationMemory`：消息列表按条数滑窗；超出窗口的旧消息经 LLM 滚动摘要，
  摘要失败退化为纯截断，绝不打断对话。
- :class:`UserProfile`：跨轮保存鱼缸尺寸/鱼种/植物品种等实体，回答前注入 prompt。
- :class:`MemoryStore`：按 session_id 管理每个会话的记忆与档案。
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

from ..react_agent import LLMFn
from .prompts import SUMMARIZE_PROMPT
from .schema import AgentMessage

logger = logging.getLogger(__name__)

# 摘要器：输入 (旧摘要, 待并入的 OpenAI 风格消息列表)，返回新摘要
Summarizer = Callable[[str, List[Dict[str, str]]], str]


class ConversationMemory:
    """单会话记忆。

    Parameters
    ----------
    max_messages:
        滑窗保留的最近消息条数（user/assistant 各算一条）。
    summarizer:
        可选的滚动摘要函数；为 ``None`` 时超窗旧消息直接丢弃。
    """

    def __init__(
        self,
        max_messages: int = 10,
        summarizer: Optional[Summarizer] = None,
    ) -> None:
        self.max_messages = max_messages
        self.summarizer = summarizer
        self.summary = ""
        self.messages: List[AgentMessage] = []

    def add_user(self, text: str) -> None:
        # 与 ReActAgent.run 的单轮格式保持一致，历史回灌时无需再转换
        self._append(AgentMessage(role="user", content=f"Question: {text}"))

    def add_assistant(self, text: str) -> None:
        self._append(AgentMessage(role="assistant", content=text))

    def _append(self, message: AgentMessage) -> None:
        self.messages.append(message)
        overflow = len(self.messages) - self.max_messages
        if overflow > 0:
            dropped = self.messages[:overflow]
            self.messages = self.messages[overflow:]
            self._compact(dropped)

    def _compact(self, dropped: List[AgentMessage]) -> None:
        """把滑窗挤出的旧消息并入摘要；摘要器不可用/失败时静默丢弃。"""
        if self.summarizer is None:
            return
        try:
            dialogue = "\n".join(
                f"{'用户' if m.role == 'user' else '助手'}: {m.content}"
                for m in dropped
            )
            new_summary = self.summarizer(self.summary, [m.to_llm() for m in dropped])
            if new_summary and new_summary.strip():
                self.summary = new_summary.strip()
        except Exception as exc:  # 摘要只是增强，失败不能影响主链路，但要留日志
            logger.warning(
                "会话历史滚动摘要失败，本次旧消息直接丢弃: %s: %s",
                type(exc).__name__,
                str(exc)[:200],
            )
            return

    def openai_history(self) -> List[Dict[str, str]]:
        """输出可直接放进 ReActAgent.run(history=...) 的消息列表。"""
        history: List[Dict[str, str]] = []
        if self.summary:
            history.append({"role": "system", "content": f"之前对话的摘要：{self.summary}"})
        history.extend(
            {"role": m.role, "content": m.content}
            for m in self.messages
            if isinstance(m.content, str)
        )
        return history

    def recent_user_texts(self, n: int = 3) -> List[str]:
        """最近 n 条用户原文（去掉 "Question: " 前缀），供路由识别话题延续。"""
        texts = [
            m.content[len("Question: ") :]
            for m in self.messages
            if m.role == "user" and isinstance(m.content, str)
        ]
        return texts[-n:]


class UserProfile:
    """跨轮记住用户条件（缸尺寸、鱼种、植物品种、环境等）。"""

    def __init__(self) -> None:
        self.values: Dict[str, str] = {}

    # 路由实体的英文槽位 -> 注入 prompt 时的中文标签
    _LABELS = {
        "fish_species": "鱼种",
        "tank_size": "鱼缸规格",
        "water_temperature": "水温",
        "ph": "pH",
        "stocking_density": "饲养密度",
        "symptoms": "症状",
        "duration": "持续时间",
        "medication": "在用药物",
        "plant_species": "植物品种",
        "pot_size": "花盆规格",
        "light_environment": "光照环境",
        "watering_frequency": "浇水频率",
        "fertilizer": "在用肥料",
        "indoor_outdoor": "室内/室外",
    }

    def remember(self, entities: Dict[str, object]) -> None:
        """合并路由抽出的实体；新值非空时覆盖旧值。"""
        for key, value in (entities or {}).items():
            text = str(value).strip()
            if text:
                self.values[str(key)] = text

    def render(self) -> str:
        if not self.values:
            return ""
        lines = [
            f"- {self._LABELS.get(k, k)}：{v}"
            for k, v in self.values.items()
        ]
        return "\n".join(lines)


class MemoryStore:
    """按 session_id 持有记忆与用户档案。"""

    def __init__(
        self,
        *,
        max_messages: int = 10,
        summarizer: Optional[Summarizer] = None,
    ) -> None:
        self._memories: Dict[str, ConversationMemory] = {}
        self._profiles: Dict[str, UserProfile] = {}
        self.max_messages = max_messages
        self.summarizer = summarizer

    def memory(self, session_id: str) -> ConversationMemory:
        if session_id not in self._memories:
            self._memories[session_id] = ConversationMemory(
                max_messages=self.max_messages, summarizer=self.summarizer
            )
        return self._memories[session_id]

    def profile(self, session_id: str) -> UserProfile:
        if session_id not in self._profiles:
            self._profiles[session_id] = UserProfile()
        return self._profiles[session_id]


def make_summarizer(llm: LLMFn) -> Summarizer:
    """用主 LLM 构造滚动摘要器（异常由 ConversationMemory 统一吞掉）。"""

    def _summarize(old_summary: str, messages: List[Dict[str, str]]) -> str:
        dialogue = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        prompt = SUMMARIZE_PROMPT.format(
            old_summary=old_summary or "（暂无）", dialogue=dialogue
        )
        return llm([{"role": "user", "content": prompt}])

    return _summarize
