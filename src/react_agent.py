# -*- coding: utf-8 -*-
"""一个最小可用的 ReAct Agent 封装。

用法概览
--------
1. 准备工具：直接传普通函数（用函数名与 docstring 作为描述），或显式构造 ``Tool``。
2. 准备 LLM：任何形如 ``llm(messages: list[dict]) -> str`` 的可调用对象均可，
   ``messages`` 为 OpenAI 风格的消息列表；模块末尾提供了面向 ms-swift
   （``swift deploy``，OpenAI 兼容端点）的 ``ChatLLM``，内置主备两个候选并自动故障切换。
3. 运行：

       agent = ReActAgent(llm=llm, tools=[calc, weather],
                          max_iterations=5, verbose=True)
       answer = agent.run("帮我算一下 (3+4)*2")

ReAct 每轮协议：``Thought -> Action/Action Input -> Observation``，
模型输出 ``Final Answer`` 时结束。
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union
from urllib.parse import urlparse

from .agent_policy import EVIDENCE_INTEGRITY_RULES as _EVIDENCE_INTEGRITY_RULES

logger = logging.getLogger(__name__)

# LLM 协议：输入 OpenAI 风格消息列表，返回文本
LLMFn = Callable[[List[Dict[str, str]]], str]

_OBSERVATION_MAX_CHARS = 2000
_REASON_MAX_CHARS = 120
# 日志中长文本（query / 模型原始输出 / 工具参数）的截断长度
_LOG_FIELD_MAX_CHARS = 500


def _clip(text: Any, limit: int = _LOG_FIELD_MAX_CHARS) -> str:
    """把日志字段截断到固定长度，防止超长模型输出撑爆日志文件。"""
    rendered = str(text).replace("\n", "\\n")
    return rendered if len(rendered) <= limit else rendered[:limit] + f"...（共 {len(rendered)} 字符）"

# 默认候选：ms-swift 多卡部署，主 4B-Instruct(8001) / 备 2B-Instruct(8000)，均为非思考模型
# 4B 推理与工具调用更稳，作为默认；2B 仅在 4B 端点不可用时兜底
# model id 以服务端 GET /v1/models 的返回为准（swift deploy 默认不带 "Qwen/" 前缀）
_DEFAULT_CANDIDATES = (
    ("Qwen3-VL-4B-Instruct", "http://localhost:8001/v1"),
    ("Qwen3-VL-2B-Instruct", "http://localhost:8000/v1"),
)

# 收尾/兜底时必须遵守的证据诚信约束：统一引用 src.agent_policy 的单一来源
# （防小模型编造书名、跨物种套用治疗参数），见文件顶部导入。

# 防御性剥离 <think>...</think> 思考链（Instruct 正常不会输出）
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# 小模型常把 JSON 写成中文全角标点，做一次等价修复
_FULLWIDTH_MAP = str.maketrans(
    {"“": '"', "”": '"', "‘": "'", "’": "'", "：": ":", "，": ","}
)

# 小模型想结束时偶尔不写 Final Answer，而是虚构这些“结束工具”
_FINAL_ACTION_ALIASES = {
    "finalize_answer", "final_answer", "finalanswer", "finish",
    "final", "done", "answer", "give_final_answer", "submit_answer",
}


def _balanced_slice(text: str, start: int, open_ch: str, close_ch: str) -> Optional[str]:
    """从 ``start`` 处的开括号起，截取第一个括号平衡的子串（识别字符串与转义）。"""
    depth = 0
    in_string: Optional[str] = None
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
            continue
        if ch in ('"', "'"):
            in_string = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_action_input(raw_input: str) -> Any:
    """把 Action Input 解析成 Python 对象；尽力兼容小模型的非标准写法。

    依次尝试：原样 JSON → 全角标点修复后的 JSON → 截取平衡括号片段
    （去掉模型在 JSON 后夹带的格式模板等杂质）再解析。
    全部失败时返回哨兵 ``_RAW_TEXT``，调用方按纯文本处理。
    """
    text = (raw_input or "").strip()
    if not text:
        return _RAW_TEXT

    candidates = [text, text.translate(_FULLWIDTH_MAP)]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        if start != -1:
            segment = _balanced_slice(text, start, open_ch, close_ch)
            if segment and segment not in candidates:
                candidates.extend([segment, segment.translate(_FULLWIDTH_MAP)])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
    return _RAW_TEXT


class _RawText:
    """哨兵：Action Input 无法解析为 JSON，按纯文本位置参数处理。"""


_RAW_TEXT = _RawText()


@dataclass
class Tool:
    """显式工具定义。``func`` 为真正执行的函数。"""

    name: str
    description: str
    func: Callable[..., Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.func(*args, **kwargs)


@dataclass
class ModelCandidate:
    """一个 LLM 部署候选。

    Attributes:
        name: 请求体中的 ``model`` 字段，以部署后 ``GET {base_url}/v1/models``
            的返回为准。
        base_url: 该候选的 OpenAI 兼容端点；为 ``None`` 时回退到 ``ChatLLM``
            的全局 ``base_url`` / 环境变量 ``OPENAI_BASE_URL``。
    """

    name: str
    base_url: Optional[str] = None


class _EmptyResponseError(RuntimeError):
    """模型返回空内容（视为可切换的瞬时故障）。"""


def _as_tool(tool: Union[Tool, Callable[..., Any]]) -> Tool:
    """把普通函数包装成 Tool：名称取 ``__name__``，描述取 docstring。"""
    if isinstance(tool, Tool):
        return tool
    if not callable(tool):
        raise TypeError(f"工具必须是 Tool 或可调用对象，收到: {type(tool)!r}")
    name = getattr(tool, "__name__", None)
    if not isinstance(name, str) or not name:
        raise TypeError(
            f"无法从 {tool!r} 推断工具名称，请用 Tool(name=..., description=..., func=...) 显式构造"
        )
    description = (inspect.getdoc(tool) or "").strip()
    return Tool(name=name, description=description, func=tool)


class ReActAgent:
    """ReAct Agent。

    Parameters
    ----------
    llm:
        形如 ``llm(messages) -> str`` 的可调用对象（如 :class:`ChatLLM`）。
    tools:
        任意工具列表，元素可以是 :class:`Tool` 或带 docstring 的普通函数。
    max_iterations:
        单次 ``run`` 最多执行的 Thought/Action 轮数，防止死循环。
    verbose:
        为 ``True`` 时打印每轮的 Thought / Action / Action Input / Observation；
        若 ``llm`` 带有可写的 ``verbose`` 属性（如 :class:`ChatLLM`），会一并打开
        其候选切换日志。
    system_prompt:
        可选的自定义系统提示词；为空时使用内置 ReAct 模板（自定义时也会自动
        追加 ReAct 输出协议段）。
    tool_call_limits:
        工具族调用预算：``{正则: 次数}``，凡工具名匹配任一正则的调用合并计数，
        超限后不再执行并回喂“必须立即 Final Answer”的 Observation。
        例如 ``{r"^(search_text|web_search)$": 3}`` 表示这两个搜索工具合计最多 3 次，
        用于在框架层强制小模型不要反复换词搜索。
    """

    def __init__(
        self,
        llm: LLMFn,
        tools: Optional[List[Union[Tool, Callable[..., Any]]]] = None,
        max_iterations: int = 5,
        verbose: bool = False,
        system_prompt: Optional[str] = None,
        tool_call_limits: Optional[Dict[str, int]] = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations 必须 >= 1")
        self.llm = llm
        self.max_iterations = max_iterations
        self.verbose = verbose
        # 预编译工具族预算正则；执行期对命中的工具名合并计数
        self.tool_call_limits = [
            (re.compile(pattern), int(limit)) for pattern, limit in (tool_call_limits or {}).items()
        ]

        wrapped = [_as_tool(t) for t in (tools or [])]
        names = [t.name for t in wrapped]
        if len(names) != len(set(names)):
            raise ValueError(f"工具名称重复: {names}")
        self.tools: Dict[str, Tool] = {t.name: t for t in wrapped}
        # 自定义 prompt 也必须追加 ReAct 输出协议（格式/规则/工具清单）
        self.system_prompt = (
            self._with_protocol(system_prompt, self._react_protocol())
            if system_prompt
            else self._default_system_prompt()
        )

        # 联动打开 LLM 侧的切换日志（仅对提供 verbose 属性的客户端生效）
        if verbose and hasattr(self.llm, "verbose"):
            try:
                self.llm.verbose = True
            except Exception:
                pass

        # 最近一次 run 的结构化轨迹（Thought/Action/Observation/Final Answer），
        # 供编排层组装引用、安全提示与评估导出
        self.trace: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    # Prompt
    # ------------------------------------------------------------------ #
    def _react_protocol(self) -> str:
        """ReAct 输出协议段（格式 + 规则 + 工具清单）。

        无论使用默认 prompt 还是外部传入的自定义 system prompt，都必须带上这一段，
        否则小模型不知道 Thought/Action/Final Answer 的输出约定，容易自行发明
        ``finalize_answer`` 之类的伪工具。
        """
        if self.tools:
            tool_block = "\n".join(
                f"- {t.name}: {t.description or '（无描述）'}" for t in self.tools.values()
            )
            tool_names = ", ".join(self.tools)
        else:
            tool_block = "（当前没有提供任何工具）"
            tool_names = "（无）"

        return f"""严格使用下面的 ReAct 格式输出，每次只输出下一步：

Question: 用户提出的问题
Thought: 你对当前情况的分析，以及下一步该做什么
Action: 要调用的工具名称，必须是 [{tool_names}] 之一
Action Input: 传给工具的输入，可以是普通文本，也可以是 JSON 对象（如 {{"key": "value"}}）
Observation: 工具返回的结果
...（Thought / Action / Action Input / Observation 可以重复多轮）
Thought: 我已经掌握足够信息，可以回答了
Final Answer: 给用户的最终回答

规则：
1. 每轮必须先输出 Thought，然后要么输出 Action + Action Input，要么直接输出 Final Answer。
2. 不要编造 Observation，Observation 由系统在工具执行后提供。
3. 信息足够后立刻用“Final Answer:”结束，不要做多余的工具调用；
   不存在 finalize_answer / finish 之类的工具，结束只能写 Final Answer。
4. 如果上一轮格式解析失败，请按上述格式重新输出。
5. 不要用完全相同的参数重复调用同一个工具：结果不相关时换一组不同关键词/参数
   （同义词、更具体或更简短的说法）；连续两次都拿不到相关结果，就直接用
   Final Answer 如实说明没查到，不要继续循环。
6. 搜索/检索类工具（web_search、search_text、web_deep_search 等）累计最多调用 3 次：
   仍无足够资料时，也要基于已获得的结果与你的常识给出当前最佳回答、说明依据与局限，
   立即用 Final Answer 结束，严禁反复换关键词继续搜索。
7. 你不能在回答过程中向用户追问：不存在“询问用户/ask_user”之类的工具，
   Action 只能是上方列出的工具名；需要更多信息时，直接基于常见情况作答，
   并在 Final Answer 里说明假设与建议用户补充的信息。

可用工具：
{tool_block}"""

    def _default_system_prompt(self) -> str:
        return (
            "你可以通过反复的推理（Reasoning）与行动（Acting）来回答问题。\n\n"
            + self._react_protocol()
        )

    @staticmethod
    def _with_protocol(system_prompt: Optional[str], protocol: str) -> str:
        """外部自定义 prompt 也要拼上 ReAct 协议段。"""
        if not system_prompt:
            return protocol
        return f"{system_prompt.rstrip()}\n\n{protocol}"

    # ------------------------------------------------------------------ #
    # 解析与工具执行
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_alias_answer(raw_input: str) -> str:
        """从“伪结束工具”的 Action Input 中提取最终答案正文。"""
        parsed = parse_action_input(raw_input)
        if parsed is _RAW_TEXT:
            return raw_input
        if isinstance(parsed, dict):
            for key in ("final_answer", "answer", "result", "response", "text", "content"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return json.dumps(parsed, ensure_ascii=False)
        return str(parsed)

    @staticmethod
    def _parse_response(text: str) -> Dict[str, Any]:
        """解析模型一轮输出。

        返回:
            {"type": "final", "answer": str}
            {"type": "action", "thought": str, "action": str, "action_input": str}
            {"type": "error", "reason": str}
        """
        text = text.strip()
        # 防御性剥离思考链，避免思考过程中举例的格式串干扰字段匹配
        text = _THINK_BLOCK_RE.sub("", text).strip()

        final_labels = list(re.finditer(r"Final Answer\s*:\s*", text))
        if final_labels:
            return {"type": "final", "answer": text[final_labels[-1].end() :].strip()}

        action_matches = list(
            re.finditer(r"^\s*Action\s*:\s*(.+?)\s*$", text, re.MULTILINE)
        )
        input_labels = list(re.finditer(r"Action Input\s*:\s*", text))

        if not action_matches:
            return {"type": "error", "reason": "未找到 `Action:` 或 `Final Answer:` 字段"}

        action_match = action_matches[-1]
        action = action_match.group(1).strip()

        # 兼容小模型偏差：想结束时不写 Final Answer，而是调用虚构的
        # finalize_answer/finish/done 等“工具”，此时把其输入内容当作最终答案
        if action.lower() in _FINAL_ACTION_ALIASES:
            if not input_labels:
                # 没有 Action Input 时，取 Action 行之后的全部文本
                tail = text[action_match.end() :].strip()
                return {"type": "final", "answer": tail}
            input_label = input_labels[-1]
            next_observation = re.search(r"\n\s*Observation\s*:", text[input_label.end() :])
            input_end = (
                input_label.end() + next_observation.start() if next_observation else len(text)
            )
            raw_input = text[input_label.end() : input_end].strip()
            return {"type": "final", "answer": ReActAgent._extract_alias_answer(raw_input)}

        if not input_labels:
            return {"type": "error", "reason": "找到 `Action:` 但缺少 `Action Input:` 字段"}

        # Action Input 取最后一个标签，内容截到其后第一个 Observation 标签之前
        input_label = input_labels[-1]
        next_observation = re.search(r"\n\s*Observation\s*:", text[input_label.end() :])
        input_end = (
            input_label.end() + next_observation.start() if next_observation else len(text)
        )
        action_input = text[input_label.end() : input_end].strip()

        # Thought 取最后一个位于 Action 之前的标签，内容为标签后到 Action 之间的文本
        thought = ""
        for label_match in re.finditer(r"Thought\s*:\s*", text):
            if label_match.end() <= action_match.start():
                thought = text[label_match.end() : action_match.start()].strip()
        return {
            "type": "action",
            "thought": thought,
            "action": action,
            "action_input": action_input,
        }

    def _call_tool(self, name: str, raw_input: str) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return (
                f"错误：工具 `{name}` 不存在，可用工具为: {list(self.tools)}。"
                "你只能调用上述工具，不能运行 shell/pip 命令或安装软件；"
                "请改用列出的工具，或直接用 Final Answer 回答。"
            )

        args: tuple = ()
        kwargs: Dict[str, Any] = {}
        raw_input = (raw_input or "").strip()
        parsed = parse_action_input(raw_input) if raw_input else None

        try:
            if not raw_input:
                pass  # 无入参，直接无参调用
            elif parsed is _RAW_TEXT:
                # 非 JSON：把整段文本作为唯一的位置参数
                args = (raw_input,)
            elif isinstance(parsed, dict):
                kwargs = parsed
            elif isinstance(parsed, list):
                args = tuple(parsed)
            else:
                args = (parsed,)
            result = tool(*args, **kwargs)
        except Exception as exc:  # 工具异常不应打断整个 Agent 循环
            logger.warning(
                "工具 `%s` 执行出错（已把错误回喂模型）: %s: %s",
                name,
                type(exc).__name__,
                _clip(exc, 200),
                exc_info=exc,
            )
            return f"工具 `{name}` 执行出错: {type(exc).__name__}: {exc}"

        observation = str(result)
        if len(observation) > _OBSERVATION_MAX_CHARS:
            observation = (
                observation[:_OBSERVATION_MAX_CHARS]
                + f"\n...（输出已截断，共 {len(observation)} 字符）"
            )
        return observation

    # ------------------------------------------------------------------ #
    # verbose 输出
    # ------------------------------------------------------------------ #
    @staticmethod
    def _log(title: str, content: Any) -> None:
        print(f"{title}: {content}", flush=True)

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def run(self, query: str, history: Optional[List[Dict[str, Any]]] = None) -> str:
        """对 ``query`` 执行 ReAct 循环，返回 Final Answer 文本。

        Parameters
        ----------
        query:
            本轮用户问题。
        history:
            可选的历史消息（OpenAI 风格 dict 列表，role/content），由外部会话记忆注入；
            为 ``None`` 时行为与旧版完全一致（单轮对话）。
        """
        self.trace = []
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
        ]
        for past in history or []:
            if isinstance(past, dict) and past.get("role") in ("user", "assistant", "system"):
                messages.append({"role": past["role"], "content": past.get("content", "")})
        messages.append({"role": "user", "content": f"Question: {query}"})
        logger.info("ReAct run 开始: query=%r, max_iterations=%d", _clip(query, 100), self.max_iterations)

        last_response = ""
        # 记录本次 run 已执行过的 (工具, 参数)，防止模型反复调用同一工具同一参数
        seen_calls = set()
        # 连续“无进展”计数：解析失败 / 工具不存在 / 重复调用 / 预算拦截均计入，
        # 成功执行一次工具即清零；达到阈值后强制模型收尾，防止原地打转耗尽轮次
        stall_count = 0
        # 与 stall_count 同步的连续停滞原因（成功执行一次工具即清空），
        # 触发强制收尾时随 WARNING 日志一起输出，方便定位模型卡在哪类问题上
        stall_reasons: List[str] = []
        for iteration in range(1, self.max_iterations + 1):
            if self.verbose:
                print(f"\n===== Iteration {iteration}/{self.max_iterations} =====", flush=True)

            response = self.llm(messages).strip()
            last_response = response
            messages.append({"role": "assistant", "content": response})

            parsed = self._parse_response(response)

            if parsed["type"] == "final":
                # 小模型偶发 "Final Answer:" 后没有正文：不当作成功，
                # 回喂要求补全后重试
                if not parsed["answer"]:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Observation: 你写的 Final Answer 后面没有正文，"
                                "答案为空。请重新输出：以 Final Answer: 开头，"
                                "并在同一行之后紧接着写完整的回答内容，不要留空。"
                            ),
                        }
                    )
                    stall_count += 1
                    stall_reasons.append(f"第{iteration}轮 Final Answer 为空")
                    forced = self._maybe_force_final(messages, stall_count, iteration, stall_reasons)
                    if forced is not None:
                        return forced
                    continue
                if self.verbose:
                    self._log("Thought", "(直接给出最终答案)")
                    self._log("Final Answer", parsed["answer"])
                self.trace.append({"type": "final", "iteration": iteration, "answer": parsed["answer"]})
                logger.info("ReAct run 正常结束: 第 %d 轮给出 Final Answer", iteration)
                return parsed["answer"]

            if parsed["type"] == "error":
                if self.verbose:
                    self._log("Parse Error", parsed["reason"])
                logger.info(
                    "第 %d 轮模型输出解析失败: %s；原始输出=%r",
                    iteration,
                    parsed["reason"],
                    _clip(response, 200),
                )
                self.trace.append(
                    {"type": "parse_error", "iteration": iteration, "reason": parsed["reason"]}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Observation: 输出解析失败（{parsed['reason']}）。"
                            "请严格按照 Thought / Action / Action Input 的格式重新输出。"
                        ),
                    }
                )
                stall_count += 1
                stall_reasons.append(f"第{iteration}轮解析失败（{parsed['reason']}）")
                forced = self._maybe_force_final(messages, stall_count, iteration, stall_reasons)
                if forced is not None:
                    return forced
                continue

            # parsed["type"] == "action"
            thought = parsed["thought"]
            action = parsed["action"]
            action_input = parsed["action_input"]
            if self.verbose:
                self._log("Thought", thought or "(模型未输出 Thought)")
                self._log("Action", action)
                self._log("Action Input", action_input)

            call_key = (action, re.sub(r"\s+", "", action_input))
            repeated = call_key in seen_calls
            # 工具族预算：该工具所属族已调用次数达到上限 → 不再执行，强制收尾
            budget_limit: Optional[int] = None
            for pattern, limit in self.tool_call_limits:
                used = sum(1 for name, _ in seen_calls if pattern.search(name))
                if pattern.search(action) and used >= limit:
                    budget_limit = limit
                    break
            budget_blocked = budget_limit is not None
            tool_missing = action not in self.tools
            if budget_blocked:
                logger.info(
                    "第 %d 轮工具族预算拦截: action=%s, input=%r, 上限=%d 次",
                    iteration,
                    action,
                    _clip(action_input, 200),
                    budget_limit,
                )
                observation = (
                    f"搜索/检索类工具累计调用已达上限（{budget_limit} 次），"
                    "再次调用不会被执行。请立即停止调用任何搜索/检索工具，"
                    "基于已有的 Observation 直接用 Final Answer 作答：\n"
                    f"{_EVIDENCE_INTEGRITY_RULES}"
                )
                if self.verbose:
                    self._log("Observation", f"（工具族预算已用尽）{observation}")
            elif repeated:
                logger.info(
                    "第 %d 轮重复调用拦截: action=%s, input=%r",
                    iteration,
                    action,
                    _clip(action_input, 200),
                )
                # 重复调用不再执行，回喂明确纠偏，强制模型换思路或直接作答
                observation = (
                    f"你已经用完全相同的参数调用过 `{action}`（{action_input}），"
                    "再次调用结果不会变化。请勿重复该调用：换一个工具、换一组参数/关键词，"
                    "或基于已有信息直接输出 Final Answer；如果确实查不到，就如实说明查不到。"
                )
                if self.verbose:
                    self._log("Observation", f"（重复调用已拦截）{observation}")
            else:
                if tool_missing:
                    logger.warning(
                        "第 %d 轮模型调用了不存在的工具: %r（可用工具: %s），input=%r",
                        iteration,
                        action,
                        list(self.tools),
                        _clip(action_input, 200),
                    )
                seen_calls.add(call_key)
                observation = self._call_tool(action, action_input)
                if self.verbose:
                    self._log("Observation", observation)
            stalled = budget_blocked or repeated or tool_missing
            if stalled:
                stall_count += 1
                if budget_blocked:
                    stall_reasons.append(f"第{iteration}轮预算拦截（{action}）")
                elif repeated:
                    stall_reasons.append(f"第{iteration}轮重复调用（{action}）")
                else:
                    stall_reasons.append(f"第{iteration}轮工具不存在（{action}）")
            else:
                stall_count = 0
                stall_reasons = []
            self.trace.append(
                {
                    "type": "action",
                    "iteration": iteration,
                    "thought": thought,
                    "action": action,
                    "action_input": action_input,
                    "observation": observation,
                    "repeated": repeated,
                    "budget_blocked": budget_blocked,
                    "tool_missing": tool_missing,
                }
            )
            messages.append(
                {"role": "user", "content": f"Observation: {observation}"}
            )
            forced = self._maybe_force_final(messages, stall_count, iteration, stall_reasons)
            if forced is not None:
                return forced

        self.trace.append(
            {
                "type": "max_iterations",
                "iteration": self.max_iterations,
                "last_response": last_response,
            }
        )
        logger.error(
            "ReAct run 达到最大迭代次数 %d 仍未得到 Final Answer，返回兜底文本；"
            "模型最后一次输出=%r",
            self.max_iterations,
            _clip(last_response),
        )
        return (
            f"[已达到最大迭代次数 {self.max_iterations}，未能得到 Final Answer] "
            f"模型最后一次输出:\n{last_response}"
        )

    # ------------------------------------------------------------------ #
    # 卡死保护：连续无进展时强制模型收尾
    # ------------------------------------------------------------------ #
    _STALL_LIMIT = 2
    _FORCE_FINAL_MESSAGE = (
        "系统强制提示：你已连续多轮没有取得任何新进展。现在禁止再调用任何工具，"
        "也禁止向用户提问。请直接输出 Final Answer，基于已有的 Observation 作答：\n"
        "- 信息充分就给可执行步骤；信息不足就明确说明假设；\n"
        "- 结尾用一句话提示用户补充哪些信息可以获得更有针对性的建议；\n"
        f"{_EVIDENCE_INTEGRITY_RULES}\n"
        "请立即以“Final Answer:”开头输出，不要输出 Action。"
    )

    def _maybe_force_final(
        self,
        messages: List[Dict[str, Any]],
        stall_count: int,
        iteration: int,
        stall_reasons: Optional[List[str]] = None,
    ) -> Optional[str]:
        """连续无进展达到阈值时，做一次“强制收尾”调用。

        模型若给出 Final Answer 则正常返回；若仍输出动作，则尽力从其输出中
        提取可用文本作为兜底答案，保证不把卡死循环暴露给用户。返回 ``None``
        表示尚未达到阈值、继续正常循环。
        """
        if stall_count < self._STALL_LIMIT:
            return None

        reasons = "；".join(stall_reasons or []) or "(未记录具体停滞原因)"
        logger.warning(
            "[卡死保护] 连续 %d 轮无有效工具调用（%s），第 %d 轮后发起一次"
            "“强制 Final Answer”调用",
            stall_count,
            reasons,
            iteration,
        )
        messages.append({"role": "user", "content": self._FORCE_FINAL_MESSAGE})
        if self.verbose:
            print("\n[卡死保护] 连续无进展，强制模型输出 Final Answer", flush=True)
        response = self.llm(messages).strip()
        messages.append({"role": "assistant", "content": response})
        parsed = self._parse_response(response)

        if parsed["type"] == "final" and parsed["answer"].strip():
            answer = parsed["answer"].strip()
            self.trace.append(
                {"type": "final", "iteration": iteration, "answer": answer, "forced": True}
            )
            logger.warning(
                "[卡死保护] 强制收尾调用后模型配合给出 Final Answer（第 %d 轮）",
                iteration,
            )
            return answer

        # 强制后仍不按格式收尾：剥离 Thought/Action 行，取剩余正文兜底
        stripped = re.sub(
            r"^\s*(Thought|Action(?:\s+Input)?)\s*:.*$",
            "",
            response,
            flags=re.MULTILINE,
        ).strip()
        used_canned_fallback = len(stripped) < 20
        if used_canned_fallback:
            fallback = (
                "抱歉，我暂时没能基于现有资料整理出可靠结论。建议你补充以下信息后再问一次："
                "鱼的品种与规格、鱼缸大小、水温/pH 等水质参数、症状出现时间与具体表现"
                "（植物问题则补充品种、摆放光照位置、浇水频率）。"
            )
        else:
            fallback = stripped
        self.trace.append(
            {"type": "final", "iteration": iteration, "answer": fallback, "forced": True,
             "raw_response": response}
        )
        logger.error(
            "[卡死保护] 强制收尾调用后模型仍不输出 Final Answer，已优雅兜底返回"
            "（第 %d 轮，兜底来源: %s）；模型原始输出=%r，兜底答案=%r",
            iteration,
            "固定话术" if used_canned_fallback else "从模型输出剥离",
            _clip(response),
            _clip(fallback, 200),
        )
        if self.verbose:
            self._log("Final Answer(兜底)", fallback)
        return fallback


def build_openai_client(
    *,
    base_url: str,
    api_key: str,
    timeout: float = 60.0,
    max_retries: int = 2,
):
    """构造 OpenAI 客户端；访问本地地址时忽略系统代理，避免 502。"""
    import httpx
    from openai import OpenAI

    host = (urlparse(base_url).hostname or "").lower()
    http_client = (
        httpx.Client(trust_env=False, timeout=timeout)
        if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
        else None
    )
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
        http_client=http_client,
    )


class ChatLLM:
    """ms-swift（``swift deploy``）OpenAI 兼容端点的聊天客户端。

    按候选顺序请求：连接失败、404（模型未加载）、5xx（服务端错误）、空响应时
    自动切换下一候选并重试同一请求；400 类请求错误直接抛出；全部失败则抛出
    最后一次异常。

    适用于 ms-swift / vLLM 以及任何 OpenAI 兼容服务。
    api_key / base_url 默认从环境变量 ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` 读取。

    Parameters
    ----------
    models:
        单个模型名 / :class:`ModelCandidate`，或它们组成的列表。``None`` 时使用
        默认主备候选：``Qwen3-VL-4B-Instruct@localhost:8001``（主）与
        ``Qwen3-VL-2B-Instruct@localhost:8000``（备）。
    base_url:
        候选未单独指定 ``base_url`` 时的全局默认值。
    """

    def __init__(
        self,
        models: Union[str, ModelCandidate, List[Union[str, ModelCandidate]], None] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
        verbose: bool = False,
    ) -> None:
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.verbose = verbose
        # 最近一次请求实际命中的模型名，便于观测
        self.current_model: str = ""

        global_base_url = (
            base_url or os.getenv("OPENAI_BASE_URL") or "http://localhost:8000/v1"
        )
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY", "EMPTY")

        candidates = self._normalize_candidates(models)
        clients: Dict[str, Any] = {}
        self._targets: List[tuple] = []
        for candidate in candidates:
            url = candidate.base_url or global_base_url
            if url not in clients:
                clients[url] = build_openai_client(
                    base_url=url, api_key=resolved_api_key, timeout=timeout
                )
            self._targets.append((candidate, clients[url]))

    @staticmethod
    def _normalize_candidates(
        models: Union[str, ModelCandidate, List[Union[str, ModelCandidate]], None],
    ) -> List[ModelCandidate]:
        if models is None:
            return [ModelCandidate(name, url) for name, url in _DEFAULT_CANDIDATES]
        if isinstance(models, (str, ModelCandidate)):
            raw_list: list = [models]
        else:
            raw_list = list(models)
        if not raw_list:
            raise ValueError("models 候选列表不能为空")

        normalized: List[ModelCandidate] = []
        for item in raw_list:
            if isinstance(item, ModelCandidate):
                normalized.append(item)
            elif isinstance(item, str):
                normalized.append(ModelCandidate(name=item))
            else:
                raise TypeError(f"不支持的候选类型: {type(item)!r}")
        return normalized

    # ms-swift(pt) 对"模型不在该端点"返回 400，信息形如
    # "`x` is not in the model_list: [...]"，语义等同 404，可切换到下一候选
    _MODEL_ROUTING_RE = re.compile(
        r"model_list|unknown model|model[^\n]{0,40}(not found|不存在)", re.IGNORECASE
    )

    @classmethod
    def _is_retryable(cls, exc: BaseException) -> bool:
        """连接失败 / 超时 / 404 / 5xx / 空响应可切换。

        400 中仅"模型路由类"错误（如 ms-swift 的 not in the model_list）可切换，
        其余 400（请求参数本身有错）直接抛出。
        """
        if isinstance(exc, _EmptyResponseError):
            return True
        exc_name = type(exc).__name__
        if exc_name in ("APIConnectionError", "APITimeoutError"):
            return True
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            if status_code == 404 or status_code >= 500:
                return True
            if status_code == 400 and cls._MODEL_ROUTING_RE.search(str(exc)):
                return True
        return False

    @staticmethod
    def _endpoint_label(candidate: ModelCandidate) -> str:
        netloc = urlparse(candidate.base_url or "").netloc or candidate.base_url or "?"
        return f"{candidate.name}@{netloc}"

    @staticmethod
    def _short_reason(exc: BaseException) -> str:
        status_code = getattr(exc, "status_code", None)
        prefix = f"HTTP {status_code} " if isinstance(status_code, int) else ""
        reason = f"{prefix}{type(exc).__name__}: {exc}"
        return reason if len(reason) <= _REASON_MAX_CHARS else reason[:_REASON_MAX_CHARS] + "..."

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        last_exc: Optional[BaseException] = None
        total = len(self._targets)

        for index, (candidate, client) in enumerate(self._targets):
            try:
                completion = client.chat.completions.create(
                    model=candidate.name,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    # 阻止模型替系统编造 Observation
                    stop=["Observation:"],
                )
                content = completion.choices[0].message.content or ""
                if not content.strip():
                    raise _EmptyResponseError("模型返回空内容")
                self.current_model = candidate.name
                return content
            except Exception as exc:
                last_exc = exc
                is_last = index == total - 1
                if not self._is_retryable(exc) or is_last:
                    raise
                next_candidate = self._targets[index + 1][0]
                logger.warning(
                    "[LLM] 候选 %s 请求失败（%s），切换 %s",
                    self._endpoint_label(candidate),
                    self._short_reason(exc),
                    self._endpoint_label(next_candidate),
                )

        # 理论上不会走到这里（最后一个候选失败已在循环内 raise）
        raise last_exc  # type: ignore[misc]


if __name__ == "__main__":
    # 无网络演示：用脚本化的 FakeLLM 模拟模型的两轮 ReAct 输出
    import collections

    def calculator(expression: str) -> float:
        """计算一个数学表达式，例如 "(3+4)*2"。仅支持数字与 + - * / ( ) **。"""
        if not re.fullmatch(r"[\d\s+\-*/().eE]+", expression):
            raise ValueError("表达式包含非法字符")
        return eval(expression, {"__builtins__": {}}, {})  # noqa: S307 - 受限字符集

    def get_weather(city: str) -> str:
        """查询给定城市的天气，参数 city 为城市名称。"""
        return {"北京": "晴，25℃", "上海": "多云，27℃"}.get(city, "未知城市")

    class FakeLLM:
        def __init__(self, scripts: List[str]) -> None:
            self.scripts = collections.deque(scripts)

        def __call__(self, messages: List[Dict[str, str]]) -> str:
            return self.scripts.popleft()

    fake_llm = FakeLLM(
        [
            "Thought: 我需要先计算 (3+4)*2，同时查北京天气。先算数。\n"
            "Action: calculator\n"
            'Action Input: {"expression": "(3+4)*2"}',
            "Thought: 计算结果是 14，再查一下天气。\n"
            "Action: get_weather\n"
            'Action Input: {"city": "北京"}',
            "Thought: 信息齐全，可以作答。\n"
            "Final Answer: (3+4)*2 = 14；北京今天晴，25℃。",
        ]
    )

    agent = ReActAgent(
        llm=fake_llm,
        tools=[calculator, get_weather],
        max_iterations=5,
        verbose=True,
    )
    answer = agent.run("帮我算一下 (3+4)*2，并告诉我北京天气如何？")
    print("\n>>> 最终回答:", answer)
