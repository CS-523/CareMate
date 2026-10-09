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
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union
from urllib.parse import urlparse

# LLM 协议：输入 OpenAI 风格消息列表，返回文本
LLMFn = Callable[[List[Dict[str, str]]], str]

_OBSERVATION_MAX_CHARS = 2000
_REASON_MAX_CHARS = 120

# 默认候选：ms-swift 多卡部署，主 2B-Instruct(8000) / 备 4B-Instruct(8001)，均为非思考模型
# model id 以服务端 GET /v1/models 的返回为准（swift deploy 默认不带 "Qwen/" 前缀）
_DEFAULT_CANDIDATES = (
    ("Qwen3-VL-2B-Instruct", "http://localhost:8000/v1"),
    ("Qwen3-VL-4B-Instruct", "http://localhost:8001/v1"),
)

# 防御性剥离 <think>...</think> 思考链（Instruct 正常不会输出）
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# 小模型常把 JSON 写成中文全角标点，做一次等价修复
_FULLWIDTH_MAP = str.maketrans(
    {"“": '"', "”": '"', "‘": "'", "’": "'", "：": ":", "，": ","}
)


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
        可选的自定义系统提示词；为空时使用内置 ReAct 模板。
    """

    def __init__(
        self,
        llm: LLMFn,
        tools: Optional[List[Union[Tool, Callable[..., Any]]]] = None,
        max_iterations: int = 5,
        verbose: bool = False,
        system_prompt: Optional[str] = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations 必须 >= 1")
        self.llm = llm
        self.max_iterations = max_iterations
        self.verbose = verbose

        wrapped = [_as_tool(t) for t in (tools or [])]
        names = [t.name for t in wrapped]
        if len(names) != len(set(names)):
            raise ValueError(f"工具名称重复: {names}")
        self.tools: Dict[str, Tool] = {t.name: t for t in wrapped}
        self.system_prompt = system_prompt or self._default_system_prompt()

        # 联动打开 LLM 侧的切换日志（仅对提供 verbose 属性的客户端生效）
        if verbose and hasattr(self.llm, "verbose"):
            try:
                self.llm.verbose = True
            except Exception:
                pass

    # ------------------------------------------------------------------ #
    # Prompt
    # ------------------------------------------------------------------ #
    def _default_system_prompt(self) -> str:
        if self.tools:
            tool_block = "\n".join(
                f"- {t.name}: {t.description or '（无描述）'}" for t in self.tools.values()
            )
            tool_names = ", ".join(self.tools)
        else:
            tool_block = "（当前没有提供任何工具）"
            tool_names = "（无）"

        return f"""你可以通过反复的推理（Reasoning）与行动（Acting）来回答问题。\
严格使用下面的格式输出，每次只输出下一步：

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
3. 信息足够后立刻用 Final Answer 结束，不要做多余的工具调用。
4. 如果上一轮格式解析失败，请按上述格式重新输出。
5. 不要用完全相同的参数重复调用同一个工具：结果不相关时换一组不同关键词/参数
   （同义词、更具体或更简短的说法）；连续两次都拿不到相关结果，就直接用
   Final Answer 如实说明没查到，不要继续循环。

可用工具：
{tool_block}"""

    # ------------------------------------------------------------------ #
    # 解析与工具执行
    # ------------------------------------------------------------------ #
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
        if not input_labels:
            return {"type": "error", "reason": "找到 `Action:` 但缺少 `Action Input:` 字段"}

        action_match = action_matches[-1]
        action = action_match.group(1).strip()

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
            return f"错误：工具 `{name}` 不存在，可用工具为: {list(self.tools)}"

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
    def run(self, query: str) -> str:
        """对 ``query`` 执行 ReAct 循环，返回 Final Answer 文本。"""
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Question: {query}"},
        ]

        last_response = ""
        # 记录本次 run 已执行过的 (工具, 参数)，防止模型反复调用同一工具同一参数
        seen_calls = set()
        for iteration in range(1, self.max_iterations + 1):
            if self.verbose:
                print(f"\n===== Iteration {iteration}/{self.max_iterations} =====", flush=True)

            response = self.llm(messages).strip()
            last_response = response
            messages.append({"role": "assistant", "content": response})

            parsed = self._parse_response(response)

            if parsed["type"] == "final":
                if self.verbose:
                    self._log("Thought", "(直接给出最终答案)")
                    self._log("Final Answer", parsed["answer"])
                return parsed["answer"]

            if parsed["type"] == "error":
                if self.verbose:
                    self._log("Parse Error", parsed["reason"])
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Observation: 输出解析失败（{parsed['reason']}）。"
                            "请严格按照 Thought / Action / Action Input 的格式重新输出。"
                        ),
                    }
                )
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
            if call_key in seen_calls:
                # 重复调用不再执行，回喂明确纠偏，强制模型换思路或直接作答
                observation = (
                    f"你已经用完全相同的参数调用过 `{action}`（{action_input}），"
                    "再次调用结果不会变化。请勿重复该调用：换一个工具、换一组参数/关键词，"
                    "或基于已有信息直接输出 Final Answer；如果确实查不到，就如实说明查不到。"
                )
                if self.verbose:
                    self._log("Observation", f"（重复调用已拦截）{observation}")
            else:
                seen_calls.add(call_key)
                observation = self._call_tool(action, action_input)
                if self.verbose:
                    self._log("Observation", observation)
            messages.append(
                {"role": "user", "content": f"Observation: {observation}"}
            )

        return (
            f"[已达到最大迭代次数 {self.max_iterations}，未能得到 Final Answer] "
            f"模型最后一次输出:\n{last_response}"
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
        默认主备候选：``Qwen3-VL-2B-Instruct@localhost:8000`` 与
        ``Qwen3-VL-4B-Instruct@localhost:8001``。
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
        from openai import OpenAI  # 延迟导入，未安装 openai 也不影响核心功能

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
                clients[url] = OpenAI(
                    api_key=resolved_api_key, base_url=url, timeout=timeout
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
                if self.verbose:
                    print(
                        f"[LLM] 候选 {self._endpoint_label(candidate)} 请求失败"
                        f"({self._short_reason(exc)})，切换 {self._endpoint_label(next_candidate)}",
                        flush=True,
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
