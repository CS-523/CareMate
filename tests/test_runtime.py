# -*- coding: utf-8 -*-
"""阶段三验收：统一 AgentRuntime（CLI/Gradio 共用核心编排）。

纯本地测试：不调用真实 LLM、GPU、网络与向量库。重点校验：
- 入口配置（EntryConfig）决定工具授权：CLI 全量、Gradio 最小白名单、联网追加；
- run_deterministic_events 事件透传、参数下发、由 Runtime 统一绑定 search_domains；
- 联网 bundle 按领域缓存，ReActAgent 每次请求新建（避免并发共享 agent.trace）；
- CLI respond() 走 ReAct 路径（规则路由寒暄直答，不触碰工具/向量库）。

运行：cd <repo> && python -m unittest tests.test_runtime -v
"""

import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from src.orchestrator import registry  # noqa: E402
from src.orchestrator.runtime import (  # noqa: E402
    AgentRuntime,
    CLI_ENTRY,
    GRADIO_ENTRY,
)
from src.orchestrator.schema import (  # noqa: E402
    AgentResult,
    RouteDecision,
    get_current_context,
)


def _gradio_runtime():
    # 传一个不会被真正调用的假 LLM；构造期不触发网络
    return AgentRuntime(
        (lambda messages: "x"),
        config=GRADIO_ENTRY,
        enable_llm_router=False,
        max_history_messages=0,
    )


class _FakeAgent:
    def __init__(self):
        self.runs = 0
        self.bound_search = None

    def run(self, query, history=None):
        self.runs += 1
        ctx = get_current_context()
        self.bound_search = ctx.search_domains if ctx else None
        return "联网答案"


class _RecordingRagStrategy:
    """替代 DeterministicRAGStrategy：记录入参并产出固定事件，运行给定 web agent。"""

    def __init__(self, fake_agent):
        self.fake_agent = fake_agent
        self.calls = []

    def run_events(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("allow_web") and kwargs.get("web_agent_factory") is not None:
            agent = kwargs["web_agent_factory"]()
            agent.run("q")
        yield {"kind": "status", "text": "① 状态", "citations": ["《书》"]}
        yield {
            "kind": "result",
            "result": AgentResult(
                answer="答案",
                domains=[s.id for s in kwargs["bundle"].specs],
                route=kwargs["decision"],
                citations=["《书》"],
                steps=[{"type": "deterministic_rag", "mode": "direct"}],
            ),
        }


class TestEntryToolAllowlist(unittest.TestCase):
    def test_gradio_base_and_web_allowlist(self):
        rt = _gradio_runtime()
        base = {s.name for s in rt.build_bundle([], include_web=False).tools}
        web = {s.name for s in rt.build_bundle([], include_web=True).tools}
        self.assertEqual(base, {"search_text", "search_image", "calculator"})
        self.assertEqual(
            web,
            {"search_text", "search_image", "calculator",
             "web_search", "web_deep_search", "read_webpage", "lookup_baike"},
        )
        # 明确不下发天气/养护指南/视频
        self.assertNotIn("get_weather", web)
        self.assertNotIn("plant_care_guide", web)
        self.assertNotIn("search_video", web)

    def test_gradio_domain_search_tags(self):
        rt = _gradio_runtime()
        self.assertEqual(rt.build_bundle(["fish"]).search_domains, ["fish"])
        self.assertEqual(rt.build_bundle(["flower"]).search_domains, ["flower"])
        self.assertEqual(rt.build_bundle([]).search_domains, [])

    def test_cli_full_grant_without_calculator(self):
        # CLI 不做入口裁剪；calculator 是网页进程专属，测试内临时摘除避免串扰
        saved = registry._TOOL_REGISTRY.get("calculator")
        registry._TOOL_REGISTRY.pop("calculator", None)
        try:
            rt = AgentRuntime(
                (lambda m: "x"), config=CLI_ENTRY,
                enable_llm_router=False, max_history_messages=0,
            )
            names = {s.name for s in rt.build_bundle(["fish"]).tools}
        finally:
            if saved is not None:
                registry._TOOL_REGISTRY["calculator"] = saved
        self.assertIn("search_video", names)
        self.assertIn("get_weather", names)
        self.assertNotIn("calculator", names)


class TestDeterministicDispatch(unittest.TestCase):
    def _runtime_with_recording_rag(self, fake_agent):
        rt = _gradio_runtime()
        rec = _RecordingRagStrategy(fake_agent)
        rt._rag = rec  # 替换确定性策略，隔离检索/模型
        return rt, rec

    def test_events_passthrough_and_params(self):
        agent = _FakeAgent()
        rt, rec = self._runtime_with_recording_rag(agent)
        events = list(rt.run_deterministic_events(
            text="问题", session_id="gradio", domain="fish",
            allow_web=False, image_path=None, history_text="历史",
        ))
        self.assertEqual(events[0]["text"], "① 状态")
        self.assertEqual(events[-1]["kind"], "result")
        self.assertEqual(events[-1]["result"].answer, "答案")
        # 参数正确下发；未联网不构造/运行 web agent
        kwargs = rec.calls[0]
        self.assertEqual(kwargs["domain"], "fish")
        self.assertFalse(kwargs["allow_web"])
        self.assertEqual(kwargs["history_text"], "历史")
        self.assertEqual(agent.runs, 0)

    def test_context_bound_and_web_agent_per_request(self):
        from unittest import mock

        agent = _FakeAgent()
        rt = _gradio_runtime()
        rec = _RecordingRagStrategy(agent)
        rt._rag = rec

        # 用假 agent 工厂替代真实 ReActAgent 构造，Runtime 每次联网都调用它
        with mock.patch(
            "src.orchestrator.runtime.build_web_react_agent", return_value=agent
        ) as factory:
            events = list(rt.run_deterministic_events(
                text="未覆盖问题", domain="fish", allow_web=True,
            ))
        # 联网 agent 恰好运行一次（请求上下文由真实策略在 agent.run 内绑定，
        # 见 tests.test_deterministic_strategy 的跨线程用例）
        self.assertEqual(agent.runs, 1)
        self.assertEqual(factory.call_count, 1)
        # 联网 bundle 含 web 工具
        tool_names = {s.name for s in rec.calls[0]["bundle"].tools}
        self.assertIn("web_search", tool_names)
        # bundle 按领域缓存且不可变复用；agent 实例每次新建（并发安全）
        self.assertIn(("fish",), rt._web_bundles)
        bundle = rt._web_bundles[("fish",)]
        with mock.patch(
            "src.orchestrator.runtime.build_web_react_agent",
            side_effect=lambda b, llm=None: _FakeAgent(),
        ) as factory2:
            a1 = rt._get_web_agent(("fish",))
            a2 = rt._get_web_agent(("fish",))
        self.assertIsNot(a1, a2)
        self.assertIs(factory2.call_args_list[0].args[0], bundle)
        self.assertIs(factory2.call_args_list[1].args[0], bundle)
        self.assertEqual(events[-1]["result"].route.domains, ["fish"])


class TestCliReactDispatch(unittest.TestCase):
    def test_respond_chitchat_goes_direct_without_tools(self):
        # 规则路由把寒暄识别为 chitchat，ReActStrategy 直答，不碰工具/向量库
        def fake_llm(messages):
            return "你好呀，有什么养护问题都可以问我。"

        rt = AgentRuntime(
            fake_llm, config=CLI_ENTRY,
            enable_llm_router=False, max_history_messages=4,
        )
        result = rt.respond("你好", session_id="cli-rt")
        self.assertIsInstance(result, AgentResult)
        self.assertIn("你好呀", result.answer)
        self.assertEqual(result.steps[0]["type"], "chitchat_direct")
        # 同 session 记忆已回写
        self.assertTrue(rt.memories.memory("cli-rt").openai_history())


if __name__ == "__main__":
    unittest.main(verbosity=2)


def _drain_each_next_in_new_thread(gen):
    """模拟 Gradio/anyio：每次 next() 都在一个全新线程（独立 contextvars.Context）驱动。"""
    import threading

    events = []
    while True:
        box = {}

        def _step():
            try:
                box["value"] = next(gen)
            except StopIteration:
                box["stop"] = True
            except Exception as exc:  # noqa: BLE001
                box["error"] = exc

        t = threading.Thread(target=_step)
        t.start()
        t.join()
        if "error" in box:
            raise box["error"]
        if "stop" in box:
            return events
        events.append(box["value"])


class TestCrossContextGenerator(unittest.TestCase):
    def test_deterministic_events_safe_across_threads(self):
        # 回归：Runtime 不得用跨 yield 的 bind_context，否则跨线程 next() 时
        # contextvar token 在另一个 Context reset，抛 "different Context"
        rt = _gradio_runtime()
        agent = _FakeAgent()
        rt._rag = _RecordingRagStrategy(agent)

        from unittest import mock

        with mock.patch(
            "src.orchestrator.runtime.build_web_react_agent", return_value=agent
        ):
            events = _drain_each_next_in_new_thread(
                rt.run_deterministic_events(text="未覆盖", domain="fish", allow_web=True)
            )
        self.assertEqual(events[0]["text"], "① 状态")
        self.assertEqual(events[-1]["kind"], "result")
        self.assertEqual(agent.runs, 1)
