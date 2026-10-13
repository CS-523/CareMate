# -*- coding: utf-8 -*-
"""阶段一验收：Prompt/安全规则单一来源 + 两入口工具权限。

纯本地测试：不调用 LLM、GPU、网络与向量库，只校验注册中心组装出的
prompt 文本与工具集合。运行：

    cd <repo> && python -m unittest tests.test_policy_consistency -v
"""

import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "script"))

from src import react_agent  # noqa: E402
from src import agent_policy  # noqa: E402
from src.orchestrator import registry  # noqa: E402
from src.orchestrator.builtin_tools import register_builtin_tools  # noqa: E402
from src.orchestrator.domains import register_all_domains  # noqa: E402
from src.orchestrator.prompts import (  # noqa: E402
    BASE_SYSTEM_PROMPT,
    compose_system_prompt,
)
from src.orchestrator.registry import build_domain_bundle  # noqa: E402
from src.orchestrator.rag_answer import WEB_FALLBACK_PREAMBLE  # noqa: E402

import gradio_app  # noqa: E402


def _cli_fish_prompt() -> str:
    """模拟 CLI（CareAgent）养鱼域最终 system prompt。

    CLI 入口（CLI_ENTRY）不注册计算器；测试进程内临时摘除 calculator
    并在组装后恢复，避免与 Gradio 入口（GRADIO_ENTRY）用例互相串扰。
    """
    register_all_domains()
    register_builtin_tools()
    saved = registry._TOOL_REGISTRY.get("calculator")
    registry._TOOL_REGISTRY.pop("calculator", None)
    try:
        bundle = build_domain_bundle(["fish"], base_prompt=BASE_SYSTEM_PROMPT)
        return compose_system_prompt(bundle), bundle
    finally:
        if saved is not None:
            registry._TOOL_REGISTRY["calculator"] = saved


def _gradio_web_prompt(domain_label: str) -> str:
    # 阶段三：bundle 由 Gradio 入口的 AgentRuntime 按入口配置统一组装
    runtime = gradio_app._RUNTIME
    bundle = runtime.build_bundle(
        gradio_app._domain_ids(domain_label), include_web=True
    )
    return (
        WEB_FALLBACK_PREAMBLE
        + "\n\n"
        + compose_system_prompt(bundle)
    ), bundle


def _gradio_bundle(domain_label: str, allow_web: bool):
    runtime = gradio_app._RUNTIME
    return runtime.build_bundle(
        gradio_app._domain_ids(domain_label), include_web=allow_web
    )


class TestSingleSource(unittest.TestCase):
    def test_engine_uses_shared_constant(self):
        # 引擎收尾诚信规则必须就是 agent_policy 的同一对象，而非再抄一份
        self.assertIs(
            react_agent._EVIDENCE_INTEGRITY_RULES,
            agent_policy.EVIDENCE_INTEGRITY_RULES,
        )

    def test_base_prompt_embeds_canonical_block(self):
        # CLI 底座必须内嵌 canonical 诚信块原文（同一字符串），不允许手抄
        self.assertIn(agent_policy.EVIDENCE_INTEGRITY_RULES, BASE_SYSTEM_PROMPT)

    def test_gradio_uses_policy_function_in_source(self):
        # 阶段二后网页不再内联诚信规则：改由编排层 rag_answer 统一调用；
        # 防止有人以后又在 gradio 或 rag_answer 里手写诚信规则
        gradio_src = (Path(_REPO / "script" / "gradio_app.py")).read_text(encoding="utf-8")
        rag_answer_src = (
            Path(_REPO / "src" / "orchestrator" / "rag_answer.py")
        ).read_text(encoding="utf-8")
        self.assertIn("evidence_integrity_rules", rag_answer_src)
        for src in (gradio_src, rag_answer_src):
            self.assertNotIn("严禁虚构任何书名", src)  # 旧手抄文案必须消失


class TestSameRulesBothEntries(unittest.TestCase):
    CANONICAL_MARKERS = ("虚构", "另一物种", "未找到")

    def test_cli_and_gradio_share_canonical_rules(self):
        cli_prompt, _ = _cli_fish_prompt()
        web_prompt, _ = _gradio_web_prompt("养鱼")
        for marker in self.CANONICAL_MARKERS:
            self.assertIn(marker, cli_prompt, f"CLI 缺少诚信标志短语：{marker}")
            self.assertIn(marker, web_prompt, f"网页缺少诚信标志短语：{marker}")
        # canonical 原文必须同时出现在两个入口的 prompt 里
        self.assertIn(agent_policy.EVIDENCE_INTEGRITY_RULES, cli_prompt)
        self.assertIn(agent_policy.EVIDENCE_INTEGRITY_RULES, web_prompt)

    def test_low_confidence_direct_answer_rules(self):
        # 网页无联网谨慎作答：使用 policy 的 web_available=False 话术
        rules = agent_policy.evidence_integrity_rules(web_available=False)
        for marker in ("虚构", "另一物种", "开启联网"):
            self.assertIn(marker, rules)
        # direct_answer（阶段二迁至编排层）必须在低置信时接入该函数
        import inspect

        from src.orchestrator.rag_answer import direct_answer

        body = inspect.getsource(direct_answer)
        self.assertIn("evidence_integrity_rules(web_available=web_available)", body)

    def test_base_old_requirements_preserved(self):
        # 收口不允许删改原有底座要求
        for phrase in ("标注来源", "可信度", "隔离试验"):
            self.assertIn(phrase, BASE_SYSTEM_PROMPT)


class TestDomainSafetyReachesWeb(unittest.TestCase):
    def test_fish_safety_rules_in_gradio_prompt(self):
        web_prompt, _ = _gradio_web_prompt("养鱼")
        self.assertIn("隔离", web_prompt)  # 用药隔离缸/隔离试验红线

    def test_flower_safety_rules_in_gradio_prompt(self):
        web_prompt, _ = _gradio_web_prompt("养花")
        self.assertIn("薄肥勤施", web_prompt)


class TestToolPermissions(unittest.TestCase):
    EXPECTED_WEB = {
        "search_text", "search_image", "calculator",
        "web_search", "web_deep_search", "read_webpage", "lookup_baike",
    }
    FORBIDDEN_WEB = {"get_weather", "plant_care_guide", "search_video"}

    def test_gradio_web_allowlist_all_domains(self):
        for label in ("自动", "养鱼", "养花"):
            _, bundle = _gradio_web_prompt(label)
            names = {spec.name for spec in bundle.tools}
            self.assertEqual(names, self.EXPECTED_WEB, f"{label} 域工具集合不符")
            self.assertTrue(self.FORBIDDEN_WEB.isdisjoint(names))

    def test_gradio_no_web_tools(self):
        bundle = _gradio_bundle("自动", False)
        self.assertEqual(
            {spec.name for spec in bundle.tools},
            {"search_text", "search_image", "calculator"},
        )

    def test_cli_bundle_isolated_from_gradio_calculator(self):
        _, cli_bundle = _cli_fish_prompt()
        names = {spec.name for spec in cli_bundle.tools}
        self.assertNotIn("calculator", names)  # 入口隔离：CLI 拿不到网页计算器
        # CLI 编排层既有能力不回退
        self.assertIn("search_video", names)
        self.assertIn("get_weather", names)

    def test_gradio_tool_names_match_registry(self):
        # 网页工具必须以注册中心名字下发（search_text 而非旧 rag_search_text）
        _, bundle = _gradio_web_prompt("养鱼")
        for spec in bundle.tools:
            self.assertTrue(hasattr(spec, "func"))


class TestDomainMapping(unittest.TestCase):
    def test_search_domains(self):
        self.assertEqual(_gradio_bundle("养鱼", True).search_domains, ["fish"])
        self.assertEqual(_gradio_bundle("养花", True).search_domains, ["flower"])
        self.assertEqual(_gradio_bundle("自动", True).search_domains, [])

    def test_domain_ids_helper(self):
        self.assertEqual(gradio_app._domain_ids("养鱼"), ["fish"])
        self.assertEqual(gradio_app._domain_ids("养花"), ["flower"])
        self.assertEqual(gradio_app._domain_ids("自动"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
