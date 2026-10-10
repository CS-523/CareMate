# -*- coding: utf-8 -*-
"""FakeLLM 全链路冒烟入口：``python -m src.orchestrator``。

不依赖任何模型服务与向量库（RAG 工具在库未就绪时走友好降级提示）。
"""

from __future__ import annotations

import json

from . import CareAgent
from .registry import build_domain_bundle, get_tool


class FakeLLM:
    """按 system prompt 区分“路由调用”与“ReAct 调用”的脚本化假模型。"""

    def __init__(self) -> None:
        self.calls = 0
        self.seen_messages: list = []

    def __call__(self, messages: list) -> str:
        self.calls += 1
        self.seen_messages.append(messages)
        system_text = messages[0].get("content", "") if messages else ""
        user_text = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "user"
        )

        if "意图识别与领域路由" in system_text:
            if "鱼" in user_text:
                payload = {
                    "domains": ["fish"], "intent": "diagnose",
                    "complexity": "complex", "risk": "normal",
                    "entities": {"fish_species": "金鱼", "symptoms": "白点"},
                    "confidence": 0.95,
                }
            elif "绿萝" in user_text or "花" in user_text:
                payload = {
                    "domains": ["flower"], "intent": "qa",
                    "complexity": "simple", "risk": "normal",
                    "entities": {"plant_species": "绿萝"},
                    "confidence": 0.9,
                }
            else:
                payload = {
                    "domains": [], "intent": "chitchat",
                    "complexity": "simple", "risk": "normal",
                    "entities": {}, "confidence": 0.3,
                }
            return json.dumps(payload, ensure_ascii=False)

        # ReAct 调用：拿到过 Observation 就收尾，否则先调 search_text
        has_observation = any(
            str(m.get("content", "")).startswith("Observation:")
            for m in messages
            if m.get("role") == "user"
        )
        if has_observation:
            return (
                "Thought: 已检索到资料，可以作答。\n"
                "Final Answer: 建议按资料隔离治疗并观察，来源见检索结果中的《家庭养鱼一本通》。"
            )
        return (
            "Thought: 需要先查本地知识库。\n"
            "Action: search_text\n"
            'Action Input: {"question": "金鱼白点病怎么治疗"}'
        )


def main() -> None:
    fake = FakeLLM()
    agent = CareAgent(fake, max_iterations=4, max_history_messages=10)

    passed: list = []

    # 1) 养鱼路由 + 工具组装 + 引用抽取 + 高风险安全网
    r1 = agent.respond("金鱼身上长白点，用甲基蓝剂量多少？", session_id="smoke-fish")
    assert r1.domains and r1.domains[0] == "fish", r1.domains
    tool_names = {s.name for s in build_domain_bundle(["fish"]).tools}
    assert {"search_text", "search_image", "search_video", "web_deep_search"} <= tool_names
    assert r1.route is not None and r1.route.risk == "high", r1.route
    assert any("《家庭养鱼一本通》" in c for c in r1.citations), r1.citations
    assert r1.safety_warnings, "用药问题必须带安全提示"
    assert any("金鱼" in v for v in agent.memories.profile("smoke-fish").values.values())
    passed.append("养鱼路由/工具集/高风险安全网/引用/档案")

    # 2) 养花路由
    r2 = agent.respond("绿萝叶子发黄是水浇多了吗", session_id="smoke-flower")
    assert r2.domains[0] == "flower", r2.domains
    passed.append("养花路由")

    # 3) 多轮记忆：第二轮的 ReAct 调用必须能看到第一轮历史
    agent.respond("那升温到多少度合适？", session_id="smoke-fish")
    react_calls = [
        msgs for msgs in fake.seen_messages
        if "意图识别与领域路由" not in str(msgs[0].get("content", ""))
    ]
    latest_react_msgs = react_calls[-1]
    assert any("白点" in str(m.get("content", "")) for m in latest_react_msgs[:-1]), \
        "历史未注入 ReAct 调用"
    passed.append("多轮记忆回灌")

    # 4) 跨领域强信号：鱼+花关键词都强命中 → 双领域激活（草缸造景同机制）
    r4 = agent.respond(
        "金鱼白点还没好，鱼缸里水培的绿萝叶子发黄，绿萝怎么救，鱼怎么办",
        session_id="smoke-cross",
    )
    assert set(r4.domains) >= {"fish", "flower"}, r4.domains
    bundle4 = build_domain_bundle(r4.route.domains if r4.route else [])
    assert set(bundle4.search_domains) == {"fish", "flower"}, bundle4.search_domains
    passed.append("跨领域双激活（草缸式组合领域的同机制验证）")

    # 5) 规则-only 路由（LLM 关闭）+ general 兜底
    rule_agent = CareAgent(FakeLLM(), enable_llm_router=False, max_history_messages=4)
    r5 = rule_agent.respond("你好", session_id="smoke-general")
    assert r5.domains[-1] == "general", r5.domains
    passed.append("规则路由 + general 兜底")

    # 6) 视频桩降级友好
    video_out = get_tool("search_video").func("草缸开缸教程")
    assert "建设中" in video_out and "web_deep_search" in video_out
    passed.append("search_video 降级桩")

    print("FakeLLM 全链路冒烟通过：")
    for i, name in enumerate(passed, 1):
        print(f"  {i}. {name}")
    print(f"\n示例答案：{r1.answer}")
    print(f"引用：{r1.citations}")
    print(f"安全提示：{r1.safety_warnings[0][:60]}...")


if __name__ == "__main__":
    main()
