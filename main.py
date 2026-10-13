# -*- coding: utf-8 -*-
"""对话入口。

默认走 Agent 编排层（CareAgent）：意图识别/领域路由（养鱼/养花）、
知识库检索、联网兜底、多轮会话记忆、来源引用与安全提示。

    python main.py                 # 编排层多轮对话（同一 session 内保留上下文）
    python main.py --legacy        # 旧版单轮 ReAct（直连 ReActAgent，不做路由）
    python main.py --no-llm-router # 只走关键词规则路由（省一次模型调用）
"""

import argparse

from src.log_setup import configure_logging
from src.orchestrator import AgentRuntime, CLI_ENTRY
from src.orchestrator.runtime import calculator
from src.react_agent import ChatLLM, ReActAgent
from src.agent_tools import ALL_TOOLS


def run_orchestrated(enable_llm_router: bool = True) -> None:
    # 与 Gradio 共用同一个 AgentRuntime，仅入口配置不同（CLI 全量工具授权）
    agent = AgentRuntime(
        config=CLI_ENTRY,
        enable_llm_router=enable_llm_router,
        verbose=True,
    )
    session_id = "cli-session"
    print("已进入智能养护助手（多轮对话，自动识别养鱼/养花领域），例如：")
    print("  - 金鱼身上长白点怎么治疗？用甲基蓝剂量多少？")
    print("  - 绿萝叶子发黄是什么原因？多久浇一次水？")
    print("  - 网上最新的金鱼白点病治疗方法是什么？（知识库不足时联网兜底）")
    while True:
        try:
            query = input("\n请输入问题（直接回车退出）：\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if not query:
            break
        result = agent.respond(query, session_id=session_id)
        print("\n>>>", result.answer)
        if result.citations:
            print("\n引用来源：")
            for citation in result.citations:
                print("  -", citation)
        if result.safety_warnings:
            print("\n安全提示：")
            for warning in result.safety_warnings:
                print("  -", warning)


def run_legacy() -> None:
    llm = ChatLLM(max_tokens=768, timeout=120)
    agent = ReActAgent(
        llm,
        tools=ALL_TOOLS + [calculator],
        max_iterations=6,
        verbose=True,
    )
    print("（旧版模式：直连 ReActAgent，无领域路由与会话记忆）")
    while True:
        try:
            query = input("\n请输入问题（直接回车退出）：\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if not query:
            break
        print("\n>>>", agent.run(query))


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="智能养护助手对话入口")
    parser.add_argument("--legacy", action="store_true", help="使用旧版单轮 ReAct 入口")
    parser.add_argument(
        "--no-llm-router",
        action="store_true",
        help="编排层只使用关键词规则路由（不额外调用模型做意图分类）",
    )
    args = parser.parse_args()

    if args.legacy:
        run_legacy()
    else:
        run_orchestrated(enable_llm_router=not args.no_llm_router)


if __name__ == "__main__":
    main()
