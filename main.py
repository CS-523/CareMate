# -*- coding: utf-8 -*-
"""ReAct Agent 入口：计算器 + 浏览器（搜索/读网页）+ 天气 + 花草养护。

直接运行后进入对话循环，输入问题即可（回车退出）。
"""

from src.react_agent import ChatLLM, ReActAgent
from src.agent_tools import ALL_TOOLS


def calculator(expression: str) -> str:
    """计算数学表达式，如 "(3+4)*2"。仅支持数字与 + - * / ( )。"""
    import re

    if not re.fullmatch(r"[\d\s+\-*/().eE]+", expression):
        raise ValueError("表达式包含非法字符")
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - 受限字符集


def main() -> None:
    llm = ChatLLM(max_tokens=768, timeout=120)
    agent = ReActAgent(
        llm,
        tools=ALL_TOOLS + [calculator],
        max_iterations=6,
        verbose=True,
    )
    print("已就绪，可直接提问，例如：")
    print("  - 上海明天天气怎么样？要带伞吗？")
    print("  - 绿萝怎么养护？多久浇一次水？")
    print("  - 帮我联网搜一下 2024 年诺贝尔物理学奖得主")
    print("  - 网上最新的金鱼白点病治疗方法是什么？（深度搜索+全文抓取）")
    print("  - 一眉道人是什么电影？（百科查询）")
    print("  - 帮我算一下 (12+8)*3")
    while True:
        try:
            query = input("\n请输入问题（直接回车退出）：\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if not query:
            break
        print("\n>>>", agent.run(query))


if __name__ == "__main__":
    main()


