# -*- coding: utf-8 -*-
"""跨入口共享的"证据诚信规则"单一来源。

CLI 编排层（``orchestrator/prompts.py``）、ReAct 引擎（``react_agent.py``
的强制收尾/空答案回喂）与 Gradio 网页的直答/联网兜底都引用本模块，
避免同一套"不虚构、不跨物种套疗法、查不到如实说"规则在多处手抄漂移。

本模块刻意保持零内部依赖（叶子模块），因此可被 ``react_agent`` 安全导入，
不会与 ``src.orchestrator`` 形成循环导入。
"""

from __future__ import annotations


def evidence_integrity_rules(web_available: bool = True) -> str:
    """返回证据诚信约束正文（不含标题）。

    Parameters
    ----------
    web_available:
        本轮是否具备联网条件。为 True 时要求区分本地/联网两路证据，且两路都
        查不到才如实说明；为 False（如网页未勾选联网的谨慎作答）时，只承诺
        本地未查到对症资料，并建议开启联网或咨询专业人士。
    """
    if web_available:
        not_found = (
            "- 若本地知识库与联网都未查到对症资料，直接如实说明"
            "「本地知识库和联网搜索均未找到可靠资料」，只给谨慎的一般性建议"
            "（如隔离、观察、改善环境）并建议咨询专业兽医，不要编造具体治疗步骤。"
        )
        distinguish = (
            "- 严格区分本地知识库与联网各自查到了什么，"
            "不要把弱相关片段说成权威依据；\n"
        )
    else:
        not_found = (
            "- 若本地知识库未查到对症资料，直接如实说明"
            "「本地知识库未找到可靠资料」，只给谨慎的一般性建议"
            "（如隔离、观察、改善环境），并建议开启联网搜索或咨询专业人士，"
            "不要编造具体治疗步骤。"
        )
        distinguish = ""

    return (
        "必须遵守：\n"
        f"{distinguish}"
        "- 只能引用真实出现在资料/工具结果中的来源（书名/网页链接），"
        "严禁虚构任何书名、文献或链接；\n"
        "- 严禁把一个物种的治疗参数套用到另一物种（例如把鱼类白点病的"
        "升温 30~32℃ 用于乌龟），疾病不同也不得混用疗法；\n"
        f"{not_found}"
    )


# 默认（具备联网能力）的完整约束，供引擎收尾与通用底座直接引用
EVIDENCE_INTEGRITY_RULES = evidence_integrity_rules(web_available=True)
