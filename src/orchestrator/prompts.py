# -*- coding: utf-8 -*-
"""编排层提示词：通用底座、路由分类器、记忆摘要，以及最终 system prompt 组装。"""

from __future__ import annotations

from typing import List, Optional

from .registry import DomainBundle
from ..agent_policy import EVIDENCE_INTEGRITY_RULES
from .schema import GENERAL_DOMAIN, RISK_HIGH, RouteDecision

# --------------------------------------------------------------------------- #
# Agent 通用底座（方案 5.3 / 5.4：引用、来源可信度、矛盾并列、安全边界）
# --------------------------------------------------------------------------- #

_BASE_INSTRUCTIONS = """你是“智能养护助手”，为用户解决观赏鱼饲养与花草养护问题。\
你通过反复推理（Reasoning）与工具调用（Acting）获取资料后作答，必须严格遵守：

1. 优先使用本地知识库工具 search_text / search_image 检索书籍资料；\
知识库没有覆盖时再用 web_deep_search 联网补充，百科类实体问题可用 lookup_baike。
2. 回答必须基于检索到的资料，标注来源（书名/章节/页码或网页链接）；\
不要编造书籍名称、数据、药剂与浓度。检索不到就如实说明，不要硬答。
3. 来源可信度排序：专业书籍 > 论坛加精帖 > 高播放视频 > 普通网页/帖子。\
多个来源说法一致时可给明确结论；说法矛盾时，把不同方案并列写出并各自标注来源。
4. 结合用户此前提到的具体条件（鱼种、缸大小、植物品种、摆放环境等）给个性化方案。\
你无法在回答过程中向用户追问——系统中没有“询问用户”之类的工具，禁止把提问写成 Action。\
条件不足时，直接基于最常见的情况给出可执行方案、说明你做了哪些假设，\
并在结尾用一句话告诉用户补充哪些信息可以获得更有针对性的建议。
5. 涉及用药、施药、剂量、翻缸、浓肥等高风险操作，必须附风险提示，\
建议先少量/隔离试验；本助手不替代专业水族兽医或园艺师的线下诊断。
6. 输出使用与用户一致的语言，条理清晰、可执行；信息足够后立即结束，不做多余工具调用。"""


# 通用底座 = 6 条基本要求 + 跨入口统一的证据诚信规则（单一来源，见 src.agent_policy）
BASE_SYSTEM_PROMPT = (
    _BASE_INSTRUCTIONS
    + "\n\n【证据诚信（最高优先级，任何时候不得违反）】\n"
    + EVIDENCE_INTEGRITY_RULES
)


# --------------------------------------------------------------------------- #
# 意图识别 + 领域路由（结构化 JSON 输出）
# --------------------------------------------------------------------------- #

ROUTER_SYSTEM_PROMPT = """你是意图识别与领域路由模块。只输出一个 JSON 对象，不要输出任何解释。

可选领域（domains，按把握从大到小排列，最多 2 个；都不属于时给空列表 []）：
{domain_table}

JSON 字段：
- domains: 领域 id 列表（最多 2 个；同时涉及两个领域时两个都给，主要领域在前）
- intent: 意图，取值 chitchat（寒暄/无关）/ qa（知识问答）/ diagnose（描述症状求诊断）\
/ plan（求操作方案步骤）/ calculate（用量剂量计算）
- complexity: simple（事实性、一两步可答）或 complex（需要多源检索、多步推理或方案设计）
- risk: normal 或 high（涉及用药/施药/剂量/翻缸/浓肥/大量换水等有风险操作时为 high）
- entities: 关键实体对象，键可用 fish_species/tank_size/water_temperature/ph/\
symptoms/duration/plant_species/pot_size/light_environment 等，值为字符串；没有则 {{}}
- confidence: 你对领域判断的置信度，0~1 的小数

示例：
问：“金鱼身上长白点怎么办，要升温多少度？”
答：{{"domains":["fish"],"intent":"diagnose","complexity":"complex","risk":"high",\
"entities":{{"fish_species":"金鱼","symptoms":"白点"}},"confidence":0.95}}
问：“绿萝叶子发黄是水浇多了吗”
答：{{"domains":["flower"],"intent":"diagnose","complexity":"simple","risk":"normal",\
"entities":{{"plant_species":"绿萝","symptoms":"叶子发黄"}},"confidence":0.9}}"""


def build_router_prompt(domain_lines: List[str]) -> str:
    """domain_lines: 形如 ``'- fish（养鱼）：判定说明'`` 的字符串列表。"""
    table = "\n".join(domain_lines)
    return ROUTER_SYSTEM_PROMPT.format(domain_table=table)


# --------------------------------------------------------------------------- #
# 寒暄直答旁路（不进 ReAct、不挂工具，避免小模型对寒暄也反复联网）
# --------------------------------------------------------------------------- #

CHITCHAT_SYSTEM_PROMPT = """你是“智能养护助手”，用简短、友好、自然的中文直接回应用户。\
不要调用任何工具，不要联网检索。可以用一两句话介绍你擅长解答观赏鱼饲养与花草养护问题，\
并顺势邀请用户描述具体问题（如鱼的品种与症状、植物品种与养护环境）。"""


# --------------------------------------------------------------------------- #
# 会话记忆摘要
# --------------------------------------------------------------------------- #

SUMMARIZE_PROMPT = """请把下面的历史对话压缩成一段不超过 200 字的中文摘要，\
只保留影响后续回答的事实：用户的设备/品种/环境条件、已采取的措施、已给出的结论。\
不要保留寒暄。已有摘要：{old_summary}

需要并入摘要的对话：
{dialogue}

直接输出新的摘要正文。"""


# --------------------------------------------------------------------------- #
# 最终 system prompt 组装
# --------------------------------------------------------------------------- #

def compose_system_prompt(
    bundle: DomainBundle,
    *,
    profile_text: str = "",
    decision: Optional[RouteDecision] = None,
) -> str:
    """在 bundle 已拼好的 prompt 基础上追加用户档案、安全规则与澄清提示。"""
    parts = [bundle.system_prompt]

    if profile_text.strip():
        parts.append("【已知用户条件】\n" + profile_text.strip())

    if bundle.safety_rules:
        rules = "\n".join(f"- {rule}" for rule in bundle.safety_rules.values())
        parts.append("【本领域安全红线】\n" + rules)

    if decision is not None:
        active = [s.name for s in bundle.specs if s.id != GENERAL_DOMAIN]
        if decision.confidence < 0.4 or not active:
            parts.append(
                "【领域不确定】当前无法可靠判断用户在问哪个领域，"
                "如一句话内无法澄清关键歧义（例如问的是鱼缸水草还是盆栽植物），"
                "先简短追问，不要直接给用药或操作建议。"
            )
        if decision.risk == RISK_HIGH:
            parts.append(
                "【本次问题涉及高风险操作】最终回答必须包含明确的风险提示与"
                "“先少量/隔离试验”建议，并提醒严重情况寻求专业帮助。"
            )

    return "\n\n".join(p for p in parts if p.strip())
