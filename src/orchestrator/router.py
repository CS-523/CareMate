# -*- coding: utf-8 -*-
"""意图识别 + 领域路由（方案 5.3）。

两级结构：

1. **规则前置**：汇总所有已注册 ``DomainSpec.keywords`` 做确定性匹配，零成本、
   可解释；规则同时负责跨域信号检测（草缸 + 鱼这类组合问题）。
2. **LLM 结构化分类**：小模型（方案六的“小模型路由”，当前复用主端点）输出 JSON，
   复用 ReAct 层同款全角/括号容错解析；输出异常或低置信度时回退规则结果。

新增领域时，路由候选表由注册中心自动生成，本模块零改动。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..react_agent import LLMFn, parse_action_input, _RAW_TEXT  # 复用 JSON 容错
from .prompts import build_router_prompt
from .registry import DomainSpec, routable_domains
from .schema import (
    COMPLEXITY_COMPLEX,
    COMPLEXITY_SIMPLE,
    INTENTS,
    INTENT_CALCULATE,
    INTENT_CHITCHAT,
    INTENT_QA,
    MAX_DOMAINS,
    RISK_HIGH,
    RISK_NORMAL,
    RouteDecision,
)

logger = logging.getLogger(__name__)

# 规则侧辅域激活阈值：第二个领域需出现至少这么多次关键词才算“强信号”，
# 避免“鱼缸里能水培绿萝吗”这类只提了一嘴的词误触发双领域。
_SECONDARY_HIT_THRESHOLD = 2

# 高风险动作词：无论 LLM 怎么判，命中即升为 high（安全兜底）
_HIGH_RISK_RE = re.compile(
    r"用药|下药|什么药|用什么药|用啥药|剂量|用量|放多少|加多少|翻缸|大量换水|全缸换水"
    r"|浓肥|施药|农药|杀虫剂|杀菌剂"
    r"|高锰酸钾|甲基蓝|土霉素|白点净|除藻剂|二氧化氯|福尔马林"
)
# 计算类意图的强信号
_CALCULATE_RE = re.compile(r"剂量|用量|放多少|加多少|多少(?:克|毫升|片|ppm|度盐)|浓度")
# 诊断类意图的弱信号（规则兜底时用）
_DIAGNOSE_RE = re.compile(r"怎么(?:办|回事|治)|什么病|症状|发黄|白点|烂|拒食|发黑|长虫|蔫")
# 寒暄
_CHITCHAT_RE = re.compile(r"^(你好|您好|嗨|哈喽|谢谢|感谢|再见|你是谁|能做什么|在吗)")


class IntentRouter:
    """两级路由器。

    Parameters
    ----------
    llm:
        用于结构化分类的 LLM；``None`` 或 ``use_llm=False`` 时只走规则。
    use_llm:
        是否启用 LLM 分类。任何异常都会安静回退到规则结果。
    """

    def __init__(self, llm: Optional[LLMFn] = None, *, use_llm: bool = True) -> None:
        self.llm = llm
        self.use_llm = use_llm and llm is not None

    # ------------------------------------------------------------------ #
    # 入口
    # ------------------------------------------------------------------ #
    def route(
        self,
        text: str,
        *,
        recent_texts: Sequence[str] = (),
    ) -> RouteDecision:
        """对当前用户消息做路由；``recent_texts`` 用于识别话题延续。"""
        text = (text or "").strip()

        # 当前消息优先计分：避免上一轮高频命中把本轮新话题（仅 1 次命中）
        # 压过 ``_SECONDARY_HIT_THRESHOLD`` 造成话题切换误判；
        # 仅当当前消息未命中任何领域时，才拼接历史做"话题延续"兜底。
        rule_domains, rule_scores = self._rule_domains(text)
        if not rule_domains and recent_texts:
            context_text = "\n".join([*recent_texts, text])
            rule_domains, rule_scores = self._rule_domains(context_text)
        decision: Optional[RouteDecision] = None
        if self.use_llm:
            decision = self._llm_route(text, rule_domains, rule_scores)
        if decision is None:
            decision = self._rule_decision(text, rule_domains, rule_scores)

        # 安全网：高风险词 / 计算意图 与最终字段强制对齐
        if _HIGH_RISK_RE.search(text):
            decision.risk = RISK_HIGH
        if _CALCULATE_RE.search(text) and decision.intent in (INTENT_QA, INTENT_CHITCHAT):
            decision.intent = INTENT_CALCULATE
            decision.risk = RISK_HIGH
        return decision

    # ------------------------------------------------------------------ #
    # 规则层
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rule_domains(text: str) -> Tuple[List[str], Dict[str, int]]:
        scores: Dict[str, int] = {}
        for spec in routable_domains():
            score = 0
            for kw in spec.keywords:
                if kw:
                    score += text.count(kw)
            if score:
                scores[spec.id] = score

        if not scores:
            return [], scores

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        primary = ranked[0][0]
        domains = [primary]
        # 第二个领域信号也强（如“草缸里鱼长白点、水草又爆藻”）→ 双领域
        if len(ranked) > 1 and ranked[1][1] >= _SECONDARY_HIT_THRESHOLD:
            domains.append(ranked[1][0])
        return domains[:MAX_DOMAINS], scores

    @staticmethod
    def _confidence_from_score(score: int) -> float:
        if score >= 3:
            return 0.9
        if score == 2:
            return 0.75
        return 0.55

    def _rule_decision(
        self,
        text: str,
        domains: List[str],
        scores: Dict[str, int],
    ) -> RouteDecision:
        if not domains:
            intent = INTENT_CHITCHAT if _CHITCHAT_RE.match(text) else INTENT_QA
            return RouteDecision(
                domains=[],
                intent=intent,
                complexity=COMPLEXITY_SIMPLE,
                risk=RISK_NORMAL,
                confidence=0.2,
                source="rule",
                rationale="规则未命中任何领域关键词",
            )
        primary_score = scores.get(domains[0], 0)
        if _CALCULATE_RE.search(text):
            intent = INTENT_CALCULATE
        elif _DIAGNOSE_RE.search(text):
            intent = "diagnose"
        elif _CHITCHAT_RE.match(text):
            intent = INTENT_CHITCHAT
        else:
            intent = INTENT_QA
        complexity = COMPLEXITY_COMPLEX if len(domains) > 1 or primary_score >= 4 else COMPLEXITY_SIMPLE
        return RouteDecision(
            domains=domains,
            intent=intent,
            complexity=complexity,
            risk=RISK_HIGH if _HIGH_RISK_RE.search(text) else RISK_NORMAL,
            confidence=self._confidence_from_score(primary_score),
            source="rule",
            rationale=f"关键词命中分数：{scores}",
        )

    # ------------------------------------------------------------------ #
    # LLM 层
    # ------------------------------------------------------------------ #
    def _llm_route(
        self,
        text: str,
        rule_domains: List[str],
        rule_scores: Dict[str, int],
    ) -> Optional[RouteDecision]:
        assert self.llm is not None
        specs: List[DomainSpec] = routable_domains()
        lines = [f"- {s.id}（{s.name}）：{s.description}" for s in specs]
        messages = [
            {"role": "system", "content": build_router_prompt(lines)},
            {"role": "user", "content": text},
        ]
        try:
            raw = self.llm(messages)
        except Exception as exc:  # 路由失败必须安静回退，不能打断主流程，但要留日志
            logger.warning(
                "LLM 路由调用失败，回退关键词规则路由: %s: %s",
                type(exc).__name__,
                str(exc)[:200],
            )
            return None

        parsed = parse_action_input(raw)
        if parsed is _RAW_TEXT or not isinstance(parsed, dict):
            logger.info(
                "LLM 路由输出无法解析为 JSON 对象，回退关键词规则路由；原始输出=%.200s",
                raw.replace("\n", "\\n") if isinstance(raw, str) else raw,
            )
            return None
        return self._validate_llm_output(parsed, rule_domains, rule_scores)

    def _validate_llm_output(
        self,
        data: Dict[str, Any],
        rule_domains: List[str],
        rule_scores: Dict[str, int],
    ) -> Optional[RouteDecision]:
        known = {s.id for s in routable_domains()}

        raw_domains = data.get("domains") or []
        if not isinstance(raw_domains, list):
            raw_domains = [raw_domains]
        domains = [str(d) for d in raw_domains if str(d) in known][:MAX_DOMAINS]

        # 与规则结果合并：
        # 1) 规则强信号（>=2 次命中）的领域被 LLM 漏掉 → 补入（跨域问题兜底）
        for did, score in sorted(rule_scores.items(), key=lambda kv: kv[1], reverse=True):
            if did not in domains and score >= _SECONDARY_HIT_THRESHOLD and len(domains) < MAX_DOMAINS:
                domains.append(did)
        # 2) LLM 给了 general/空，但规则强命中某领域 → 以规则为准
        if not domains and rule_domains:
            domains = list(rule_domains)

        intent = str(data.get("intent") or "").strip()
        if intent not in INTENTS:
            intent = "diagnose" if _DIAGNOSE_RE.search(json.dumps(data, ensure_ascii=False)) else INTENT_QA

        complexity = data.get("complexity")
        complexity = complexity if complexity in (COMPLEXITY_SIMPLE, COMPLEXITY_COMPLEX) else COMPLEXITY_SIMPLE

        risk = data.get("risk")
        risk = RISK_HIGH if risk == RISK_HIGH else RISK_NORMAL

        entities = data.get("entities") if isinstance(data.get("entities"), dict) else {}
        entities = {str(k): str(v) for k, v in entities.items() if v not in (None, "")}

        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        return RouteDecision(
            domains=domains,
            intent=intent,
            complexity=complexity,
            risk=risk,
            entities=entities,
            confidence=confidence,
            source="llm",
            rationale="LLM 结构化分类" + (f"，规则分：{rule_scores}" if rule_scores else ""),
        )
