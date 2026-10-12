# -*- coding: utf-8 -*-
"""工具与领域的声明式注册中心。

扩展性两条主线都收敛在这里：

- **新增领域**：构造一个 ``DomainSpec`` 调 :func:`add_domain` 即可，
  路由候选、system prompt 片段、检索 tag、安全规则随之自动生效，编排器零改动。
- **新增工具**：写一个带 docstring 的普通函数，调 :func:`add_tool`
  （或用 :func:`tool` 装饰）声明它的分类、适用领域与风险等级即可，
  工具集会按当前激活的领域自动裁剪组装。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

from .schema import GENERAL_DOMAIN, MAX_DOMAINS

# --------------------------------------------------------------------------- #
# 工具注册
# --------------------------------------------------------------------------- #

# 工具分类：决定组装时的排序，也便于按类别裁剪/统计
CATEGORY_GENERAL = "general"      # 通用联网/百科/天气
CATEGORY_RAG = "rag"              # 知识库检索
CATEGORY_CALCULATE = "calculate"  # 确定性计算（剂量等）
CATEGORY_VISION = "vision"        # 视觉理解（图片诊断，阶段 C）
CATEGORY_VIDEO = "video"          # 视频检索
_CATEGORY_ORDER = {
    CATEGORY_GENERAL: 0,
    CATEGORY_RAG: 1,
    CATEGORY_CALCULATE: 2,
    CATEGORY_VISION: 3,
    CATEGORY_VIDEO: 4,
}

RISK_NORMAL = "normal"
RISK_SENSITIVE = "sensitive"


@dataclass
class ToolSpec:
    """工具声明。``func`` 是真正执行的普通函数（名称/docstring 即给模型的描述）。"""

    name: str
    func: Callable[..., Any]
    description: str
    category: str = CATEGORY_GENERAL
    # None = 全领域可用；列表 = 仅这些领域激活时可用
    domains: Optional[List[str]] = None
    # sensitive 工具被调用后，最终答案强制带安全提示（阶段 B 的反思循环同样感知）
    risk: str = RISK_NORMAL
    # 是否消费本轮图片附件（阶段 C 的 diagnose 使用）
    accepts_attachments: bool = False


_TOOL_REGISTRY: Dict[str, ToolSpec] = {}


def add_tool(
    func: Callable[..., Any],
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    category: str = CATEGORY_GENERAL,
    domains: Optional[List[str]] = None,
    risk: str = RISK_NORMAL,
    accepts_attachments: bool = False,
) -> ToolSpec:
    """注册（或覆盖）一个工具。幂等，``register_builtin_tools`` 可安全重复调用。"""
    import inspect

    tool_name = name or getattr(func, "__name__", None)
    if not tool_name:
        raise ValueError("无法从函数推断工具名，请显式传 name=")
    tool_desc = (description or inspect.getdoc(func) or "").strip()
    spec = ToolSpec(
        name=tool_name,
        func=func,
        description=tool_desc,
        category=category,
        domains=list(domains) if domains else None,
        risk=risk,
        accepts_attachments=accepts_attachments,
    )
    _TOOL_REGISTRY[tool_name] = spec
    return spec


def tool(
    name: Optional[str] = None,
    *,
    category: str = CATEGORY_GENERAL,
    domains: Optional[List[str]] = None,
    risk: str = RISK_NORMAL,
    accepts_attachments: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """装饰器形式的工具注册。"""

    def _decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        add_tool(
            func,
            name=name,
            category=category,
            domains=domains,
            risk=risk,
            accepts_attachments=accepts_attachments,
        )
        return func

    return _decorate


def get_tool(name: str) -> Optional[ToolSpec]:
    return _TOOL_REGISTRY.get(name)


def all_tools() -> List[ToolSpec]:
    return list(_TOOL_REGISTRY.values())


# --------------------------------------------------------------------------- #
# 领域注册
# --------------------------------------------------------------------------- #


@dataclass
class DomainSpec:
    """一个领域的完整声明包。

    Attributes:
        id: 稳定标识（向量库 metadata 的 domain 字段、工具 domains 都引用它）。
        name / description: 给 LLM 路由判断使用的中文名与判定说明。
        keywords: 规则路由的确定性关键词。
        prompt_section: 该领域的 system prompt 片段（方案 5.3 的专用 prompt）。
        search_domains: 映射到向量库的 domain tag；一个领域可映射多个 tag，
            未来水草书打 ``aquatic_plant`` tag 后直接往这里追加即可。
        tool_names: 额外显式加入的工具名（工具未用 domains 声明归属时使用）。
        entity_slots: 该领域关心的实体槽位（仅作文档与路由提示约束）。
        safety_rules: 高风险动作 -> 提示模板。
        parents: 继承的其他领域 id（合并其 safety_rules / tool_names），
            为草缸造景这类组合领域预留。
    """

    id: str
    name: str
    description: str
    keywords: List[str] = field(default_factory=list)
    prompt_section: str = ""
    search_domains: List[str] = field(default_factory=list)
    tool_names: Optional[List[str]] = None
    entity_slots: List[str] = field(default_factory=list)
    safety_rules: Dict[str, str] = field(default_factory=dict)
    parents: List[str] = field(default_factory=list)


_DOMAIN_REGISTRY: Dict[str, DomainSpec] = {}


def add_domain(spec: DomainSpec) -> DomainSpec:
    """注册（或覆盖）一个领域。"""
    _DOMAIN_REGISTRY[spec.id] = spec
    return spec


def get_domain(domain_id: str) -> Optional[DomainSpec]:
    return _DOMAIN_REGISTRY.get(domain_id)


def routable_domains() -> List[DomainSpec]:
    """可被路由到的领域（general 兜底不参与 LLM/规则判定）。"""
    return [s for s in _DOMAIN_REGISTRY.values() if s.id != GENERAL_DOMAIN]


# --------------------------------------------------------------------------- #
# 按激活领域组装 bundle
# --------------------------------------------------------------------------- #


@dataclass
class DomainBundle:
    """一次请求激活领域的并集产物。"""

    specs: List[DomainSpec]
    system_prompt: str          # 已拼入通用底座与各领域片段
    tools: List[ToolSpec]
    search_domains: List[str]
    safety_rules: Dict[str, str]


def _resolve_with_parents(domain_id: str) -> List[DomainSpec]:
    """返回领域自身及其 parents（递归去重，子在前父在后）。"""
    ordered: List[DomainSpec] = []
    seen: set = set()

    def _walk(did: str) -> None:
        if did in seen:
            return
        seen.add(did)
        spec = _DOMAIN_REGISTRY.get(did)
        if spec is None:
            return
        ordered.append(spec)
        for pid in spec.parents:
            _walk(pid)

    _walk(domain_id)
    return ordered


def build_domain_bundle(
    domain_ids: List[str],
    *,
    base_prompt: str = "",
    max_tools: int = 12,
    tool_allowlist: Optional[Iterable[str]] = None,
) -> DomainBundle:
    """按路由决策激活的领域组装 prompt / 工具 / 检索 tag / 安全规则。

    组装规则：
    - general 兜底域始终自动补在最后；
    - prompt = 通用底座 + 各领域片段（按激活顺序）；
    - 工具 = domains 为 None 的全局工具 ∪ 声明归属任一激活领域的工具
      ∪ 各领域显式 tool_names，按分类排序去重，超过 ``max_tools`` 截断；
    - ``tool_allowlist`` 非空时，再只保留名字在白名单内的工具
      （供不同入口做最小授权，如 Gradio 不下发天气/视频工具）；
    - search_domains / safety_rules 取并集。
    """
    # 主域 + 辅域最多 MAX_DOMAINS 个（不计 general 兜底域）
    primary_ids: List[str] = []
    for did in list(domain_ids or []):
        if did not in primary_ids:
            primary_ids.append(did)
    primary_ids = primary_ids[:MAX_DOMAINS]
    if not primary_ids:
        primary_ids = [GENERAL_DOMAIN]

    specs: List[DomainSpec] = []
    for did in primary_ids:
        for spec in _resolve_with_parents(did):
            if spec not in specs:
                specs.append(spec)
    # general 兜底域始终补在最后（工具多为全局工具，这里主要补 prompt 片段）
    if GENERAL_DOMAIN not in {s.id for s in specs}:
        general_specs = _resolve_with_parents(GENERAL_DOMAIN)
        for spec in general_specs:
            if spec not in specs:
                specs.append(spec)

    # ---- prompt ----
    sections = [base_prompt] if base_prompt else []
    for spec in specs:
        if spec.prompt_section:
            sections.append(spec.prompt_section)
    system_prompt = "\n\n".join(s for s in sections if s.strip())

    # ---- search domains ----
    search_domains: List[str] = []
    for spec in specs:
        for tag in spec.search_domains:
            if tag not in search_domains:
                search_domains.append(tag)

    # ---- safety rules ----
    safety_rules: Dict[str, str] = {}
    for spec in specs:
        safety_rules.update(spec.safety_rules)

    # ---- tools ----
    active_ids = {spec.id for spec in specs}
    extra_names = {name for spec in specs for name in (spec.tool_names or [])}
    allow_names = set(tool_allowlist) if tool_allowlist else None

    eligible: List[ToolSpec] = []
    seen_names: set = set()
    for tspec in all_tools():
        visible = (
            tspec.domains is None
            or bool(set(tspec.domains) & active_ids)
            or tspec.name in extra_names
        )
        if allow_names is not None and tspec.name not in allow_names:
            visible = False
        if visible and tspec.name not in seen_names:
            seen_names.add(tspec.name)
            eligible.append(tspec)
    eligible.sort(key=lambda t: (_CATEGORY_ORDER.get(t.category, 99), t.name))
    if len(eligible) > max_tools:
        eligible = eligible[:max_tools]

    return DomainBundle(
        specs=specs,
        system_prompt=system_prompt,
        tools=eligible,
        search_domains=search_domains,
        safety_rules=safety_rules,
    )
