# 阶段一：收口 Prompt、安全规则与工具权限 — 实施计划

## 一、仓库调研结论

### 1. 现状：规则实际散落在 5 处

| # | 位置 | 内容 | 谁在用 |
| --- | --- | --- | --- |
| R1 | `src/react_agent.py` L56-66 `_EVIDENCE_INTEGRITY_RULES` | 不得虚构书名/链接、不得跨物种套疗法、查不到如实说 | **引擎级，两入口共享**（强制收尾/空答案回喂时注入） |
| R2 | `src/orchestrator/prompts.py` `BASE_SYSTEM_PROMPT`（6 条） | 优先本地检索、标注来源不编造、来源可信度排序、个性化/禁止反问工具、高风险提示、语言与停止 | 仅 CLI（CareAgent） |
| R3 | `domains.py` FISH/FLOWER `prompt_section` + `safety_rules` | 领域知识要求 + 用药/翻缸/下盐、施药/施肥/换盆安全红线 | 仅 CLI（经 compose_system_prompt 组装） |
| R4 | `script/gradio_app.py` L78-90 联网 Agent 内联 system prompt | 弱相关提示 + 不虚构 + 跨物种 + 查不到如实说 | 仅网页（联网兜底 Agent） |
| R5 | `gradio_app.py` L331-346 `_direct_answer` 的 system + caution | 基于资料、不编造、低置信时不跨物种、不对症如实说 | 仅网页（覆盖直答/谨慎作答） |

R1 已是两入口唯一共享的引擎级规则；**真正重复维护的是 R4、R5 对 R1/R2 内容的手抄**，且 R3 的领域安全红线网页完全拿不到。

### 2. 工具集现状：两套硬编码

- CLI：`register_builtin_tools()` 注册 6 通用 + search_text/search_image/search_video，`build_domain_bundle` 按激活领域自动裁剪。
- 网页：`get_agent()` 内硬编码 `RAG_TOOLS(rag_search_text/rag_search_image) + _calculator`，联网再加 4 个 web 工具；**不走注册中心、不感知领域**（工具名也与编排层不同，少了自动领域过滤）。
- 实际调用点只有 `get_agent(True)`（L466），`allow_web=False` 分支为死代码。
- 编排层工具 `search_text/search_image`（builtin_tools.py）通过 contextvar 自动注入领域 tag，空 tag 时不过滤——与网页"自动"域行为一致。

### 3. 关键约束

- `react_agent` ← `orchestrator` 单向依赖；orchestrator 包 `__init__` 即 import react_agent，故 react_agent **不能反向 import orchestrator 子模块**（循环导入）。共享规则必须放中性叶子模块。
- 环境**无 pytest**（只有 conda swift 环境，不新增依赖），测试用标准库 `unittest`。
- 确定性检索分流的控制流本阶段**不动**（那是阶段二的 DeterministicRAGStrategy）。

## 二、设计方案

### 核心思路

跨入口的"诚信规则"抽到中性模块单一来源；领域规则继续由 domains.py 声明；网页改为通过注册中心按"领域 + 入口白名单"取工具、用 `compose_system_prompt` 拼 prompt，删掉全部手写的诚信/跨物种规则文本。

### 规则单一来源结构

```
src/agent_policy.py（新增，零内部依赖的叶子模块）
   └─ evidence_integrity_rules(web_available: bool = True) -> str
        · True（默认）= 现 R1 原文：本地+联网均未找到的措辞
        · False        = 仅本地未找到对症资料、建议开启联网/咨询专业人士（供网页无联网谨慎作答）
   └─ EVIDENCE_INTEGRITY_RULES = evidence_integrity_rules(True)  # 常量，引擎/base 复用
        ▲                        ▲
        │ import 别名            │ 组装进 BASE
react_agent._EVIDENCE_      orchestrator/prompts.BASE_SYSTEM_PROMPT
INTEGRITY_RULES（调用点不改）  （CLI 因此也获得"跨物种"条，仅增量不删除）
                                 ▲
              gradio 联网 Agent 用 compose_system_prompt（拿到 BASE+领域安全红线）
              gradio _direct_answer 低置信 caution 用 evidence_integrity_rules(False)
```

## 三、变更文件与步骤（依赖序）

1. **新增 `src/agent_policy.py`**：搬迁 R1 文本为唯一来源，提供 `evidence_integrity_rules(web_available)` 与常量 `EVIDENCE_INTEGRITY_RULES`。
2. **改 `src/react_agent.py`**：删除 L56-66 本地定义，改为 `from .agent_policy import EVIDENCE_INTEGRITY_RULES as _EVIDENCE_INTEGRITY_RULES`，两个注入点（约 L583、L674）零改动。
3. **改 `src/orchestrator/prompts.py`**：`BASE_SYSTEM_PROMPT` 改为在原 6 条结构中嵌入 canonical 诚信块（拼字符串引用，不复制文本）；对外常量名与整体含义不变，仅新增跨物种/如实告知细则。
4. **改 `src/orchestrator/registry.py`**：`build_domain_bundle(..., tool_allowlist: Optional[Iterable[str]] = None)`，在资格筛选后、`max_tools` 截断前按白名单过滤；默认 None → CLI 行为完全不变。
5. **改 `script/gradio_app.py`**：
   - 新增 `_ensure_registry()`（幂等）：`register_all_domains()` + `register_builtin_tools()` + 把 `_calculator` 以 `category=CATEGORY_CALCULATE` 注册进注册中心（仅网页进程注册，CLI 进程不出现 calculator）。
   - 新增白名单常量：基础 `{search_text, search_image, calculator}`；联网追加 `{web_search, web_deep_search, read_webpage, lookup_baike}`。显式排除 get_weather / plant_care_guide / search_video。
   - 新增 `_build_entry_bundle(domain_label, allow_web)`：自动→`[]`（general 兜底，不过滤），养鱼→`["fish"]`，养花→`["flower"]`；调 `build_domain_bundle(base_prompt=BASE_SYSTEM_PROMPT, tool_allowlist=...)`。
   - `get_agent(domain_label, allow_web=True)`：工具由 `bundle.tools` 构造 `Tool(spec.name, spec.description, spec.func)`；system prompt = 联网兜底前言（弱证据已给、优先联网、勿重复本地检索、工具名更新为 search_text/search_image）+ `compose_system_prompt(bundle)`；缓存键改 `(domain, allow_web)`；搜索预算正则更新为 `^(search_text|search_image|web_search|web_deep_search)$`。
   - `respond` 中 `with bind_context(RequestContextData(search_domains=bundle.search_domains)):` 包裹 `agent.run(...)`，使"养鱼/养花"选择真正按域过滤工具检索（自动域为空，维持不过滤的原行为）。
   - `_direct_answer(..., web_available: bool = False)`：低置信 caution 改调 `evidence_integrity_rules(web_available)`，删除手写跨物种/虚构文本；`respond` 无联网谨慎作答传 False。
6. **新增 `tests/test_policy_consistency.py`（stdlib unittest）**：见验收测试。

## 四、明确不做（留给后续阶段）

- 不统一控制流、不抽 DeterministicRAGStrategy、不移动确定性检索分流与配图流水线（阶段二/三）。
- 不改 CLI CareAgent 的任何调用方式与默认工具集。
- 不改 main.py legacy 模式自带的 calculator。

## 五、验收测试（tests/test_policy_consistency.py，纯本地、不调 LLM/GPU/网络）

1. **单一来源**：`react_agent._EVIDENCE_INTEGRITY_RULES` 与 `agent_policy.EVIDENCE_INTEGRITY_RULES` 文本同一（相等/同一对象）。
2. **两入口同规则**：分别构造
   - CLI 养鱼最终 prompt：`build_domain_bundle(["fish"], BASE)` + `compose_system_prompt`；
   - 网页养鱼+联网 Agent prompt：新 builder；
   - 网页低置信直答 prompt：`evidence_integrity_rules(False)` 组装结果；

   断言三者都含 canonical 标志短语（"虚构"/"物种"/"未找到"），且诚信块文本来自同一字符串（用同一常量做子串断言，杜绝再手抄）。
3. **领域安全规则已到网页**：网页养鱼 prompt 含"隔离缸"、养花 prompt 含"薄肥勤施"（证明 R3 不再是 CLI 专属）。
4. **工具权限最小化**：
   - 网页养鱼+联网工具集合 == 白名单 7 个（search_text/search_image/calculator/web_search/web_deep_search/read_webpage/lookup_baike）；
   - 网页任何域都**不含** get_weather、plant_care_guide、search_video；
   - CLI fish bundle 不含 calculator（入口隔离），但含其编排层既有工具（回归对照）。
5. **领域映射**：bundle.search_domains 养鱼==["fish"]、养花==["flower"]、自动==[]。

## 六、验证方式

- `python -m py_compile` 全部改动文件。
- `python -m unittest tests.test_policy_consistency -v` 全绿。
- 离线构造冒烟：对三个域分别 build 网页 Agent（只组装不调用 LLM），确认工具数/prompt 无异常；`build_care_agent()` 组装不回归。
- 服务在 8001/8002 运行时，可补一次真实 covered 提问确认网页问答链路无回归（可选）。

## 七、风险与处理

- **注册中心全局可变**：calculator 仅网页进程注册，CLI 进程不 import gradio，天然隔离；白名单保证网页最小权限。
- **行为细微变化**：网页选"养鱼/养花"时联网兜底 Agent 的本地检索将真正按域过滤（此前不过滤）——属修正；"自动"域与此前一致（不过滤）。
- **BASE 文本微调影响 CLI**：仅追加跨物种/如实告知两条，不删任何既有约束；测试对关键旧短语（"标注来源""可信度"）保留断言防回退。
- **测试 import gradio_app**：需把 `script/` 加入 sys.path；仅触发模块顶层定义，不 launch、不连服务。
- **不提交 train.sh**；提交时仅精确 add 本计划涉及文件（提交动作仍待用户确认）。
