# 阶段二：抽取 DeterministicRAGStrategy — 实施计划

## 一、仓库调研结论

Gradio 的"确定性检索分流"目前全部内联在 [gradio_app.py](file:///remote-home/sunxiaoting/ybkong/swift/script/gradio_app.py)，编排层无法复用。要迁移的纯逻辑（与 UI 无关）共 8 个函数：

| 现位置 | 函数 | 性质 | 去向 |
| --- | --- | --- | --- |
| gradio L155 | `_vlm_describe_image` | VLM 描述（openai/base64，环境变量配置） | `orchestrator/vision.py` |
| gradio L198 | `_collect_display_images` | 图片命中→可展示图鉴（阈值/去重/文件存在） | `orchestrator/rag_evidence.py` |
| gradio L223 | `_search_display_images` | 文搜图+静默降级 | `orchestrator/vision.py` |
| gradio L256 | `_gather_text_evidence` | 文本检索+0.75 覆盖判定（核心） | `orchestrator/rag_evidence.py` |
| gradio L295 | `_gather_image_evidence` | VLM 描述→相似图证据 | `orchestrator/vision.py` |
| gradio L351 | `_build_query`/`_history_text` | 历史+证据→问题串 | 保留 gradio（UI 历史结构），结果以 `history_text` 入参传入策略 |
| gradio L369 | `_direct_answer` | 据证据直答/谨慎作答（已用 agent_policy） | `orchestrator/rag_answer.py` |
| gradio L390 区 | `_pick_image_query` | LLM 抽品种名 | `orchestrator/vision.py` |

控制流（respond L478-534）：①文本检索 → ②(有图)VLM 描述+相似图 → ③按 covered 三分支（直答 / 联网 ReAct / 谨慎直答）→ ④配图。迁到策略 `run()`。

**留在 gradio（纯 UI 表示，不迁移）**：`_assistant_messages`、`_format_citations`、用户消息拆分、`respond` 生成器、`build_ui`、`PROCESSED_ROOT`(launch 授权)、`_calculator`、`get_agent` 缓存外壳。

编排层现状：`Strategy` Protocol（strategies.py L38）run 签名是同步返回 `AgentResult`；`ReActStrategy` 已示范如何用 bundle.tools 构造 ReActAgent。`AgentResult`（schema L133）含 answer/citations/safety_warnings/steps，可承载策略产物；图片展示列表需要一个出口。

## 二、设计

### 新增三个编排层叶子/策略模块（均可被 CLI/网页共用，零 gradio 依赖）

1. **`src/orchestrator/rag_evidence.py`**
   - 常量 `IMAGE_DISPLAY_K=3`、`IMAGE_DISPLAY_MIN_SCORE=0.35`
   - `collect_display_images(hits)`、`gather_text_evidence(question, domain) -> (evidence, citations, covered)`（**逐字迁移，阈值仍引 `rag_retriever.TEXT_STRONG_SCORE=0.75`**）

2. **`src/orchestrator/vision.py`**
   - `vlm_describe_image(path)`、`pick_image_query(question)`、`search_display_images(query, domain)`、`gather_image_evidence(desc, question, domain)`（逐字迁移，ChatLLM/OpenAI/RAGRetriever 依赖不变）

3. **`src/orchestrator/rag_answer.py`**
   - `direct_answer(question, evidence, low_confidence=False, web_available=False)`（逐字迁移 `_direct_answer`）
   - `build_web_react_agent(llm, bundle)`：用 bundle.tools 构造联网 ReActAgent（system = web 前言 + `compose_system_prompt(bundle)`，搜索预算 3）——把 gradio `get_agent` 的**构造逻辑**收口于此，gradio 只保留按 (domain,web) 的缓存外壳。
   - `WEB_FALLBACK_PREAMBLE` 迁到此处（gradio `_WEB_FALLBACK_PREAMBLE` 删除改 import）。

4. **`strategies.py` 新增 `DeterministicRAGStrategy`**
   - 方法：
     ```
     run(*, request, decision, bundle, memory, profile, llm,
         allow_web=False, image_path=None, history_text="",
         on_status=None) -> AgentResult
     ```
   - 内部严格复刻现 respond 步骤①-④与全部降级（VectorStoreUnavailable、VLM 异常 try/except、图片库异常静默）。
   - `on_status: Callable[[str, List[str]], None]`，策略在每个原 yield 点回调 `(状态文案, 当前citations)`；CLI 直接不传（静默），gradio 传入后转成它的 `yield`。状态文案字符串**保持与现状逐字一致**。
   - 配图列表经 `AgentResult` 出口：给 `AgentResult` 增加一个可选字段 `display_images: List[Dict[str,Any]] = field(default_factory=list)`（默认空，ReActStrategy/CLI 不受影响）。
   - steps 记录分支：`{"type":"deterministic_rag","mode":"direct"|"web_react"|"cautious","covered":bool,"image":bool}`，联网时附 `agent.trace`。
   - 联网分支沿用 `bind_context(RequestContextData(...search_domains=bundle.search_domains))`（与现 gradio 一致）。

### gradio_app 改造为薄适配层

- 删除已迁函数定义，改为 `from src.orchestrator import ...` 复用（保留薄包装名以最小化 respond 改动，或直接用新名）。
- `respond()` 保留：入参规整、用户消息拆分与 history 拼接、构造 `AgentRequest`、`_build_entry_bundle`、`on_status→yield` 适配、拿到 `AgentResult` 后 `_assistant_messages(result.answer, result.display_images)` 渲染、citations/status。
- 用 `DeterministicRAGStrategy()` 模块级单例；`get_agent` 内部改调 `build_web_react_agent`（缓存不变）。
- `_history_text(history)` 仍在 gradio，结果作为 `history_text` 传入。

## 三、文件清单

- 新增：`src/orchestrator/rag_evidence.py`、`vision.py`、`rag_answer.py`
- 修改：`src/orchestrator/strategies.py`（新增策略类）、`src/orchestrator/schema.py`（AgentResult 加 display_images）、`script/gradio_app.py`（薄化）
- 测试：扩展 `tests/test_policy_consistency.py` 或新增 `tests/test_deterministic_strategy.py`

## 四、实施步骤（依赖序）

1. schema 给 `AgentResult` 加 `display_images` 可选字段。
2. 建 `rag_evidence.py`，逐字迁移文本证据/图片收集逻辑与常量。
3. 建 `vision.py`，逐字迁移 VLM/品种抽取/图片证据。
4. 建 `rag_answer.py`，迁移直答 + 抽出联网 Agent 构造器与前言。
5. `strategies.py` 加 `DeterministicRAGStrategy`，复刻步骤与降级、on_status 回调。
6. gradio 改为 import 复用、respond 走策略；删除重复定义；get_agent 复用构造器。
7. 编译 + 单测 + 离线/在线行为对照。

## 五、行为一致性验证（验收核心）

**A. 纯函数级（不调 LLM，可确定性断言）**
- `gather_text_evidence`：构造 fake retriever（hits 分数 0.86 / 0.60）断言 covered=True/False、证据 head 文案、citations 顺序与旧函数一致；空命中 / VectorStoreUnavailable 两条降级文案一致。
- `collect_display_images`：阈值 0.35 过滤、不存在文件剔除、路径去重、caption 截断 40 字、最多 3 张。
- 对比方式：测试中用同一组 fake hits 同时驱动"迁移后函数"，并对关键输出字符串/结构快照断言（旧函数已删除，故以"当前已知行为"固化为期望值）。

**B. 策略控制流（mock llm + fake retriever/fake agent，不连服务）**
- covered=True → mode=direct，调用直答、不构造联网 Agent；status 序列含 ①/③选图/④生成。
- covered=False + allow_web=True → mode=web_react，调用 ReActAgent.run 恰好一次，问题串含证据。
- covered=False + allow_web=False → mode=cautious，直答 low_confidence。
- image 路径 + VLM 抛异常 → 不崩溃，证据含"图片识别失败"，仍出文字答案。
- on_status 收到的文案与 citations 与旧 respond 的 yield 顺序逐点一致。

**C. 工具调用记录对照**
- web_react 分支用 fake agent 记录被绑上下文与传入 query；断言 search_domains（fish/flower/自动空）与重构前一致；下发工具名集合仍为白名单 7 个（复用阶段一测试）。

**D. 真实链路冒烟（服务在线时，人工/脚本各跑一次重构前后等价问法）**
- covered 问"七彩神仙鱼发黑…"：直答 + 3 张图鉴；
- 未覆盖+联网：进入 ReAct；未覆盖+不联网：谨慎作答；
- 对比答案结构、citations 栏、状态文案；允许 LLM 文本本身有差异，流程/工具/配图必须一致。

## 六、风险与处理

- **逐字迁移引入行为漂移**：所有迁移函数体不改逻辑，仅改 import 与模块归属；测试用期望值固化关键文案/阈值/顺序。
- **gradio 仍需模块级单例 retriever/agent 缓存**：策略不持有重资源，retriever 继续走 `RAGRetriever.shared()`；联网 Agent 缓存留在 gradio 外壳，策略内构造器为纯函数。
- **AgentResult 加字段影响 CLI**：用 default_factory 可选字段，ReActStrategy 不设该字段，CLI 输出零变化。
- **on_status 漏点导致界面状态文案缺失**：以旧 respond 的 6 个 yield 文案建立检查清单，测试逐一覆盖。
- 不碰 train.sh；不提交/推送除非用户要求。
