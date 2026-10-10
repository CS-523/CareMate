# 缺口 4：Agent 编排层（方案第五章）设计计划

> 范围：意图识别 + 领域路由、Plan-Execute + Reflection、工具补齐、多轮记忆、多模态消息、模型角色配置
> 原则：**先设计后实现，本文件只做设计，不含代码落地**；实施须经审批后分阶段进行。

## 一、调研结论：现状与约束

| 组件 | 现状 | 结论 |
| --- | --- | --- |
| [src/react_agent.py](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py) | 自研最小 ReAct：`Tool` dataclass、docstring 即描述、JSON 容错解析、重复调用拦截、`ChatLLM` 主备故障切换 | 直接复用为执行器；仅需小幅扩展（外部注入历史、多模态消息透传） |
| [src/agent_tools.py](file:///remote-home/sunxiaoting/ybkong/swift/src/agent_tools.py) | web_search / read_webpage / web_deep_search / lookup_baike / get_weather / plant_care_guide，标准库优先、重依赖延迟导入、依赖缺失时友好降级 | 沿用此风格新增工具 |
| [src/rag_retriever.py](file:///remote-home/sunxiaoting/ybkong/swift/src/rag_retriever.py) | `RAGRetriever` 已支持 `domain` 过滤（`{"domain": "fish/flower"}`）、`rag_search_text/rag_search_image` 即方案 5.2 的 `search_text/search_image` 雏形；`hybrid_search_text` 已为 4.2 预留 | 编排层只做"按域绑定"，4.2 混合检索/Rerank 上线时工具内部升级、编排层无感 |
| [main.py](file:///remote-home/sunxiaoting/ybkong/swift/main.py) | CLI 直连 ReActAgent，无会话/路由 | 改为调用统一门面 |
| 向量库 / Gradio / 视频流水线 | embeddings、vector_store、gradio_app 当前工作区尚未落盘；视频未做 | search_video 先做降级桩；图片诊断可先用现有 Qwen3-VL-2B/4B 端点 |

**非功能约束**（来自既有约定与用户偏好）：

1. 不新引重型框架依赖（LangGraph 等），不自行新建 conda 环境；缺库由用户安装。
2. 与现有风格一致：dataclass + 标准库（json/re/contextvars）、重依赖延迟导入、`__main__` + FakeLLM 冒烟。
3. 模型端点不硬编码：现有 2B/4B 主备保留为默认，35B/32B 上线只改配置。
4. 方案声明"不替代专业兽医诊断"——用药类工具只做算术、必须带风险提示。

## 二、可扩展性的核心判断

"养鱼 / 养花"如果写成 `if/elif` 硬路由，新增"草缸造景"时必须改编排器代码。而且**草缸造景不是与鱼/花互斥的第三类**：

- 它横跨"鱼 + 水草 + 设备（CO2/灯光/过滤/底床）"；
- 典型问题"草缸下盐治白点会不会伤水草？"同时需要养鱼和水草两套知识、两个知识库过滤、两组工具。

因此扩展性沿四条轴线设计，**编排器只认接口、不认具体领域**：

1. **领域可插拔**：领域 = 一份声明式配置包 `DomainSpec`（prompt 片段 + 检索 tag + 工具白名单 + 实体槽位 + 安全规则）。新增领域 = 新增一个配置实例，编排器零改动。
2. **多领域可叠加**：一次请求可激活 1 个主域 + 至多 1 个辅域，prompt 片段拼接、工具集并集去重、检索 tag 取并集。
3. **工具可插拔**：统一注册中心，工具自带分类/适用领域/风险等级/是否吃图片等元数据；按当前激活领域自动组装。
4. **编排策略可插拔**：`Strategy` 统一接口，简单问题走 ReAct、复杂/高风险走 Plan-Execute+Reflection；未来加新策略（多智能体辩论、LangGraph 后端）只增实现不改调用方。

## 三、总体架构

```
应用层（main.py CLI / 未来 Gradio / FastAPI）
  │  AgentRequest(text, images=[], session_id)
  ▼
┌────────────────────────── CareAgent（统一门面）──────────────────────────┐
│ 1. Router 意图识别+领域路由（规则兜底 → 小模型结构化分类）                 │
│    → RouteDecision(domains, intent, complexity, risk, entities)          │
│ 2. Memory：ConversationMemory（滑窗+滚动摘要） + UserProfile（实体档案）   │
│ 3. DomainBundle 组装：DomainSpec 并集 → system prompt + 工具集 + 检索域   │
│ 4. Strategy 选择与执行（RequestContext 经 contextvars 注入）              │
│    ├─ ReActStrategy（复用 ReActAgent，simple/chitchat）                   │
│    └─ PlanExecuteReflectStrategy（complex / high 强制）                   │
│         Plan → 逐子问题 ReAct 执行 → Synthesize → Reflect(≤N 轮)          │
│ 5. AgentResult（答案 + 引用 + 安全提示 + 完整轨迹）                       │
└──────────────────────────────────────────────────────────────────────────┘
        │ 工具按域自动组装
        ▼
 通用工具（agent_tools）  RAG 工具（rag_retriever，域绑定）
 领域工具（剂量计算/图片诊断/视频[桩]）
```

### 关于 LangGraph

方案 5.1 写"用 LangGraph 实现"。本期采用**自研轻量实现**：与现有 `react_agent.py` 同风格、零新依赖、不增加 V100 部署负担。但状态对象（`AgentState`/`Trace`）与 `Strategy` 接口按 LangGraph 节点语义设计（state 传入传出、无隐式状态），后续需要断点恢复/图可视化/持久化时，可新增一个 LangGraph 后端实现同一接口直接替换，门面与领域配置不动。

## 四、核心抽象设计

### 4.1 消息与状态（schema.py）

- `Part`：`TextPart(text)` / `ImagePart(url 或 base64 data-uri)`，采用 OpenAI VL 兼容的 `{"type":"text"|"image_url",...}` 结构，`ChatLLM` 透传——**纯文本路径完全不变**。
- `AgentMessage`：role + content（`str` 或 `Part` 列表）。
- `AgentRequest`：`session_id / text / images: list[ImagePart]`。
- `RouteDecision`：`domains: list[str]`（主域在前，至多 2 个）、`intent`（chitchat/qa/diagnose/plan/calculate）、`complexity`（simple/complex）、`risk`（normal/high）、`entities: dict`、`confidence: float`。
- `AgentResult`：`answer / citations / safety_warnings / domains / route / plan / steps[] / reflection_rounds`。结构化轨迹可直接导出 JSON，供方案第七章 LLM-as-Judge 评估与 Phase 4 轨迹微调复用。
- `RequestContext`（`contextvars.ContextVar`）：每请求的当前激活域、用户档案、本轮图片附件。**工具签名对模型保持简洁**（如 `search_text(question)`），domain 与图片由上下文注入；同时保留显式参数可覆盖。

### 4.2 领域声明包（registry.py + domains.py）

```text
DomainSpec:
  id                # "fish" / "flower" / "general" / 未来 "aquascape"
  name, description # description 给路由 LLM 判断用
  keywords          # 规则兜底词典（造景/水草/CO2/白点/绿萝…）
  prompt_section    # 领域 system prompt 片段（方案 5.3 两套 prompt → 可叠加片段）
  search_domains    # 向量库 metadata tag 列表（一个领域可映射多个 tag；未来视频/网页库通用）
  tool_names        # 领域专属工具白名单；None = 通用工具集
  entity_slots      # 关心的槽位：鱼→鱼种/缸尺寸/水温/pH；花→品种/盆径/光照环境
  safety_rules      # 高风险动作→提示模板（用药/翻缸/大量换水/浓肥…）
  parents           # 可选继承（aquascape 可继承 fish 通用规则）
```

多域激活时的组装规则：`prompt = 通用底座 + 主域片段 (+辅域片段)`；工具集 = 通用集 ∪ 各域专属集（去重，设数量上限防 prompt 膨胀）；RAG 过滤 = 各域 `search_domains` 并集。

### 4.3 工具注册中心（registry.py + builtin_tools.py）

- 新增 `ToolSpec` 包装（不破坏现有 `Tool` 与普通函数用法）：`name / func / description(docstring) / category(general|rag|vision|video|calculate) / domains(None=全领域) / risk(normal|sensitive) / accepts_attachments(bool) / availability()`。
- 注册方式：写普通函数 + `@register_tool(...)` 一行装饰；启动时 `register_builtin_tools()` 汇总。**新增工具的位置有唯一归宿：builtin_tools.py**（agent_tools.py 保持纯通用）。
- 工具数量与种类按 `RouteDecision.domains` 自动裁剪；`sensitive` 工具（剂量计算、图片诊断）一旦被调用，最终答案强制过安全校验。
- 不可用工具沿用 `web_deep_search` 的友好降级模式（返回"库未建立/依赖未装"的中文提示），不阻塞 Agent。

### 4.4 意图识别与领域路由（router.py）

两级实现，任一层可用：

1. **规则前置**：汇总各 `DomainSpec.keywords` 做确定性匹配（含"水草/造景/CO2/爆藻"等），零成本、可解释。
2. **LLM 结构化分类**：用小模型（方案六"小模型路由"，当前复用主端点）输出 JSON，复用 `parse_action_input` 同款全角/括号容错；输出 `RouteDecision`。

低置信度/解析失败：回退 `general` 域直答或追问澄清（"您说的是鱼缸里的水草还是盆栽植物？"），不硬猜。每轮携带近几轮历史重新路由以识别话题切换；抽出的实体写入 `UserProfile`。

### 4.5 编排策略（strategies.py + prompts.py）

- `ReActStrategy`：直接驱动现有 `ReActAgent`，注入组装后的 system prompt、工具集、记忆历史。
- `PlanExecuteReflectStrategy`：
  1. **Plan**：LLM 输出结构化子问题清单与各步工具意图；
  2. **Execute**：每个子问题各跑一次现有 ReActAgent（工具循环不重写），收集带引用发现；
  3. **Synthesize**：按方案 5.4 组织答案——来源可信度加权（书籍 > 加精帖 > 高播放视频 > 普通帖，权重取 metadata）、说法矛盾时并列标注来源、结合 `UserProfile` 个性化；
  4. **Reflect**：checker 输出 `{pass, missing[], contradiction, citation_missing, safety_missing}`；不过则带缺口回 Plan 补检索，上限 2 轮。
- 选择规则：`complexity=simple/chitchat` → ReAct；`complex=complex` → Plan-Execute；**`risk=high`（用药/翻缸等）无论复杂度都强制 Reflect**，且答案必须含安全提示（先少量试验/隔离缸/不替代兽医）。

### 4.6 多轮记忆（memory.py）

- `ConversationMemory(session_id)`：消息列表按 token 预算滑窗；超窗旧消息经 LLM 滚动摘要（摘要调用失败退化为纯截断，不报错）。
- `UserProfile`：跨轮保存缸尺寸/鱼种/植物品种/环境等槽位，综合时注入 prompt（方案 5.4 个性化适配）。
- `ReActAgent.run` 增加可选 `history` 入参（外部注入消息），旧签名与 main.py 现有行为兼容；Gradio 未来改为只传 session_id，不再自管历史。

### 4.7 模型角色配置

在门面构造时配置三个角色，全部复用 `ChatLLM` 主备机制，端点走环境变量/构造参数：

| 角色 | 用途 | 当前默认 | 方案目标 |
| --- | --- | --- | --- |
| `agent_main` | ReAct/Plan/Reflect | 现有 Qwen3-VL-2B/4B 主备 | Qwen3.6-35B-A3B@8000 |
| `vision` | diagnose 图片诊断 | 现有 VL 端点 | Qwen3-VL-32B@8001 |
| `small` | 路由/摘要（可空，空则复用 main） | 复用主端点 | 独立小模型 |

## 五、方案 5.2 工具落位

| 方案工具 | 落位方式 | 阶段 |
| --- | --- | --- |
| `search_text` | 包装现有 `rag_search_text`，domain 由 `RequestContext` 注入（模型只传 question）；4.2 上线后内部切混合检索+Rerank | A |
| `search_image` | 包装现有 `rag_search_image`（文→图）；图→图查询随 4.2 跨模态检索补（ImageEmbedder 已规划） | A / C |
| `search_video` | 先注册降级桩（"视频库建设中，可改用 web_deep_search"）；缺口 2 视频流水线完成后接 `video_segments`，编排层不改 | A 桩 / D 实装 |
| `diagnose` | 会话级上下文工具（图片不能经 Action Input 传递：模型只发调用，工具从 `RequestContext.images` 取本轮附件）→ 专用诊断 prompt 调 `vision` 角色 → 症状/可能病因/置信度；随后 Agent 自行用 search_text/search_image 交叉验证。2B/4B 先跑，32B 仅换配置 | C |
| `calculate_dosage` | 纯 Python 确定性算术：长方体/圆柱缸水量 = 几何体积 × 投放系数；**药品浓度必须由模型从书籍检索结果带入并引用，工具只算不编**；结果强制附"隔离缸/先少量试验/异常换水/不替代兽医"提示；注册为 fish 域 sensitive | B |
| 现有 6 个通用工具 | 全部保留为 general 类，`web_deep_search` 继续作为知识库兜底 | A |

## 六、新增"草缸造景"领域的完整步骤（扩展性验证）

1. 在 `domains.py` 新增一个 `AQUASCAPE = DomainSpec(...)`：keywords（草缸/造景/水草/CO2/黑毛藻/底床）、prompt_section（水草生理、光照-CO2-肥力平衡、造景构图）、search_domains `["fish"]`（未来水草书入库打 `aquatic_plant` tag 后追加）、safety_rules（翻缸、除藻剂对鱼虾影响）。
2. 无第二步——路由候选由注册表自动生成，工具集与安全规则自动生效。
3. 跨域问题（"草缸鱼长白点，下盐伤水草吗？"）自动激活 `[fish, aquascape]`：两套 prompt 片段、工具并集、双 tag 检索；若将来出现水草专用工具（CO2/灯光计算器），加函数+注册时声明 `domains=["aquascape"]` 即可。

## 七、文件清单

**新增（一个小包，7 个文件，全部轻量）**：

- `src/orchestrator/__init__.py`：门面 `CareAgent.respond(AgentRequest) -> AgentResult`、`build_care_agent()`（组装模型角色/工具/领域/策略）
- `src/orchestrator/schema.py`：Part/Message/Request/Result/RouteDecision/Trace、RequestContext
- `src/orchestrator/registry.py`：ToolSpec/register_tool/DomainSpec/register_domain/domain_bundle 组装
- `src/orchestrator/domains.py`：general/fish/flower 三个内置 DomainSpec（含 aquascape 注释示例，不实装）
- `src/orchestrator/router.py`：规则 + LLM 两级路由
- `src/orchestrator/memory.py`：ConversationMemory / UserProfile
- `src/orchestrator/strategies.py` + `prompts.py`：两类策略与 plan/synthesize/reflect/底座模板
- `src/orchestrator/builtin_tools.py`：calculate_dosage、diagnose、search_video 桩、RAG 工具的域绑定封装

**改动（小步、向后兼容）**：

- [src/react_agent.py](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py)：① content 支持多模态 list 透传；② `run(query, history=None)` 支持外部注入消息
- [src/rag_retriever.py](file:///remote-home/sunxiaoting/ybkong/swift/src/rag_retriever.py)：增加域绑定工具工厂（或由 builtin_tools 经上下文调用），不改检索逻辑
- [main.py](file:///remote-home/sunxiaoting/ybkong/swift/main.py)：改走 `CareAgent` 门面（多轮 session；可选保留 `--legacy` 直跑）

## 八、分阶段实施（对齐《待办.md》推进顺序）

- **阶段 A（P0，支撑待办第 3 条"Agent 接入 search_text/search_image"）**：schema/registry/domains/router/memory + ReActStrategy + RAG 工具按域绑定 + search_video 降级桩 + CareAgent 门面 + main.py 接入。纯标准库，FakeLLM 可全链路测试。
- **阶段 B**：Plan-Execute + Reflection、risk=high 强制校验、calculate_dosage、AgentResult 轨迹输出。
- **阶段 C**：多模态消息透传、diagnose（先用现有 2B/4B VL 端点）、CLI 支持本地图片路径；图→图随 4.2。
- **阶段 D（按需）**：search_video 实装（等视频流水线）、模型换 35B/32B（仅配置）、小模型独立路由端点、可选 LangGraph backend。

## 九、验证

1. FakeLLM 脚本化冒烟（沿用 react_agent.py 末尾演示风格）：
   - 规则路由：白点病→fish、绿萝黄叶→flower、草缸爆藻→（示例域行为）、跨域问句激活两域；
   - 按域组装：flower 会话不暴露 calculate_dosage；
   - 记忆：超窗触发摘要、UserProfile 记住缸尺寸并在后续轮被引用；
   - Reflection：脚本化首轮判 fail、补检索后 pass，轮数有上限。
2. 真实端点冒烟（现有 swift 服务）：三类问题各一条，检查答案带书名/章节/页码引用；用药类问题必须出现安全提示。
3. 回归：`python main.py` 旧交互、`python -m src.rag_retriever` 冒烟均不受影响。

## 十、风险与处理

| 风险 | 处理 |
| --- | --- |
| 小模型 JSON 输出不稳 | 复用 `parse_action_input` 容错；规则兜底；失败回退 general/simple，不硬路由 |
| 多域误激活致 prompt/工具膨胀 | 主域 1 个、辅域至多 1 个；工具总数设上限；仅当两个域信号都强时叠加 |
| 图片无法经 Action Input 传给工具 | 上下文工具模式：附件放 RequestContext，工具无参读取，编排器负责传入 |
| 用药剂量的责任风险 | 工具只做算术；浓度参数必须带书籍引用；sensitive 强制安全提示与"不替代兽医"边界 |
| 与 4.2 / 视频流水线的衔接 | 依赖倒置：编排层只依赖工具抽象；hybrid、rerank、video_segments 在工具内部升级，接口不变 |
| 自研编排与方案 LangGraph 表述不一致 | Strategy/state 对齐 LangGraph 语义，D 阶段可平滑替换后端，门面不变 |
