# ReAct Agent 类封装（ms-swift 多卡 + Qwen3-VL Instruct 官方模型）实施计划

## 调研结论

- 全仓与本需求相关的代码只有 `src/react_agent.py`（已有一版 ReAct 初稿，类封装、任意工具、`max_iterations`、`verbose` 已具备，本计划聚焦 LLM 接入侧按实际部署环境收敛）与 `script/`（训练产出，与本方案无关，不改动）。
- 框架为 **ms-swift**：模型通过 `swift deploy` 暴露 OpenAI 兼容 `/v1/chat/completions` 端点，Agent 按通用 OpenAI 协议访问即可。**本机不安装 vLLM，推理后端使用 ms-swift 自带的 `pt`（transformers）**，Agent 侧不感知后端差异。
- 本机已通过 ModelScope 缓存 `Qwen/Qwen3-VL-2B-Instruct`
  （`/remote-home/sunxiaoting/ybkong/cache/modelscope/models/Qwen--Qwen3-VL-2B-Instruct/snapshots/master`）；更大的候选首次部署时由 ms-swift 自动下载。
- **前提约束（用户确认）**：不使用自训 LoRA，只部署官方原版 Instruct 模型；**机器有多张 V100 GPU**（Volta 架构，推理统一使用 FP16），主备候选各自绑定一张卡、双实例常驻，故障切换不需要排队等加载。

## 候选模型：为什么是 2 个同构 Instruct，而不是越多越好

多卡消除了"显存装不下"的约束，但堆叠候选依然不产生线性收益，结论是**主 + 备共 2 个，均为 Qwen3-VL Instruct（非 Thinking）**：

| 候选 | 部署模型（--model） | 服务后 model id（GET /v1/models 实测） | 部署 | 定位 |
|---|---|---|---|---|
| 主 | `Qwen/Qwen3-VL-2B-Instruct` | `Qwen3-VL-2B-Instruct` | GPU 0，端口 8000，FP16 | 体量小、延迟低，承担日常全部请求 |
| 备 | `Qwen/Qwen3-VL-4B-Instruct` | `Qwen3-VL-4B-Instruct` | GPU 1，端口 8001，FP16 | 主服务故障（连接失败/404/5xx/空响应/模型路由错误）时兜底；同档格式、能力略强 |

> 已真机验证（2026-10-06）：两个端点存活；`swift deploy` 的 `--model` 用带 `Qwen/` 前缀的 ModelScope 标识，
> 但服务后请求体里的 model 字段是不带前缀的短名，客户端默认候选已按实测短名配置。
> 另：pt 后端对"模型不在该端点"返回 400（信息含 `not in the model_list`），客户端已将该类 400 识别为可切换，
> 普通参数错误型 400 仍直接抛出。

不继续堆候选的理由：

1. **故障切换只对"真正部署且存活"的模型有意义**：fallback 到未加载的模型只会多一次 404 和一段等待，候选数 ≠ 可用性，实例健康度才是。
2. **拒绝异构（Thinking）候选**：8B-Thinking 等带思考链的模型在输出结构、token 长度、stop 行为上都与 Instruct 不同，ReAct 解析需要为候选分叉，排查成本高于收益。两个候选同为 Instruct，**输出格式完全一致，Agent 侧零分叉**。
3. **ReAct 是多轮调用**：一次 run 通常含 3~5 轮 LLM 请求，候选链越长，每轮都可能付出"等满超时再切换"的尾延迟。2 个候选已覆盖单点故障，第 3 个的边际收益很低。
4. 备用模型默认选 4B 而非更大：它只在主服务故障时接管，4B 在 V100 上余量充足、切换后延迟也低；若备用卡是 32G 显存版本，想追求更强兜底，可把备用整体换成 **`Qwen/Qwen3-VL-8B-Instruct`**（构造参数改一行即可，格式仍一致；16G 版本装不下，不要换）。

后续若实测 2B 能力不足，正确做法是**直接把主模型整体换成 4B/8B-Instruct**，而不是把一堆模型堆进 fallback 链。

## 需求与范围

1. 把 ReAct Agent 封装成 `ReActAgent` 类，构造时支持传入**任意工具列表**（普通函数以函数名 / docstring 作为工具元信息，或显式 `Tool`）。
2. 支持 `max_iterations`（最大 Thought/Action 轮数）与 `verbose`（逐轮打印 Thought / Action / Action Input / Observation）。
3. LLM 客户端内置上表的 **2B / 4B-Instruct 主备两个候选**（各自 base_url），按顺序故障切换；候选列表可由构造参数覆盖。
4. **故障切换策略**：连接失败、404（模型未加载）、5xx（服务端错误）、空响应时切换下一候选并重试同一请求；400 类请求错误直接抛出（重试无意义）；全部失败则抛出最后一次异常。不做多模型投票 / 结果对比（超出范围）。
5. 不做：历史压缩、异步工具、多模态图像输入、内置部署脚本、Thinking 模型适配（仅保留防御性 think 块剥离）。

## 目标接口

```python
@dataclass
class ModelCandidate:
    name: str                          # 请求体中的 model 字段，以 GET /v1/models 返回为准
    base_url: str | None = None        # 缺省回退到 ChatLLM 的全局 base_url / OPENAI_BASE_URL

class ChatLLM:
    """ms-swift (swift deploy, OpenAI 兼容) 聊天客户端，实现 llm(messages) -> str。"""
    def __init__(
        self,
        models: str | list = (
            ModelCandidate("Qwen3-VL-2B-Instruct", base_url="http://localhost:8000/v1"),  # 主：GPU 0（短名为服务后 id）
            ModelCandidate("Qwen3-VL-4B-Instruct", base_url="http://localhost:8001/v1"),  # 备：GPU 1
        ),
        base_url: str | None = None,   # 全局默认：构造参数 > 环境变量 OPENAI_BASE_URL > http://localhost:8000/v1
        api_key: str | None = None,    # 构造参数 > 环境变量 OPENAI_API_KEY > "EMPTY"（本地部署无需鉴权）
        temperature: float = 0.0,
        max_tokens: int = 512,         # 非 Thinking 模型，无需为思考链预留长度
        timeout: float = 60.0,
    ): ...
    def __call__(self, messages: list[dict]) -> str:
        """按候选顺序尝试，返回首个成功候选的文本；self.current_model 记录本次实际命中的模型。"""

class ReActAgent:
    def __init__(self, llm, tools: list[Callable],
                 max_iterations: int = 5, verbose: bool = False): ...
    def run(self, query: str) -> str: ...
```

- 两个候选部署在不同端口、model id 不同，客户端靠各自的 `name + base_url` 区分；实际 `name` 一律以部署后 `GET {base_url}/v1/models` 的返回为准，代码不写死猜测值。
- ReAct 协议：`Thought → Action / Action Input → Observation` 循环，以 `Final Answer` 结束；请求带 `stop=["Observation:"]`，防止模型替系统编造 Observation。
- Instruct 为非思考模型，输出中不应出现思考链。解析器对 `<think>...</think>` 块的剥离仅作**防御性保留**（未来换模型时兜底），`Action:` / `Final Answer:` 取全文最后一个匹配；无思考链时等价于普通匹配，不增加复杂度。
- Qwen3-VL 虽为视觉模型，Agent 只发文本消息，纯文本对话完全兼容。

## ms-swift 多卡部署参考（实施前准备，不属于交付代码）

```bash
# 主服务：2B-Instruct，绑定 0 号卡（不装 vLLM，使用 swift 自带 pt 后端；V100 用 float16）
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --infer_backend pt \
    --torch_dtype float16 \
    --host 0.0.0.0 --port 8000

# 备用服务：4B-Instruct，绑定 1 号卡（首启自动从 ModelScope 下载权重）
CUDA_VISIBLE_DEVICES=1 swift deploy \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --infer_backend pt \
    --torch_dtype float16 \
    --host 0.0.0.0 --port 8001
```

> `pt` 后端无需额外安装（能跑 `swift sft` 即可用），单人 ReAct 串行调用场景吞吐足够；
> 将来需要高并发时，再把两条命令的 `--infer_backend pt` 换成 `vllm`（需另行安装），Agent 代码不变。

- 部署后分别 `curl http://localhost:8000/v1/models`、`curl http://localhost:8001/v1/models` 确认实际 model id，再填 `ModelCandidate.name`。
- 备用想换成 8B（仅限 32G 显存的 V100）：第二条命令改 `--model Qwen/Qwen3-VL-8B-Instruct --port 8001` 即可，Agent 侧只改候选配置。
- 若两张卡通过多机/不同地址提供，把对应 `base_url` 改为实际地址即可，客户端逻辑不变。

## verbose 输出样例

```text
===== Iteration 1/5 =====
Thought: 需要先计算表达式
Action: calculator
Action Input: {"expression": "(3+4)*2"}
Observation: 14
===== Iteration 2/5 =====
Thought: 信息已足够
Final Answer: 结果是 14
（verbose 下发生故障切换时另打印一行：[LLM] 主候选 Qwen3-VL-2B-Instruct@8000 请求失败(404 ...)，切换 Qwen3-VL-4B-Instruct@8001）
```

## 实施步骤

1. **工具列表适配**：普通函数包装为 `Tool`（名称取 `__name__`，描述取 docstring）；构造时校验工具名不重复、`max_iterations >= 1`。
2. **ChatLLM**：基于 OpenAI 兼容协议实现（构造参数与环境变量两级配置）；候选支持各自独立的 `name + base_url`；`__call__` 内按候选顺序请求与故障切换，记录失败原因与 `current_model`；`stop`、`temperature`、`max_tokens` 透传。
3. **ReAct Prompt**：system 消息动态列出 `- 名称: 描述` 与严格的 Thought / Action / Action Input / Observation / Final Answer 格式约定，并给出 JSON 入参示例。
4. **解析器**：防御性剥离 `<think>` 块 → 正则匹配 `Final Answer`（优先）或 `Action` + `Action Input`，字段取最后一个匹配；无法解析时返回 error 并回喂纠错。
5. **工具执行**：Action Input 优先按 JSON 对象解析为关键字参数，JSON 数组为位置参数，纯文本为单个位置参数；未知工具、工具抛异常、解析失败均转成 Observation 文本回喂，循环不中断。
6. **主循环 `run()`**：维护 messages（system/user/assistant）；每轮「LLM → 解析 → 工具 → Observation 回喂」；命中 Final Answer 立即返回；超过 `max_iterations` 返回含最后一次模型输出的超限提示。
7. **verbose**：按样例逐轮打印真实 Thought / Action / Action Input / Observation；Final Answer 轮打印 Thought + Final Answer；候选切换时打印一行含模型名、端点与原因的切换说明；`verbose=False` 零打印。
8. 文件最终保留 `ChatLLM` / `ModelCandidate` + `ReActAgent` / `Tool` 及必要适配函数，`__main__` 保留 FakeLLM 离线演示。

## 依赖与注意事项

- 依赖 OpenAI 兼容客户端（官方 `openai` SDK，延迟导入，未安装不影响 FakeLLM 演示与核心 Agent 逻辑）。
- `stop=["Observation:"]` 对两个候选一致生效；temperature 设 0 提升 ReAct 格式稳定性。
- 兼容 Python 3.8（仓库现存 cpython-38 缓存）：加 `from __future__ import annotations`，不使用 3.10+ 语法。
- 4B / 8B 权重首次启动自动下载，需保证 ModelScope 网络可达；也可提前 `modelscope download` 预置。
- **V100 精度约束**：部署必须显式 `--torch_dtype float16`；Agent 侧不感知精度，无需特殊处理。

## 验证（离线为主，不依赖真实 swift 服务）

1. **Agent 循环（FakeLLM 脚本）**：两轮工具调用后 Final Answer；verbose 开关输出正确；持续 Action 精确触发 `max_iterations` 且 LLM 调用数等于上限；首轮格式错误后回喂恢复；未知工具 / 工具异常不中断；重名工具与 `max_iterations=0` 抛 `ValueError`。
2. **思考链防御**：喂入带 `<think>...</think>` 且思考块内含干扰性 `Action:` 示例的响应，断言解析取到思考块之后的真实字段；普通无 think 输出行为不变。
3. **故障切换（mock client）**：主候选（8000 / 2B）依次返回 404 / 500 → 备用候选（8001 / 4B）返回 200，断言按顺序请求了两个 base_url 与各自 model 名且成功返回、`current_model` 正确；全部失败抛出最后一次异常；400 错误不触发切换。
4. **静态检查**：`GetDiagnostics` 无报错；`python src/react_agent.py` 离线演示通过。
5. **真机联调（部署后可选，不阻塞交付）**：两个 swift deploy 实例就绪后 `curl /v1/models` 核对名称，用真实 ChatLLM 跑一条带工具的简单问题，并手动停掉主服务验证切换日志。

## 风险

- **served model id 与预期不一致**：以 `/v1/models` 返回为准，`ModelCandidate.name` 可配置。
- **备用实例未存活导致伪切换**：部署后把两个端点纳入健康检查；Agent 侧通过 verbose / `current_model` 让切换可观测。
- **Thinking 变体误配**：默认配置不使用；用户自行把候选换成 Thinking 模型时需另行适配思考链解析。
- **模型不遵守 ReAct 格式**：解析失败回喂 + `max_iterations` 兜底，杜绝死循环。
- **2B 能力不足以完成复杂工具链**：通过整体替换主模型（4B/8B-Instruct）解决，不通过堆砌候选解决。
