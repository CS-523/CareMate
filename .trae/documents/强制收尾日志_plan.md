# 强制收尾/异常静默路径日志补全 实现计划

## 需求理解

现有代码已实现“连续 2 轮无有效工具调用（解析失败 / 工具不存在 / 重复调用 / 预算用尽）→ 发一次强制 Final Answer 调用 → 仍不收尾则优雅兜底返回”的卡死保护（[react_agent.py](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L561-L619) `_STALL_LIMIT=2`、`_maybe_force_final`）。

问题：这些异常路径目前**只在 `verbose=True` 时 print**，Gradio/正式运行时没有持久化记录，问题被“优雅返回”掩盖、无法暴露。本次改动：用标准库 `logging` 把强制收尾及各类静默兜底事件收集到日志文件，不改变任何返回行为。

## 仓库调研：现有异常静默路径清单

| # | 位置 | 现状 | 拟记录级别 |
|---|------|------|-----------|
| 1 | [react_agent.py L553-556](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L553-L556) 达到最大迭代次数 | 直接返回兜底文本，**trace 都没有条目**，完全静默 | ERROR |
| 2 | [react_agent.py L586-589](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L586-L589) 触发强制 Final Answer 调用 | 仅 verbose print | WARNING |
| 3 | [react_agent.py L593-598](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L593-L598) 强制后模型配合收尾 | 无任何记录 | WARNING |
| 4 | [react_agent.py L600-619](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L600-L619) 强制后仍不收尾，正则剥离/固定话术兜底 | 仅 verbose print | ERROR（含模型原始响应截断） |
| 5 | [react_agent.py L467-486](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L467-L486) 输出解析失败 | 仅 verbose print | INFO |
| 6 | [react_agent.py L378-383](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L378-L383) 工具不存在 | 错误串回喂模型，无日志 | WARNING |
| 7 | [react_agent.py L403-404](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L403-L404) 工具执行抛异常 | 错误串回喂模型，无日志 | WARNING（含异常类型/信息） |
| 8 | [react_agent.py L508-525](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L508-L525) 预算拦截 / 重复调用拦截 | 仅 verbose print | INFO |
| 9 | [react_agent.py L756-767](file:///remote-home/sunxiaoting/ybkong/swift/src/react_agent.py#L756-L767) ChatLLM 候选端点故障切换 | 仅 verbose print | WARNING（不再依赖 verbose） |
| 10 | [router.py L183-190](file:///remote-home/sunxiaoting/ybkong/swift/src/orchestrator/router.py#L183-L190) LLM 路由异常/解析失败安静回退规则 | 完全静默 | WARNING（异常）/ INFO（解析失败） |
| 11 | [memory.py L62-71](file:///remote-home/sunxiaoting/ybkong/swift/src/orchestrator/memory.py#L62-L71) 历史摘要失败静默丢弃 | 完全静默 | WARNING |

约束：
- 项目 agent 侧当前无 logging 体系（仅 crawler 用 scrapy 自带 logger），本次用**标准库 logging，零新依赖**（遵守“不自行装依赖”约束）。
- 两个入口：[main.py](file:///remote-home/sunxiaoting/ybkong/swift/main.py)（CLI）与 [script/gradio_app.py](file:///remote-home/sunxiaoting/ybkong/swift/script/gradio_app.py)（Gradio）。
- 模块 logger 天然单例，Gradio 缓存多个 ReActAgent 不受影响。

## 改动文件与模块

- `src/log_setup.py`（**新建，小模块**）：`configure_logging()` 统一初始化。
- `src/react_agent.py`：加模块 logger，在上述 1-9 各路径补日志；路径 1 顺带补一条 trace 结构化记录。
- `src/orchestrator/router.py`：路由 LLM 异常/解析回退补日志。
- `src/orchestrator/memory.py`：摘要失败补日志。
- `main.py`、`script/gradio_app.py`：启动时调用 `configure_logging()`。
- `.gitignore`：若未忽略则追加 `logs/`。

## 实现步骤

1. **新建 `src/log_setup.py`**
   - `configure_logging(log_dir=None, level=None)`，幂等（同名 handler 已挂则直接返回）。
   - 只配置项目 logger 层级 `"src"`（`logging.getLogger("src")`，`propagate=False`），避免 openai/httpx 等第三方库噪音。
   - Handler：
     - `RotatingFileHandler`：默认 `<项目根>/logs/agent.log`，UTF-8，单文件 5MB、保留 3 份；级别默认 INFO（支持环境变量 `AGENT_LOG_LEVEL` 覆盖）；格式 `时间 | 级别 | logger名 | 消息`。
     - StreamHandler：控制台 WARNING 级别——详细轨迹仍由现有 `verbose` print 负责，日志文件收集全量，避免双重刷屏。
   - 项目根用 `Path(__file__).resolve().parent.parent` 推断，不依赖进程 cwd。

2. **`src/react_agent.py` 加日志**（`logger = logging.getLogger(__name__)`）
   - `run()` 开头 INFO：query（截断 ~100 字）；正常 Final Answer 结束 INFO：迭代轮数。
   - 解析失败：INFO，带 iteration 与 reason。
   - 工具不存在：WARNING，带工具名与 iteration；工具执行异常：WARNING，带工具名、异常类型与信息。
   - 重复/预算拦截：INFO，带 action、参数截断及拦截原因。
   - `_maybe_force_final`：
     - 触发时 WARNING：iteration、stall_count、从 `self.trace` 汇总最近连续停滞原因（parse_error/tool_missing/repeated/budget_blocked）。
     - 强制调用后模型配合给出 Final Answer：WARNING（forced final accepted）。
     - 仍不收尾走兜底：ERROR，记录模型原始响应（截断 ~500 字）与最终兜底文本来源（剥离提取/固定话术）。
   - 最大迭代次数兜底返回处（L553）：ERROR，带 last_response 截断；并补一条 trace：`{"type": "max_iterations", "iteration": ..., "last_response": ...}`，保证结构化轨迹也能暴露。
   - `ChatLLM.__call__` 候选切换：改/加 `logging.getLogger(__name__).warning(...)`，不再受 verbose 限制（保留原 verbose print 也可，二选一，倾向直接替换为 logger）。

3. **`src/orchestrator/router.py`**
   - LLM 调用异常：WARNING，带异常类型/信息，注明“回退规则路由”。
   - LLM 输出无法解析为 dict：INFO，记录 raw 截断。

4. **`src/orchestrator/memory.py`**
   - `_compact` 摘要异常：WARNING，带异常类型/信息。

5. **入口接线**
   - `main.py`：`main()` 开头 `from src.log_setup import configure_logging; configure_logging()`。
   - `script/gradio_app.py`：启动主流程处同样调用一次（幂等）。

6. **`.gitignore`**：确认/追加 `logs/`。

## 依赖与注意事项

- 仅用标准库 `logging/logging.handlers`，无需安装任何依赖。
- 不改变任何对用户的返回内容与控制流，只加观测；trace 仅新增条目类型，`strategies._extract_citations` 读 `observation` 字段，不受影响。
- 日志中只记 query/模型输出/工具参数，可能含用户输入：落本地文件，默认 .gitignore，不对外发送。
- Gradio 下 handler 幂等，多次点击/多 Agent 共用不会重复写。

## 验证

1. `python -m compileall src main.py script/gradio_app.py` 语法检查。
2. 用 `react_agent.py` 末尾的 FakeLLM 模式另写临时内联脚本（不落文件，或 `python - <<'PY'`）模拟：第 1 轮调用不存在工具、第 2 轮同参数重复调用、强制调用时模型仍输出 Action → 断言：
   - 返回兜底文本且流程不挂；
   - `logs/agent.log` 中依次出现 WARNING（工具不存在）、WARNING（触发强制 Final Answer，含停滞原因）、ERROR（拒绝收尾，含原始响应）。
3. 再模拟“正常 2 轮工具后 Final Answer”，确认只有 INFO 级轨迹、无 WARNING/ERROR。
4. 启动一次 `python main.py --legacy`（或现有真机冒烟方式），确认控制台不被 INFO 日志刷屏、文件内日志完整。

## 风险

- **日志过多淹没文件**：单条拦截记 INFO、真正异常才 WARNING/ERROR；5MB×3 滚动，量级可控。
- **与 verbose print 内容重复**：控制台 handler 限 WARNING，详细每轮轨迹仍只走 print；文件侧全量。
- **logs 目录写权限**：`configure_logging` 内对 mkdir/handler 创建失败做兜底（失败则只保留控制台 handler 并 warning 一次），不阻断主程序启动。
