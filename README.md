# 多模态 RAG + Agent 智能养护助手

> 领域：观赏鱼养护 + 花草养护
> 详细设计见 [多模态RAG-Agent智能养护助手方案.md](多模态RAG-Agent智能养护助手方案.md)

本仓库当前包含以下可直接使用的入口：

| 入口 | 对应方案章节 | 作用 |
| --- | --- | --- |
| `main.py` | Agent 编排层 | 命令行多轮对话入口（基于 `AgentRuntime` + `ReActStrategy`：意图路由、会话记忆、混合检索、联网兜底与安全提示） |
| `script/gradio_app.py` | 应用层 | Gradio 网页界面（基于 `DeterministicRAGStrategy`：先图后文 VLM 识图诊断、图鉴内嵌、安全提示与来源引用） |
| `script/fastapi_server.py` | 应用层 | 新版 CareMate FastAPI 后端服务（默认托管 `web/dist` 前端 + SSE 流式诊断 + 知识库分页 + B站扫码/视频入库） |
| `script/bili_qr_login.py` | 工具脚本 | B站手机扫码自动登录独立模块（支持 CLI 单独调试） |
| `script/process_books.py` | 3.2.1 | 批量处理养鱼养花书籍（PDF/EPUB），输出结构化分块与图鉴图片 |
| `script/process_videos.py` | 3.2.3 | B 站 CC 字幕 / 离线 FunASR 语音转写 / 本地 SRT 视频分段流水线，写入 `video_segments` |
| `script/run_crawler_ingest.py` | 3.2.2 | 一键运行 Scrapy 爬虫并将 `data/crawled/` 增量去重灌入 `text_chunks` |
| `script/web_search_pipeline.py` | 3.2.4 | 网页在线搜索：多引擎搜索 → 并发全文抓取 → 图片 VLM 描述 → 多层过滤 → 分块打分 → 缓存沉淀 |
| `script/build_vector_store.py` | 4.1 | 向量库灌库：书籍文本/图片、爬虫增量数据、视频分段写入 Chroma |

爬虫工程位于独立的 `crawler/` 目录（Scrapy），使用方式见 3.6 节。

---

## 一、整体流程图

```mermaid
flowchart TD
    U[用户输入问题] --> ENTRY{使用哪个入口}
    ENTRY -->|命令行| MAIN["main.py<br/>AgentRuntime · ReActStrategy"]
    ENTRY -->|网页界面| GR["script/gradio_app.py<br/>DeterministicRAGStrategy · 多轮对话/传图"]

    MAIN --> RT["IntentRouter 领域路由<br/>fish / flower / general"]
    GR --> RT
    GR --> UPIMG[上传病鱼/病花图片]
    UPIMG --> VLM1[① VLM 识图生成描述]

    RT --> LLM["本地大模型服务（主备切换）<br/>8001 4B-Instruct → 8000 2B-Instruct"]
    VLM1 --> HYB["混合检索 hybrid_search_text<br/>查询改写 + 向量 + BM25 + RRF + 精排"]
    LLM --> DECIDE{策略与工具调用}

    DECIDE -->|知识库文本| HYB
    DECIDE -->|知识库图片| RSI[search_image · Chinese-CLIP]
    DECIDE -->|教学视频| RSV[search_video · video_segments]
    DECIDE -->|要网页全文| WDS[web_deep_search]
    DECIDE -->|摘要/网页/天气/百科| GEN[web_search / read_webpage / get_weather / lookup_baike]

    HYB --> VS[("Chroma 向量库<br/>text_chunks · images · video_segments")]
    RSI --> VS
    RSV --> VS

    WDS --> PIPE["script/web_search_pipeline.py<br/>含 VLM 图片描述钩子"]
    PIPE --> WC[("data/web_cache<br/>全文/图片 · 缓存7天")]

    BOOKS[data/fish、data/flower 下的 PDF/EPUB] --> PB["script/process_books.py"] --> BVS["script/build_vector_store.py"] --> VS
    CRAWL["crawler/ + run_crawler_ingest.py"] --> BVS
    VID["B站/SRT + process_videos.py"] --> VS

    HYB --> OBS[动态覆盖度判定 & 上下文截断]
    RSI --> OBS
    RSV --> OBS
    WDS --> OBS
    GEN --> OBS
    OBS --> LLM
    LLM --> FA[Final Answer：带来源引用与安全提示]
```

---

## 二、环境准备

### 2.1 Python 环境

使用服务器上已有的 conda 环境 **swift（Python 3.10）**，依赖均已安装：

```bash
# 方式一：直接用绝对路径调用
/remote-home/LLM/miniconda3/envs/swift/bin/python --version

# 方式二：先激活环境
conda activate swift
python --version
```

> 注意：仓库内的 `.venv`（Python 3.12）未安装本项目依赖，请使用上面的 conda 环境。

### 2.2 依赖安装

```bash
# 运行 main.py / 两个脚本所需（已安装）
pip install openai requests tiktoken pymupdf EbookLib beautifulsoup4 lxml

# 3.2.4 网页搜索流水线所需（已安装）
pip install trafilatura ddgs          # trafilatura 2.3.1 / ddgs 9.16

# Gradio 网页界面（已安装：gradio 5.50）
pip install gradio

# ---- 爬虫工程（crawler/ 目录）与中文 BM25 分词（已安装）----
pip install scrapy jieba              # swift 环境中均已安装

# ---- 离线视频语音转写（无 CC 字幕 B站视频自动兜底，V100 显存约 2~3GB）----
pip install -U funasr modelscope kaldi-native-fbank yt-dlp imageio-ffmpeg

# 下载 FunASR 离线标准三件套到默认 ModelScope 缓存目录（可在网页设置或 MODELSCOPE_CACHE_MODELS 指定）
# 1. 主 ASR 模型（Paraformer 大版，支持时间戳 + 热词）
modelscope download --model iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
# 2. 语音活动检测（切分长音频，防爆显存）
modelscope download --model iic/speech_fsmn_vad_zh-cn-16k-common-pytorch
# 3. 标点恢复（用于切分句子级时间戳）
modelscope download --model iic/punc_ct-transformer_cn-en-common-vocab471067-large

# ---- 可选组件 ----
pip install tavily-python            # Tavily 搜索（需官网免费 Key，质量最高，直接返回正文）
pip install redis                    # 用 Redis 替代默认的文件缓存
pip install playwright               # JS 渲染页面兜底（当前仅预留接口，未自动启用）
```

### 2.3 环境变量（均为可选）

| 变量名 | 作用 | 默认值 |
| --- | --- | --- |
| `OPENAI_BASE_URL` | 大模型 OpenAI 兼容端点 | 内置主备候选：`Qwen3-VL-4B-Instruct@8001`（主）→ `Qwen3-VL-2B-Instruct@8000`（备，自动故障切换） |
| `OPENAI_API_KEY` | 模型服务密钥 | `EMPTY` |
| `SEARXNG_URL` | 自建 SearXNG 地址 | `http://localhost:8080` |
| `DDGS_ALLOW_DIRECT` | 设为 `1` 时即使无代理也尝试直连 DuckDuckGo（国内会超时，一般不用） | 未设置：仅检测到 `http_proxy/https_proxy` 时才启用 ddgs |
| `TAVILY_API_KEY` | Tavily 免费 Key（tavily.com 注册） | 未设置则不使用 Tavily |
| `WEB_CACHE_REDIS_URL` | 如 `redis://localhost:6379/0`，设置后缓存改走 Redis | 未设置则使用文件缓存 |
| `MINERU_API_TOKEN` | MinerU 云端 OCR Key（扫描版 PDF 用） | 未设置时扫描版只标记不处理 |
| `EMBEDDING_BASE_URL` | 检索时文本 Embedding 服务地址 | `http://localhost:8002/v1` |
| `EMBEDDING_MODEL` | 检索时使用的 Embedding 模型名 | `Qwen3-Embedding-0.6B` |
| `VLM_DESCRIBE_MODEL` | Gradio 图片诊断时的视觉模型名 | `Qwen3-VL-4B-Instruct` |
| `VLM_DESCRIBE_BASE_URL` | 图片诊断视觉模型端点 | `http://localhost:8001/v1` |
| `BAIDU_API_KEY` / `BAIDU_SECRET_KEY` | 百度智能云图像识别（动物/植物/组合接口）AK/SK 鉴权，可在[百度智能云控制台](https://console.bce.baidu.com/ai-engine/imagesearch/overview/index)申请并在网页设置中填写 | 未设置时仅使用本地 VLM 识图 |
| `BAIDU_IMAGE_BEARER_TOKEN` | 百度智能云图像识别 BCE v3 Bearer Token（`bce-v3/...`，可选替代 AK/SK） | 未设置 |
| `FUNASR_DEVICE` | 指定离线 FunASR 视频转写推理设备（如 `cuda:4`） | 未设置时自动选择当前显存最空闲 GPU |
| `MODELSCOPE_CACHE_MODELS` | 离线 FunASR 三件套本地模型根目录 | `/remote-home/sunxiaoting/ybkong/cache/modelscope/models` |
| `RETRIEVAL_SYNONYMS_PATH` | 检索侧自定义同义词表 JSON 路径 | `src/retrieval_synonyms.json` |
| `ENABLE_QUERY_REWRITE` | 设为 `1` 时启用轻量 LLM 辅助检索关键词扩展 | `0`（默认仅规则去噪 + 词表扩展） |
| `RERANKER_BASE_URL` | 外部 Rerank 服务端点（如 `/v1/rerank`） | 未设置时走本地 `BGE_RERANKER_MODEL` 或内置多信号精排 |
| `BGE_RERANKER_MODEL` | 本地 HuggingFace/ModelScope 精排模型名或路径 | 未设置时使用内置向量+BM25+词面覆盖精排 |

### 2.4 启动本地对话 / 视觉模型服务（ms-swift 多卡部署）

对话智能体、图片诊断与本地知识库文本检索默认连接本地 `ms-swift` 部署的 OpenAI 兼容端点（多卡独立常驻，对话主备端点支持自动故障切换）。机器为 V100 GPU 时对话/视觉模型需显式指定 `--torch_dtype float16`；使用 `swift` 自带的 `pt` 后端无需额外安装 vLLM。建议先一次性启动以下三个服务：

```bash
# 1) 主服务：4B-Instruct，绑定 1 号卡（工具调用与 VLM 识图默认主端点；首启自动从 ModelScope 下载权重）
CUDA_VISIBLE_DEVICES=1 swift deploy \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --infer_backend pt \
    --torch_dtype float16 \
    --host 0.0.0.0 --port 8001

# 2) 备用服务：2B-Instruct，绑定 0 号卡（4B 端点不可用时自动切换兜底）
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --infer_backend pt \
    --torch_dtype float16 \
    --host 0.0.0.0 --port 8000

# 3) 文本 Embedding 服务：Qwen3-Embedding-0.6B，绑定 9 号卡（知识库文本检索与灌库必选）
CUDA_VISIBLE_DEVICES=9 swift deploy \
    --model Qwen/Qwen3-Embedding-0.6B \
    --task_type embedding --infer_backend pt \
    --host 0.0.0.0 --port 8002
```

> 说明：早期设计文档 [react_agent_plan.md](.trae/documents/react_agent_plan.md) 中曾以 `2B@8000` 为主、`4B@8001` 为备；当前代码（`src/react_agent.py`）已将 **`4B@8001` 设为默认主服务、承担图片诊断与工具调用，`2B@8000` 作为兜底备用**，两者的部署命令与端口不变。

部署注意事项：

- **验证服务与 model id**：启动后分别执行 `curl http://localhost:8001/v1/models`、`curl http://localhost:8000/v1/models`、`curl http://localhost:8002/v1/models` 确认返回正常（`swift deploy` 服务后的 model id 为不带 `Qwen/` 前缀的短名，如 `Qwen3-VL-4B-Instruct`、`Qwen3-Embedding-0.6B`）。
- **推理后端切换**：单人交互场景 `pt` 后端即可；需要高并发时把 `--infer_backend pt` 改为 `vllm`（需另行安装），Agent 代码无需改动。
- **更换更大模型**：若 GPU 为 32G 显存版本，可把 8001 端口服务替换为 `--model Qwen/Qwen3-VL-8B-Instruct`（16G 显存版本装不下，请勿更换），并在 `ChatLLM` / `VLM_DESCRIBE_MODEL` 中同步模型名。
- **知识库检索与图片诊断**：`8001`/`8000` 负责对话与 VLM 识图，`8002` 负责知识库文本检索与灌库（更多灌库参数见 [3.4 节](#34-向量库灌库scriptbuild_vector_storepy方案-41)）。

### 2.5 数据准备与目录放置（克隆仓库后必看）

由于原始书籍、向量库和抓取缓存体积较大（合计 > 1GB），[`.gitignore`](.gitignore) 已忽略整个 `data/` 目录；新环境克隆仓库后，请按下面分工准备并放置文件：

| 类别 | 你需要准备的文件 | 放置目录 | 生成/消费方式 |
|---|---|---|---|
| **养鱼书籍**（必选） | 养鱼相关 PDF / EPUB 电子书 | `data/fish/` | 运行 `script/process_books.py` 自动解析并分块 |
| **养花书籍**（必选） | 养花相关 PDF / EPUB 电子书 | `data/flower/` | 运行 `script/process_books.py` 自动解析并分块 |
| **书籍处理产物**（自动生成） | 无需手动准备 | `data/processed/<书名>/` | `process_books.py` 生成 `full.md`、`chunks.jsonl`、`images/` |
| **爬虫增量数据**（可选） | 无需手动准备（或放入已有清洗 `*.jsonl`） | `data/crawled/<站点>/` | 运行 `script/run_crawler_ingest.py` 爬取并增量灌库 |
| **教学视频字幕**（可选） | 本地 `.srt` 字幕 / `.mp4`（或直接传 B 站 BV 号） | 任意路径（产物落入 `data/processed_videos/<bvid>/`） | 运行 `script/process_videos.py --bvid ... --ingest` |
| **向量数据库**（自动生成） | 无需手动准备（已有成品库可直接整目录拷入） | `data/vector_store/chroma/` | `script/build_vector_store.py` 自动构建并写入模型指纹 |
| **检索同义词表**（随库自带） | 可按需增删病名/药名/俗称（支持热加载） | `src/retrieval_synonyms.json` | 被 `src/rag_retriever.py` 读取（可用 `RETRIEVAL_SYNONYMS_PATH` 覆盖） |
| **联网搜索缓存**（自动生成） | 无需手动准备 | `data/web_cache/` | `web_deep_search` / `web_search_pipeline.py` 运行时自动写入 |

> **最简初始化顺序**：将 PDF/EPUB 放入 `data/fish/` 与 `data/flower/` → 启动 `8002` Embedding 服务 → 执行 `python script/process_books.py` → 执行 `python script/build_vector_store.py` → 启动 `8001`/`8000` 模型并运行 `main.py` 或 `script/gradio_app.py`。
>
> **未建库直接运行 `main.py` 会怎样**：程序不会报错崩溃，但知识库检索工具会返回“向量库目录不存在，请先运行 `script/build_vector_store.py` 完成建库灌库”，随后 Agent 会自动降级为仅靠联网搜索或通用常识回答，无法引用本地书籍资料。

---

## 三、用法

### 3.1 启动对话智能体：`main.py`

前提：本地已用 `swift deploy` 启动模型服务（见 [2.4 节](#24-启动本地对话--视觉模型服务ms-swift-多卡部署)，默认 8001 / 8000 端口；若需检索本地知识库，还需启动 8002 端口 Embedding 服务），或通过 `OPENAI_BASE_URL` 指定其他 OpenAI 兼容服务。

> 注意：`main.py`（以及 `script/gradio_app.py`）仅做**在线对话与检索**，**不会**自动执行 `process_books.py` 或 `build_vector_store.py`。新环境首次使用前需先完成 [2.5 节](#25-数据准备与目录放置克隆仓库后必看) 的建库步骤。

```bash
cd /remote-home/sunxiaoting/ybkong/swift
/remote-home/LLM/miniconda3/envs/swift/bin/python main.py                  # 默认：AgentRuntime 编排（路由 + 记忆 + 混合检索 + 安全提示）
/remote-home/LLM/miniconda3/envs/swift/bin/python main.py --no-llm-router  # 仅关键词规则路由（省一次模型调用）
/remote-home/LLM/miniconda3/envs/swift/bin/python main.py --legacy         # 旧版单轮 ReAct（直连 ReActAgent，不做路由）
```

启动后直接输入问题，回车发送；空回车退出。示例：

```
  - 上海明天天气怎么样？要带伞吗？
  - 绿萝怎么养护？多久浇一次水？
  - 网上最新的金鱼白点病治疗方法是什么？（深度搜索+全文抓取）
  - 一眉道人是什么电影？（百科查询）
  - 帮我算一下 (12+8)*3
```

模型每轮按 `Thought → Action → Action Input → Observation` 推理，信息齐全后输出 `Final Answer`，最多 6 轮，重复调用会被自动拦截。

### 3.2 书籍处理：`script/process_books.py`（方案 3.2.1）

批量处理 `data/fish`、`data/flower` 下的全部 PDF / EPUB，完成**解析 → 图文关联 → 结构化分块**，输出可直接向量化入库的数据。

#### 命令

```bash
# 处理全部书籍（默认跳过已生成 meta.json 的书，支持断点续跑）
/remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py

# 只处理书名含指定关键词的书
/remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py --books 怎样养鱼 绿萝

# 强制重跑（会先清空该书 images/，避免旧图残留）
/remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py --force

# 自定义输入/输出目录
/remote-home/LLM/miniconda3/envs/swift/bin/python script/process_books.py \
    --data-dir data --out-dir data/processed
```

#### 处理流水线

```
原生 PDF  → PyMuPDF 版面块提取（段落 block + 图片 bbox）
扫描版 PDF → 自动检测（采样页文字极少）→ MinerU 云端精准解析 API（vlm, is_ocr=true）
            · 超 200 页自动本地拆书：≤200 页/分片 → 同批提交 → 按顺序合并、页码加偏移
            · 网络抖动指数退避重试（5 次）
EPUB      → ebooklib + BeautifulSoup 按 spine 递归解析，识别 <p class="titleN"> 类标题
        ↓
图文关联：图片下方最近短文本 → 图注；最近正文 → 关联上下文
         （PDF 按 bbox 距离，MinerU 按 content_list 阅读顺序，EPUB 取 alt/figcaption/上文）
清洗：去页码与重复页眉页脚；装饰小图过滤（<2KB / 短边<60px / 长宽比>10）；图片 md5 去重
分块：按章节层级切分保留 chapter_path；语义段落贪心合并；tiktoken 精确计数，每块 ≤ 512 token
      （超长段按句切，单句仍超长按字符硬切）
        ↓
full.md + chunks.jsonl + images/ + meta.json（扫描版另留 mineru_raw/，含 bbox JSON）
```

扫描版走 MinerU 云端需要 Token（在 [mineru.net/apiManage](https://mineru.net/apiManage) 创建），二选一提供：

```bash
export MINERU_API_TOKEN='你的Token'        # 方式一：环境变量
echo '你的Token' > .mineru_token           # 方式二：仓库根目录文件（已加入 .gitignore）
```

未提供 Token 时，扫描版只在报告中标记"待 OCR"，不会产出低质量文本；下次带 Token 重跑即可。

#### 输出说明（`data/processed/<书名>/`）

| 文件 | 说明 |
| --- | --- |
| `full.md` | 结构化 Markdown（标题层级 + 正文 + 图片引用），供人阅读检查 |
| `chunks.jsonl` | 分块结果，每行一块（≤512 token），含章节路径/图片/页码，用于入向量库 |
| `meta.json` | 统计信息（页数、字符数、分块数、图片数、过滤/重复图数、解析后端、是否扫描版） |
| `images/` | 提取的图鉴图片（图注与关联正文随 chunk 保存），后续过 VLM 生成描述 |
| `mineru_raw/partN/` | 仅扫描版：MinerU 原始产物（`full.md` + `*_content_list.json` + 原图），可离线重建不耗 OCR 额度 |

`chunks.jsonl` 每个分块的字段：

```json
{
  "chunk_id": "怎样养鱼_00015",
  "source": "data/fish/怎样养鱼.pdf",
  "domain": "fish",
  "book": "怎样养鱼",
  "chapter_path": ["主要养殖鱼类的生物学", "一、形态特征"],
  "text": "语义段落合并后的正文，token_est ≤ 512",
  "images": [
    {"file": "images/怎样养鱼_m015.jpg",
     "caption": "草鱼(又名: 鲌鱼, 白鲩…)",
     "context": "身体呈圆筒形。体青黑色；背部和各鳍条颜色更深…",
     "page": 15}
  ],
  "pages": [15],
  "char_count": 312,
  "token_est": 298
}
```

#### 已处理数据（2026-10-09）

data 下 7 本书全部处理完成，共 **7568 个分块、3872 张图片**（校验：无超 512 token 块、无图片断链）：

| 书名 | 格式 | 解析方式 | 页数 | 分块 | 图片 |
| --- | --- | --- | --- | --- | --- |
| 家庭养鱼一本通 | PDF（扫描版） | MinerU vlm+OCR | 178 | 444 | 346 |
| 怎样养鱼 | PDF（扫描版） | MinerU vlm+OCR | 161 | 316 | 53 |
| 热带鱼图鉴·世界600种热带鱼 | PDF（扫描版） | MinerU，拆 2 分片 | 225 | 900 | 1088 |
| 鱼类学与海水鱼类养殖 | PDF（扫描版） | MinerU，拆 3 分片 | 541 | 1665 | 408 |
| 图解·家庭养花和阳台种菜 | PDF（扫描版） | MinerU，拆 3 分片 | 451 | 2553 | 1836 |
| 实用养鱼1000问 | EPUB | ebooklib | 7 文档 | 1142 | 6 |
| 怎样才能不杀死你的植物 | EPUB | ebooklib | 175 文档 | 548 | 135 |

> 《实用养鱼1000问》EPUB 内含 826 张完全相同的装饰占位图，已按 md5 自动去重，保留 6 张真实配图。详细统计与后续工作（图片过 VLM、术语纠错、质量分级、20 页人工抽检标准）见自动生成的处理报告 [data/文件处理.md](data/文件处理.md)。

### 3.3 网页搜索流水线：`script/web_search_pipeline.py`（方案 3.2.4）

> 搜索源容错顺序：Tavily（需 Key）→ SearXNG（8080）→ DuckDuckGo（ddgs）→ 内置 360/Bing 兜底。当前网络下前三者默认不可用会自动降级到 builtin；需要外网（DuckDuckGo）时按 [5.1 节](#51-通过-ssh-反向隧道借用本机-clash-访问外网推荐免装代理) 配置 SSH 反向隧道代理，无需改代码。

#### 命令行用法

```bash
# 基本用法：搜索 → 抓取前 5 个页面 → 过滤分块
/remote-home/LLM/miniconda3/envs/swift/bin/python script/web_search_pipeline.py "金鱼白点病治疗"

# 常用参数
/remote-home/LLM/miniconda3/envs/swift/bin/python script/web_search_pipeline.py "水草缸褐藻怎么去除" \
    --max-pages 5              # 最多处理几个页面（3~8，默认 5）
    --max-candidates 8         # 初筛候选 URL 数（默认 8）
    --concurrency 4            # 全文抓取并发数（默认 4）
    --no-images                # 不下载正文图片
    --no-cache                 # 不使用缓存
    --prefer-tavily            # 优先 Tavily（需 TAVILY_API_KEY）
    --json                     # 只向标准输出打印 JSON

# 直接处理指定 URL（不经过搜索；query 用于相关性校验，位置参数）
/remote-home/LLM/miniconda3/envs/swift/bin/python script/web_search_pipeline.py \
    --url http://www.iyanghua.com/ "养花"
```

每次运行的完整结果保存在 `data/web_cache/runs/<时间戳>/`：

| 文件 | 说明 |
| --- | --- |
| `report.json` | 完整结构化报告：搜索词、搜索结果、合格页面、**丢弃页面及原因**、各源错误 |
| `documents.jsonl` | 合格页面（正文、分块、图片、三维打分、来源与发布时间） |
| `result.md` | 整理好的 Markdown 结果 |

正文图片下载到 `data/web_cache/images/`；被不同问题命中 ≥3 次且综合分 >70 的页面会标记为知识库沉淀候选。

#### 网页搜索流程图（3.2.4）

```mermaid
flowchart TD
    Q[用户问题] --> RW[查询改写<br/>同义词/术语扩展，最多3组搜索词]
    RW --> S1{1. SearXNG 自建<br/>SEARXNG_URL}
    S1 -->|成功且结果充足| MERGE
    S1 -->|连接失败/超时/结果少| S2{2. DuckDuckGo<br/>ddgs 免密钥}
    S2 -->|成功且结果充足| MERGE
    S2 -->|超时/被限流| TAV{Tavily<br/>是否有 Key}
    TAV -->|有 Key，返回已清洗正文| MERGE
    TAV -->|无 Key| S3{3. 内置 360 → cn.bing → www.bing}
    S3 -->|成功| MERGE
    S3 -->|全部失败| FAIL[返回失败提示<br/>建议换关键词]

    MERGE[多组结果合并<br/>URL 规范化去重] --> SCREEN[初筛：标题+摘要<br/>过滤强广告，保留 Top 8]
    SCREEN --> FETCH[并发抓取候选页 4 线程<br/>同域名间隔 2.5 秒 · 超时 10 秒 · 重试 1 次]

    FETCH --> CHK{页面类型判断}
    CHK -->|JS/meta 中转页| REDIR[跟随跳转，最多 3 跳] --> EXTRACT
    CHK -->|403/验证码| DROP1[放弃该页，记录原因]
    CHK -->|正常页面| EXTRACT[正文提取<br/>trafilatura → BeautifulSoup 兜底]
    EXTRACT --> MULTI[检测“下一页”链接<br/>多页文章合并，最多 10 页]

    MULTI --> F1["广告过滤：营销段落剔除<br/>广告占比 > 30% 丢整页"]
    F1 --> F2[相关性打分：查询词覆盖度 + 标题命中]
    F2 --> F3[质量打分：信息密度 + 段落完整度]
    F3 --> F4["时效处理：发布 > 5 年标注降权"]
    F4 --> F5[安全过滤：危险用药操作标注警示]
    F5 --> IMG[图片处理：下载正文图 ≤5 张<br/>可挂 VLM 生成描述]
    IMG --> CHUNK[语义分块 ≤ 512 token<br/>每块带来源 URL / 发布时间 / 抓取时间]
    CHUNK --> SCORE["综合分 = 相关性50% + 质量30% + 可信度20%"]
    SCORE --> DEDUP[近似去重：字符 5-gram Jaccard]
    DEDUP --> KEEP{综合分 ≥ 40}
    KEEP -->|否| DROP2[低分丢弃，写入报告]
    KEEP -->|是| CACHE[写入缓存 7 天<br/>文件缓存 / Redis]
    CACHE --> HIT[命中次数统计]
    HIT --> SEDI{"命中 ≥ 3 次<br/>且综合分 > 70"}
    SEDI -->|是| CAND[标记知识库沉淀候选<br/>审核后入正式知识库]
    SEDI -->|否| OUT
    CAND --> OUT[format_for_agent：正文要点 + 来源链接<br/>注入 Agent 上下文生成答案]
```

#### 在代码中调用（供多智能体编排）

```python
from script.web_search_pipeline import run_pipeline, format_for_agent

# 完整流水线，返回结构化结果
result = run_pipeline(
    "七彩神仙鱼水霉病治疗",
    max_pages=5,                 # 最多处理页面数
    # image_describer=vlm_describe,   # 可选：VLM 图片描述钩子，(图片本地路径) -> 描述文本
    # query_rewriter=llm_rewrite,     # 可选：LLM 查询改写钩子，(原问题) -> 搜索词列表
)

# 转成直接回喂模型的 Observation 文本（带来源链接，约 1800 字）
observation = format_for_agent(result)
```

`main.py` 的智能体已经通过 `src/agent_tools.py` 中的 `web_deep_search(query, max_pages)` 工具自动使用该流水线（已注册在 `ALL_TOOLS` 中，并已默认传入基于 `vlm_describe_image` 的 `image_describer` 钩子），无需额外接线。

### 3.4 向量库灌库：`script/build_vector_store.py`（方案 4.1）

多库分离架构，存于 `data/vector_store/chroma/`：

| Collection | 内容 | Embedding | 维度 |
| --- | --- | --- | --- |
| `text_chunks` | 书籍文本块 + 清洗入库的爬虫网页块 | Qwen3-Embedding-0.6B（Swift 部署的远程服务） | 1024 |
| `images` | 书籍图鉴/配图 | Chinese-CLIP-ViT-L/14（`AI-ModelScope/chinese-clip-vit-large-patch14`，进程内推理，ModelScope 自动下载） | 768 |
| `video_segments` | 教学视频分段（字幕/摘要+时间戳+关键帧） | Qwen3-Embedding-0.6B（通过 `script/process_videos.py --ingest` 写入） | 1024 |

**第 1 步：下载并部署文本 Embedding 服务（一次性）**

```bash
# 从 ModelScope 下载 Qwen3-Embedding-0.6B（原生正好 1024 维）
modelscope download --model Qwen/Qwen3-Embedding-0.6B \
    --local_dir /remote-home/sunxiaoting/ybkong/models/Qwen3-Embedding-0.6B

# Swift 部署到 8002 端口（与 8000/8001 对话服务独立）
CUDA_VISIBLE_DEVICES=1 swift deploy \
    --model Qwen/Qwen3-Embedding-0.6B \
    --task_type embedding --infer_backend pt \
    --host 0.0.0.0 --port 8002

# 验证：返回向量长度 1024 即成功
curl http://localhost:8002/v1/embeddings \
    -H "Content-Type: application/json" \
    -d '{"model":"Qwen3-Embedding-0.6B","input":"金鱼白点病怎么治疗"}'
```

**第 2 步：灌库**

```bash
# 文本 + 图片全部灌库（图片模型首次运行自动从 ModelScope 下载，约 1GB）
/remote-home/LLM/miniconda3/envs/swift/bin/python script/build_vector_store.py

# 常用参数
#   --text-only / --images-only     只灌文本或只灌图片
#   --include-crawled / --crawled-only  增量灌入 data/crawled/ 爬虫数据
#   --include-videos / --videos-only    增量灌入 data/processed_videos/ 视频分段
#   --domain fish|flower            只灌某个领域
#   --rebuild                       换 embedding 模型后删库全部重建
#   --embedding-url http://...      指定 embedding 服务地址
#   --concurrency 16                编码并发数（默认 16）
```

灌库幂等，可重复执行；模型/维度/服务地址记录在 `data/vector_store/embedding_fingerprint.json`，与本次配置不一致时脚本会拒绝写入并提示 `--rebuild`。

**当前灌库结果（2026-10-10）**

| Collection | 条数 | 说明 |
| --- | --- | --- |
| `text_chunks` | 6992 | 原始 7568 块，其中 576 个空文本纯图片块自动跳过 |
| `images` | 3872 | chunks 实际引用的唯一图片去重数（磁盘 8521 个文件含未引用/重名文件） |

灌库时原始文本会随向量一起存入 Chroma（documents 字段），检索可直接拿到正文，无需回读 chunks.jsonl；损坏图片计数跳过，不中断流程。

#### 更换文本 Embedding 模型指南（无需重做前面数据处理）

`Qwen3-Embedding-0.6B` 可以随时替换为其他文本 Embedding 模型，**前面耗时的数据预处理（书籍 OCR/分块、网页爬虫、视频字幕/ASR 转写）均无需重做**，只需要重新执行向量化建库并同步检索配置即可：

1. **无需重做的部分（直接复用）**：
   - 书籍解析与分块：`data/processed/*/chunks.jsonl` 及图片（`script/process_books.py` 产物）
   - 爬虫数据：`data/crawled/`
   - 视频分段数据：`data/processed_videos/`（`script/process_videos.py` 产物）
2. **部署新模型并重建向量库（必须加 `--rebuild`）**：
   由于 `data/vector_store/embedding_fingerprint.json` 锁定了模型名与向量维度，混用不同模型的向量会导致检索报错或结果错乱。请先在 `8002` 端口启动新 Embedding 服务，再执行删库重建（带上 `--include-crawled` 和 `--include-videos` 即可一次性把书籍、爬虫、视频和 Chinese-CLIP 图片库全部重灌）：
   ```bash
   /remote-home/LLM/miniconda3/envs/swift/bin/python script/build_vector_store.py \
       --rebuild \
       --include-crawled \
       --include-videos \
       --embedding-url http://localhost:8002/v1 \
       --model <你的新Embedding模型名>
   ```
3. **同步更新检索侧配置**：
   - 修改环境变量 `EMBEDDING_MODEL`（以及必要的 `EMBEDDING_BASE_URL`），或在 `script/fastapi_server.py`（`RUNTIME_SETTINGS`）/ 网页设置面板中同步新模型名。
   - **查询指令检查**：`src/embedding_client.py` 中的 `DEFAULT_QUERY_INSTRUCTION` 是针对 Qwen3-Embedding 的检索前缀；若换用非 Qwen3 系列模型（如 BGE、BCE 等），需按新模型规范修改或置空该指令。

**第 3 步：检索使用**

```python
import sys
sys.path.insert(0, '.')
from src import vector_store as vs
from src.embedding_client import (
    RemoteTextEmbedder, LocalImageEmbedder, DEFAULT_QUERY_INSTRUCTION
)

client = vs.get_client()

# 文本检索：查询侧必须加 Qwen3 官方检索指令（灌库侧不加），
# 不加指令检索质量会明显下降
text_coll = vs.get_collection(client, vs.TEXT_SPEC)
text_emb = RemoteTextEmbedder(concurrency=8)
query_vec = text_emb.encode(
    ["金鱼白点病怎么治疗"], instruction=DEFAULT_QUERY_INSTRUCTION
)[0]
result = vs.query_topk(text_coll, query_vec, topk=3)
for dist, meta, doc in zip(result["distances"][0], result["metadatas"][0],
                           result["documents"][0]):
    print(1 - dist, meta["book"], doc[:80])

# 图片检索：Chinese-CLIP 文本与图片在同一 768 维空间，查询不加额外指令
img_coll = vs.get_collection(client, vs.IMAGE_SPEC)
img_emb = LocalImageEmbedder()
img_query_vec = img_emb.encode_query("鱼身上长白色小点")
img_result = vs.query_topk(img_coll, img_query_vec, topk=3)
for dist, meta in zip(img_result["distances"][0], img_result["metadatas"][0]):
    print(1 - dist, meta["source_book"], meta["caption"] or meta["file"])
```

实测效果：「金鱼白点病怎么治疗」Top-1 cos≈0.86，命中专用药/升温 30~32℃ 治疗；「绿萝叶子发黄怎么办」命中浇水过多/老叶正常脱落；图片查询「鱼身上长白色小点」命中热带鱼图鉴。

**已知注意点**

- Chroma 1.5.x 批量写入时偶发 `InternalError: Error in compaction`（后台异步 compaction 与写入冲突），`upsert_batched` 已内置 6 次指数退避重试，灌库过程中出现后自动恢复，无需手工干预。
- Qwen3-Embedding 的 Swift 服务**每次请求只接受单条文本**，灌库靠 `--concurrency` 多线程提速；该服务单请求延迟约 1.4s，全量灌库约 10 分钟。
- 知识库文本检索已升级为 `RAGRetriever.hybrid_search_text`（查询改写 + 向量检索 + `jieba`/BM25 + RRF 融合 + 精排 + 动态覆盖度判定与上下文截断）；视频检索通过 `script/process_videos.py` 灌入 `video_segments` 后即可由 `search_video` 工具直接召回带 `?t=` 时间戳的片段。

### 3.5 Gradio 网页界面：`script/gradio_app.py`（方案 4.2 / 应用层）

在命令行 Agent 之外提供网页界面，支持多轮对话与图片诊断。

#### 启动

```bash
cd /remote-home/sunxiaoting/ybkong/swift
/remote-home/LLM/miniconda3/envs/swift/bin/python script/gradio_app.py
# 自定义端口 / 公网分享
/remote-home/LLM/miniconda3/envs/swift/bin/python script/gradio_app.py --port 7861
# ... --share
```

浏览器打开 `http://<服务器IP>:7860`（服务器内网直连，如 `http://172.17.0.13:7860`）。需先启动对话模型服务（8000/8001）；使用图片诊断时还需 Embedding 服务（8002，见 3.4）。

> 界面内嵌的书籍图鉴由 Gradio 直接返回 `data/processed/` 下的图片文件，启动时已通过 `allowed_paths` 仅授权该目录（目录外文件请求返回 403）。经下条 SSH 本地转发访问时，图片同样走隧道，无需额外开放端口。

#### 新版 CareMate 工作台（`script/fastapi_server.py` + `web/`）

采用前后端代码隔离架构（`web/` 为独立 React 前端工程，`script/fastapi_server.py` 为 FastAPI API 后端），并默认自动托管 `web/dist` 构建产物，支持单命令一键启动：

```bash
# 1. 仅在修改 web/ 前端源码后需要重新打包
cd web && npm run build && cd ..

# 2. 单端口启动前后端（默认 http://localhost:7861）
uvicorn script.fastapi_server:app --host 0.0.0.0 --port 7861

# 可选：指定离线 FunASR 使用的 GPU（未设置时自动选择显存最空闲的 GPU）
FUNASR_DEVICE=cuda:4 uvicorn script.fastapi_server:app --host 0.0.0.0 --port 7861

# 可选：同时挂载原 /gradio 页面
CAREMATE_MOUNT_GRADIO=1 uvicorn script.fastapi_server:app --host 0.0.0.0 --port 7861
```

> 说明：
> - **多模态识图与公网定种**：上传图片后支持本地 `Chinese-CLIP-ViT-L/14` 直接「以图搜图」匹配书籍图鉴；开启「允许联网」且配置了百度 `API Key / Secret Key`（可在「系统与模型配置 -> 02」填写）时，会调用百度图像识别组合接口 + 百科接口补全结构化资料。
> - **可点击溯源与知识库跳转**：诊断回答的「直接检索出处」与右侧「本次检索溯源」支持点击打开公网链接，或直接点击本地书籍/图鉴出处跳转到知识库对应条目查看原文与原图；知识库支持全量分页与多词检索。
> - **离线视频转写与显存管理**：离线 FunASR 三件套（Paraformer + FSMN-VAD + CT-Punc）与本地 `Chinese-CLIP` 按需加载，FunASR 会自动挑选最空闲 GPU 并在转写结束后 `del asr_model` + `torch.cuda.empty_cache()` 释放显存；模型路径均可在网页端实时修改与校验。
> - **B站扫码登录**：支持在「B站凭据配置」弹窗中使用手机 B站 App 扫码自动提取并填入会话凭据。

#### 远程访问（SSH 端口隧道）

界面跑在服务器上、未对公网开放时，在**自己的电脑**上执行：

```bash
ssh -4 -p 20077 -L 127.0.0.1:7861:localhost:7860 root@10.60.150.94
```

含义：登录服务器（端口 20077），并把本机 `127.0.0.1:7861` 转发到服务器上的 `localhost:7860`（Gradio 默认端口）。保持该终端不要关闭，然后在本机浏览器打开：

```
http://127.0.0.1:7861
```

> 注意端口对应关系：浏览器访问的是**本机 7861**，Gradio 仍监听服务器的 **7860**，两者由 `-L` 映射。若启动时用了 `--port 7861`，则隧道右侧也要改成 `localhost:7861`，本机侧另选一个不冲突的端口即可。
> 临时公网演示也可在启动时加 `--share`，由 Gradio 生成 72 小时有效的 `gradio.live` 链接，无需隧道。

#### 界面操作

| 区域 | 用法 |
| --- | --- |
| 中间对话区 | 展示完整多轮对话；在底部输入框打字，**回车**或点「发送」提交 |
| 输入框右侧「上传图片」 | 可选，上传病鱼/病花照片；只发图不打字时自动按「请帮我诊断这张图片」处理；发送后图片会显示在对话气泡中 |
| 「发送」/「清空对话」按钮 | 提交问题 / 一键清空对话记录与已上传图片 |
| 右侧「领域」单选 | 自动 / 养鱼 / 养花，图片与知识库检索时可按领域过滤，不确定就保持「自动」 |
| 「允许联网搜索」勾选框 | 默认关闭。**无论是否勾选，系统都会先自动检索本地知识库**，并按最高相关度（阈值 0.75）判断是否覆盖：覆盖时直接据书籍作答（不联网，快）；未覆盖且勾选后，Agent 才调用 web_search / web_deep_search / read_webpage / 百科联网兜底，速度更慢 |
| 「状态」框 | 实时显示处理进度：① 正在检索本地知识库 →（有图时）② 视觉模型识别图片 → ③ 知识库未覆盖时 Agent 联网 / 覆盖时直接生成回答 → 完成 |
| 右下「本次直接检索来源」 | 展示本次自动检索命中的书籍资料（《书名》·章节·页码）；Agent 联网得到的引用直接写在回答正文里 |

#### 功能与交互

| 功能 | 说明 |
| --- | --- |
| 多轮对话 | 界面保留完整历史，随提问一并带给 Agent，支持追问 |
| 图片上传诊断 | 上传病鱼/病花图片后：① VLM 描述客观症状（只描述可见现象，不下治疗结论）→ ② 用描述检索 3 张相似图鉴并在回答下方直接展示 → ③ 证据连同问题进入路由；VLM 故障时自动降级为纯文字问答，不会卡死 |
| 回答内嵌书籍图鉴 | 知识库高置信命中、且问题围绕**具体品种**（如「七彩神仙鱼…」「地图鱼…」）时，先由 4B 抽出品种名，再用 Chinese-CLIP 以文搜图，在回答下方内嵌最多 3 张该品种图鉴（带图注、书名、相似度）。纯疾病治疗/水质操作/泛称问题（如「白点病怎么治」「水浑怎么办」）不强行配图，避免配出只沾边的品种图；未覆盖需联网时也不配本地图，防止别的物种误导。CLIP 相似度低于 0.35 的噪声结果自动过滤 |
| 确定性检索路由 | 每次提问系统先自动检索知识库（不依赖模型自觉），按最高 cosine 相关度分档：≥0.75 视为覆盖，直接据证据生成回答，无多余工具调用；<0.75 视为未覆盖，勾选联网则 Agent 上网查询，未勾选则基于弱相关资料谨慎作答并标注局限。模型偶发空回答、反复换词空转分别由「空 Final Answer 回喂重试」与「搜索类工具合计 3 次预算」兜底 |
| 证据诚信约束 | 未覆盖/强制收尾时模型被明确要求：只引用真实出现过的书名或链接、不得虚构文献、不得把一个物种的疗法套到另一物种（如把鱼类升温加盐用于乌龟）；联网也查不到时如实说明「本地知识库和联网均未找到可靠资料」，只给隔离/观察/改善环境等谨慎建议并提示就医 |
| 默认对话模型 | `Qwen3-VL-4B-Instruct`（8001，主，工具调用更稳），`Qwen3-VL-2B-Instruct`（8000）自动兜底；图片描述同样默认走 4B，可用 `VLM_DESCRIBE_MODEL` / `VLM_DESCRIBE_BASE_URL` 覆盖 |
| 来源展示 | 侧边栏列出本次直接检索到的来源（《书名》·章节·页码），回答中的关键论断也标注引用 |

界面背后的检索逻辑封装在 `src/rag_retriever.py`：`RAGRetriever` 读取 Chroma 的 `text_chunks` / `images` / `video_segments` collection，提供 `hybrid_search_text`（查询改写 + 向量检索 + `jieba`/BM25 + RRF 融合 + 精排）、`search_images_by_text` 与 `search_video`；`is_confident_coverage` 与 `pack_evidence_hits` 负责动态覆盖度判定与上下文截断。向量库未就绪时界面仍可启动，工具返回友好提示。

> 说明：命令行 `main.py`（`CLI_ENTRY` + `ReActStrategy`）与网页界面 `script/gradio_app.py`（`GRADIO_ENTRY` + `DeterministicRAGStrategy`）现已统一接入 `src/orchestrator/AgentRuntime` 编排层，共用 `IntentRouter` 领域意图路由、入口工具权限隔离、高风险安全提示与核心回答规范。网页界面在保留“确定性先检索（有图时先 VLM 识图再用描述检索文本）→ 按覆盖度直答/联网/谨慎作答 → 图鉴内嵌”流程的同时，按浏览器 `session_hash` 隔离会话并注入多轮对话上下文。

### 3.6 爬虫工程：`crawler/`（方案 3.2.2）

独立的 Scrapy 工程，覆盖方案规划的五个站点，爬取结果经质量管道处理后输出。

#### 工程结构

```
crawler/
├── scrapy.cfg
└── care_spider/
    ├── settings.py          # 爬虫礼仪：遵守 robots、请求间隔 2.5s、自动节流、低并发
    ├── items.py             # 统一数据结构 CarePostItem
    ├── pipelines.py         # 清洗 → 质量打分 → 去重 → JSONL 导出
    ├── middlewares.py
    └── spiders/
        ├── discuz.py        # Discuz! 通用基类（ZNDS/CTA 共用）
        ├── znds.py          # ZNDS 养鱼论坛
        ├── cta.py           # CTA 南美水族
        ├── tieba.py         # 百度贴吧
        ├── iyanghua.py      # 爱养花
        └── mlcscs.py        # 家庭养花大全
```

#### 可用 Spider 与采集策略

| Spider | 站点 | 采集策略 |
| --- | --- | --- |
| `znds` | yu.znds.com | 9 个版块全量（站点约 2700 主题，不设列表门槛）+ portal 门户精选文章 |
| `cta` | bbs.tropica.cn | P0 水草核心版块，列表级质量筛选：加精/置顶恒收，否则需回复 ≥50 或浏览 ≥1 万 |
| `tieba` | tieba.baidu.com | 默认观赏鱼/热带鱼/金鱼吧，可通过 `-a bars=` 指定贴吧与领域 |
| `iyanghua` | iyanghua.com | CrawlSpider 规则自动发现百科与栽培文章，多候选正文容器容错解析 |
| `mlcscs` | mlcscs.com | 同上，站点小（数百篇）可全量 |

Discuz! 通用基类负责：forum 首页按版块名发现 fid → 版块列表翻页与质量筛选 → 帖子详情解析（楼主正文 + 前 N 楼回复 + 附件原图）；portal 门户按栏目发现并解析精选文章。

#### 运行命令

```bash
cd /remote-home/sunxiaoting/ybkong/swift/crawler

scrapy list                                # 查看全部 spider

# 试水：ZNDS 每版块只翻 2 页
scrapy crawl znds -a max_list_pages=2

# 正式采集
scrapy crawl znds                          # ZNDS 论坛 + 门户
scrapy crawl cta                           # CTA P0 版块 + 质量门槛
scrapy crawl cta -a min_replies=100        # 命令行调整门槛
scrapy crawl tieba -a bars="观赏鱼,金鱼"
scrapy crawl tieba -a bars="兰花,绿萝" -a domain=flower
scrapy crawl mlcscs                        # 站点小可直接全量
```

#### 数据管道与输出

每条记录依次经过：文本清洗（去样板/广告行、字段归一）→ 质量打分（正文充实度、有效回复、加精/置顶、回复/浏览量加权）→ URL 与正文 10-gram 相似度去重 → 导出。正文过短且无有效回复的低质内容直接丢弃。

结果按站点写入 `data/crawled/<站点>/items_<时间戳>.jsonl`，字段包含来源、版块、标题、作者、发布时间、正文、图片、回复楼层、加精/置顶标记、质量分等，可作为知识库增量（清洗分块后灌库）。

---

## 四、目录结构

```
swift/
├── main.py                          # 对话入口（默认走 AgentRuntime 编排，--legacy 走单轮 ReAct）
├── 多模态RAG-Agent智能养护助手方案.md  # 完整方案设计
├── 现存问题.md                       # 核验与修复跟踪清单
├── src/
│   ├── react_agent.py               # ReAct Agent 框架 + ChatLLM（主备端点自动切换）
│   ├── agent_policy.py              # CLI 与 Gradio 共用的核心回答与安全规范
│   ├── agent_tools.py               # 通用工具：搜索/读网页（trafilatura + 图片/视频抽取）/深度搜索/天气/百科（含结构化卡片与配图）
│   ├── embedding_client.py          # 4.1 Qwen3-Embedding 远程编码器 + Chinese-CLIP 本地图片编码器
│   ├── vector_store.py              # 4.1 Chroma collection schema / upsert / 模型指纹
│   ├── rag_retriever.py             # 4.2 混合检索（BM25+向量+RRF+精排）/ 以图搜图 / 视频检索
│   ├── retrieval_synonyms.json      # 检索侧可插拔同义词表（支持热加载）
│   ├── log_setup.py                 # 统一日志配置
│   └── orchestrator/                # Agent 编排层
│       ├── runtime.py               # AgentRuntime 统一入口与入口工具隔离配置
│       ├── router.py                # IntentRouter 领域意图路由（当前消息优先计分）
│       ├── strategies.py            # ReActStrategy（CLI）与 DeterministicRAGStrategy（网页端）
│       ├── rag_evidence.py          # 确定性检索、动态覆盖度判定与图鉴筛选
│       ├── rag_answer.py            # 直答 / 谨慎作答 / 联网 ReAct 构建
│       ├── baidu_vision.py          # 百度智能云动物/植物/组合图像识别 + 百科资料补全
│       ├── vision.py                # VLM 识图与以图搜图/以文搜图查询提取
│       ├── builtin_tools.py         # 域绑定 RAG 工具（search_text / search_image / search_video）
│       └── domains.py / prompts.py / registry.py / memory.py / schema.py
├── tests/                           # 单元测试
│   ├── test_deterministic_strategy.py
│   ├── test_hybrid_and_data_pipeline.py
│   ├── test_policy_consistency.py
│   └── test_runtime.py
├── script/
│   ├── process_books.py             # 3.2.1 书籍 PDF/EPUB 处理流水线
│   ├── process_videos.py            # B 站/本地教学视频字幕分段与入库流水线
│   ├── run_crawler_ingest.py        # 爬虫抓取 + 增量灌库闭环脚本
│   ├── web_search_pipeline.py       # 3.2.4 网页搜索（全文抓取+过滤）流水线
│   ├── build_vector_store.py        # 4.1 向量库灌库（书籍/爬虫/视频）
│   ├── gradio_app.py                # Gradio 网页界面（多轮对话+图片诊断）
│   ├── fastapi_server.py            # 新版 CareMate FastAPI 后端（托管 web/dist + /api/*）
│   ├── bili_qr_login.py             # B站手机扫码自动登录独立模块
│   └── train.sh
├── web/                             # 新版 React + Vite 前端工作台（前后端代码隔离）
├── crawler/                         # 3.2.2 Scrapy 爬虫工程
│   ├── scrapy.cfg
│   └── care_spider/                 # 配置/Item/管道 + 五个站点 Spider
└── data/                            # 本地数据目录（已在 .gitignore 中忽略，不随 Git 提交）
    ├── fish/                        # [手动准备] 养鱼原始书籍（PDF/EPUB）
    ├── flower/                      # [手动准备] 养花原始书籍（PDF/EPUB）
    ├── processed/                   # [脚本生成] 书籍处理产物（full.md / chunks.jsonl / images/）
    ├── processed_videos/            # [脚本生成] 视频分段产物（segments.jsonl / keyframes/）
    ├── vector_store/                # [脚本生成] Chroma 向量库（chroma/ + embedding_fingerprint.json）
    ├── web_cache/                   # [运行生成] 网页搜索缓存（pages/search/pipeline/images/runs）
    ├── crawled/                     # [爬虫生成] 爬虫输出（按站点分目录的 JSONL）
    └── 文件处理.md                   # 书籍处理报告
```

---

## 五、当前网络环境说明

2026-10-09 实测：本机 SearXNG 尚未部署（8080 端口无服务），DuckDuckGo 直连超时（ddgs 请求 startpage/duckduckgo 约 20s 后 TimeoutException），百度百科/知乎返回 403。网页搜索实际降级到内置 360 → Bing 源（日志中标注 `来源 builtin`），可正常抓取全文，但对长尾医疗类查询（如「乌龟白眼病治疗」）召回较差，只返回百科与泛文。

搜索源的容错优先级（见 `script/web_search_pipeline.py` 的 `search_one_query`）：Tavily（需 `TAVILY_API_KEY` 且 prefer_tavily）→ SearXNG（`SEARXNG_URL`，默认 8080）→ DuckDuckGo（ddgs 库）→ builtin（360/Bing 兜底）。前序源失败或无结果时自动降级。**让 DuckDuckGo 可用（或部署 SearXNG、配置 Tavily）后，流水线会自动优先使用，无需改代码。**

实现细节（2026-10-11）：

- 轻量工具 `web_search` 与深度工具 `web_deep_search` 均按上述顺序多源检索；返回结果会标注实际命中源（如 `搜索源：ddgs` / `builtin-360/bing`）。
- 国内直连 DuckDuckGo 被墙，**仅当 shell 中存在代理环境变量（`http_proxy/https_proxy`）或显式设置 `DDGS_ALLOW_DIRECT=1` 时才尝试 ddgs**，避免无代理时每次等待超时；ddgs 单次请求失败自动重试 1 次（超时 15s）。
- 仅由 builtin 兜底得到的搜索列表**不写入缓存**，防止一次偶发降级被缓存 1 天（搜索列表缓存 TTL 为 1 天，正文缓存 7 天）；如需立即清掉历史降级结果：`rm -f data/web_cache/search/*.json`。
- 代理必须在**启动 Gradio 服务的同一 shell** 中配置（环境变量只对子进程生效），并保留 `no_proxy=127.0.0.1,localhost`，否则本地 8000/8001/8002 推理请求会被错误地发往代理。

### 5.1 通过 SSH 反向隧道借用本机 Clash 访问外网（推荐，免装代理）

本机是 Windows + Clash Verge，通过 SSH 连接远程 Linux 服务器（`ssh root@10.60.150.94 -p 20077`）。可以用反向隧道让服务器经 Windows 上的 Clash 出网，**服务器上无需安装 Clash**。

**第一步：确认 Clash Verge 的混合端口**

打开 Windows 上的 Clash Verge，查看设置里的 **Mixed Port（混合端口）**，下面以 `7897` 为例，请替换成你自己的端口。

**第二步：在 Windows PowerShell 建立反向隧道**

另开一个新的 PowerShell 窗口（不是登录服务器后的 shell），执行：

```powershell
ssh -p 20077 -N -R 17890:127.0.0.1:7897 root@10.60.150.94
```

含义：把服务器端的 `127.0.0.1:17890` 经 SSH 隧道（端口 20077）转发到 Windows 的 `127.0.0.1:7897`（Clash 混合端口）。`-N` 表示只建隧道、不执行远程命令。

> 这个 PowerShell 窗口必须**一直保持运行**；关掉窗口隧道即断开。可以用原来的 SSH 命令另开终端登录服务器操作。

**第三步：在服务器上配置代理环境变量**

登录服务器后执行：

```bash
export http_proxy=http://127.0.0.1:17890
export https_proxy=http://127.0.0.1:17890
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
# 关键：本机模型/检索服务必须绕过代理，否则 8000/8001/8002 的请求会被发到 Clash 而失败
export no_proxy="127.0.0.1,localhost,::1"
export NO_PROXY="$no_proxy"
```

**第四步：验证**

```bash
# 外网连通性（返回 200/301 即成功）
curl -I --connect-timeout 10 https://www.google.com
curl -I --connect-timeout 10 https://duckduckgo.com

# 验证 ddgs 搜索源（成功会打印若干标题；不再 TimeoutException）
python - <<'PY'
from ddgs import DDGS
with DDGS() as d:
    for r in d.text("乌龟白眼病怎么治疗", max_results=5):
        print("-", r["title"])
PY
```

**第五步：让程序走代理**

代理只对**配置了上述环境变量的 shell 及其子进程**生效。因此 Gradio 服务 / 灌库 / 模型下载需要在这个 shell 里启动（或先 `export` 再启动）：

```bash
# 在已 export 代理变量的终端里
modelscope download ...              # 需要外网的模型下载同理
```

**重启正在运行的 Gradio 服务使其走代理**（进程不会自动继承启动后才设置的环境变量，必须在带代理变量的 shell 中重新启动）：

```bash
tmux attach -t gradio
# Ctrl+C 停掉旧服务，然后：
export http_proxy=http://127.0.0.1:17890 https_proxy=http://127.0.0.1:17890
export no_proxy="127.0.0.1,localhost,::1"
python script/gradio_app.py
```

重启后联网提问，Agent 的搜索结果会标注 `搜索源：ddgs`（见 tmux 日志或界面轨迹）；标注 `builtin-360/bing` 则说明代理未生效、已降级到内置源。

**如果仍然不通，按序排查**

1. Clash Verge 实际混合端口不是 `7897`：在 Verge 设置里确认后替换命令中的端口；
2. PowerShell 隧道窗口已关闭：重新执行第二步，保持窗口不关；
3. 服务器端未监听 17890：`ss -ltn | grep 17890`，无输出说明隧道未建立；
4. SSH 服务禁止远程端口转发：检查服务器 `/etc/ssh/sshd_config` 中 `AllowTcpForwarding`（需为 `yes`，默认通常允许），修改后 `systemctl restart sshd`；
5. `Connection refused`：隧道没建好或端口不对；`curl` 能通但程序不通：确认程序是在 export 了代理变量的同一终端启动的，并检查 `no_proxy` 是否漏配导致本地服务被代理。

> 取消代理：`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY` 即可（不影响已建立的隧道）。需要长期生效可把第三步的 export 写进 `~/.bashrc`，但**务必同时保留 `no_proxy`**，否则本地 Swift 推理服务会受影响。
