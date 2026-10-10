# 多模态 RAG + Agent 智能养护助手

> 领域：观赏鱼养护 + 花草养护
> 详细设计见 [多模态RAG-Agent智能养护助手方案.md](多模态RAG-Agent智能养护助手方案.md)

本仓库当前包含以下可直接使用的入口：

| 入口 | 对应方案章节 | 作用 |
| --- | --- | --- |
| `main.py` | Agent 编排层 | 交互式 ReAct 智能体（命令行），自动调用搜索 / 读网页 / 天气 / 百科 / 花草养护等工具 |
| `script/gradio_app.py` | 应用层 | Gradio 网页界面：多轮对话 + 图片上传诊断 + 知识库来源展示 |
| `script/process_books.py` | 3.2.1 | 批量处理养鱼养花书籍（PDF/EPUB），输出结构化分块与图鉴图片 |
| `script/web_search_pipeline.py` | 3.2.4 | 网页在线搜索：多引擎搜索 → 并发全文抓取 → 多层过滤 → 分块打分 → 缓存沉淀 |
| `script/build_vector_store.py` | 4.1 | 向量库灌库：文本（Qwen3-Embedding 远程服务）+ 图片（Chinese-CLIP 本地）写入 Chroma |

爬虫工程位于独立的 `crawler/` 目录（Scrapy），使用方式见 3.6 节。

---

## 一、整体流程图

```mermaid
flowchart TD
    U[用户输入问题] --> ENTRY{使用哪个入口}
    ENTRY -->|命令行| MAIN["main.py（ReAct Agent）"]
    ENTRY -->|网页界面| GR["script/gradio_app.py<br/>多轮对话 · 图片上传"]
    GR --> MAIN
    GR --> UPIMG[上传病鱼/病花图片]

    MAIN --> LLM["本地大模型服务<br/>swift deploy · localhost:8000/8001"]
    LLM --> DECIDE{Thought：需要哪类工具}

    DECIDE -->|知识库文本检索| RST[rag_search_text]
    DECIDE -->|知识库以文搜图| RSI[rag_search_image]
    DECIDE -->|要链接和摘要| WS[web_search]
    DECIDE -->|要网页全文| WDS[web_deep_search]
    DECIDE -->|读指定链接| RW[read_webpage]
    DECIDE -->|花草养护| PC[plant_care_guide]
    DECIDE -->|天气| GW[get_weather]
    DECIDE -->|名词解释| LB[lookup_baike]

    RST --> VS[("Chroma 向量库<br/>data/vector_store/chroma")]
    RSI --> VS
    UPIMG --> VLM1[① VLM 识图生成描述]
    VLM1 --> RST
    VLM1 --> RSI

    WDS --> PIPE["script/web_search_pipeline.py"]
    WS --> ENG["搜索引擎：SearXNG / DuckDuckGo / 360 / Bing"]
    PIPE --> ENG
    PIPE --> WC[("data/web_cache<br/>全文/图片 · 缓存7天")]
    PIPE --> SEDI[高质量内容 → 知识库沉淀候选]

    BOOKS[data/fish、data/flower 下的 PDF/EPUB] --> PB["script/process_books.py"]
    PB --> PROC[("data/processed/<书名>/<br/>full.md · chunks.jsonl · images/")]
    PROC --> BVS["script/build_vector_store.py"] --> VS

    WS --> OBS[Observation 回喂模型]
    WDS --> OBS
    RW --> OBS
    PC --> OBS
    GW --> OBS
    LB --> OBS
    RST --> OBS
    RSI --> OBS
    OBS --> LLM
    LLM --> FA[Final Answer：带来源引用的回答]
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

# ---- 爬虫工程（crawler/ 目录）----
pip install scrapy                    # 未安装，运行爬虫前需安装

# ---- 可选组件 ----
pip install tavily-python            # Tavily 搜索（需官网免费 Key，质量最高，直接返回正文）
pip install redis                    # 用 Redis 替代默认的文件缓存
pip install playwright               # JS 渲染页面兜底（当前仅预留接口，未自动启用）
```

### 2.3 环境变量（均为可选）

| 变量名 | 作用 | 默认值 |
| --- | --- | --- |
| `OPENAI_BASE_URL` | 大模型 OpenAI 兼容端点 | `http://localhost:8000/v1`（自动故障切换到 8001） |
| `OPENAI_API_KEY` | 模型服务密钥 | `EMPTY` |
| `SEARXNG_URL` | 自建 SearXNG 地址 | `http://localhost:8080` |
| `TAVILY_API_KEY` | Tavily 免费 Key（tavily.com 注册） | 未设置则不使用 Tavily |
| `WEB_CACHE_REDIS_URL` | 如 `redis://localhost:6379/0`，设置后缓存改走 Redis | 未设置则使用文件缓存 |
| `MINERU_API_TOKEN` | MinerU 云端 OCR Key（扫描版 PDF 用） | 未设置时扫描版只标记不处理 |
| `EMBEDDING_BASE_URL` | 检索时文本 Embedding 服务地址 | `http://localhost:8002/v1` |
| `EMBEDDING_MODEL` | 检索时使用的 Embedding 模型名 | `Qwen3-Embedding-0.6B` |
| `VLM_DESCRIBE_MODEL` | Gradio 图片诊断时的视觉模型名 | `Qwen3-VL-2B-Instruct` |

---

## 三、用法

### 3.1 启动对话智能体：`main.py`

前提：本地已用 `swift deploy` 启动模型服务（默认 8000 / 8001 端口），或通过 `OPENAI_BASE_URL` 指定其他 OpenAI 兼容服务。

```bash
cd /remote-home/sunxiaoting/ybkong/swift
/remote-home/LLM/miniconda3/envs/swift/bin/python main.py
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

`main.py` 的智能体已经通过 `src/agent_tools.py` 中的 `web_deep_search(query, max_pages)` 工具自动使用该流水线（已注册在 `ALL_TOOLS` 中），无需额外接线。

### 3.4 向量库灌库：`script/build_vector_store.py`（方案 4.1）

多库分离架构，存于 `data/vector_store/chroma/`：

| Collection | 内容 | Embedding | 维度 |
| --- | --- | --- | --- |
| `text_chunks` | 书籍文本块 | Qwen3-Embedding-0.6B（Swift 部署的远程服务） | 1024 |
| `images` | 书籍图鉴/配图 | Chinese-CLIP-ViT-L/14（`AI-ModelScope/chinese-clip-vit-large-patch14`，进程内推理，ModelScope 自动下载） | 768 |
| `video_segments` | 视频片段 | — | 1024 | 预留，暂无数据 |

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
#   --text-only / --images-only   只灌文本或只灌图片
#   --domain fish|flower          只灌某个领域
#   --rebuild                     换 embedding 模型后删库全部重建
#   --embedding-url http://...    指定 embedding 服务地址
#   --concurrency 16              编码并发数（默认 16）
```

灌库幂等，可重复执行；模型/维度/服务地址记录在 `data/vector_store/embedding_fingerprint.json`，与本次配置不一致时脚本会拒绝写入并提示 `--rebuild`。

**当前灌库结果（2026-10-10）**

| Collection | 条数 | 说明 |
| --- | --- | --- |
| `text_chunks` | 6992 | 原始 7568 块，其中 576 个空文本纯图片块自动跳过 |
| `images` | 3872 | chunks 实际引用的唯一图片去重数（磁盘 8521 个文件含未引用/重名文件） |

灌库时原始文本会随向量一起存入 Chroma（documents 字段），检索可直接拿到正文，无需回读 chunks.jsonl；损坏图片计数跳过，不中断流程。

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
- `video_segments` 仅预留 collection 名，暂无视频数据，脚本不会创建。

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
| 「允许联网搜索」勾选框 | 默认关闭（只查 7 本书知识库，快且带来源）；勾选后追加 web_search / web_deep_search / read_webpage / 百科等在线工具，知识库不足时联网兜底，但速度更慢 |
| 「状态」框 | 实时显示处理进度：① 视觉模型正在识别图片 → ② 正在用识别结果检索知识库 → ③ Agent 正在检索推理 → 完成 |
| 右下「本次直接检索来源」 | 图片诊断时展示本次直接命中的书籍资料（《书名》·章节·页码）；Agent 自己调用工具得到的引用直接写在回答正文里 |

#### 功能与交互

| 功能 | 说明 |
| --- | --- |
| 多轮对话 | 界面保留完整历史，随提问一并带给 Agent，支持追问 |
| 图片上传诊断 | 上传病鱼/病花图片后：① VLM 描述客观症状（只描述可见现象，不下治疗结论）→ ② 用描述到向量库检索 4 条相关文本与 3 张相似图鉴 → ③ 证据连同问题交 Agent 出带引用的诊断方案；VLM 故障时自动降级为纯文字问答，不会卡死 |
| 来源展示 | 侧边栏列出本次直接检索到的来源（《书名》·章节·页码），Agent 回答中的关键论断也标注引用 |

界面背后的检索逻辑封装在 `src/rag_retriever.py`：`RAGRetriever` 直接读取 Chroma 的 `text_chunks` / `images` collection，提供 `search_text` 与 `search_images_by_text`；对外暴露两个 Agent 工具 `rag_search_text`、`rag_search_image`。向量库未就绪时界面仍可启动，工具返回友好提示。BM25 混合检索与 Rerank 属于方案 4.2 后续工作，已在 `hybrid_search_text` 预留入口。

> 说明：当前网页界面走的是经典 `ReActAgent + RAG_TOOLS` 路线（工具集与是否联网见 `script/gradio_app.py` 的 `get_agent`）；命令行 `main.py` 使用的是新版 Agent 编排层 `CareAgent`（意图路由 / 领域工具裁剪 / 高风险安全提示 / 会话滚动摘要），这些能力暂未接入网页界面。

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
├── main.py                          # ReAct 智能体入口（交互对话）
├── 多模态RAG-Agent智能养护助手方案.md  # 完整方案设计
├── 待办.md                           # 方案组件缺口清单与建设计划
├── src/
│   ├── react_agent.py               # ReAct Agent 框架 + ChatLLM（主备端点自动切换）
│   ├── agent_tools.py               # 工具集：搜索/读网页/深度搜索/天气/百科/花草养护
│   ├── embedding_client.py          # 4.1 Qwen3-Embedding 远程编码器 + Chinese-CLIP 本地图片编码器
│   ├── vector_store.py              # 4.1 Chroma collection schema / upsert / 模型指纹
│   └── rag_retriever.py             # 4.2 RAG 检索封装（文本检索/以文搜图 + Agent 工具）
├── script/
│   ├── process_books.py             # 3.2.1 书籍 PDF/EPUB 处理流水线
│   ├── web_search_pipeline.py       # 3.2.4 网页搜索（全文抓取+过滤）流水线
│   ├── build_vector_store.py        # 4.1 向量库灌库
│   ├── gradio_app.py                # Gradio 网页界面（多轮对话+图片诊断）
│   └── train.sh
├── crawler/                         # 3.2.2 Scrapy 爬虫工程
│   ├── scrapy.cfg
│   └── care_spider/                 # 配置/Item/管道 + 五个站点 Spider
└── data/
    ├── fish/                        # 养鱼原始书籍（PDF/EPUB）
    ├── flower/                      # 养花原始书籍（PDF/EPUB）
    ├── processed/                   # 书籍处理产物（full.md / chunks.jsonl / images/）
    ├── vector_store/                # Chroma 向量库（chroma/ + embedding_fingerprint.json）
    ├── web_cache/                   # 网页搜索缓存（pages/search/pipeline/images/runs）
    ├── crawled/                     # 爬虫输出（按站点分目录的 JSONL）
    └── 文件处理.md                   # 书籍处理报告
```

---

## 五、当前网络环境说明

2026-10-09 实测：本机 SearXNG 尚未部署（8080 端口无服务），DuckDuckGo 直连超时，百度百科/知乎返回 403。网页搜索实际走内置 360 → Bing 源，可正常抓取全文。部署 SearXNG（方案 3.2.4 的 Docker 命令）或配置 Tavily Key 后，流水线会自动优先使用，无需改代码。
