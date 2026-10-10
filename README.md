# 多模态 RAG + Agent 智能养护助手

> 领域：观赏鱼养护 + 花草养护
> 详细设计见 [多模态RAG-Agent智能养护助手方案.md](多模态RAG-Agent智能养护助手方案.md)

本仓库当前包含三个可直接使用的入口：

| 入口 | 对应方案章节 | 作用 |
| --- | --- | --- |
| `main.py` | Agent 编排层 | 交互式 ReAct 智能体，自动调用搜索 / 读网页 / 天气 / 百科 / 花草养护等工具 |
| `script/process_books.py` | 3.2.1 | 批量处理养鱼养花书籍（PDF/EPUB），输出结构化分块与图鉴图片 |
| `script/web_search_pipeline.py` | 3.2.4 | 网页在线搜索：多引擎搜索 → 并发全文抓取 → 多层过滤 → 分块打分 → 缓存沉淀 |
| `script/build_vector_store.py` | 4.1 | 向量库灌库：文本（Qwen3-Embedding 远程服务）+ 图片（Chinese-CLIP 本地）写入 Chroma |

---

## 一、整体流程图

```mermaid
flowchart TD
    U[用户输入问题] --> MAIN["main.py（ReAct Agent）"]
    MAIN --> LLM["本地大模型服务<br/>swift deploy · localhost:8000/8001"]
    LLM --> DECIDE{Thought：需要哪类工具}

    DECIDE -->|要链接和摘要| WS[web_search]
    DECIDE -->|要网页全文| WDS[web_deep_search]
    DECIDE -->|读指定链接| RW[read_webpage]
    DECIDE -->|花草养护| PC[plant_care_guide]
    DECIDE -->|天气| GW[get_weather]
    DECIDE -->|名词解释| LB[lookup_baike]

    WDS --> PIPE["script/web_search_pipeline.py"]
    WS --> ENG["搜索引擎：SearXNG / DuckDuckGo / 360 / Bing"]
    PIPE --> ENG
    PIPE --> WC[("data/web_cache<br/>全文/图片 · 缓存7天")]
    PIPE --> SEDI[高质量内容 → 知识库沉淀候选]

    BOOKS[data/fish、data/flower 下的 PDF/EPUB] --> PB["script/process_books.py"]
    PB --> PROC[("data/processed/<书名>/<br/>full.md · chunks.jsonl · images/")]
    PROC -. 后续入向量库，供 RAG 检索 .-> MAIN
    WC -. 沉淀内容审核入库 .-> PROC

    WS --> OBS[Observation 回喂模型]
    WDS --> OBS
    RW --> OBS
    PC --> OBS
    GW --> OBS
    LB --> OBS
    OBS --> LLM
    LLM --> FA[Final Answer：带来源链接的回答]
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

---

## 四、目录结构

```
swift/
├── main.py                          # ReAct 智能体入口（交互对话）
├── 多模态RAG-Agent智能养护助手方案.md  # 完整方案设计
├── src/
│   ├── react_agent.py               # ReAct Agent 框架 + ChatLLM（主备端点自动切换）
│   ├── agent_tools.py               # 工具集：搜索/读网页/深度搜索/天气/百科/花草养护
│   ├── embedding_client.py          # 4.1 Qwen3-Embedding 远程编码器 + Chinese-CLIP 本地图片编码器
│   └── vector_store.py              # 4.1 Chroma collection schema / upsert / 模型指纹
├── script/
│   ├── process_books.py             # 3.2.1 书籍 PDF/EPUB 处理流水线
│   ├── web_search_pipeline.py       # 3.2.4 网页搜索（全文抓取+过滤）流水线
│   ├── build_vector_store.py        # 4.1 向量库灌库
│   └── train.sh
└── data/
    ├── fish/                        # 养鱼原始书籍（PDF/EPUB）
    ├── flower/                      # 养花原始书籍（PDF/EPUB）
    ├── processed/                   # 书籍处理产物（full.md / chunks.jsonl / images/）
    ├── vector_store/                # Chroma 向量库（chroma/ + embedding_fingerprint.json）
    ├── web_cache/                   # 网页搜索缓存（pages/search/pipeline/images/runs）
    └── 文件处理.md                   # 书籍处理报告
```

---

## 五、当前网络环境说明

2026-10-09 实测：本机 SearXNG 尚未部署（8080 端口无服务），DuckDuckGo 直连超时，百度百科/知乎返回 403。网页搜索实际走内置 360 → Bing 源，可正常抓取全文。部署 SearXNG（方案 3.2.4 的 Docker 命令）或配置 Tavily Key 后，流水线会自动优先使用，无需改代码。
