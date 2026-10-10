# 4.1 向量库设计 — 实现计划

## 一、调研结论：现在可以实现吗？

**可以。** 方案 4.1 的前置条件已经具备：

| 前置条件 | 当前状态 |
| --- | --- |
| 待入库文本块 | ✅ 7 本书已解析完成，共 **7568 个文本块**（`data/processed/*/chunks.jsonl`，单块 ≤512 token，字段含 chunk_id/source/domain/book/chapter_path/text/images/pages） |
| 待入库图片 | ✅ **8521 张**图鉴与正文配图（`data/processed/*/images/`），chunks 中图片条目带 caption/context 关联文本 |
| 算力 | ✅ 3× Tesla V100 32GB，两张空闲、一张仅用 3.9GB（当前 8000/8001 的 Qwen3-VL 服务在跑） |
| 模型来源 | ✅ 统一走 **ModelScope**（ms-swift 默认就是 ModelScope，无需任何环境变量切换） |
| 磁盘 | ✅ 工作盘剩余 75T |
| 向量库 | ❌ 未安装，本计划安装 Chroma（数据规模约 1.6 万向量，属于方案明确的"小规模可用 Chroma"区间） |

本期只做 4.1（建库 + 灌库 + 冒烟验证）；检索编排（混合检索/Rerank）属于 4.2，不在本次范围。

## 二、总体设计（对齐方案"多库分离"）

| 库（Collection） | 内容 | Embedding 模型 | 维度 | 本期是否建 |
| --- | --- | --- | --- | --- |
| `text_chunks` | 书籍文本块（网页沉淀块后续追加） | **Qwen3-Embedding-0.6B**（Swift 部署为独立服务） | 1024 | ✅ 建库灌库 |
| `images` | 书籍图鉴/正文配图 | Chinese-CLIP-ViT-L-16（进程内推理，ModelScope 下载） | 768 | ✅ 建库灌库 |
| `video_segments` | 视频片段元数据 | 同 text_chunks | 1024 | ⏸ 暂无视频数据，代码预留 schema，不创建 |

选型说明（如不认可可在审批时调整）：

1. **文本 Embedding 推荐 Qwen/Qwen3-Embedding-0.6B**：它的**原生维度正好是 1024**，与方案完全一致；32K 上下文、支持指令感知，CMTEB 中文榜 71.02，优于同尺寸 BGE-Reranker 底座；模型仅约 1.2GB，V100 上单条推理几十毫秒。
   - 不推荐这次用 4B/8B：它们原生维度为 2560/4096，而当前 swift 版本（3.12.6）的 `/v1/embeddings` 不支持请求时指定 `dimensions`，会与方案的 1024 维冲突。
2. **图片模型用 Chinese-CLIP-ViT-L-16**：方案 4.2 有中文"图片查询"和中文图注检索，Chinese-CLIP 中文侧效果远好于英文 CLIP，维度同为 768；transformers 4.57 已内置，进程内直接跑，不额外占部署槽位。
   - 备选：`Qwen/Qwen3-VL-Embedding-2B`（多模态统一向量空间，原生 2048 维，30 万+下载）。如果你希望图文共用一个模型，可改用它——但维度要改 2048，且需要单独部署，本期默认不采用。

存储位置：`data/vector_store/chroma/`（持久化目录；.gitignore 第 54 行 `data/` 已整体忽略）。

## 三、Embedding 模型下载与 Swift 部署（由你执行）

### 3.1 下载模型（ModelScope，两种方式任选）

```bash
# 方式一：modelscope CLI 下载到指定目录（推荐，路径可控）
modelscope download --model Qwen/Qwen3-Embedding-0.6B \
    --local_dir /remote-home/sunxiaoting/ybkong/models/Qwen3-Embedding-0.6B

# 方式二：不预下载，swift deploy 时自动从 ModelScope 拉取（默认缓存到 ~/.cache/modelscope）
```

图片模型在灌库时由 transformers 自动从 ModelScope 拉取（`OFA-Sys/chinese-clip-vit-large-patch16`，约 1GB）；想预下载：

```bash
modelscope download --model OFA-Sys/chinese-clip-vit-large-patch16 \
    --local_dir /remote-home/sunxiaoting/ybkong/models/chinese-clip-vit-large-patch16
```

### 3.2 Swift 部署 Embedding 服务

```bash
# 占用一张空闲卡（当前 0 号卡跑着服务，这里选 1 号）
export CUDA_VISIBLE_DEVICES=1
swift deploy \
    --model Qwen/Qwen3-Embedding-0.6B \
    --task_type embedding \
    --infer_backend pt \
    --host 0.0.0.0 \
    --port 8002
```

要点：

- `--task_type embedding` **必须显式指定**，否则 swift 按对话模型处理；
- `--infer_backend pt`：PyTorch 后端，Embedding 模型兼容性最好（vllm 对 pooling 模型的支持随版本而异）；
- 若用 3.1 的本地目录，把 `--model` 换成该目录路径；
- 与现有 8000（Qwen3-VL-2B）、8001（Qwen3-VL-4B）完全独立，端口选 8002。

### 3.3 验证服务

```bash
curl http://localhost:8002/v1/embeddings \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen3-Embedding-0.6B", "input": "金鱼白点病怎么治疗"}'
```

返回 JSON 中 `data[0].embedding` 长度为 **1024** 即成功。注意：swift 该版本 embedding 接口一次只接受**单条文本**，灌库时用多线程并发调用。

## 四、文件与模块

| 文件 | 变更 |
| --- | --- |
| `src/embedding_client.py` | **新增**：两个编码器封装。`RemoteTextEmbedder` 通过 OpenAI SDK 调 8002 的 `/v1/embeddings`（多线程并发、批量队列、失败重试）；`LocalImageEmbedder` 进程内加载 Chinese-CLIP（单例、fp16、批量编码图片，另支持文本编码供图片查询冒烟验证） |
| `src/vector_store.py` | **新增**：Chroma PersistentClient 与三个 collection 的 schema、upsert/计数接口、模型指纹管理 |
| `script/build_vector_store.py` | **新增**：灌库 CLI（读 processed 数据 → 编码 → 幂等 upsert） |
| `README.md` | **修改**：新增"向量库构建（4.1）"小节：模型下载、8002 部署、灌库命令与数据位置 |

## 五、实现步骤（按依赖顺序）

1. **安装向量库依赖**（swift conda 环境，沿用之前关闭沙箱写系统目录的方式）：
   - `pip install chromadb`
   - 确认 `modelscope` 已安装（你下载模型用；swift 环境一般自带，缺则 `pip install modelscope`）
2. **等你完成第三节的模型下载与 8002 服务部署**，我这边先写代码：
3. **实现 `src/embedding_client.py`**：
   - `RemoteTextEmbedder(base_url=http://localhost:8002/v1, model=Qwen3-Embedding-0.6B, concurrency=16)`：内部线程池把 7568 条文本并发发往 embedding 服务（单条/请求），指数退避重试，保持与输入同序返回
   - 查询侧支持传入检索指令（Qwen3 官方推荐指令：`Given a web search query, retrieve relevant passages that answer the query`），仅冒烟检索用；灌库文档不加指令
   - `LocalImageEmbedder`：ChineseCLIPModel/Processor 单例，自动选空闲 GPU，`encode_images(paths, batch_size=32)`、`encode_query(text)`
4. **实现 `src/vector_store.py`**：
   - Chroma PersistentClient（`data/vector_store/chroma`）
   - `text_chunks`：id=`chunk_id`；metadata = source/source_type/domain/book/chapter_path（拍平为字符串）/pages/token_est/char_count/image_refs
   - `images`：id=图片相对路径 sha1；metadata = file/source_book/domain/caption/context（关联正文）/page
   - 写 `embedding_fingerprint.json`：记录两个模型名、维度、服务地址、构建时间；打开库时强制校验，不一致直接报错并提示 `--rebuild`，避免换模型后维度混用
5. **实现 `script/build_vector_store.py`**：
   - 扫描 `data/processed/*/chunks.jsonl`：空文本块跳过并计数（这些块经 images 库承载）→ `RemoteTextEmbedder` 编码 → upsert（幂等，可重复执行）
   - 汇总 chunks 中的图片条目 → 定位 `images/<file>` → `LocalImageEmbedder` 批量编码 → upsert；损坏/缺失图片跳过计数
   - CLI：`--rebuild`（删库重建）、`--text-only` / `--images-only`、`--domain fish|flower`、`--embedding-url`、`--concurrency`
   - 结束打印汇总（成功/跳过/失败计数、耗时）
6. **更新 README**：新增向量库构建小节。

## 六、验证方式

1. 灌库后核对条数：text_chunks ≈ 7568 减去空文本块数；images ≈ 实际可读图片数
2. **文本冒烟检索**："金鱼白点病怎么治疗""绿萝叶子发黄"加查询指令编码后取 Top-3，人工确认召回相关、metadata 完整
3. **图片冒烟检索**：中文查询"鱼身上长白色小点"经 Chinese-CLIP 文本编码检索图片库，确认能召回症状/图鉴相关图片
4. **幂等验证**：再跑一次灌库，条数不变、无重复
5. 全部通过后按你的习惯用 git 提交（不自动提交）

## 七、风险与处理

| 风险 | 处理 |
| --- | --- |
| 8002 服务未部署或地址变化 | 灌库启动前做 `/v1/models` 探活；地址可用 `--embedding-url` 覆盖；探活失败直接给出部署提示退出 |
| 7568 次单条请求耗时 | 16 线程并发（V100 + 0.6B 模型可承受）；实测若慢可在部署侧加 worker 数，或后续切 vllm pooling |
| GPU 被其他任务占用 | 启动前 nvidia-smi 选空闲卡；显存不足自动降 batch_size |
| 部分图片损坏（8521 张） | 单张 try/except，计数不中断 |
| 纯图片块（text 为空）误入文本库 | 显式跳过计数；信息经 images 库 caption/context 承载 |
| 未来更换 embedding 模型导致维度不一致 | 指纹文件强制校验，换模型必须 `--rebuild` |
| Chroma 未来不满足规模/混合检索 | 访问逻辑集中在 vector_store.py，4.2 阶段可平滑替换 Qdrant/Milvus |
| 网页临时缓存被误灌正式库 | 本期只入书籍数据；网页内容按 3.2.4 沉淀流程审核后再追加 |
