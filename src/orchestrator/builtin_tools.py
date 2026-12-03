# -*- coding: utf-8 -*-
"""编排层内置工具的注册入口。

- 6 个通用工具（``src/agent_tools.py``）原样注册为全领域可用；
- ``search_text`` / ``search_image``（方案 5.2）包装 ``src/rag_retriever.py``，
  领域过滤由请求上下文自动注入，模型只需传查询本身；4.2 混合检索/Rerank 上线时
  只改 rag_retriever 内部，本文件与编排层无感；
- ``search_video`` 阶段 A 为降级桩，等缺口 2 视频流水线与 video_segments 库完成后
  在本文件替换实现即可，工具名与编排层保持不变。

所有重依赖（chromadb 等）保持延迟导入；库未就绪时工具返回中文提示而不是抛异常。
"""

from __future__ import annotations

from typing import List

from .registry import (
    CATEGORY_GENERAL,
    CATEGORY_RAG,
    CATEGORY_VIDEO,
    add_tool,
)
from .schema import get_current_context


def _context_search_domains() -> List[str]:
    ctx = get_current_context()
    return list(ctx.search_domains) if ctx else []


# --------------------------------------------------------------------------- #
# RAG 工具（域绑定封装，对应方案 5.2 的 search_text / search_image）
# --------------------------------------------------------------------------- #


def search_text(question: str = "", domain: str = "", query: str = "") -> str:
    """从本地知识库（养鱼/养花专业书籍）检索与问题最相关的资料片段。

    参数 question 为要检索的问题，例如“金鱼白点病怎么治疗”
    （传 query 作为参数名也可以，二者等价）。
    领域（养鱼/养花）会按当前对话自动限定，一般无需传 domain；
    确需跨域或指定时 domain 可传 "fish" / "flower"。
    返回若干资料片段，每条末尾标注书名/章节/页码，回答时必须引用这些来源；
    知识库没有查到时会明确提示，此时再用 web_deep_search 联网补充。
    """
    from src.rag_retriever import rag_search_text

    question = question or query
    if not isinstance(question, str) or not question.strip():
        return "请给出要检索的具体问题，例如 search_text(question='金鱼白点病怎么治疗')。"
    tags = [domain] if domain else _context_search_domains()
    if not tags:
        return rag_search_text(question)
    # 多领域激活（如养鱼+水草）：逐 tag 检索后拼接，互不污染过滤条件
    blocks = []
    for tag in tags:
        blocks.append(f"【知识库·{tag} 领域】\n" + rag_search_text(question, domain=tag))
    return "\n\n".join(blocks)


def search_image(query: str, domain: str = "") -> str:
    """用文字描述检索知识库中的相关图片（鱼病症状图、品种图鉴、植物病害图）。

    参数 query 为对目标图片的中文描述，如“鱼身上长白色小点”“叶片发黄有黑斑”。
    领域按当前对话自动限定，一般无需传 domain。
    返回匹配图片的图注、关联正文与来源，可与 search_text 的结果交叉验证。
    """
    from src.rag_retriever import rag_search_image

    tags = [domain] if domain else _context_search_domains()
    if not tags:
        return rag_search_image(query)
    blocks = []
    for tag in tags:
        blocks.append(f"【图片库·{tag} 领域】\n" + rag_search_image(query, domain=tag))
    return "\n\n".join(blocks)


def search_video(query: str, domain: str = "") -> str:
    """检索养护教学视频片段（字幕+关键帧+时间戳）。

    参数 query 为要检索的问题；领域按当前对话自动限定。
    返回匹配视频分段的时间戳、标题、直达链接与字幕摘要；
    若视频库尚未入库对应内容，可改用 web_deep_search 联网检索。
    """
    from src.rag_retriever import rag_search_video

    tags = [domain] if domain else _context_search_domains()
    if not tags:
        return rag_search_video(query)
    blocks = []
    for tag in tags:
        blocks.append(f"【视频库·{tag} 领域】\n" + rag_search_video(query, domain=tag))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# 一次性注册
# --------------------------------------------------------------------------- #


def register_builtin_tools() -> None:
    """幂等注册全部内置工具。重复调用安全（后注册覆盖同名）。"""
    # 通用工具：保持 src/agent_tools.py 的纯净，不往原文件加装饰器
    from src.agent_tools import ALL_TOOLS

    for func in ALL_TOOLS:
        add_tool(func, category=CATEGORY_GENERAL)

    add_tool(search_text, category=CATEGORY_RAG)
    add_tool(search_image, category=CATEGORY_RAG)
    add_tool(search_video, category=CATEGORY_VIDEO)
