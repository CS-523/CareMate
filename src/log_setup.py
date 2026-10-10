# -*- coding: utf-8 -*-
"""项目日志统一配置。

用标准库 ``logging`` 把 Agent 运行中的异常与兜底事件（强制收尾、达到迭代
上限、工具不存在/执行出错、路由回退等）持久化到本地滚动文件，避免这些问题
被“优雅返回”掩盖。

- 文件 handler：``<项目根>/logs/agent.log``，UTF-8，单文件 5MB、保留 3 份，
  默认收集 INFO 及以上（可用环境变量 ``AGENT_LOG_LEVEL`` 覆盖）。
- 控制台 handler：只输出 WARNING 及以上；每轮详细轨迹仍由各模块的
  ``verbose`` print 负责，避免双重刷屏。

只配置项目自身的 ``src`` logger 层级，不接管 root logger，openai/httpx 等
第三方库日志不会混入。``configure_logging`` 幂等，可在多个入口重复调用。
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LOG_DIR = _PROJECT_ROOT / "logs"
_LOG_FILE_NAME = "agent.log"
_FILE_HANDLER_NAME = "care-agent-file"
_CONSOLE_HANDLER_NAME = "care-agent-console"

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

# 标记位，避免对同一 logger 重复挂 handler
_configured = False


def configure_logging(
    log_dir: Optional[Union[str, Path]] = None,
    level: Optional[Union[str, int]] = None,
) -> logging.Logger:
    """初始化项目日志（幂等）。

    Parameters
    ----------
    log_dir:
        日志目录，默认为项目根下的 ``logs/``。
    level:
        文件 handler 级别；默认读环境变量 ``AGENT_LOG_LEVEL``，再缺省 INFO。
    """
    global _configured

    project_logger = logging.getLogger("src")
    if _configured:
        return project_logger

    if level is None:
        level = os.getenv("AGENT_LOG_LEVEL", "INFO")
    if isinstance(level, str):
        level = level.upper()
    file_level = logging.getLevelName(level) if isinstance(level, str) else level
    if not isinstance(file_level, int):  # getLevelName 对非法字符串会返回字符串
        file_level = logging.INFO

    project_logger.setLevel(min(file_level, logging.WARNING))
    project_logger.propagate = False
    formatter = logging.Formatter(_FORMAT)

    # 文件落盘；目录/权限异常时降级为“仅控制台”，不能阻断主程序启动
    target_dir = Path(log_dir) if log_dir else _DEFAULT_LOG_DIR
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target_dir / _LOG_FILE_NAME,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.set_name(_FILE_HANDLER_NAME)
        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)
        project_logger.addHandler(file_handler)
    except OSError as exc:
        logging.getLogger("src.log_setup").warning(
            "日志文件初始化失败（%s: %s），本次仅输出到控制台",
            type(exc).__name__,
            exc,
        )

    console_handler = logging.StreamHandler()
    console_handler.set_name(_CONSOLE_HANDLER_NAME)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    project_logger.addHandler(console_handler)

    _configured = True
    return project_logger
