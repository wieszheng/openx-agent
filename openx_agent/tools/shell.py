"""Shell 与文件工具。

注意：这些工具会直接操作本地系统。`ShellTool` 执行任意命令，
存在风险，默认开启超时与输出截断，生产环境应加白名单或人工确认。
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .base import Tool

_MAX_OUTPUT = 8000  # 截断长输出，避免撑爆上下文


def _truncate(text: str) -> str:
    if len(text) > _MAX_OUTPUT:
        return text[:_MAX_OUTPUT] + f"\n...[输出已截断，共 {len(text)} 字符]"
    return text


class ShellTool(Tool):
    name = "shell"
    description = "在本地 shell 执行命令并返回 stdout/stderr。命令有 60 秒超时。"
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要执行的 shell 命令"},
        },
        "required": ["command"],
    }

    def run(self, command: str, **_: Any) -> str:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        parts = [f"exit_code={proc.returncode}"]
        if proc.stdout:
            parts.append(f"stdout:\n{proc.stdout}")
        if proc.stderr:
            parts.append(f"stderr:\n{proc.stderr}")
        return _truncate("\n".join(parts))


class ReadFileTool(Tool):
    name = "read_file"
    description = "读取一个文本文件的内容。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件路径"},
        },
        "required": ["path"],
    }

    def run(self, path: str, **_: Any) -> str:
        p = Path(path).expanduser()
        if not p.is_file():
            return f"错误：文件不存在或不是普通文件: {path}"
        return _truncate(p.read_text(encoding="utf-8", errors="replace"))


class WriteFileTool(Tool):
    name = "write_file"
    description = "把内容写入文件（覆盖写）。会自动创建父目录。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件路径"},
            "content": {"type": "string", "description": "要写入的文本内容"},
        },
        "required": ["path", "content"],
    }

    def run(self, path: str, content: str, **_: Any) -> str:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"已写入 {len(content)} 字符到 {p}"
