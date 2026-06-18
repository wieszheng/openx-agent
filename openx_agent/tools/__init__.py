"""内置工具集合。"""

from __future__ import annotations

from .base import Tool, ToolRegistry
from .basic import CalculatorTool, CurrentTimeTool
from .browser import BrowseTool
from .shell import ReadFileTool, ShellTool, WriteFileTool


def default_tools() -> list[Tool]:
    """返回一套默认内置工具实例。"""
    return [
        CalculatorTool(),
        CurrentTimeTool(),
        ShellTool(),
        ReadFileTool(),
        WriteFileTool(),
        BrowseTool(),
    ]


__all__ = [
    "Tool",
    "ToolRegistry",
    "CalculatorTool",
    "CurrentTimeTool",
    "ShellTool",
    "ReadFileTool",
    "WriteFileTool",
    "BrowseTool",
    "default_tools",
]
