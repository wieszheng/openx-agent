"""工具基类与注册表。

每个工具描述自己的名称、用途和 JSON Schema 参数，
并实现一个 `run` 方法。注册表负责把工具转成 OpenAI tools 格式，
并按名称分发调用。
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any


class Tool(ABC):
    """工具抽象基类。"""

    #: 工具名，需在一个 agent 内唯一
    name: str = ""
    #: 给模型看的用途描述
    description: str = ""
    #: 参数的 JSON Schema（OpenAI function parameters 格式）
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    @abstractmethod
    def run(self, **kwargs: Any) -> str:
        """执行工具，返回字符串结果（observation）。"""
        raise NotImplementedError

    def to_openai_schema(self) -> dict[str, Any]:
        """转成 OpenAI Chat Completions tools 的一项。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具集合，负责注册、暴露 schema 以及分发调用。"""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError(f"工具缺少 name: {tool!r}")
        if tool.name in self._tools:
            raise ValueError(f"工具名重复: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, arguments: str | dict[str, Any]) -> str:
        """按名称调用工具。arguments 可以是 JSON 字符串或 dict。"""
        tool = self._tools.get(name)
        if tool is None:
            return f"错误：未知工具 {name!r}，可用工具: {self.names()}"

        if isinstance(arguments, str):
            try:
                kwargs = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return f"错误：参数不是合法 JSON: {exc}"
        else:
            kwargs = arguments

        try:
            return str(tool.run(**kwargs))
        except Exception as exc:  # noqa: BLE001 — 工具异常需回传给模型继续推理
            return f"工具 {name} 执行出错: {type(exc).__name__}: {exc}"
