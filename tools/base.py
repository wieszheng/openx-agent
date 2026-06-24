"""
tools/base.py
─────────────
Android Agent 专用的异步 Tool 体系。

设计原则：
  - AsyncTool：每个工具描述自己的 name / description / parameters schema
    并实现 async run()，保持单一职责
  - ToolRegistry：注册、按名称分发、生成 VLM Prompt 片段
  - 与 openx_agent/ 无关，独立维护
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, TYPE_CHECKING


class AsyncTool(ABC):
    """异步工具抽象基类。"""

    #: 工具名（即 VLM 输出 action.type 的值），在 Registry 内唯一
    name: str = ""
    #: 给 VLM 的操作说明（会出现在 system prompt 里）
    description: str = ""
    #: 参数的 JSON Schema（OpenAI function parameters 格式）
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    @abstractmethod
    async def run(self, **kwargs: Any) -> str:
        """
        执行工具，返回描述执行结果的字符串（会写入 StepRecord.result）。
        抛出异常时由 ToolRegistry 捕获并转为错误字符串。
        """
        raise NotImplementedError

    def to_prompt_line(self) -> str:
        """
        生成给 VLM 看的单行操作示例，用于 system prompt 中的"可用操作"列表。
        子类可以重写以提供更精确的示例 JSON。
        """
        # 构造一个最简示例
        example: dict[str, Any] = {"type": self.name}
        props = self.parameters.get("properties", {})
        for field, schema in props.items():
            if field == "reason":
                example["reason"] = "操作原因"
            elif schema.get("type") == "string":
                example[field] = f"<{field}>"
            elif schema.get("type") == "array":
                example[field] = [0.1, 0.2, 0.1, 0.05]
            elif schema.get("type") == "number":
                example[field] = 0.5
        return f'{self.description}：\n{json.dumps(example, ensure_ascii=False)}'

    def to_openai_schema(self) -> dict[str, Any]:
        """转成 OpenAI function calling schema（备用，当前 VLM 使用文本 prompt）。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """
    工具注册表。

    职责：
      - 维护 name -> AsyncTool 的映射
      - 提供 async call_async(name, args) 分发入口
      - 提供 prompt_section() 生成 VLM system prompt 的"可用操作"段落
    """

    def __init__(self, tools: list[AsyncTool] | None = None) -> None:
        self._tools: dict[str, AsyncTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: AsyncTool) -> "ToolRegistry":
        """注册一个工具，返回 self 以支持链式调用。"""
        if not tool.name:
            raise ValueError(f"Tool 缺少 name: {tool!r}")
        if tool.name in self._tools:
            raise ValueError(f"Tool 名重复: {tool.name!r}")
        self._tools[tool.name] = tool
        return self

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> AsyncTool | None:
        return self._tools.get(name)

    async def call_async(self, name: str, args: dict[str, Any]) -> str:
        """
        按名称异步调用工具。

        Args:
            name: tool.name（即 action["type"]）
            args: 从 action dict 中提取的参数（不含 "type" 键）

        Returns:
            工具返回的结果字符串；出错时返回错误描述（不抛出异常）
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"未知操作: {name!r}，已注册操作: {self.names()}"
        try:
            return await tool.run(**args)
        except Exception as exc:  # noqa: BLE001
            return f"Tool [{name}] 执行出错: {type(exc).__name__}: {exc}"

    def prompt_section(self) -> str:
        """
        生成适合嵌入 system prompt 的"可用操作"段落。
        每个 tool 贡献一条说明 + 示例 JSON。
        """
        lines = ["## 可用操作\n从以下操作中选择一个输出（只输出 JSON）：\n"]
        for tool in self._tools.values():
            lines.append(tool.to_prompt_line())
            lines.append("")
        return "\n".join(lines)

    def schemas(self) -> list[dict[str, Any]]:
        """返回所有工具的 OpenAI function schema 列表（备用）。"""
        return [t.to_openai_schema() for t in self._tools.values()]
