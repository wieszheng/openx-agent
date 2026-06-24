"""
skills/base.py
──────────────
Skill 抽象基类 + SkillRegistry。

Skill 与 Tool 的区别：
  - Tool：单一原子操作（tap / swipe / input ...）
  - Skill：多步复合操作，内部可以按顺序调用多个 Tool
            例如 scroll_to_text = 循环 swipe + assert
            例如 open_app = home + swipe + tap(icon)

VLM 通过输出 {"type": "skill", "skill_name": "...", ...} 来调用 Skill。
SkillRegistry 负责查找并执行对应 Skill，Skill 内部使用 ToolRegistry 调用原子 Tool。
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from tools.base import ToolRegistry


class Skill(ABC):
    """
    Skill 抽象基类。

    每个 Skill 代表一个有语义、可复用的多步操作序列。
    例如："打开 App"、"滚动查找文本"、"登录表单"。
    """

    #: Skill 标识符，VLM 在 action JSON 中用 skill_name 字段指定
    name: str = ""
    #: 给 VLM 看的用途描述
    description: str = ""
    #: 参数的 JSON Schema
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    @abstractmethod
    async def execute(
        self,
        tool_registry: "ToolRegistry",
        **kwargs: Any,
    ) -> str:
        """
        执行多步操作，返回结果摘要字符串。

        Args:
            tool_registry: 可调用的原子 Tool 集合
            **kwargs:      来自 action JSON 的参数
        """
        raise NotImplementedError

    def to_prompt_line(self) -> str:
        """生成给 VLM 看的调用示例行。"""
        example: dict[str, Any] = {"type": "skill", "skill_name": self.name}
        props = self.parameters.get("properties", {})
        for field, schema in props.items():
            if field == "reason":
                example["reason"] = "操作原因"
            elif schema.get("type") == "string":
                example[field] = f"<{field}>"
            elif schema.get("type") == "integer":
                example[field] = 3
        example["reason"] = example.get("reason", "调用 Skill 的原因")
        return f'{self.description}：\n{json.dumps(example, ensure_ascii=False)}'


class SkillRegistry:
    """
    Skill 注册表。

    用法：
        registry = SkillRegistry()
        registry.register(ScrollToTextSkill())
        result = await registry.call_async("scroll_to_text", {"text": "排行"}, tool_registry)
    """

    def __init__(self, skills: list[Skill] | None = None) -> None:
        self._skills: dict[str, Skill] = {}
        for skill in skills or []:
            self.register(skill)

    def register(self, skill: Skill) -> "SkillRegistry":
        """注册一个 Skill，返回 self 以支持链式调用。"""
        if not skill.name:
            raise ValueError(f"Skill 缺少 name: {skill!r}")
        if skill.name in self._skills:
            raise ValueError(f"Skill 名重复: {skill.name!r}")
        self._skills[skill.name] = skill
        return self

    def has(self, name: str) -> bool:
        return name in self._skills

    def names(self) -> list[str]:
        return list(self._skills)

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    async def call_async(
        self,
        name: str,
        args: dict[str, Any],
        tool_registry: "ToolRegistry",
    ) -> str:
        """
        按名称异步执行 Skill。

        Args:
            name:          skill.name
            args:          来自 action JSON 的参数（已去掉 type / skill_name）
            tool_registry: 传给 skill.execute() 使用

        Returns:
            执行结果摘要；出错时返回错误描述（不抛出异常）
        """
        skill = self._skills.get(name)
        if skill is None:
            return f"未知 Skill: {name!r}，已注册 Skills: {self.names()}"
        try:
            return await skill.execute(tool_registry, **args)
        except Exception as exc:  # noqa: BLE001
            return f"Skill [{name}] 执行出错: {type(exc).__name__}: {exc}"

    def prompt_section(self) -> str:
        """
        生成适合嵌入 system prompt 的"可用 Skill"段落。
        """
        if not self._skills:
            return ""
        lines = ["## 可用 Skill（多步复合操作）\n使用 skill 类型调用：\n"]
        for skill in self._skills.values():
            lines.append(skill.to_prompt_line())
            lines.append("")
        return "\n".join(lines)
