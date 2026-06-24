"""
tools/android.py
────────────────
将 AndroidDriver 的每个操作封装为独立的 AsyncTool。

设计要点：
  - 每个 Tool 通过构造函数注入 driver（和 perceiver），保持可测试性
  - `android_tools(driver, perceiver)` 工厂函数一次性创建全套工具
  - AssertTool 真正调用 perceiver 进行二次 VLM 验证，而非只是记录"待确认"
"""

from __future__ import annotations

import json
from typing import Any, TYPE_CHECKING

from .base import AsyncTool

if TYPE_CHECKING:
    from mobile_platform import AndroidDriver
    from mobile_platform.mock import MockAndroidDriver
    from vlm.qwen import QwenVLPerceiver
    from vlm.mock import MockVLMPerceiver

    AnyDriver    = AndroidDriver | MockAndroidDriver
    AnyPerceiver = QwenVLPerceiver | MockVLMPerceiver


# ─────────────────────────────────────────────────────
# 基础触控工具
# ─────────────────────────────────────────────────────

class TapTool(AsyncTool):
    """点击屏幕元素。"""

    name        = "tap"
    description = "点击元素中心（bbox 为归一化坐标 [x, y, width, height]，范围 0~1）"
    parameters  = {
        "type": "object",
        "properties": {
            "bbox":   {"type": "array",  "items": {"type": "number"}, "description": "归一化 bbox [x, y, w, h]"},
            "reason": {"type": "string", "description": "点击原因"},
        },
        "required": ["bbox"],
    }

    def __init__(self, driver: "AnyDriver") -> None:
        self._driver = driver

    def to_prompt_line(self) -> str:
        return (
            '点击元素（bbox 为归一化坐标 [x, y, width, height]，范围 0~1）：\n'
            '{"type": "tap", "bbox": [0.1, 0.2, 0.15, 0.05], "reason": "点击原因"}'
        )

    async def run(self, bbox: list[float], reason: str = "", **_: Any) -> str:
        await self._driver.tap_bbox(bbox)
        return f"点击坐标 bbox={bbox}"


class InputTextTool(AsyncTool):
    """输入文字（需先 tap 定位到输入框）。"""

    name        = "input"
    description = "在当前焦点输入框中输入文字（请先 tap 定位输入框）"
    parameters  = {
        "type": "object",
        "properties": {
            "text":   {"type": "string", "description": "要输入的文字"},
            "reason": {"type": "string", "description": "输入原因"},
        },
        "required": ["text"],
    }

    def __init__(self, driver: "AnyDriver") -> None:
        self._driver = driver

    def to_prompt_line(self) -> str:
        return (
            '输入文字（先 tap 定位输入框，再调用 input）：\n'
            '{"type": "input", "text": "要输入的文字", "reason": "输入原因"}'
        )

    async def run(self, text: str, reason: str = "", **_: Any) -> str:
        await self._driver.input_text(text)
        return f"输入文字: '{text}'"


class SwipeTool(AsyncTool):
    """滑动屏幕。"""

    name        = "swipe"
    description = "上下左右滑动屏幕（用于滚动列表、翻页）"
    parameters  = {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["up", "down", "left", "right"],
                "description": "滑动方向",
            },
            "reason": {"type": "string", "description": "滑动原因"},
        },
        "required": ["direction"],
    }

    def __init__(self, driver: "AnyDriver") -> None:
        self._driver = driver

    def to_prompt_line(self) -> str:
        return (
            '上下滑动屏幕：\n'
            '{"type": "swipe", "direction": "up", "reason": "滑动原因"}'
        )

    async def run(self, direction: str, reason: str = "", **_: Any) -> str:
        await self._driver.swipe(direction)
        return f"滑动方向: {direction}"


class BackTool(AsyncTool):
    """按返回键。"""

    name        = "back"
    description = "按 Android 返回键，返回上一个页面"
    parameters  = {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "返回原因"},
        },
        "required": [],
    }

    def __init__(self, driver: "AnyDriver") -> None:
        self._driver = driver

    def to_prompt_line(self) -> str:
        return (
            '返回上一页：\n'
            '{"type": "back", "reason": "返回原因"}'
        )

    async def run(self, reason: str = "", **_: Any) -> str:
        await self._driver.press_back()
        return "按返回键"


class OpenUrlTool(AsyncTool):
    """通过 am start 打开 URL。"""

    name        = "open_url"
    description = "通过系统 Intent 打开一个 URL（在默认浏览器或对应 App 内）"
    parameters  = {
        "type": "object",
        "properties": {
            "url":    {"type": "string", "description": "要打开的 URL，需以 http(s):// 开头"},
            "reason": {"type": "string", "description": "打开原因"},
        },
        "required": ["url"],
    }

    def __init__(self, driver: "AnyDriver") -> None:
        self._driver = driver

    def to_prompt_line(self) -> str:
        return (
            '打开 URL：\n'
            '{"type": "open_url", "url": "https://example.com", "reason": "打开原因"}'
        )

    async def run(self, url: str, reason: str = "", **_: Any) -> str:
        await self._driver.open_url(url)
        return f"打开 URL: {url}"


# ─────────────────────────────────────────────────────
# 断言工具（调用 VLM 二次验证）
# ─────────────────────────────────────────────────────

class AssertTool(AsyncTool):
    """
    截图后调用 VLM，验证页面是否包含期望内容。

    与旧实现的区别：
    旧：只截图 + 记录"待 VLM 二次确认"（实际上没有验证）
    新：截图 → 调用 perceiver.decide() → 解析 VLM 回复确认期望内容
    """

    name        = "assert"
    description = "截图并调用 VLM 验证页面是否包含期望的文字或元素"
    parameters  = {
        "type": "object",
        "properties": {
            "expected": {"type": "string", "description": "期望出现的文字或元素描述"},
            "reason":   {"type": "string", "description": "断言原因"},
        },
        "required": ["expected"],
    }

    def __init__(self, driver: "AnyDriver", perceiver: "AnyPerceiver") -> None:
        self._driver    = driver
        self._perceiver = perceiver

    def to_prompt_line(self) -> str:
        return (
            '断言（验证页面是否包含某内容，会截图并调用 VLM 确认）：\n'
            '{"type": "assert", "expected": "期望出现的文字或元素", "reason": "断言原因"}'
        )

    async def run(self, expected: str, reason: str = "", **_: Any) -> str:
        # 1. 截图
        _, b64 = await self._driver.screenshot()

        # 2. 构造验证任务，调用 VLM 判断期望内容是否出现
        verify_task = (
            f"请只回答 YES 或 NO：当前截图中是否可以看到「{expected}」？"
        )
        action, raw = await self._perceiver.decide(
            screenshot_b64=b64,
            task=verify_task,
            steps=[],
            screen_w=self._driver.screen_width,
            screen_h=self._driver.screen_height,
        )

        # 3. 解析 VLM 回复
        raw_lower = raw.strip().lower()
        found = "yes" in raw_lower or "是" in raw_lower or "存在" in raw_lower

        status = "✅ 已验证存在" if found else "❌ 未检测到"
        return f"断言检查: '{expected}' → {status}（VLM 回复: {raw[:80]}）"


# ─────────────────────────────────────────────────────
# 任务完成工具（哨兵，不执行实际操作）
# ─────────────────────────────────────────────────────

class DoneTool(AsyncTool):
    """
    标志任务已完成，不执行任何 ADB 操作。
    由 plan_node 检测到 is_done=True 后不会进入 execute_node，
    此工具作为备用注册项，让 prompt_section() 能正确展示。
    """

    name        = "done"
    description = "任务已全部完成，输出完成总结"
    parameters  = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "完成情况的总结说明"},
        },
        "required": ["summary"],
    }

    def to_prompt_line(self) -> str:
        return (
            '任务完成（所有步骤已执行完毕时输出）：\n'
            '{"type": "done", "summary": "完成情况总结"}'
        )

    async def run(self, summary: str = "", **_: Any) -> str:
        return f"任务完成: {summary}"


# ─────────────────────────────────────────────────────
# 工厂函数
# ─────────────────────────────────────────────────────

def android_tools(driver: "AnyDriver", perceiver: "AnyPerceiver") -> list[AsyncTool]:
    """
    创建完整的 Android Tool 集合，注入所需依赖。

    Args:
        driver:    AndroidDriver 或 MockAndroidDriver
        perceiver: QwenVLPerceiver 或 MockVLMPerceiver

    Returns:
        可直接传入 ToolRegistry 的工具列表
    """
    return [
        TapTool(driver),
        InputTextTool(driver),
        SwipeTool(driver),
        BackTool(driver),
        OpenUrlTool(driver),
        AssertTool(driver, perceiver),
        DoneTool(),
    ]
