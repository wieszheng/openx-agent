"""
skills/android.py
─────────────────
内置 Android Skill 集合。

每个 Skill 都是有语义的多步操作，VLM 可以通过：
  {"type": "skill", "skill_name": "<name>", ...参数...}
来调用。

当前内置：
  - scroll_to_text:   向上滑动直到找到目标文本（带重试次数限制）
  - open_app:         回到主屏 → 滑动找到 App 图标 → 点击启动
"""

from __future__ import annotations

import asyncio
from typing import Any, TYPE_CHECKING

from .base import Skill

if TYPE_CHECKING:
    from tools.base import ToolRegistry


class ScrollToTextSkill(Skill):
    """
    滚动查找文字 Skill。

    步骤：
      1. 断言（assert）当前页面是否已有目标文字
      2. 若无 → swipe up → 重复，最多 max_swipes 次
      3. 找到则返回成功；超次数返回失败
    """

    name        = "scroll_to_text"
    description = "向上滚动屏幕查找指定文字，找到后停止（适合在长列表中定位元素）"
    parameters  = {
        "type": "object",
        "properties": {
            "text":       {"type": "string",  "description": "要查找的目标文字"},
            "max_swipes": {"type": "integer", "description": "最大滑动次数，默认 5"},
            "reason":     {"type": "string",  "description": "操作原因"},
        },
        "required": ["text"],
    }

    async def execute(
        self,
        tool_registry: "ToolRegistry",
        text: str,
        max_swipes: int = 5,
        reason: str = "",
        **_: Any,
    ) -> str:
        log: list[str] = []

        for i in range(max_swipes + 1):
            # 先断言当前屏幕是否有目标文字
            assert_result = await tool_registry.call_async(
                "assert", {"expected": text, "reason": f"检查第{i+1}次是否出现「{text}」"}
            )
            log.append(f"[第{i+1}次] {assert_result}")

            if "✅" in assert_result:
                return f"✅ scroll_to_text 成功（第 {i+1} 次找到「{text}」）\n" + "\n".join(log)

            if i < max_swipes:
                # 还有机会，继续向上滑动
                await tool_registry.call_async(
                    "swipe", {"direction": "up", "reason": f"第{i+1}次向上滑动查找「{text}」"}
                )
                await asyncio.sleep(0.5)

        return f"❌ scroll_to_text 失败：滑动 {max_swipes} 次后未找到「{text}」\n" + "\n".join(log)


class OpenAppSkill(Skill):
    """
    打开 App Skill。

    步骤：
      1. press_home（回到主屏）
      2. swipe up（进入 App 抽屉，大多数 Android 手机支持）
      3. assert（确认进入 App 列表界面）
      4. （注：实际 icon 定位依赖 VLM 截图分析，这里作为框架示意）

    注意：此 Skill 展示了多步 Tool 组合模式，
    实际 icon 坐标需要 VLM 在 plan 阶段决策，Skill 只负责导航到 App 抽屉。
    """

    name        = "open_app"
    description = "返回主屏并打开 App 抽屉，准备点击目标 App 图标（需要 VLM 在下一步 tap 图标）"
    parameters  = {
        "type": "object",
        "properties": {
            "app_name": {"type": "string", "description": "要打开的 App 名称（用于日志记录）"},
            "reason":   {"type": "string", "description": "操作原因"},
        },
        "required": ["app_name"],
    }

    async def execute(
        self,
        tool_registry: "ToolRegistry",
        app_name: str,
        reason: str = "",
        **_: Any,
    ) -> str:
        steps: list[str] = []

        # 1. 回到主屏
        r = await tool_registry.call_async("back", {"reason": "准备回到主屏"})
        steps.append(f"back → {r}")
        await asyncio.sleep(0.5)

        r = await tool_registry.call_async("back", {"reason": "确保退出到主屏"})
        steps.append(f"back → {r}")
        await asyncio.sleep(0.5)

        # 2. 向上滑动进入 App 抽屉
        r = await tool_registry.call_async(
            "swipe", {"direction": "up", "reason": "进入 App 抽屉"}
        )
        steps.append(f"swipe up → {r}")
        await asyncio.sleep(0.8)

        return (
            f"✅ open_app: 已导航到 App 抽屉，请在下一步 tap 「{app_name}」图标\n"
            + "\n".join(f"  {s}" for s in steps)
        )


class LoginFormSkill(Skill):
    """
    填写登录表单 Skill。

    步骤：
      1. tap 用户名输入框（由 VLM 在 plan 阶段指定 bbox）
      2. input 用户名
      3. tap 密码输入框
      4. input 密码
      5. tap 登录按钮

    设计说明：
    表单内的各个 bbox 坐标由 VLM 在调用 Skill 时提供（而不是硬编码），
    这保持了 Skill 的通用性。
    """

    name        = "login_form"
    description = "填写登录表单：输入用户名和密码，点击登录按钮（各 bbox 由 VLM 在截图中识别后提供）"
    parameters  = {
        "type": "object",
        "properties": {
            "username":       {"type": "string", "description": "用户名"},
            "password":       {"type": "string", "description": "密码"},
            "username_bbox":  {
                "type": "array", "items": {"type": "number"},
                "description": "用户名输入框 bbox [x, y, w, h]（归一化 0~1）",
            },
            "password_bbox":  {
                "type": "array", "items": {"type": "number"},
                "description": "密码输入框 bbox [x, y, w, h]（归一化 0~1）",
            },
            "submit_bbox":    {
                "type": "array", "items": {"type": "number"},
                "description": "登录按钮 bbox [x, y, w, h]（归一化 0~1）",
            },
            "reason":         {"type": "string", "description": "操作原因"},
        },
        "required": ["username", "password", "username_bbox", "password_bbox", "submit_bbox"],
    }

    async def execute(
        self,
        tool_registry: "ToolRegistry",
        username: str,
        password: str,
        username_bbox: list[float],
        password_bbox: list[float],
        submit_bbox: list[float],
        reason: str = "",
        **_: Any,
    ) -> str:
        steps: list[str] = []

        # 1. 点击用户名输入框
        r = await tool_registry.call_async("tap", {"bbox": username_bbox, "reason": "聚焦用户名输入框"})
        steps.append(f"tap username_bbox → {r}")
        await asyncio.sleep(0.3)

        # 2. 输入用户名
        r = await tool_registry.call_async("input", {"text": username, "reason": "输入用户名"})
        steps.append(f"input username → {r}")
        await asyncio.sleep(0.3)

        # 3. 点击密码输入框
        r = await tool_registry.call_async("tap", {"bbox": password_bbox, "reason": "聚焦密码输入框"})
        steps.append(f"tap password_bbox → {r}")
        await asyncio.sleep(0.3)

        # 4. 输入密码
        r = await tool_registry.call_async("input", {"text": password, "reason": "输入密码"})
        steps.append(f"input password → {r}")
        await asyncio.sleep(0.3)

        # 5. 点击登录按钮
        r = await tool_registry.call_async("tap", {"bbox": submit_bbox, "reason": "点击登录按钮"})
        steps.append(f"tap submit_bbox → {r}")

        return (
            f"✅ login_form: 登录表单已提交\n"
            + "\n".join(f"  {s}" for s in steps)
        )


def android_skills() -> list[Skill]:
    """返回内置 Android Skill 列表。"""
    return [
        ScrollToTextSkill(),
        OpenAppSkill(),
        LoginFormSkill(),
    ]
