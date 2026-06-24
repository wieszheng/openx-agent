"""
vlm/mock.py
───────────
Mock VLM 感知器，用于无 API Key 开发/调试。

按预设步骤序列依次返回 action，耗尽后输出 done。
"""

import asyncio
from typing import Any


# 默认的 Mock action 序列，可在创建时覆盖
DEFAULT_MOCK_ACTIONS: list[dict] = [
    {
        "type": "tap",
        "bbox": [0.05, 0.92, 0.20, 0.06],
        "reason": "[Mock] 点击底部导航栏「乐馆」",
    },
    {
        "type": "tap",
        "bbox": [0.25, 0.15, 0.20, 0.06],
        "reason": "[Mock] 点击「排行」入口",
    },
    {
        "type": "tap",
        "bbox": [0.10, 0.30, 0.40, 0.06],
        "reason": "[Mock] 点击「腾讯音乐榜」",
    },
    {
        "type": "assert",
        "expected": "由你榜",
        "reason": "[Mock] 断言页面出现「由你榜」",
    },
    {
        "type": "done",
        "summary": "[Mock] 已模拟完成所有步骤，实际运行时请连接设备。",
    },
]


class MockVLMPerceiver:
    """
    无需 API 的 Mock VLM。
    按 actions 列表依次返回预设操作，列表耗尽后自动返回 done。
    """

    def __init__(self, actions: list[dict] | None = None, delay: float = 0.2):
        """
        Args:
            actions: 预设 action 序列。None 时使用默认序列。
            delay:   模拟网络延迟（秒）。
        """
        self._actions = list(actions or DEFAULT_MOCK_ACTIONS)
        self._index = 0
        self._delay = delay

    async def decide(
        self,
        screenshot_b64: str,
        task: str,
        steps: list[dict],
        screen_w: int = 1080,
        screen_h: int = 2400,
    ) -> tuple[dict | None, str]:
        """
        模拟 VLM 决策，每次调用返回序列中的下一个 action。
        """
        await asyncio.sleep(self._delay)

        if self._index < len(self._actions):
            action = self._actions[self._index]
            self._index += 1
        else:
            # 序列耗尽，自动 done
            action = {"type": "done", "summary": "[Mock] 预设序列已执行完毕。"}

        import json
        raw_text = json.dumps(action, ensure_ascii=False)
        print(f"  [mock-vlm] → {raw_text}")
        return action, raw_text
