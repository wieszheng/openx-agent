"""
mobile_platform/mock.py
───────────────────────
Mock Android 驱动，用于无设备开发/调试。

所有操作会打印日志，截图从项目根目录的 tmp.png 读取。
"""

import asyncio
import base64
from pathlib import Path


class MockAndroidDriver:
    """
    无需 ADB 设备的 Mock 驱动。
    截图固定返回项目根目录的 tmp.png。
    所有触控/输入操作仅打印日志，不实际执行。
    """

    def __init__(self, screenshot_path: str | Path | None = None):
        # 默认使用项目根目录的 tmp.png
        if screenshot_path is None:
            # 相对于本文件向上一级（项目根目录）
            screenshot_path = Path(__file__).parent.parent / "tmp.png"
        self._screenshot_path = Path(screenshot_path)

        self.serial = "mock-device"
        self.screen_width = 1080
        self.screen_height = 2400

    @classmethod
    async def create(cls, screenshot_path: str | Path | None = None) -> "MockAndroidDriver":
        driver = cls(screenshot_path)
        if not driver._screenshot_path.exists():
            raise FileNotFoundError(
                f"Mock 截图文件不存在: {driver._screenshot_path}\n"
                f"请在项目根目录放置 tmp.png 文件。"
            )
        print(f"  [mock] 使用截图: {driver._screenshot_path}")
        return driver

    async def screenshot(self) -> tuple[bytes, str]:
        """读取 tmp.png 并返回 (PNG字节, base64字符串)。"""
        png_bytes = self._screenshot_path.read_bytes()
        b64 = base64.b64encode(png_bytes).decode()
        return png_bytes, b64

    async def tap(self, x: int, y: int) -> None:
        print(f"  [mock] tap({x}, {y})")
        await asyncio.sleep(0.05)

    async def tap_bbox(self, bbox: list[float]) -> None:
        x, y, w, h = bbox
        if x <= 1.0 and y <= 1.0 and w <= 1.0 and h <= 1.0:
            cx = int((x + w / 2) * self.screen_width)
            cy = int((y + h / 2) * self.screen_height)
        else:
            cx = int(x + w / 2)
            cy = int(y + h / 2)
        print(f"  [mock] tap_bbox({bbox}) → ({cx}, {cy})")
        await asyncio.sleep(0.05)

    async def input_text(self, text: str) -> None:
        print(f"  [mock] input_text('{text}')")
        await asyncio.sleep(0.05)

    async def swipe(self, direction: str = "up", distance: float = 0.4) -> None:
        print(f"  [mock] swipe({direction}, distance={distance})")
        await asyncio.sleep(0.05)

    async def press_back(self) -> None:
        print("  [mock] press_back()")
        await asyncio.sleep(0.05)

    async def press_home(self) -> None:
        print("  [mock] press_home()")
        await asyncio.sleep(0.05)

    async def open_url(self, url: str) -> None:
        print(f"  [mock] open_url('{url}')")
        await asyncio.sleep(0.05)
