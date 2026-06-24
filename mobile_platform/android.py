"""
platform/android.py
───────────────────
Android 平台驱动，封装所有 ADB 操作。

职责边界：
  - 只做设备 IO（截图、触控、输入）
  - 不做任何 AI 逻辑
  - 所有坐标单位是设备物理像素
"""

import asyncio
import base64
import shutil
import subprocess
import tempfile
from pathlib import Path


class ADBError(Exception):
    pass


class AndroidDriver:
    """
    封装 ADB 命令，提供异步接口。
    所有命令通过 asyncio.create_subprocess_exec 执行，不阻塞事件循环。
    """

    def __init__(self, serial: str | None = None):
        """
        serial: 设备序列号，None 表示自动选择第一个已连接设备。
        通过 `adb devices` 查看已连接设备列表。
        """
        self.serial = serial
        self._adb = self._find_adb()
        self.screen_width: int = 0
        self.screen_height: int = 0

    # ── 初始化 ──────────────────────────────────────

    @classmethod
    async def create(cls, serial: str | None = None) -> "AndroidDriver":
        driver = cls(serial)
        await driver._verify_device()
        await driver._fetch_screen_size()
        return driver

    def _find_adb(self) -> str:
        adb = shutil.which("adb")
        if not adb:
            raise ADBError(
                "找不到 adb 命令。\n"
                "macOS:  brew install android-platform-tools\n"
                "Linux:  sudo apt install android-tools-adb"
            )
        return adb

    async def _run(self, *args: str, timeout: float = 10.0) -> str:
        """执行 adb 命令，返回 stdout 字符串。"""
        cmd = [self._adb]
        if self.serial:
            cmd += ["-s", self.serial]
        cmd += list(args)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            raise ADBError(f"ADB 命令超时: {' '.join(cmd)}")

        if proc.returncode != 0:
            raise ADBError(f"ADB 命令失败: {stderr.decode().strip()}")

        return stdout.decode().strip()

    async def _verify_device(self) -> None:
        output = await self._run("devices")
        lines = [l for l in output.splitlines() if "\tdevice" in l]
        if not lines:
            raise ADBError(
                "没有检测到已连接的 Android 设备。\n"
                "请确认：\n"
                "  1. 手机已连接 USB 并开启 USB 调试\n"
                "  2. 手机上已点击「允许 USB 调试」\n"
                "  3. 运行 `adb devices` 确认设备在线"
            )
        # 如果没有指定 serial，自动选第一个
        if not self.serial:
            self.serial = lines[0].split("\t")[0]

    async def _fetch_screen_size(self) -> None:
        output = await self._run("shell", "wm", "size")
        # 输出格式：Physical size: 1080x2400
        for part in output.split():
            if "x" in part:
                w, h = part.split("x")
                self.screen_width = int(w)
                self.screen_height = int(h)
                return
        raise ADBError(f"无法解析屏幕尺寸: {output}")

    # ── 截图 ────────────────────────────────────────

    async def screenshot(self) -> tuple[bytes, str]:
        """
        截图并返回 (PNG字节, base64字符串)。

        实现方式：
          adb exec-out screencap -p  → 直接输出 PNG 到 stdout
          比先保存到设备再 adb pull 快约 300ms
        """
        cmd = [self._adb, "-s", self.serial, "exec-out", "screencap", "-p"]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        png_bytes, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)

        if proc.returncode != 0 or len(png_bytes) < 100:
            raise ADBError(f"截图失败: {stderr.decode().strip()}")

        b64 = base64.b64encode(png_bytes).decode()
        return png_bytes, b64

    # ── 触控操作 ─────────────────────────────────────

    async def tap(self, x: int, y: int) -> None:
        """点击屏幕坐标 (x, y)，单位：物理像素。"""
        await self._run("shell", "input", "tap", str(x), str(y))

    async def tap_bbox(self, bbox: list[float]) -> None:
        """
        点击元素中心点。
        bbox 格式：[x, y, width, height]（归一化 0~1 或绝对像素均可）

        VLM 返回的坐标通常是归一化值（0~1），需要乘以屏幕尺寸。
        如果值 > 1 则认为是绝对像素，直接使用。
        """
        x, y, w, h = bbox
        # 判断是否归一化坐标
        if x <= 1.0 and y <= 1.0 and w <= 1.0 and h <= 1.0:
            cx = int((x + w / 2) * self.screen_width)
            cy = int((y + h / 2) * self.screen_height)
        else:
            cx = int(x + w / 2)
            cy = int(y + h / 2)
        await self.tap(cx, cy)

    async def input_text(self, text: str) -> None:
        """
        输入文字。
        注意：特殊字符需要转义。中文需要借助 ADBKeyboard 输入法。
        这里使用最简单的方式，生产环境建议安装 ADBKeyboard。
        """
        # 替换空格为 %s，转义特殊字符
        escaped = text.replace(" ", "%s").replace("&", "\\&")
        await self._run("shell", "input", "text", escaped)

    async def swipe(
        self,
        direction: str = "up",
        distance: float = 0.4,
    ) -> None:
        """
        滑动屏幕。
        direction: up / down / left / right
        distance: 滑动距离（屏幕高度/宽度的比例，0~1）
        """
        cx = self.screen_width // 2
        cy = self.screen_height // 2
        dist_px = int(self.screen_height * distance)

        coords = {
            "up":    (cx, cy + dist_px, cx, cy - dist_px),
            "down":  (cx, cy - dist_px, cx, cy + dist_px),
            "left":  (cx + dist_px, cy, cx - dist_px, cy),
            "right": (cx - dist_px, cy, cx + dist_px, cy),
        }
        if direction not in coords:
            raise ADBError(f"不支持的滑动方向: {direction}，可选: up/down/left/right")

        x1, y1, x2, y2 = coords[direction]
        # duration=300ms，模拟人手速度
        await self._run("shell", "input", "swipe",
                        str(x1), str(y1), str(x2), str(y2), "300")

    async def press_back(self) -> None:
        """按返回键（Android 物理/虚拟返回键）。"""
        await self._run("shell", "input", "keyevent", "4")

    async def press_home(self) -> None:
        """按 Home 键。"""
        await self._run("shell", "input", "keyevent", "3")

    async def open_url(self, url: str) -> None:
        """通过 am start 打开 URL（在默认浏览器或 App 内）。"""
        await self._run(
            "shell", "am", "start",
            "-a", "android.intent.action.VIEW",
            "-d", url,
        )