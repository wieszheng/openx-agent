"""网页浏览工具：基于 Playwright 抓取页面可读文本。"""

from __future__ import annotations

import re
from typing import Any

from .base import Tool

_MAX_OUTPUT = 8000


class BrowseTool(Tool):
    name = "browse"
    description = "打开一个网页 URL，返回页面的可读文本内容（去掉脚本/样式）。"
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "要访问的网址，需以 http(s) 开头"},
        },
        "required": ["url"],
    }

    def run(self, url: str, **_: Any) -> str:
        if not re.match(r"^https?://", url):
            return "错误：url 必须以 http:// 或 https:// 开头"

        # 延迟导入，未安装浏览器内核时给出清晰提示
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return "错误：未安装 playwright，请先 `uv add playwright`。"

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                try:
                    page = browser.new_page()
                    page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    text = page.inner_text("body")
                finally:
                    browser.close()
        except Exception as exc:  # noqa: BLE001
            return f"打开页面失败: {type(exc).__name__}: {exc}"

        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > _MAX_OUTPUT:
            text = text[:_MAX_OUTPUT] + f"\n...[内容已截断，共 {len(text)} 字符]"
        return text or "（页面无可读文本）"
