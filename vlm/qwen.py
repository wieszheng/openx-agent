"""
vlm/qwen.py
───────────
Qwen-VL 感知模块。

职责：
  - 接收截图 base64
  - 调用 Qwen-VL，让模型直接决定下一步操作
  - 解析返回的 JSON action，做容错处理
  - 返回结构化的 Action 对象

关键设计：
  VLM 模式下感知和规划合二为一。
  模型的输入 = 系统提示 + 任务 + 历史步骤 + 当前截图
  模型的输出 = 下一步操作的 JSON
"""

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


# ── Action 类型定义 ────────────────────────────────────

VALID_ACTION_TYPES = {"tap", "input", "swipe", "back", "open_url", "assert", "done"}


def validate_action(raw: dict) -> dict | None:
    """
    校验 VLM 输出的 action 是否合法。
    返回 None 表示解析失败，调用方负责处理重试。
    """
    if not isinstance(raw, dict):
        return None
    action_type = raw.get("type")
    if action_type not in VALID_ACTION_TYPES:
        return None

    # 各类型必填字段校验
    required = {
        "tap":      ["bbox"],
        "input":    ["text"],
        "swipe":    ["direction"],
        "back":     [],
        "open_url": ["url"],
        "assert":   ["expected"],
        "done":     ["summary"],
    }
    for field in required.get(action_type, []):
        if field not in raw:
            return None

    return raw


def extract_json_from_text(text: str) -> dict | None:
    """
    从 VLM 返回的文本中提取 JSON。
    VLM 有时会在 JSON 前后加解释文字或 markdown 代码块，需要容错。
    """
    # 先尝试直接解析
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # 尝试提取 ```json ... ``` 块
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if md_match:
        try:
            return json.loads(md_match.group(1))
        except json.JSONDecodeError:
            pass

    # 尝试提取第一个 { ... } 块
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group())
        except json.JSONDecodeError:
            pass

    return None


# ── 系统提示 ──────────────────────────────────────────

def build_system_prompt(
    task: str,
    steps: list[dict],
    screen_w: int,
    screen_h: int,
    tool_registry: "ToolRegistry | None" = None,
    skill_registry: "SkillRegistry | None" = None,
) -> str:
    """
    动态构建 system prompt。

    可用操作列表从 ToolRegistry / SkillRegistry 自动生成，
    新增 Tool 或 Skill 后无需手动修改此函数。

    兼容旧调用方式（tool_registry=None 时使用内置默认操作描述）。
    """
    steps_text = ""
    if steps:
        steps_text = "\n## 已完成步骤\n" + "\n".join(
            f"  {s['step_num']}. [{s['action_type']}] {s['result']}"
            for s in steps
        )

    # ── 生成可用操作段落 ──────────────────────────────
    if tool_registry is not None:
        actions_section = tool_registry.prompt_section()
    else:
        # 兼容旧调用（无注册表时使用静态描述）
        actions_section = _default_actions_section()

    skills_section = ""
    if skill_registry is not None:
        skills_section = skill_registry.prompt_section()

    return f"""你是一个 Android UI 自动化 Agent。
你会收到一张手机截图，请根据当前画面决定下一步操作。

## 当前任务
{task}
{steps_text}

## 屏幕尺寸
宽: {screen_w}px, 高: {screen_h}px

{actions_section}
{skills_section}
## 重要规则
- bbox 必须是归一化坐标（0~1 之间的小数）
- 每次只输出一个操作的 JSON，不要输出任何其他文字
- 如果任务已经完成，输出 done
- 如果需要先点击输入框再输入，分两步：先 tap，下一轮再 input
- 如果需要滚动查找文字，优先使用 scroll_to_text skill
"""


def _default_actions_section() -> str:
    """兼容旧调用（无 ToolRegistry 时）的静态操作描述。"""
    return """## 可用操作
从以下操作中选择一个输出（只输出 JSON）：

点击元素（bbox 为归一化坐标 [x, y, width, height]，范围 0~1）：
{"type": "tap", "bbox": [0.1, 0.2, 0.15, 0.05], "reason": "点击原因"}

输入文字（先 tap 定位输入框，再调用 input）：
{"type": "input", "text": "要输入的文字", "reason": "输入原因"}

上下滑动：
{"type": "swipe", "direction": "up", "reason": "滑动原因"}

返回上一页：
{"type": "back", "reason": "返回原因"}

打开 URL：
{"type": "open_url", "url": "https://example.com", "reason": "打开原因"}

断言（验证页面是否包含某内容）：
{"type": "assert", "expected": "期望出现的文字或元素", "reason": "断言原因"}

任务完成：
{"type": "done", "summary": "完成情况总结"}
"""



# ── Qwen-VL 客户端 ───────────────────────────────────

class QwenVLPerceiver:
    """
    封装 Qwen-VL API 调用。
    使用 DashScope 的 OpenAI 兼容接口，和 langchain-openai 无缝对接。
    """

    def __init__(
        self,
        api_key: str,
        model: str = "qwen-vl-plus",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature: float = 0.1,
    ):
        self.model_name = model
        self.llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            # Qwen-VL 支持最大 token
            max_tokens=512,
        )

    async def decide(
        self,
        screenshot_b64: str,
        task: str,
        steps: list[dict],
        screen_w: int = 1080,
        screen_h: int = 2400,
    ) -> tuple[dict | None, str]:
        """
        主调用入口。

        Args:
            screenshot_b64: 截图的 base64 字符串（无 data URI 前缀）
            task: 用户的自然语言任务
            steps: 已执行步骤列表
            screen_w/h: 屏幕物理尺寸（像素）

        Returns:
            (action_dict, raw_text)
            action_dict 为 None 表示解析失败
        """
        system_prompt = build_system_prompt(task, steps, screen_w, screen_h)

        # Qwen-VL 的图片格式：data URI
        image_url = f"data:image/png;base64,{screenshot_b64}"

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=[
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                },
                {
                    "type": "text",
                    "text": "请观察当前截图，决定下一步操作，只输出 JSON。",
                },
            ]),
        ]

        response = await self.llm.ainvoke(messages)
        raw_text: str = response.content

        # 解析 + 校验
        raw_dict = extract_json_from_text(raw_text)
        action = validate_action(raw_dict) if raw_dict else None

        return action, raw_text