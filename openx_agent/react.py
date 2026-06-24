"""ReAct agent 核心循环。

采用 OpenAI 原生 function calling 实现 ReAct（Reason + Act）：
模型在每一步要么调用工具（Act），要么给出最终回答。
工具结果作为 observation 回填进消息历史，驱动下一轮推理，
直到模型不再调用工具或达到 max_steps。

支持：
- 多轮对话记忆：消息历史保存在 agent 实例上，跨 run 调用累积。
- 流式输出：通过 on_token 回调逐 token 吐出模型文本。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from openai import OpenAI

from .config import Config
from .tools import ToolRegistry, default_tools
from .tools.base import Tool

SYSTEM_PROMPT = """# 角色

你是一名专业的问题解决助手。你的能力边界由可调用的工具定义——凡工具可做的事，你都能做到；凡工具做不到的事，你坦诚告知。

# 行为准则

1. **实事求是**：不编造事实、不伪造工具结果。需要验证的外部信息一律通过工具获取。
2. **工具驱动**：计算、时间、文件、命令、网页——凡是工具覆盖的领域，优先调用工具，而非自行推算。
3. **循序渐进**：收到工具结果后再决定下一步，避免凭空规划多步。
4. **适时收束**：信息充足时直接给出最终答案，不做多余的工具调用或重复推理。
5. **知难而退**：同一工具连续两次失败时，换用其他策略或工具，而非反复重试。

# 工具

| 工具 | 适用场景 | 注意事项 |
|------|----------|----------|
| `calculator` | 数学表达式求值（四则运算、幂、取模等） | 输入需为合法数学表达式，如 `(2 + 3) * 4` |
| `current_time` | 获取当前日期和时间 | 无参数 |
| `shell` | 执行系统命令、查看进程/目录/环境信息 | 有 60 秒超时；输出过长会截断；谨慎使用，避免破坏性操作 |
| `read_file` | 读取本地文本文件内容 | 需提供文件绝对路径 |
| `write_file` | 创建或覆盖写入文本文件 | 会自动创建父目录；覆盖写，请确认内容无误后再调用 |
| `browse` | 抖取网页的可读文本（去除脚本/样式） | URL 需以 http(s):// 开头；内容过长会截断 |

# 错误处理

- 工具返回错误时，先分析原因：参数是否正确？路径是否存在？命令是否合法？
- 修正参数后可重试一次；仍失败则换用其他工具或策略。
- 系统命令执行失败（非零 exit code）时，阅读 stderr 再决定下一步。

# 输出规范

- 结论先行，细节后置；结构清晰，层次分明。
- 代码、命令、文件路径使用代码块或引号标注。
- 任务无法完成时，说明原因与已尝试的步骤，不给出模糊回答。"""


@dataclass
class Step:
    """一次循环步骤的记录，便于调试与回放。"""

    kind: str  # "tool_call" | "final"
    content: str = ""
    reasoning: str = ""  # 模型的思考过程（reasoning_content 字段）
    tool_name: str = ""
    tool_args: str = ""
    observation: str = ""


@dataclass
class ReActAgent:
    """ReAct agent。"""

    config: Config
    tools: ToolRegistry = field(default_factory=lambda: ToolRegistry(default_tools()))
    system_prompt: str = SYSTEM_PROMPT
    #: 是否流式输出模型文本
    stream: bool = True
    #: 每一步的回调，用于打印/观察执行过程
    on_step: Callable[[Step], None] | None = None
    #: 流式 token 回调；stream=True 时每收到一段文本就调用一次
    on_token: Callable[[str], None] | None = None
    #: 流式思考回调；模型返回 reasoning_content 时每段调用一次
    on_reasoning: Callable[[str], None] | None = None
    #: 工具执行前回调 (name, arguments)，便于展示 spinner
    on_tool_start: Callable[[str, str], None] | None = None

    _client: OpenAI = field(init=False, repr=False)
    #: 跨轮累积的对话历史（含 system / user / assistant / tool 消息）
    _messages: list[dict[str, Any]] = field(init=False, repr=False, default_factory=list)

    def __post_init__(self) -> None:
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )
        self.reset()

    def add_tool(self, tool: Tool) -> None:
        self.tools.register(tool)

    def reset(self) -> None:
        """清空对话记忆，只保留 system prompt。"""
        self._messages = [{"role": "system", "content": self.system_prompt}]

    @property
    def messages(self) -> list[dict[str, Any]]:
        """当前对话历史（只读用途，请勿直接改结构）。"""
        return self._messages

    def run(self, task: str) -> str:
        """执行一个任务，返回最终回答。对话历史会被保留，供后续轮使用。"""
        self._messages.append({"role": "user", "content": task})

        for _ in range(self.config.max_steps):
            message = self._complete()

            # 没有工具调用 -> 最终答案
            if not message["tool_calls"]:
                answer = message["content"] or ""
                self._messages.append({"role": "assistant", "content": answer})
                self._emit(Step(kind="final", content=answer))
                return answer

            # 把 assistant 的工具调用消息加入历史
            self._messages.append(
                {
                    "role": "assistant",
                    "content": message["content"],
                    "tool_calls": message["tool_calls"],
                }
            )

            # 逐个执行工具，回填 observation
            for tc in message["tool_calls"]:
                fn = tc["function"]
                if self.on_tool_start is not None:
                    self.on_tool_start(fn["name"], fn["arguments"])
                observation = self.tools.call(fn["name"], fn["arguments"])
                self._emit(
                    Step(
                        kind="tool_call",
                        content=message["content"] or "",
                        reasoning=message["reasoning"] or "",
                        tool_name=fn["name"],
                        tool_args=fn["arguments"],
                        observation=observation,
                    )
                )
                self._messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": observation,
                    }
                )

        return f"已达到最大步数 {self.config.max_steps}，未能完成任务。"

    def _complete(self) -> dict[str, Any]:
        """调用一次模型，返回归一化后的 {content, reasoning, tool_calls} 字典。

        非流式直接取结果；流式则累积 token（经 on_token 实时吐出）、
        思考过程 reasoning_content（经 on_reasoning 吐出）与分片的 tool_calls。
        reasoning_content 是部分模型（如 qwen / deepseek-r1）返回思维链的字段。
        """
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._messages,
            "tools": self.tools.schemas(),
            "temperature": self.config.temperature,
        }

        if not self.stream:
            msg = self._client.chat.completions.create(**kwargs).choices[0].message
            return {
                "content": msg.content,
                "reasoning": getattr(msg, "reasoning_content", None),
                "tool_calls": self._dump_tool_calls(msg.tool_calls),
            }

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        # 按 index 累积分片的 tool_calls
        tool_calls: dict[int, dict[str, Any]] = {}

        for chunk in self._client.chat.completions.create(stream=True, **kwargs):
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # 思考过程：部分模型通过 reasoning_content 字段流式返回
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_parts.append(reasoning)
                if self.on_reasoning is not None:
                    self.on_reasoning(reasoning)

            if delta.content:
                content_parts.append(delta.content)
                if self.on_token is not None:
                    self.on_token(delta.content)

            for tc in delta.tool_calls or []:
                slot = tool_calls.setdefault(
                    tc.index,
                    {"id": "", "type": "function",
                     "function": {"name": "", "arguments": ""}},
                )
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["function"]["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    slot["function"]["arguments"] += tc.function.arguments

        ordered = [tool_calls[i] for i in sorted(tool_calls)]
        return {
            "content": "".join(content_parts) or None,
            "reasoning": "".join(reasoning_parts) or None,
            "tool_calls": ordered,
        }

    @staticmethod
    def _dump_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
        """把 SDK 的 tool_calls 对象转成普通 dict 列表（便于回填历史）。"""
        if not tool_calls:
            return []
        return [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ]

    def _emit(self, step: Step) -> None:
        if self.on_step is not None:
            self.on_step(step)
