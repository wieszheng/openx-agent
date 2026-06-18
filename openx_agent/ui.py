"""基于 Rich + Prompt Toolkit 的终端 UI 展示层。

设计原则：UI 与 agent 核心解耦——这里只实现回调，agent 不感知 Rich。
- 输出端用 Rich：banner / 流式 Markdown / 工具面板 / spinner。
- 输入端用 Prompt Toolkit：历史、多行、补全、快捷键。
- 两者协调：输入用 PT，输出用 Rich，分时使用，互不抢屏。
"""

from __future__ import annotations

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.text import Text

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings

from .react import Step

# 工具名 -> 边框颜色，便于一眼区分
_TOOL_COLORS = {
    "calculator": "cyan",
    "current_time": "cyan",
    "shell": "yellow",
    "read_file": "green",
    "write_file": "magenta",
    "browse": "blue",
}


class TerminalUI:
    """封装一次会话的终端交互与渲染。"""

    def __init__(self, model: str, tool_names: list[str]) -> None:
        self.console = Console()
        self._model = model
        self._tool_names = tool_names

        # 流式回答状态
        self._live: Live | None = None
        self._answer_buf: list[str] = []
        # 流式思考状态
        self._reasoning_buf: list[str] = []
        self._reasoning_live: Live | None = None

        # 输入会话：历史 + 工具名/命令补全
        completer = WordCompleter(
            tool_names + ["exit", "quit", "reset"],
            ignore_case=True,
        )
        self._session: PromptSession = PromptSession(
            history=InMemoryHistory(),
            completer=completer,
            key_bindings=self._build_keybindings(),
            multiline=False,  # 默认单行，Esc+Enter 切多行提交
        )

    # ---------- 启动 / 输入 ----------

    def banner(self) -> None:
        body = Text()
        body.append("模型  ", style="bold")
        body.append(f"{self._model}\n", style="cyan")
        body.append("工具  ", style="bold")
        body.append(", ".join(self._tool_names), style="dim")
        self.console.print(
            Panel(body, title="openx-agent", border_style="bright_blue", expand=False)
        )
        self.console.print(
            "[dim]输入任务开始 · exit/quit 退出 · reset 清空记忆 · "
            "Esc→Enter 多行提交 · Tab 补全[/dim]\n"
        )

    def _build_keybindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("escape", "enter")
        def _(event) -> None:  # Esc 后 Enter：插入换行进入多行编辑
            event.current_buffer.insert_text("\n")

        return kb

    def prompt(self) -> str:
        """读取一行（或多行）用户输入。"""
        return self._session.prompt([("class:prompt", "› ")]).strip()

    # ---------- agent 回调 ----------

    def on_reasoning(self, text: str) -> None:
        """流式思考：累积并在暗灰「思考」面板里实时刷新。"""
        if self._reasoning_live is None:
            self._reasoning_live = Live(
                console=self.console,
                refresh_per_second=12,
                vertical_overflow="visible",
            )
            self._reasoning_live.start()
            self._reasoning_buf = []
        self._reasoning_buf.append(text)
        self._reasoning_live.update(self._render_reasoning())

    def on_token(self, text: str) -> None:
        """流式 token：累积并实时刷新 Markdown 渲染。"""
        self._finish_reasoning()  # 思考结束、正式回答开始，固定住思考面板
        if self._live is None:
            self._live = Live(
                console=self.console,
                refresh_per_second=12,
                vertical_overflow="visible",
            )
            self._live.start()
            self._answer_buf = []
        self._answer_buf.append(text)
        self._live.update(self._render_answer())

    def on_tool_start(self, name: str, arguments: str) -> None:
        """工具开始执行：先结掉思考/回答区，再显示 spinner。"""
        self._finish_reasoning()
        self._finish_live()
        color = _TOOL_COLORS.get(name, "white")
        spinner = Spinner("dots", text=Text(f" 正在执行 {name} …", style=color))
        self._live = Live(spinner, console=self.console, refresh_per_second=12)
        self._live.start()

    def on_step(self, step: Step) -> None:
        if step.kind == "tool_call":
            self._finish_live()  # 关掉 spinner
            self._render_tool_panel(step)
        elif step.kind == "final":
            self._finish_reasoning()  # 固定住思考
            self._finish_live()  # 固定住流式回答
            if not self._answer_buf and step.content:
                # 没走流式（非 stream 模式）时补渲染
                self.console.print(
                    Panel(Markdown(step.content), border_style="green",
                          title="回答", title_align="left")
                )
            self._answer_buf = []
            self.console.print()

    # ---------- 渲染辅助 ----------

    def _render_reasoning(self):
        text = Text("".join(self._reasoning_buf) or "…", style="italic dim")
        return Panel(text, border_style="grey50", title="💭 思考",
                     title_align="left")

    def _render_answer(self):
        md = Markdown("".join(self._answer_buf) or "…")
        return Panel(md, border_style="green", title="回答", title_align="left")

    def _render_tool_panel(self, step: Step) -> None:
        color = _TOOL_COLORS.get(step.tool_name, "white")
        body = Text()
        body.append("参数  ", style="bold")
        body.append(f"{step.tool_args}\n", style=color)
        obs = step.observation.strip()
        if len(obs) > 500:
            obs = obs[:500] + f"\n…[已截断，共 {len(step.observation)} 字符]"
        body.append("结果  ", style="bold")
        body.append(obs, style="dim")
        self.console.print(
            Panel(body, title=f"🔧 {step.tool_name}", title_align="left",
                  border_style=color, expand=False)
        )

    def _finish_reasoning(self) -> None:
        if self._reasoning_live is not None:
            self._reasoning_live.stop()
            self._reasoning_live = None

    def _finish_live(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def info(self, message: str) -> None:
        self.console.print(f"[dim]{message}[/dim]")

    def error(self, message: str) -> None:
        self.console.print(f"[bold red]{message}[/bold red]")
