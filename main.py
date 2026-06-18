"""命令行入口。

用法：
    uv run python main.py              # 进入交互式对话（保留多轮记忆）
    uv run python main.py "你的任务"    # 单次执行

UI 由 openx_agent.ui.TerminalUI 负责（Rich 输出 + Prompt Toolkit 输入），
本文件只做装配：把 UI 的回调接到 agent 上。
"""

from __future__ import annotations

import sys

from openx_agent import Config, ReActAgent
from openx_agent.ui import TerminalUI


def _build_agent(config: Config, ui: TerminalUI) -> ReActAgent:
    return ReActAgent(
        config=config,
        on_token=ui.on_token,
        on_reasoning=ui.on_reasoning,
        on_tool_start=ui.on_tool_start,
        on_step=ui.on_step,
    )


def main() -> None:
    try:
        config = Config.from_env()
    except RuntimeError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        sys.exit(1)

    # 先建临时 UI 拿工具名（用于补全），再正式装配
    tmp_agent = ReActAgent(config=config)
    ui = TerminalUI(model=config.model, tool_names=tmp_agent.tools.names())
    agent = _build_agent(config, ui)

    # 单次模式
    if len(sys.argv) > 1:
        ui.banner()
        agent.run(" ".join(sys.argv[1:]))
        return

    # 交互模式：同一 agent 实例跨轮保留对话记忆。
    # 输入(Prompt Toolkit)与输出(Rich Live)分时使用，互不并发，
    # 因此无需 patch_stdout —— 它会接管 stdout 并破坏 Rich Live 的原地刷新。
    ui.banner()
    while True:
        try:
            task = ui.prompt()
        except (EOFError, KeyboardInterrupt):
            ui.console.print()
            break
        if task.lower() in {"exit", "quit"}:
            break
        if task.lower() == "reset":
            agent.reset()
            ui.info("（已清空对话记忆）")
            continue
        if not task:
            continue
        agent.run(task)


if __name__ == "__main__":
    main()
