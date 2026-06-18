# openx-agent

一个最小可用的 **ReAct agent 框架**，基于 OpenAI 兼容接口的原生 function calling 实现，
带有 Rich + Prompt Toolkit 打造的终端交互界面（类 Claude Code 体验）。

## 特性

- **ReAct 循环**：模型推理 → 调用工具 → 观察结果 → 继续推理，直到给出最终答案。
- **原生 function calling**：工具调用由 API 保证结构化，可靠性高，无需自己解析。
- **流式输出**：回答与思考（`reasoning_content`）逐 token 实时渲染。
- **多轮记忆**：交互模式下跨轮保留对话历史。
- **内置工具**：计算器、当前时间、shell、读/写文件、网页抓取（Playwright）。
- **可扩展**：继承 `Tool` 基类即可注册新工具，UI 与核心逻辑解耦。

## 安装

依赖管理使用 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync
# 网页浏览工具需要安装浏览器内核
uv run playwright install chromium
```

## 配置

复制 `.env.example` 为 `.env` 并填入模型连接信息：

```bash
cp .env.example .env
```

支持 `LLM_*`（优先）或标准 `OPENAI_*` 命名：

| 变量 | 说明 |
|------|------|
| `LLM_API_KEY` | API Key（必填） |
| `LLM_BASE_URL` | OpenAI 兼容接口地址 |
| `LLM_MODEL` | 模型名 |
| `LLM_TEMPERATURE` | 采样温度，默认 `0.0` |
| `AGENT_MAX_STEPS` | 单任务最大步数，默认 `20` |

## 使用

```bash
# 交互式对话（保留多轮记忆）
uv run python main.py

# 单次执行
uv run python main.py "用计算器算 (88 + 12) * 7"
```

交互模式下：`exit`/`quit` 退出，`reset` 清空记忆，`Esc → Enter` 多行输入，`Tab` 补全。

## 项目结构

```
openx_agent/
├── __init__.py      # 导出 ReActAgent, Config
├── config.py        # 从 .env 读取模型配置
├── react.py         # ReAct 核心循环（流式 + 多轮记忆）
├── ui.py            # 终端 UI（Rich 输出 + Prompt Toolkit 输入）
└── tools/
    ├── base.py      # Tool 抽象基类 + ToolRegistry 注册表
    ├── basic.py     # calculator、current_time
    ├── shell.py     # shell、read_file、write_file
    └── browser.py   # browse（Playwright 抓网页文本）
main.py              # CLI 入口
```

## 扩展工具

```python
from openx_agent.tools.base import Tool

class MyTool(Tool):
    name = "my_tool"
    description = "工具用途说明"
    parameters = {
        "type": "object",
        "properties": {"arg": {"type": "string"}},
        "required": ["arg"],
    }

    def run(self, arg: str, **_) -> str:
        return f"处理了 {arg}"

# agent.add_tool(MyTool())
```

## 安全提示

- `shell` 工具会执行任意命令、`write_file` 会覆盖写文件，目前均无白名单/人工确认。
  生产环境使用前建议加命令白名单或确认拦截。
- `.env` 含密钥，已在 `.gitignore` 中排除，请勿提交。
