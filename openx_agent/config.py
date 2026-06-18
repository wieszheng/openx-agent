"""配置加载：从环境变量 / .env 读取模型连接信息（OpenAI 兼容接口）。"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class Config:
    """模型与运行参数配置。"""

    api_key: str
    base_url: str | None
    model: str
    temperature: float = 0.0
    max_steps: int = 20

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量加载配置，自动读取项目根目录下的 .env。

        兼容两套命名，优先 LLM_*（本项目 .env 使用），回退到标准 OPENAI_*。
        """
        load_dotenv()

        def _get(*names: str, default: str | None = None) -> str | None:
            for name in names:
                value = os.getenv(name)
                if value:
                    return value
            return default

        api_key = _get("LLM_API_KEY", "OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "缺少 API Key，请在 .env 中配置 LLM_API_KEY（或 OPENAI_API_KEY）。"
            )

        return cls(
            api_key=api_key,
            base_url=_get("LLM_BASE_URL", "OPENAI_BASE_URL"),
            model=_get("LLM_MODEL", "OPENAI_MODEL", default="gpt-4o-mini"),
            temperature=float(_get("LLM_TEMPERATURE", "OPENAI_TEMPERATURE", default="0.0")),
            max_steps=int(_get("AGENT_MAX_STEPS", default="20")),
        )
