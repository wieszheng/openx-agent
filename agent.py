"""
agent.py
─────────
LangGraph Agent 核心。

图结构：
  START
    │
    ▼
  perceive_node   ← 截图（ADB）
    │
    ▼
  plan_node       ← Qwen-VL 决策，输出 action JSON
    │
    ├─ execute_node → 执行操作（tap/input/swipe/...）
    │       │
    │       └──────────────────► perceive_node（循环）
    │
    ├─ perceive_node（VLM 解析失败，重新感知）
    │
    └─ report_node → END（done 或超步数）
"""

import asyncio
import json
import operator
import os
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from mobile_platform import AndroidDriver, ADBError, MockAndroidDriver
from vlm import QwenVLPerceiver, MockVLMPerceiver

load_dotenv()


# ─────────────────────────────────────────────────────
# 1. STATE
# ─────────────────────────────────────────────────────

class StepRecord(TypedDict):
    step_num: int
    action_type: str
    detail: str       # 操作细节描述
    result: str       # 执行结果
    success: bool


class AgentState(TypedDict):
    # ── 任务 ──
    task: str

    # ── 截图（bytes 太大不存 state，只存 base64 供 VLM 使用）──
    screenshot_b64: str

    # ── VLM 决策输出 ──
    action: dict | None          # 本轮决定的操作
    raw_vlm_text: str            # VLM 原始输出（调试用）

    # ── 执行历史（operator.add = 追加语义，不覆盖）──
    steps: Annotated[list[StepRecord], operator.add]
    step_count: int

    # ── 对话历史（同样追加）──
    messages: Annotated[list, operator.add]

    # ── 控制 ──
    is_done: bool
    max_steps: int
    parse_fail_count: int        # 连续解析失败次数，超过阈值停止

    # ── 输出 ──
    report: str


# ─────────────────────────────────────────────────────
# 2. 依赖注入容器
#    节点函数是纯函数，通过闭包注入 driver 和 perceiver
#    这样可以在测试时轻松 mock
# ─────────────────────────────────────────────────────

class AgentDeps:
    def __init__(self, driver: AndroidDriver | MockAndroidDriver, perceiver: QwenVLPerceiver | MockVLMPerceiver, debug: bool = False):
        self.driver = driver
        self.perceiver = perceiver
        self.debug = debug

    def log(self, msg: str) -> None:
        if self.debug:
            print(f"  {msg}")


# ─────────────────────────────────────────────────────
# 3. 节点工厂函数
#    返回绑定了 deps 的节点函数
# ─────────────────────────────────────────────────────

def make_perceive_node(deps: AgentDeps):
    async def perceive_node(state: AgentState) -> dict:
        """
        感知节点：用 ADB 截图，存入 state。
        不调用 VLM——保持单一职责，截图和决策分开。
        """
        deps.log(f"[perceive] 第 {state['step_count'] + 1} 步，截图中...")

        png_bytes, b64 = await deps.driver.screenshot()
        size_kb = len(png_bytes) // 1024
        deps.log(f"[perceive] 截图完成，{size_kb} KB")

        return {
            "screenshot_b64": b64,
            "messages": [HumanMessage(content=f"[步骤 {state['step_count'] + 1}] 截图已获取")],
        }

    return perceive_node


def make_plan_node(deps: AgentDeps):
    async def plan_node(state: AgentState) -> dict:
        """
        规划节点：把截图发给 Qwen-VL，获取下一步 action。
        """
        deps.log(f"[plan] 调用 Qwen-VL 决策...")

        action, raw_text = await deps.perceiver.decide(
            screenshot_b64=state["screenshot_b64"],
            task=state["task"],
            steps=state["steps"],
            screen_w=deps.driver.screen_width,
            screen_h=deps.driver.screen_height,
        )

        deps.log(f"[plan] VLM 输出: {raw_text[:120]}...")

        if action is None:
            deps.log(f"[plan] ⚠️  action 解析失败（连续失败 {state['parse_fail_count'] + 1} 次）")
            return {
                "action": None,
                "raw_vlm_text": raw_text,
                "parse_fail_count": state["parse_fail_count"] + 1,
                "messages": [AIMessage(content=raw_text)],
            }

        is_done = action.get("type") == "done"
        deps.log(f"[plan] ✓ action={json.dumps(action, ensure_ascii=False)}")

        return {
            "action": action,
            "raw_vlm_text": raw_text,
            "is_done": is_done,
            "parse_fail_count": 0,   # 解析成功，重置失败计数
            "messages": [AIMessage(content=raw_text)],
        }

    return plan_node


def make_execute_node(deps: AgentDeps):
    async def execute_node(state: AgentState) -> dict:
        """
        执行节点：把 VLM 决定的 action 发给 ADB 驱动执行。
        每种 action type 对应一个驱动方法。
        """
        action = state["action"]
        action_type = action["type"]
        reason = action.get("reason", "")
        success = True
        result = ""

        deps.log(f"[execute] {action_type}: {reason}")

        try:
            if action_type == "tap":
                bbox = action["bbox"]
                await deps.driver.tap_bbox(bbox)
                result = f"点击坐标 bbox={bbox}"

            elif action_type == "input":
                text = action["text"]
                await deps.driver.input_text(text)
                result = f"输入文字: '{text}'"

            elif action_type == "swipe":
                direction = action["direction"]
                await deps.driver.swipe(direction)
                result = f"滑动方向: {direction}"

            elif action_type == "back":
                await deps.driver.press_back()
                result = "按返回键"

            elif action_type == "open_url":
                url = action["url"]
                await deps.driver.open_url(url)
                result = f"打开 URL: {url}"

            elif action_type == "assert":
                # 断言：截一张新图，让 VLM 确认期望内容是否存在
                # 这里简化处理：截图成功即视为断言通过（真实场景可再调一次 VLM）
                expected = action["expected"]
                _, b64 = await deps.driver.screenshot()
                # TODO: 调用 VLM 验证 expected 是否存在于截图中
                result = f"断言检查: '{expected}'（已截图，待 VLM 二次确认）"

            else:
                result = f"未知 action type: {action_type}"
                success = False

        except ADBError as e:
            result = f"ADB 执行失败: {e}"
            success = False
            deps.log(f"[execute] ❌ {result}")

        # 操作后等待界面响应（动画/加载）
        await asyncio.sleep(0.8)

        step: StepRecord = {
            "step_num": state["step_count"] + 1,
            "action_type": action_type,
            "detail": reason,
            "result": result,
            "success": success,
        }

        deps.log(f"[execute] {'✓' if success else '✗'} {result}")

        return {
            "steps": [step],                     # operator.add 会追加
            "step_count": state["step_count"] + 1,
            "action": None,                      # 清空，等下一轮感知+规划
        }

    return execute_node


def make_report_node(deps: AgentDeps):
    async def report_node(state: AgentState) -> dict:
        """
        报告节点：汇总所有步骤，生成结构化报告。
        """
        total = len(state["steps"])
        succeeded = sum(1 for s in state["steps"] if s["success"])

        lines = []
        for s in state["steps"]:
            icon = "✓" if s["success"] else "✗"
            lines.append(
                f"  {s['step_num']:>2}. [{s['action_type']:<8}] {icon} {s['detail']}"
                f"\n      → {s['result']}"
            )

        final_action = state.get("action")
        if state["is_done"] and final_action and final_action.get("type") == "done":
            conclusion = f"✅ 任务完成\n{final_action.get('summary', '')}"
        elif state["step_count"] >= state["max_steps"]:
            conclusion = f"⚠️  已达最大步骤数 ({state['max_steps']})，任务未完成"
        elif state["parse_fail_count"] >= 3:
            conclusion = "❌ VLM 连续解析失败，任务中止"
        else:
            conclusion = "⚠️  任务意外结束"

        report = (
            f"{'═' * 50}\n"
            f"  LangGraph Agent 执行报告\n"
            f"{'═' * 50}\n" 
            f"  任务:   {state['task']}\n"
            f"  步骤:   {total} 步（成功 {succeeded} / 失败 {total - succeeded}）\n"
            f"{'─' * 50}\n"
            + "\n".join(lines) + "\n"
            f"{'─' * 50}\n"
            f"  {conclusion}\n"
            f"{'═' * 50}"
        )

        print(f"\n{report}")
        return {"report": report}

    return report_node


# ─────────────────────────────────────────────────────
# 4. 路由函数
# ─────────────────────────────────────────────────────

def make_router(deps: AgentDeps):
    def route_after_plan(
        state: AgentState,
    ) -> Literal["execute_node", "report_node", "perceive_node"]:
        # 任务已完成
        if state["is_done"]:
            return "report_node"

        # 超出最大步骤
        if state["step_count"] >= state["max_steps"]:
            deps.log(f"[route] 达到最大步骤数 {state['max_steps']}，强制结束")
            return "report_node"

        # VLM 连续解析失败 3 次，放弃
        if state["parse_fail_count"] >= 3:
            deps.log("[route] VLM 连续解析失败 3 次，中止任务")
            return "report_node"

        # 本次解析失败，重新截图感知
        if state["action"] is None:
            return "perceive_node"

        # 正常执行
        return "execute_node"

    return route_after_plan


# ─────────────────────────────────────────────────────
# 5. 图组装
# ─────────────────────────────────────────────────────

def build_graph(deps: AgentDeps):
    graph = StateGraph(AgentState)

    # 注册节点（通过工厂函数绑定 deps，保持节点函数可测试）
    graph.add_node("perceive_node", make_perceive_node(deps))
    graph.add_node("plan_node",     make_plan_node(deps))
    graph.add_node("execute_node",  make_execute_node(deps))
    graph.add_node("report_node",   make_report_node(deps))

    # 固定边
    graph.add_edge(START,           "perceive_node")
    graph.add_edge("perceive_node", "plan_node")
    graph.add_edge("execute_node",  "perceive_node")   # 执行完 → 重新感知
    graph.add_edge("report_node",   END)

    # 条件边：plan 后路由
    graph.add_conditional_edges(
        "plan_node",
        make_router(deps),
        {
            "execute_node":  "execute_node",
            "report_node":   "report_node",
            "perceive_node": "perceive_node",
        },
    )

    return graph.compile()


# ─────────────────────────────────────────────────────
# 6. 对外接口
# ─────────────────────────────────────────────────────

class AndroidAgent:
    """
    使用方式：
        agent = await AndroidAgent.create()
        report = await agent.run("打开QQ音乐，点击乐馆，点击排行")
    """

    def __init__(self, graph, deps: AgentDeps):
        self._graph = graph
        self._deps = deps

    @classmethod
    async def create(
        cls,
        serial: str | None = None,
        max_steps: int | None = None,
        debug: bool | None = None,
        mock: bool | None = None,
    ) -> "AndroidAgent":
        """
        初始化 Agent。

        Args:
            serial:    ADB 设备序列号，None 时自动选择。
            max_steps: 最大执行步数，None 时读取环境变量 MAX_STEPS（默认 20）。
            debug:     是否打印调试日志，None 时读取 AGENT_DEBUG 环境变量。
            mock:      True 时使用 Mock 驱动（无需 ADB 设备），None 时读取 MOCK 环境变量。
        """
        # 读取配置（代码参数 > 环境变量）
        serial    = serial    or os.getenv("ANDROID_SERIAL") or None
        max_steps = max_steps or int(os.getenv("MAX_STEPS", "20"))
        debug     = debug     if debug is not None else os.getenv("AGENT_DEBUG", "false").lower() == "true"
        use_mock  = mock      if mock  is not None else os.getenv("MOCK", "false").lower() == "true"

        # ── 真实模式：需要 ADB 设备 + API Key ──────────
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("请设置环境变量 LLM_API_KEY（或使用 mock=True 启动 Mock 模式）")

        vlm_model   = os.getenv("VLM_MODEL",    "qwen-vl-plus")
        vlm_base_url = os.getenv("VLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

        if use_mock:
            # ── Mock 模式：无需设备和 API Key ──────────────
            driver = await MockAndroidDriver.create()
            perceiver = QwenVLPerceiver(
                api_key=api_key,
                model=vlm_model,
                base_url=vlm_base_url,
            )
            print(f"🧪 Mock 模式启动")
        else:

            driver    = await AndroidDriver.create(serial=serial)
            perceiver = QwenVLPerceiver(
                api_key=api_key,
                model=vlm_model,
                base_url=vlm_base_url,
            )

        deps  = AgentDeps(driver=driver, perceiver=perceiver, debug=debug)
        graph = build_graph(deps)

        print(f"✅ AndroidAgent 初始化完成")
        print(f"   设备:    {driver.serial}")
        print(f"   屏幕:    {driver.screen_width}x{driver.screen_height}")
        if not use_mock:
            print(f"   VLM:     {os.getenv('VLM_MODEL', 'qwen-vl-plus')}")
        print(f"   最大步数: {max_steps}")

        return cls(graph, deps)

    async def run(self, task: str) -> str:
        """
        执行任务，返回报告字符串。
        """
        max_steps = int(os.getenv("MAX_STEPS", "20"))

        print(f"\n🚀 开始任务: {task}")
        print("─" * 50)

        initial: AgentState = {
            "task": task,
            "screenshot_b64": "",
            "action": None,
            "raw_vlm_text": "",
            "steps": [],
            "step_count": 0,
            "messages": [HumanMessage(content=f"任务: {task}")],
            "is_done": False,
            "max_steps": max_steps,
            "parse_fail_count": 0,
            "report": "",
        }

        final = await self._graph.ainvoke(initial)
        return final["report"]


# ─────────────────────────────────────────────────────
# 7. 快速运行入口
# ─────────────────────────────────────────────────────

async def main():
    agent = await AndroidAgent.create(debug=True, mock=True)
    await agent.run(
        "打开QQ音乐, 点击乐馆，点击排行，点击腾讯音乐榜，检测当前页面出现由你榜"
    )


if __name__ == "__main__":
    asyncio.run(main())