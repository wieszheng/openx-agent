"""基础工具：计算器、当前时间。"""

from __future__ import annotations

import ast
import datetime as _dt
import operator
from typing import Any

from .base import Tool

# 仅允许的安全运算符，避免 eval 任意代码执行
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持的常量: {node.value!r}")
    if isinstance(node, ast.BinOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        return op(_safe_eval(node.operand))
    raise ValueError(f"不支持的表达式节点: {type(node).__name__}")


class CalculatorTool(Tool):
    name = "calculator"
    description = "计算一个数学表达式，支持 + - * / // % ** 和括号。"
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式，例如 '(2 + 3) * 4'",
            }
        },
        "required": ["expression"],
    }

    def run(self, expression: str, **_: Any) -> str:
        tree = ast.parse(expression, mode="eval")
        return str(_safe_eval(tree))


class CurrentTimeTool(Tool):
    name = "current_time"
    description = "获取当前的本地日期和时间。"
    parameters = {"type": "object", "properties": {}, "required": []}

    def run(self, **_: Any) -> str:
        return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
