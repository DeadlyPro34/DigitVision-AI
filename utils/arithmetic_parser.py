"""Safe restricted arithmetic expression parser (no eval/exec)."""

import ast
import operator
from typing import List, Optional, Tuple

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero is not allowed.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported or invalid expression syntax.")


def safe_evaluate_expression(expr: str) -> Tuple[Optional[float], List[str], Optional[str]]:
    """Safely parse and evaluate an arithmetic expression (+, -, ×, ÷).

    Returns (result, steps, error_message).
    """
    cleaned = expr.strip().replace("×", "*").replace("÷", "/").replace(" ", "")
    if not cleaned:
        return None, [], "Expression is empty."

    allowed_chars = set("0123456789+-*/.=")
    if any(ch not in allowed_chars for ch in cleaned):
        return None, [], "Expression contains unsupported characters."

    try:
        if "=" in cleaned:
            if cleaned.count("=") != 1:
                raise ValueError("Only one equality sign is supported.")
            left_text, right_text = cleaned.split("=", 1)
            if not left_text or not right_text:
                raise ValueError("Both sides of an equation are required.")
            left = _eval_node(ast.parse(left_text, mode="eval"))
            right = _eval_node(ast.parse(right_text, mode="eval"))
            if abs(left - right) > 1e-9:
                return None, [f"Left side: `{left:g}`", f"Right side: `{right:g}`"], "Equation sides do not match."
            result = left
            steps = [f"Left side: `{left:g}`", f"Right side: `{right:g}`", "Equation is balanced."]
            return result, steps, None
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_node(tree)
        steps = [
            f"Normalized expression: `{cleaned}`",
            f"Applied standard arithmetic precedence (`*`, `/` before `+`, `-`)",
            f"Computed result: `{result:g}`",
        ]
        return result, steps, None
    except ZeroDivisionError as exc:
        return None, [], str(exc)
    except Exception:
        return None, [], "Invalid arithmetic expression syntax."
