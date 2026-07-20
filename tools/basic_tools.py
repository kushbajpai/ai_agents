"""Example tools. A tool = a function + a schema describing its arguments."""

from __future__ import annotations
import ast
import operator as op

from agent.harness import Tool


# ---- A SAFE calculator (never use eval() on model output!) ----------------
# Interview point: eval() on LLM output is a remote-code-execution hole.
# We whitelist operations with the ast module instead.
_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
    ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")
    return str(_safe_eval(tree.body))


def web_search(query: str) -> str:
    # Stub. Swap in a real search API later.
    return f"[stub search results for: {query!r}]"


CALCULATOR = Tool(
    name="calculator",
    description="Evaluate a basic arithmetic expression, e.g. '2 * (3 + 4)'.",
    func=calculator,
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
    },
)

WEB_SEARCH = Tool(
    name="web_search",
    description="Search the web for a query and return a text snippet.",
    func=web_search,
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)
