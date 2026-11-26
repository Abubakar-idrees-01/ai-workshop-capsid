"""A minimal AI agent: Claude + two tools + the agent loop, written out by hand.

Run:  python agent.py "What is 17.5% of 2340, and what time is it?"
"""

import ast
import operator
import sys
from datetime import datetime

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from .env
client = anthropic.Anthropic()
MODEL = "claude-opus-5-5"

# --- 1. Tools: plain Python functions -------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression: str) -> str:
    """Safely evaluate arithmetic like '2340 * 0.175' (no eval())."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / ** are allowed")
    return str(ev(ast.parse(expression, mode="eval").body))


def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


TOOL_FUNCTIONS = {"calculator": calculator, "get_current_time": get_current_time}

# --- 2. Tool descriptions: what Claude sees --------------------------------

TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression. Use for any maths.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. '2340 * 0.175'"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_current_time",
        "description": "Get the current local date and time.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
]

# --- 3. The agent loop: think -> act -> observe -> repeat ------------------


def run_agent(task: str) -> str:
    messages = [{"role": "user", "content": task}]
    while True:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system="You are a helpful assistant. Use the tools when they help.",
            tools=TOOLS,
            messages=messages,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if Claude declines, the API retries on a fallback model
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            return "[Claude declined this request]"
        if response.stop_reason == "pause_turn":
            continue
        if response.stop_reason != "tool_use":  # end_turn / max_tokens: we're done
            return "".join(b.text for b in response.content if b.type == "text")

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [tool] {block.name}({block.input})")
            try:
                result, is_error = TOOL_FUNCTIONS[block.name](**block.input), False
            except Exception as e:  # send errors back so Claude can recover
                result, is_error = f"Error: {e}", True
            print(f"  [result] {result}")
            tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                 "content": result, "is_error": is_error})
        messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "What is 17.5% of 2340, and what time is it right now?"
    print(f"Task: {task}\n")
    print(run_agent(task))
