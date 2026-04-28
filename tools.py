"""
Tool-use agent with native Groq function calling and memory integration.

Tools: web_search, calculator, get_datetime, read_file, save_memory.
Long-term memory is handled via memory.py (select_relevant_memories + save_memory).
"""

import ast
import json
import math
import operator
import os
import sys
from datetime import datetime
from typing import Any, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from ddgs import DDGS
from groq import Groq

import memory as mem

load_dotenv()

MODEL_MAIN = "meta-llama/llama-4-scout-17b-16e-instruct"

AGENT_SYSTEM_PROMPT = (
    "Eres un asistente con acceso a herramientas externas. "
    "Úsalas cuando necesites datos actuales, calcular, leer archivos o guardar información del usuario. "
    "Cuando el usuario comparta algo importante sobre sí mismo, llama a save_memory para preservarlo entre sesiones. "
    "Responde siempre de forma directa y concisa."
)

# ── Tool schemas ───────────────────────────────────────────────────────────────

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Returns titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a mathematical expression safely. "
                "Supports +, -, *, /, **, %, // and functions: "
                "sqrt, log, log10, sin, cos, tan, abs, round, min, max. Constants: pi, e."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression, e.g. '2 ** 10' or 'sqrt(144) + pi'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Return the current date and time including day of week.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the text content of a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative or absolute path to the file.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": (
                "Persist a fact about the user to long-term memory so it's available in future sessions. "
                "Write in third person, e.g. 'Fran is a mechanical engineer specialized in CFD'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Short fact about the user, written in third person.",
                    }
                },
                "required": ["content"],
            },
        },
    },
]

# ── Tool implementations ───────────────────────────────────────────────────────


def web_search(query: str, max_results: int = 5) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        return "\n\n".join(
            f"Title: {r['title']}\nURL: {r['href']}\n{r['body']}"
            for r in results
        )
    except Exception as e:
        return f"Search error: {e}"


_SAFE_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_SAFE_NAMES: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_NAMES.get(node.func.id)
        if fn is None:
            raise ValueError(f"Function '{node.func.id}' not allowed.")
        return fn(*[_eval_node(a) for a in node.args])
    if isinstance(node, ast.Name):
        val = _SAFE_NAMES.get(node.id)
        if val is None:
            raise ValueError(f"Name '{node.id}' not allowed.")
        return val
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree.body)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def get_datetime() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")


def read_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"File not found: {path}"
    except PermissionError:
        return f"Permission denied: {path}"
    except Exception as e:
        return f"Error reading file: {e}"


def _save_memory_tool(content: str) -> str:
    entry = mem.save_memory(content)
    if not entry:
        return f"Duplicate or empty, not saved: {content}"
    forgotten = mem.consolidate_memories([entry])
    result = f"Saved (id={entry['id']}): {content}"
    if forgotten:
        result += f". Removed obsolete entries: {forgotten}"
    return result


_DISPATCH: dict[str, Any] = {
    "web_search": lambda a: web_search(a["query"]),
    "calculator": lambda a: calculator(a["expression"]),
    "get_datetime": lambda _: get_datetime(),
    "read_file": lambda a: read_file(a["path"]),
    "save_memory": lambda a: _save_memory_tool(a["content"]),
}


def execute_tool(name: str, args: dict) -> str:
    fn = _DISPATCH.get(name)
    if fn is None:
        return f"Unknown tool: '{name}'"
    return fn(args)


# ── Groq client ────────────────────────────────────────────────────────────────

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in environment or .env file.")
        _client = Groq(api_key=api_key)
    return _client


# ── Tool-calling loop ──────────────────────────────────────────────────────────


def _tool_loop(messages: list[dict], verbose: bool = True) -> str:
    client = _get_client()

    while True:
        response = client.chat.completions.create(
            messages=messages,
            model=MODEL_MAIN,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )

        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content or ""

        if verbose:
            for tc in msg.tool_calls:
                print(f"  \033[2m[tool: {tc.function.name} {tc.function.arguments}]\033[0m")

        messages.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = execute_tool(tc.function.name, args)
            if verbose:
                preview = result[:120] + "..." if len(result) > 120 else result
                print(f"  \033[2m> {preview}\033[0m")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )


# ── ToolAgent ──────────────────────────────────────────────────────────────────


class ToolAgent:
    """
    Agent with native Groq function calling and persistent memory.

    Short-term memory  — conversation_history: resets each session.
    Long-term memory   — long_term_memory.json via memory.py: persists across sessions.
                         Saved when the LLM explicitly calls save_memory tool.
                         Consolidated automatically after each save.
                         Retrieved via LLM-based relevance selection per message.
    """

    def __init__(self, verbose: bool = True):
        self.conversation_history: list[dict] = []
        self.verbose = verbose

    def send(self, message: str) -> str:
        relevant = mem.select_relevant_memories(message, mem.load_memories())
        system = AGENT_SYSTEM_PROMPT
        if relevant:
            memory_block = "\n".join(f"- {m['content']}" for m in relevant)
            system = f"{AGENT_SYSTEM_PROMPT}\n\nMemoria del usuario:\n{memory_block}"

        messages = [
            {"role": "system", "content": system},
            *self.conversation_history,
            {"role": "user", "content": message},
        ]

        response = _tool_loop(messages, verbose=self.verbose)

        self.conversation_history.append({"role": "user", "content": message})
        self.conversation_history.append({"role": "assistant", "content": response})

        print(response)
        return response

    def reset_session(self) -> None:
        self.conversation_history.clear()
        print("Sesión reiniciada. La memoria a largo plazo se conserva.")

    def show_memories(self) -> None:
        memories = mem.load_memories()
        if not memories:
            print("No hay memorias guardadas.")
            return
        print(f"{'ID':<10} {'Fecha':<20} Contenido")
        print("─" * 70)
        for m in memories:
            print(f"{m['id']:<10} {m['timestamp']:<20} {m['content']}")

    def forget(self, memory_id: str) -> None:
        if mem.delete_memory(memory_id):
            print(f"Memoria '{memory_id}' eliminada.")
        else:
            print(f"No se encontró ninguna memoria con id '{memory_id}'.")

    def forget_all(self) -> None:
        mem.clear_memories()
        print("Toda la memoria a largo plazo fue eliminada.")
