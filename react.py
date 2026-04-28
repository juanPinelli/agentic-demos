"""
ReAct agent — Reasoning + Acting.

The agent works in explicit cycles: Thought → Action → Action Input → Observation → repeat.
The reasoning scratchpad is fully visible, making every decision auditable.

Tools and long-term memory are reused from tools.py and memory.py.
"""

import json
import os
import re
import sys
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from groq import Groq

import memory as mem
from tools import execute_tool, TOOL_SCHEMAS

load_dotenv()

MODEL_MAIN = "openai/gpt-oss-120b"
MAX_STEPS = 8

# ── Tool description (text format, for the system prompt) ─────────────────────


def _tools_description() -> str:
    lines = []
    for t in TOOL_SCHEMAS:
        fn = t["function"]
        params = fn["parameters"]["properties"]
        if params:
            param_desc = ", ".join(
                f'{k} ({v.get("type", "str")}): {v.get("description", "")}'
                for k, v in params.items()
            )
        else:
            param_desc = "sin parámetros — usa {}"
        lines.append(f"  {fn['name']}: {fn['description']}")
        lines.append(f"    Parámetros: {param_desc}")
    return "\n".join(lines)


# ── System prompt ─────────────────────────────────────────────────────────────

REACT_SYSTEM_PROMPT = """Eres un agente que resuelve tareas razonando paso a paso.

Sigue este formato estricto en cada ciclo:

Thought: [razona qué necesitas saber o hacer a continuación]
Action: [nombre_herramienta]
Action Input: {{"key": "value"}}

El sistema ejecutará la herramienta y te devolverá la observación.
Repite Thought/Action/Action Input tantos ciclos como necesites.
Cuando tengas toda la información, escribe:

Thought: [ya tengo lo que necesito para responder]
Final Answer: [respuesta completa al usuario]

Herramientas disponibles:
{tools}

REGLAS ESTRICTAS:
- Empieza SIEMPRE con "Thought:"
- "Action Input:" debe ser JSON válido con llaves {{ }}
- Solo usa herramientas de la lista de arriba
- Termina SIEMPRE con "Final Answer:" cuando tengas la respuesta
""".format(
    tools=_tools_description()
)


# ── Parser ────────────────────────────────────────────────────────────────────

_ACTION_RE = re.compile(r"Action:\s*(\w+)", re.IGNORECASE)
_THOUGHT_RE = re.compile(
    r"Thought:\s*(.+?)(?=\n(?:Action|Final Answer)|\Z)", re.IGNORECASE | re.DOTALL
)
_FINAL_RE = re.compile(r"Final Answer:\s*(.+)", re.IGNORECASE | re.DOTALL)


def _extract_json(text: str) -> dict:
    """Extract the first valid JSON object from text using brace matching."""
    start = text.find("{")
    if start == -1:
        return {}
    depth = 0
    for i, c in enumerate(text[start:], start):
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return {}
    return {}


def parse_react_step(text: str) -> dict:
    """
    Parse one ReAct generation from the model.

    Returns a dict with:
      type:         "action" | "final_answer" | "unknown"
      thought:      str
      action:       str (if type == "action")
      action_input: dict (if type == "action")
      answer:       str (if type == "final_answer")
      raw:          original text
    """
    text = text.strip()
    result: dict = {"raw": text}

    thought_m = _THOUGHT_RE.search(text)
    result["thought"] = thought_m.group(1).strip() if thought_m else ""

    final_m = _FINAL_RE.search(text)
    if final_m:
        result["type"] = "final_answer"
        result["answer"] = final_m.group(1).strip()
        return result

    action_m = _ACTION_RE.search(text)
    if action_m:
        result["type"] = "action"
        result["action"] = action_m.group(1).strip()
        input_idx = text.lower().find("action input:")
        result["action_input"] = _extract_json(text[input_idx:]) if input_idx != -1 else {}
        return result

    result["type"] = "unknown"
    return result


# ── Verbose output ─────────────────────────────────────────────────────────────

_W = 60


def _print_step(step: dict) -> None:
    n = step.get("n", "?")
    if step["type"] == "final_answer":
        print(f"\033[32m{'─' * (_W + 4)}\033[0m")
        print(f"\033[32m  ✓ Final Answer\033[0m")
        print(f"\033[32m{'─' * (_W + 4)}\033[0m")
        if step.get("thought"):
            print(f"  \033[2mThought: {step['thought']}\033[0m")
        print(f"\033[1m{step['answer']}\033[0m")
        return

    if step["type"] == "action":
        print(f"\033[36m  Paso {n}\033[0m")
        if step.get("thought"):
            for line in step["thought"].splitlines():
                print(f"  \033[2m💭 {line}\033[0m")
        args_str = json.dumps(step["action_input"], ensure_ascii=False)
        print(f"  \033[33m⚡ Action:\033[0m {step['action']}  \033[2m{args_str}\033[0m")


def _print_observation(obs: str) -> None:
    preview = obs[:200] + ("..." if len(obs) > 200 else "")
    print(f"  \033[2m🔭 Obs: {preview}\033[0m\n")


# ── Groq client (lazy singleton) ───────────────────────────────────────────────

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in environment or .env file.")
        _client = Groq(api_key=api_key)
    return _client


# ── ReAct loop ────────────────────────────────────────────────────────────────


def react_loop(
    question: str,
    *,
    memory_context: str = "",
    verbose: bool = True,
    max_steps: int = MAX_STEPS,
) -> tuple[str, list[dict]]:
    """
    Run the ReAct reasoning loop for a question.

    Cycles Thought → Action → Observation until the model emits Final Answer.
    Uses stop=["Observation:"] so the model pauses and we inject the real tool result.

    Returns:
        answer:     the Final Answer string
        scratchpad: list of step dicts (type, thought, action, action_input, observation)
    """
    client = _get_client()
    content = f"{memory_context}\n\n{question}".strip() if memory_context else question

    messages: list[dict] = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    scratchpad: list[dict] = []

    for i in range(max_steps):
        response = client.chat.completions.create(
            messages=messages,
            model=MODEL_MAIN,
            temperature=0,
            max_tokens=512,
            stop=["Observation:"],
        )

        raw = response.choices[0].message.content or ""
        step = parse_react_step(raw)
        step["n"] = i + 1
        scratchpad.append(step)

        if verbose:
            _print_step(step)

        if step["type"] == "final_answer":
            return step["answer"], scratchpad

        if step["type"] == "action":
            obs = execute_tool(step["action"], step["action_input"])
            step["observation"] = obs

            if verbose:
                _print_observation(obs)

            # Append model's reasoning turn, then inject observation as user turn
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Observation: {obs}"})
        else:
            if verbose:
                print(f"\033[33m[!] Paso {i + 1}: formato incorrecto, reintentando...\033[0m")
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    "Formato incorrecto. Responde EXACTAMENTE así:\n\n"
                    "Thought: [tu razonamiento]\n"
                    "Action: [nombre_herramienta]\n"
                    "Action Input: {\"key\": \"value\"}\n\n"
                    "O si ya tienes la respuesta:\n"
                    "Thought: [tu razonamiento]\n"
                    "Final Answer: [respuesta]"
                ),
            })

    return "Máximo de pasos alcanzado sin respuesta final.", scratchpad


# ── Scratchpad display ─────────────────────────────────────────────────────────


def print_scratchpad(scratchpad: list[dict]) -> None:
    """Pretty-print the full reasoning chain after execution."""
    sep = "─" * (_W + 4)
    print(sep)
    print("  SCRATCHPAD")
    print(sep)
    for step in scratchpad:
        n = step.get("n", "?")
        if step.get("thought"):
            print(f"\nThought ({n}): {step['thought']}")
        if step["type"] == "action":
            print(f"Action:       {step['action']}")
            print(f"Action Input: {json.dumps(step['action_input'], ensure_ascii=False)}")
            if "observation" in step:
                obs = step["observation"]
                print(f"Observation:  {obs[:300]}{'...' if len(obs) > 300 else ''}")
        elif step["type"] == "final_answer":
            print(f"\nFinal Answer: {step['answer']}")
    print(sep)


# ── ReActAgent ─────────────────────────────────────────────────────────────────


class ReActAgent:
    """
    Agent using the ReAct (Reasoning + Acting) pattern.

    Cycles Thought → Action → Observation until it has a Final Answer.
    The reasoning scratchpad is logged in real time (verbose=True) and
    accessible via show_scratchpad() after each query.

    Long-term memory is injected as context before each query (retrieved via
    select_relevant_memories) and can be saved mid-reasoning via the save_memory tool.
    """

    def __init__(self, verbose: bool = True, max_steps: int = MAX_STEPS):
        self.verbose = verbose
        self.max_steps = max_steps
        self.last_scratchpad: list[dict] = []

    def send(self, question: str) -> str:
        relevant = mem.select_relevant_memories(question, mem.load_memories())
        memory_context = ""
        if relevant:
            memory_context = "Contexto del usuario (memoria):\n" + "\n".join(
                f"- {m['content']}" for m in relevant
            )

        answer, scratchpad = react_loop(
            question,
            memory_context=memory_context,
            verbose=self.verbose,
            max_steps=self.max_steps,
        )
        self.last_scratchpad = scratchpad

        if not self.verbose:
            print(answer)

        return answer

    def show_scratchpad(self) -> None:
        if not self.last_scratchpad:
            print("No hay scratchpad disponible.")
            return
        print_scratchpad(self.last_scratchpad)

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
