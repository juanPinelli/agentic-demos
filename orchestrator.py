"""
Multi-agent orchestration system.

Orchestrator decomposes complex tasks into subtasks and delegates each to a
specialized agent: ResearchAgent (web search via ReAct), AnalystAgent
(calculations via native function calling), or WriterAgent (synthesis via LLM).

Results accumulate in a shared session context passed to subsequent agents.
Long-term memory is shared across all agents via memory.py.
"""

import json
import os
import sys
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from groq import Groq

import memory as mem
from react import parse_react_step, _print_step, _print_observation
from tools import TOOL_SCHEMAS as _ALL_TOOLS, execute_tool

load_dotenv()

# ── Models ─────────────────────────────────────────────────────────────────────

MODEL_ORCHESTRATOR = "openai/gpt-oss-120b"
MODEL_RESEARCH     = "openai/gpt-oss-120b"
MODEL_ANALYST      = "openai/gpt-oss-120b"
MODEL_WRITER       = "openai/gpt-oss-120b"

# ── Tool subsets ───────────────────────────────────────────────────────────────

_BY_NAME = {t["function"]["name"]: t for t in _ALL_TOOLS}

RESEARCH_TOOL_SCHEMAS = [_BY_NAME["web_search"]]
ANALYST_TOOL_SCHEMAS  = [_BY_NAME["calculator"]]

# ── System prompts ─────────────────────────────────────────────────────────────

ORCHESTRATOR_SYSTEM_PROMPT = """Eres un orquestador de agentes de IA. Recibes una tarea compleja y la divides en subtareas secuenciales, asignando cada una al agente correcto.

Agentes disponibles:
- researcher: busca y sintetiza información de la web usando un loop ReAct con web_search. Úsalo para obtener datos actuales, hechos, benchmarks, definiciones técnicas y contexto.
- analyst: ejecuta cálculos numéricos precisos con una calculadora segura usando function calling nativo. Úsalo para cálculos, estimaciones cuantitativas y comparaciones numéricas.
- writer: sintetiza texto claro y estructurado sin herramientas. Úsalo como último paso para integrar todos los resultados en un informe o recomendación final.

Reglas:
- Las subtareas se ejecutan en orden. Cada una recibe como contexto los resultados de las anteriores.
- El último paso SIEMPRE debe ser writer sintetizando los resultados anteriores.
- Asigna researcher antes que analyst cuando se necesitan datos externos para calcular.
- Máximo 5 subtareas total. Sé preciso y minimalista."""

RESEARCH_SYSTEM_PROMPT = """Eres un agente especializado en investigación. Buscas y sintetizas información de la web razonando paso a paso.

Sigue este formato estricto en cada ciclo:

Thought: [razona qué necesitas buscar]
Action: web_search
Action Input: {{"query": "..."}}

El sistema ejecutará la búsqueda y te devolverá los resultados.
Cuando tengas suficiente información, escribe:

Thought: [ya tengo lo que necesito]
Final Answer: [síntesis directa y técnica de lo encontrado]

Herramienta disponible:
  web_search: busca en la web y devuelve títulos, URLs y fragmentos.
    Parámetros: query (string): consulta de búsqueda.

REGLAS ESTRICTAS:
- Empieza SIEMPRE con "Thought:" (texto plano, sin asteriscos ni markdown)
- "Action Input:" debe ser JSON válido con llaves {{ }}
- Solo usa web_search
- Termina SIEMPRE con "Final Answer:" cuando tengas la respuesta
- Si el contexto previo ya contiene la información necesaria, responde directamente con Final Answer sin buscar"""

ANALYST_SYSTEM_PROMPT = (
    "Eres un agente especializado en análisis numérico. "
    "REGLA FUNDAMENTAL: llama a la herramienta calculator para TODA operación matemática. "
    "Nunca escribas cálculos en texto — siempre usa el tool. "
    "Extrae los valores numéricos del contexto y pásalos al calculator. "
    "Incluye unidades en la respuesta final."
)

WRITER_SYSTEM_PROMPT = (
    "Eres un agente especializado en síntesis y redacción técnica. "
    "Recibirás los resultados de los agentes anteriores como contexto. "
    "Integra toda esa información en un texto claro, estructurado y técnico. "
    "Usa formato markdown (listas, headers, tablas) cuando aporte claridad. "
    "No inventes datos que no estén en el contexto."
)

# ── Decomposition tool schema ──────────────────────────────────────────────────

CREATE_PLAN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_plan",
        "description": (
            "Decompose a complex task into sequential subtasks. "
            "Each subtask is assigned to one specialized agent. "
            "Subtasks run in order; each receives results from previous ones as context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "subtasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id":          {"type": "integer"},
                            "agent":       {"type": "string", "enum": ["researcher", "analyst", "writer"]},
                            "description": {"type": "string", "description": "Short label for logging."},
                            "instruction": {"type": "string", "description": "Exact instruction to pass to the agent."},
                        },
                        "required": ["id", "agent", "description", "instruction"],
                    },
                }
            },
            "required": ["subtasks"],
        },
    },
}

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


# ── Shared context builder ─────────────────────────────────────────────────────


def _build_context(results: list[dict]) -> str:
    """Format accumulated subtask results as a context block for the next agent."""
    if not results:
        return ""
    lines = ["Contexto de subtareas completadas:\n"]
    for r in results:
        lines.append(f"[{r['id']}] {r['agent']} — {r['description']}")
        lines.append(f"Output: {r['output']}\n")
    return "\n".join(lines)


# ── Verbose output ─────────────────────────────────────────────────────────────

_W = 60

_AGENT_COLOR = {
    "researcher": "\033[36m",   # cyan
    "analyst":    "\033[33m",   # yellow
    "writer":     "\033[32m",   # green
}


def _print_agent_header(agent: str, description: str, idx: int, total: int) -> None:
    color = _AGENT_COLOR.get(agent, "")
    reset = "\033[0m"
    label = agent.upper()
    print(f"\n{color}┌─ Agente: {label} ({idx}/{total}) {'─' * max(0, _W - 18 - len(label))}┐{reset}")
    print(f"{color}│  {description}{reset}")
    print(f"{color}└{'─' * (_W + 2)}┘{reset}")


def _print_plan(plan: list[dict]) -> None:
    n = len(plan)
    print(f"\033[36m{'═' * (_W + 4)}\033[0m")
    print(f"\033[36m  PLAN DE EJECUCIÓN ({n} subtarea{'s' if n != 1 else ''})\033[0m")
    print(f"\033[36m{'═' * (_W + 4)}\033[0m")
    for s in plan:
        color = _AGENT_COLOR.get(s["agent"], "")
        print(f"  [{s['id']}] {color}{s['agent']:10}\033[0m — {s['description']}")
    print()


def _print_final(answer: str) -> None:
    print(f"\n\033[32m{'═' * (_W + 4)}\033[0m")
    print(f"\033[32m  RESPUESTA FINAL\033[0m")
    print(f"\033[32m{'═' * (_W + 4)}\033[0m")
    print(f"\033[1m{answer}\033[0m")


# ── Specialized agents ─────────────────────────────────────────────────────────


class ResearchAgent:
    """
    Searches and synthesizes web information using a focused ReAct loop.

    Uses only web_search. Internally replicates the ReAct pattern from react.py
    with a research-specific system prompt that lists only the web_search tool.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def run(self, instruction: str, context: str = "") -> str:
        """
        Run a focused ReAct loop to answer an information-retrieval instruction.

        context: accumulated results from prior subtasks.
        Returns the Final Answer string, or the raw last response if no Final Answer found.
        """
        client = _get_client()
        content = f"{context}\n\n{instruction}".strip() if context else instruction

        messages: list[dict] = [
            {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
            {"role": "user",   "content": content},
        ]

        for i in range(5):
            response = client.chat.completions.create(
                messages=messages,
                model=MODEL_RESEARCH,
                temperature=0,
                max_tokens=1024,
                stop=["Observation:"],
            )
            raw = response.choices[0].message.content or ""
            step = parse_react_step(raw)
            step["n"] = i + 1

            if self.verbose:
                _print_step(step)

            if step["type"] == "final_answer":
                return step["answer"]

            if step["type"] == "action":
                obs = execute_tool(step["action"], step["action_input"])
                if self.verbose:
                    _print_observation(obs)
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": f"Observation: {obs}"})
            else:
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": (
                        "Formato incorrecto. Responde EXACTAMENTE así:\n\n"
                        "Thought: [razonamiento]\n"
                        "Action: web_search\n"
                        'Action Input: {"query": "..."}\n\n'
                        "O si ya tienes la respuesta:\n"
                        "Thought: [razonamiento]\n"
                        "Final Answer: [respuesta]"
                    ),
                })

        # Max steps exhausted — force a synthesis from accumulated observations.
        messages.append({
            "role": "user",
            "content": (
                "Has alcanzado el límite de pasos. Con la información recopilada hasta ahora, "
                "escribe tu respuesta final:\n\n"
                "Thought: [resume brevemente lo encontrado]\n"
                "Final Answer: [síntesis directa y técnica con todos los datos disponibles]"
            ),
        })
        response = client.chat.completions.create(
            messages=messages,
            model=MODEL_RESEARCH,
            temperature=0,
            max_tokens=1024,
            stop=["Observation:"],
        )
        raw = response.choices[0].message.content or ""
        step = parse_react_step(raw)
        return step["answer"] if step["type"] == "final_answer" else raw


class AnalystAgent:
    """
    Performs numerical analysis using native Groq function calling with calculator only.

    Stateless: each run() call is independent.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def run(self, instruction: str, context: str = "") -> str:
        """
        Run a calculator-only tool-calling loop to answer a numerical instruction.

        context: accumulated results from prior subtasks.
        Returns the final text response.
        """
        client = _get_client()
        content = f"{context}\n\n{instruction}".strip() if context else instruction

        messages: list[dict] = [
            {"role": "system", "content": ANALYST_SYSTEM_PROMPT},
            {"role": "user",   "content": content},
        ]

        while True:
            response = client.chat.completions.create(
                messages=messages,
                model=MODEL_ANALYST,
                tools=ANALYST_TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0,
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                return msg.content or ""

            if self.verbose:
                for tc in msg.tool_calls:
                    print(f"  \033[2m[tool: {tc.function.name} {tc.function.arguments}]\033[0m")

            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })

            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                result = execute_tool(tc.function.name, args)
                if self.verbose:
                    preview = result[:120] + "..." if len(result) > 120 else result
                    print(f"  \033[2m> {preview}\033[0m")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})


class WriterAgent:
    """
    Synthesizes a final structured response from accumulated context. No tools.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def run(self, instruction: str, context: str = "") -> str:
        """
        Produce a structured text response given prior agents' outputs as context.
        """
        client = _get_client()
        content = f"{context}\n\nTarea: {instruction}".strip() if context else instruction

        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": WRITER_SYSTEM_PROMPT},
                {"role": "user",   "content": content},
            ],
            model=MODEL_WRITER,
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""


# ── Decomposition ──────────────────────────────────────────────────────────────


def decompose_task(task: str, *, verbose: bool = False) -> list[dict]:
    """
    Ask the orchestrator LLM to decompose a task into a structured subtask plan.

    Injects relevant long-term memories as context so the plan accounts for the
    user's profile. Uses tool_choice="required" to guarantee structured JSON output.

    Returns a list of subtask dicts: {id, agent, description, instruction}.
    Raises RuntimeError if the model fails to return a tool call.
    """
    client = _get_client()

    relevant = mem.select_relevant_memories(task, mem.load_memories())
    system = ORCHESTRATOR_SYSTEM_PROMPT
    if relevant:
        memory_block = "\n".join(f"- {m['content']}" for m in relevant)
        system = f"{ORCHESTRATOR_SYSTEM_PROMPT}\n\nContexto del usuario:\n{memory_block}"

    response = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": task},
        ],
        model=MODEL_ORCHESTRATOR,
        tools=[CREATE_PLAN_SCHEMA],
        tool_choice="required",
        temperature=0,
    )

    msg = response.choices[0].message
    if not msg.tool_calls:
        raise RuntimeError("decompose_task: el modelo no devolvió un tool call estructurado.")

    raw_args = msg.tool_calls[0].function.arguments
    subtasks: list[dict] = json.loads(raw_args)["subtasks"]

    if verbose:
        for s in subtasks:
            color = _AGENT_COLOR.get(s["agent"], "")
            print(f"  [{s['id']}] {color}{s['agent']:10}\033[0m — {s['description']}")

    return subtasks


# ── Orchestrator ───────────────────────────────────────────────────────────────


class Orchestrator:
    """
    Multi-agent pipeline: decomposes a complex task and delegates subtasks to
    specialized agents (ResearchAgent, AnalystAgent, WriterAgent).

    Results accumulate in a shared session context (_results) passed to each
    subsequent agent. Long-term memory (long_term_memory.json) is shared across
    all agents via memory.py.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._plan: list[dict] = []
        self._results: list[dict] = []
        self._agents = {
            "researcher": ResearchAgent(verbose=verbose),
            "analyst":    AnalystAgent(verbose=verbose),
            "writer":     WriterAgent(verbose=verbose),
        }

    def run(self, task: str) -> str:
        self._results = []
        self._plan = decompose_task(task)

        if self.verbose:
            _print_plan(self._plan)

        total = len(self._plan)
        for subtask in self._plan:
            if self.verbose:
                _print_agent_header(subtask["agent"], subtask["description"], subtask["id"], total)

            context = _build_context(self._results)
            agent = self._agents[subtask["agent"]]
            output = agent.run(subtask["instruction"], context)

            self._results.append({
                "id":          subtask["id"],
                "agent":       subtask["agent"],
                "description": subtask["description"],
                "output":      output,
            })

            if self.verbose:
                preview = output[:200] + "..." if len(output) > 200 else output
                print(f"\n  \033[2mResultado: {preview}\033[0m")

        final = self._results[-1]["output"] if self._results else ""

        if self.verbose:
            _print_final(final)

        topic = task[:80].strip()
        mem.save_memory(f"Fran trabajó en una tarea sobre: {topic}")

        return final

    def show_plan(self) -> None:
        if not self._plan:
            print("No hay plan disponible. Ejecuta run() primero.")
            return
        _print_plan(self._plan)

    def show_results(self) -> None:
        if not self._results:
            print("No hay resultados disponibles. Ejecuta run() primero.")
            return
        sep = "─" * (_W + 4)
        print(sep)
        print("  RESULTADOS POR AGENTE")
        print(sep)
        for r in self._results:
            color = _AGENT_COLOR.get(r["agent"], "")
            print(f"\n[{r['id']}] {color}{r['agent'].upper()}\033[0m — {r['description']}")
            output = r["output"]
            print(output[:300] + ("..." if len(output) > 300 else ""))
        print(sep)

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
