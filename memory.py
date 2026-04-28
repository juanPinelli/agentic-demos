"""
Memory management for LLM agents.

Short-term: conversation history (in-session, list of messages).
Long-term:  persistent JSON store; LLM decides what to save via memory_tool_use tags.
            After each save, a consolidation step removes entries made obsolete by new ones.
"""

import json
import os
import re
import uuid
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────

MEMORY_FILE = "long_term_memory.json"
MODEL_MAIN = "openai/gpt-oss-120b"
MODEL_FAST = "llama-3.1-8b-instant"

AGENT_SYSTEM_PROMPT = (
    "Eres un asistente de IA con memoria persistente entre conversaciones. "
    "Cuando el usuario comparta información relevante sobre sí mismo, guárdala al final "
    "de tu respuesta usando este tag (nunca lo menciones al usuario):\n"
    "  memory_tool_use: <frase corta en tercera persona>\n\n"
    "Ejemplos correctos:\n"
    "  memory_tool_use: Fran es ingeniero mecánico especializado en dinámica de fluidos\n"
    "  memory_tool_use: Fran trabaja actualmente en optimización aerodinámica de álabes de turbina\n"
    "  memory_tool_use: Fran prefiere respuestas técnicas y directas\n\n"
    "Usa lenguaje natural, nunca formato key=value ni JSON. "
    "Puedes usar varios tags por respuesta. "
    "Responde siempre de forma amable, directa y concisa."
)

_MEMORY_SELECTION_PROMPT = (
    "Eres un sistema de recuperación de memoria semántica. "
    "Selecciona de la lista qué fragmentos son relevantes o útiles para responder al mensaje del usuario. "
    "Responde SOLO con un JSON array de IDs. Sin texto adicional. "
    'Ejemplo: ["a1b2", "c3d4"]. Si ninguno es relevante: [].'
)

_MEMORY_CONSOLIDATION_PROMPT = (
    "Eres un sistema de gestión de memoria. "
    "Se acaban de guardar nuevos hechos sobre el usuario. "
    "Tu tarea es identificar qué entradas ANTERIORES han quedado obsoletas o contradichas por los nuevos hechos. "
    "Responde SOLO con un JSON array de IDs a eliminar. Sin texto adicional. "
    'Ejemplo: ["a1b2", "c3d4"]. Si ninguna debe eliminarse: [].'
)

# ── Client (lazy singleton) ───────────────────────────────────────────────────

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in environment or .env file.")
        _client = Groq(api_key=api_key)
    return _client


# ── Long-term memory CRUD ─────────────────────────────────────────────────────


def load_memories() -> list[dict]:
    """Load all long-term memories from disk, creating the file if it doesn't exist."""
    if not os.path.exists(MEMORY_FILE):
        _persist([])
        return []
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _persist(memories: list[dict]) -> None:
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memories, f, ensure_ascii=False, indent=2)


def save_memory(content: str) -> Optional[dict]:
    """Append a new memory entry. Returns the entry, or None if duplicate."""
    content = content.strip()
    if not content:
        return None
    memories = load_memories()
    if any(m["content"].lower() == content.lower() for m in memories):
        return None
    entry = {
        "id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "content": content,
    }
    memories.append(entry)
    _persist(memories)
    return entry


def delete_memory(memory_id: str) -> bool:
    """Delete a memory entry by ID. Returns True if found and deleted."""
    memories = load_memories()
    updated = [m for m in memories if m["id"] != memory_id]
    if len(updated) == len(memories):
        return False
    _persist(updated)
    return True


def clear_memories() -> None:
    """Wipe all long-term memories."""
    _persist([])


# ── Response parsing ──────────────────────────────────────────────────────────


def extract_memory_tags(text: str) -> list[str]:
    return [m.strip() for m in re.findall(r"memory_tool_use:\s*(.+)", text)]


def clean_response(text: str) -> str:
    return re.sub(r"\s*memory_tool_use:\s*.+", "", text).strip()


# ── Memory relevance selection ────────────────────────────────────────────────


def select_relevant_memories(query: str, memories: list[dict]) -> list[dict]:
    """Use the fast model to select which memories are relevant to a query."""
    if not memories:
        return []

    memory_list = "\n".join(
        f'  {{"id": "{m["id"]}", "content": "{m["content"]}"}}'
        for m in memories
    )
    response = _get_client().chat.completions.create(
        messages=[
            {"role": "system", "content": _MEMORY_SELECTION_PROMPT},
            {"role": "user", "content": f"Mensaje: {query}\n\nMemoria:\n[\n{memory_list}\n]"},
        ],
        model=MODEL_FAST,
        temperature=0,
        max_tokens=256,
    )
    raw = response.choices[0].message.content.strip()
    try:
        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        ids: list[str] = json.loads(match.group()) if match else []
    except (json.JSONDecodeError, AttributeError):
        ids = []
    return [m for m in memories if m["id"] in set(ids)]


# ── Memory consolidation ──────────────────────────────────────────────────────


def consolidate_memories(new_entries: list[dict]) -> list[str]:
    """
    Given newly saved entries, ask the fast model which existing memories
    are now obsolete or contradicted. Deletes them and returns their IDs.
    """
    all_memories = load_memories()
    new_ids = {e["id"] for e in new_entries}
    old_memories = [m for m in all_memories if m["id"] not in new_ids]

    if not old_memories:
        return []

    new_block = "\n".join(f'- "{e["content"]}"' for e in new_entries)
    old_block = "\n".join(
        f'  {{"id": "{m["id"]}", "content": "{m["content"]}"}}'
        for m in old_memories
    )

    response = _get_client().chat.completions.create(
        messages=[
            {"role": "system", "content": _MEMORY_CONSOLIDATION_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Nuevos hechos guardados:\n{new_block}\n\n"
                    f"Entradas anteriores:\n[\n{old_block}\n]"
                ),
            },
        ],
        model=MODEL_FAST,
        temperature=0,
        max_tokens=256,
    )

    raw = response.choices[0].message.content.strip()
    try:
        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        obsolete_ids: list[str] = json.loads(match.group()) if match else []
    except (json.JSONDecodeError, AttributeError):
        obsolete_ids = []

    forgotten = []
    for memory_id in obsolete_ids:
        if delete_memory(memory_id):
            forgotten.append(memory_id)
    return forgotten


# ── System prompt builder ─────────────────────────────────────────────────────


def build_system_prompt(relevant_memories: list[dict]) -> str:
    if not relevant_memories:
        return AGENT_SYSTEM_PROMPT
    memory_block = "\n".join(f"- {m['content']}" for m in relevant_memories)
    return f"{AGENT_SYSTEM_PROMPT}\n\nMemoria del usuario:\n{memory_block}"


# ── Core chat function ────────────────────────────────────────────────────────


def chat(
    user_message: str,
    conversation_history: list[dict],
    *,
    stream_output: bool = False,
) -> tuple[str, list[str], list[str]]:
    """
    Send a message to the agent with automatic memory injection and consolidation.

    Mutates conversation_history in-place.

    Returns:
        response:  clean assistant response.
        saved:     content strings saved to long-term memory this turn.
        forgotten: IDs removed from long-term memory this turn.
    """
    relevant = select_relevant_memories(user_message, load_memories())
    system = build_system_prompt(relevant)

    messages = [{"role": "system", "content": system}, *conversation_history,
                {"role": "user", "content": user_message}]

    stream = _get_client().chat.completions.create(
        messages=messages,
        model=MODEL_MAIN,
        temperature=0.2,
        max_tokens=1024,
        stream=True,
    )

    raw = ""
    for chunk in stream:
        token = chunk.choices[0].delta.content or ""
        if stream_output:
            print(token, end="", flush=True)
        raw += token

    if stream_output:
        print()

    # Save new memories
    new_entries = []
    for tag in extract_memory_tags(raw):
        entry = save_memory(tag)
        if entry:
            new_entries.append(entry)

    # Remove obsolete memories based on what was just saved
    forgotten = consolidate_memories(new_entries) if new_entries else []

    response = clean_response(raw)
    conversation_history.append({"role": "user", "content": user_message})
    conversation_history.append({"role": "assistant", "content": response})

    return response, [e["content"] for e in new_entries], forgotten


# ── MemoryAgent ───────────────────────────────────────────────────────────────


class MemoryAgent:
    """
    High-level agent combining short-term (session) and long-term (persistent) memory.

    Short-term memory  — conversation_history: resets each session.
    Long-term memory   — long_term_memory.json: persists across sessions.
                         Saved when the LLM emits memory_tool_use tags.
                         Consolidated automatically after each save.
                         Retrieved via LLM-based relevance selection per message.
    """

    def __init__(self, stream: bool = True):
        self.conversation_history: list[dict] = []
        self.stream = stream

    def send(self, message: str) -> str:
        response, saved, forgotten = chat(message, self.conversation_history, stream_output=self.stream)
        if not self.stream:
            print(response)
        for s in saved:
            print(f"  \033[2m[memoria guardada: {s}]\033[0m")
        for fid in forgotten:
            print(f"  \033[2m[memoria olvidada: {fid}]\033[0m")
        return response

    def reset_session(self) -> None:
        """Clear short-term memory. Long-term memory is unaffected."""
        self.conversation_history.clear()
        print("Sesión reiniciada. La memoria a largo plazo se conserva.")

    def show_memories(self) -> None:
        memories = load_memories()
        if not memories:
            print("No hay memorias guardadas.")
            return
        print(f"{'ID':<10} {'Fecha':<20} Contenido")
        print("─" * 70)
        for m in memories:
            print(f"{m['id']:<10} {m['timestamp']:<20} {m['content']}")

    def forget(self, memory_id: str) -> None:
        if delete_memory(memory_id):
            print(f"Memoria '{memory_id}' eliminada.")
        else:
            print(f"No se encontró ninguna memoria con id '{memory_id}'.")

    def forget_all(self) -> None:
        clear_memories()
        print("Toda la memoria a largo plazo fue eliminada.")
