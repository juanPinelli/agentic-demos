# Agentic Demos — Roadmap

Proyecto de demos progresivos de agentes con LLM (Groq API).
Cada notebook tiene su propio `.py` con la lógica; las notebooks solo importan y demuestran.

---

## Notebooks

### [x] 1. Memory Agent (`memory_agent_demo.ipynb`)
Demo del sistema de memoria a corto y largo plazo.

- [x] Memoria corto plazo — historial de conversación en sesión
- [x] Memoria largo plazo — `long_term_memory.json` persistente
- [x] El LLM decide qué guardar via `memory_tool_use:` tags
- [x] Selección de memoria relevante por mensaje (LLM fast)
- [x] Consolidación automática — elimina entradas obsoletas tras cada save
- [x] `MemoryAgent` con `send / reset_session / show_memories / forget / forget_all`
- [x] Módulo reutilizable: `memory.py`

---

### [x] 2. Tool Use Agent (`tool_agent_demo.ipynb`)
Agente con function calling real. El LLM decide cuándo y qué herramienta llamar.
Integra el sistema de memoria de la notebook 1.

- [x] Definir herramientas base (web search, calculadora, leer archivo, fecha/hora)
- [x] Implementar loop de tool calling con Groq
- [x] Integrar `memory.py` para que el agente recuerde contexto entre sesiones
- [x] Módulo reutilizable: `tools.py`
- [x] Notebook demo con casos de uso reales

---

### [x] 3. ReAct Agent (`react_agent_demo.ipynb`)
Agente que razona en ciclos: Thought → Action → Observation → repeat.
Usa las tools de la notebook 2 y la memoria de la notebook 1.

- [x] Implementar loop ReAct (scratchpad de razonamiento)
- [x] Condición de parada: el agente decide cuándo tiene suficiente info (`Final Answer:`)
- [x] Logging del proceso de razonamiento (`verbose=True`, `print_scratchpad`)
- [x] Módulo reutilizable: `react.py`
- [x] Notebook demo con tarea compleja de múltiples pasos

---

### [x] 4. Multi-Agent (`multi_agent_demo.ipynb`)
Orquestador que delega subtareas a agentes especializados.
Cada agente puede tener su propio modelo, tools y memoria.

- [x] Orquestador principal — `decompose_task` via tool calling estructurado
- [x] Agentes especializados — `ResearchAgent` (ReAct + web_search), `AnalystAgent` (function calling + calculator), `WriterAgent` (LLM puro)
- [x] Comunicación entre agentes — `_build_context` inyecta resultados acumulados
- [x] Memoria compartida — `long_term_memory.json` compartido + contexto de sesión en `_results`
- [x] Módulo reutilizable: `orchestrator.py`
- [x] Notebook demo con pipeline end-to-end (comparación NACA 0012 vs 4412)

---

## Stack

- **LLM**: Groq API (`openai/gpt-oss-120b` chat/memoria, `meta-llama/llama-4-scout-17b-16e-instruct` function calling, `llama-3.1-8b-instant` fast)
- **Env**: Poetry + Python 3.11, kernel `agentic-demos`
- **Memoria**: `long_term_memory.json` (módulo `memory.py`)
- **Config**: `.env` con `GROQ_API_KEY`
