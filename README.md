# Agentic Demos

Implementaciones progresivas de patrones de agentes LLM usando la API de Groq. Cada módulo y notebook es independiente y demuestra un patrón específico.

## Patrones cubiertos

| Módulo | Notebook | Patrón |
|--------|----------|--------|
| `memory.py` | `memory_agent_demo.ipynb` | Memoria corta y larga con consolidación automática |
| `tools.py` | `tool_agent_demo.ipynb` | Tool use nativo con function calling |
| `react.py` | `react_agent_demo.ipynb` | Loop ReAct (Thought → Action → Observation) |
| `orchestrator.py` | `multi_agent_demo.ipynb` | Orquestación multi-agente con roles especializados |

## Arquitectura

```
memory.py        # Memoria short-term (historial) y long-term (JSON persistente)
tools.py         # Herramientas: web_search, calculator, get_datetime, read_file, save_memory
react.py         # Agente ReAct con scratchpad de razonamiento visible
orchestrator.py  # Orquestador → ResearchAgent | AnalystAgent | WriterAgent
```

El orquestador descompone tareas complejas y delega subtareas a agentes especializados. Todos comparten la misma capa de memoria de `memory.py`.

## Setup

**Requisitos:** Python 3.11+, [Poetry](https://python-poetry.org/)

```bash
# 1. Instalar dependencias
poetry install

# 2. Configurar credenciales
cp .env.example .env
# Editar .env y agregar tu GROQ_API_KEY
```

Obtené tu API key en [console.groq.com](https://console.groq.com).

## Uso

Abrí los notebooks en orden para seguir la progresión de complejidad:

```
memory_agent_demo.ipynb   →  tool_agent_demo.ipynb  →  react_agent_demo.ipynb  →  multi_agent_demo.ipynb
```

O importá los módulos directamente:

```python
from memory import MemoryAgent
from tools import ToolAgent
from react import ReActAgent
from orchestrator import Orchestrator
```

## Dependencias

- [groq](https://pypi.org/project/groq/) — cliente oficial de la API de Groq
- [duckduckgo-search](https://pypi.org/project/duckduckgo-search/) — búsqueda web para el tool agent
- [python-dotenv](https://pypi.org/project/python-dotenv/) — manejo de variables de entorno
- [ipykernel](https://pypi.org/project/ipykernel/) — soporte para Jupyter
