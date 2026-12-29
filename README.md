# ZAX-AI

**A modular Python runtime for provider-neutral AI agents and bounded tool orchestration.**

ZAX-AI is an early-stage open-source framework for building API-based AI assistants. Version 0.4 adds native Anthropic Messages and Google Gemini adapters alongside the OpenAI-compatible adapter, plus API-key protection, hardened tool-schema isolation, finite timeout validation, request IDs, and secure response headers.

## What is included

- Python 3.11+, FastAPI, and Pydantic v2
- Mock, native Anthropic Messages API, native Google Gemini generateContent, and OpenAI-compatible providers (including DeepSeek)
- SQLite conversation history, including assistant tool calls and tool results
- Explicit tool allow-list with JSON Schema validation
- Async and sync tool handlers with per-tool execution timeouts
- Configurable maximum tool rounds, bounded conversation history, and capped tool outputs
- Application factory for isolated tests and custom deployments
- Ruff and pytest CI

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn zax_ai.api:app --reload
```

Windows activation: `.venv\Scripts\activate`. API docs: http://127.0.0.1:8000/docs

The mock provider is the default and requires no API key.

## API authentication

Set `ZAX_API_SERVER_KEY` to require the `X-API-Key` header on every endpoint except `/health`. The comparison is constant-time. Leave it empty only for local development; never expose an unauthenticated instance to an untrusted network. The model-provider credential remains separate as `ZAX_API_KEY`.

```bash
export ZAX_API_SERVER_KEY="replace-with-a-long-random-secret"
curl http://127.0.0.1:8000/agents -H "X-API-Key: $ZAX_API_SERVER_KEY"
```

## Configure a model provider

Set `ZAX_PROVIDER=openai_compatible`, `ZAX_API_KEY`, and `ZAX_MODEL`. Set `ZAX_BASE_URL` when using a compatible gateway. Provider requests have a configurable timeout.

## Register tools

Register tools in application code and pass the registry to `create_app`. Never register a function that executes arbitrary user-supplied code.

```python
from zax_ai.api import create_app
from zax_ai.config import get_settings
from zax_ai.tools import ToolRegistry

registry = ToolRegistry()
registry.register(
    "add_numbers",
    lambda left, right: left + right,
    description="Add two numbers.",
    parameters={
        "type": "object",
        "properties": {
            "left": {"type": "number"},
            "right": {"type": "number"},
        },
        "required": ["left", "right"],
        "additionalProperties": False,
    },
)
app = create_app(settings=get_settings(), tools=registry)
```

Tool execution is allow-listed, argument-validated, and bounded by a timeout. A timeout does not forcibly terminate an already-running synchronous Python thread; use an external worker or process sandbox for untrusted or resource-intensive work.

## API

- `GET /health`
- `GET /agents`
- `GET /agents/{agent_id}`
- `POST /agents/{agent_id}/chat`
- `GET /tools`

Example:

```bash
curl -X POST http://127.0.0.1:8000/agents/default/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Hello, ZAX-AI!"}'
```

## Configuration

See [.env.example](.env.example). Important runtime controls:

- `ZAX_MAX_TOOL_ROUNDS`: maximum model/tool cycles per request (0-12)
- `ZAX_HISTORY_LIMIT`: maximum stored messages included in a model request
- `ZAX_PROVIDER_TIMEOUT_SECONDS`: model request timeout
- `ZAX_API_SERVER_KEY`: optional API access key; when set, required on all routes except `/health`

## Security and current limitations

This is an early framework release, not a production-hardened multi-tenant service. The tool registry prevents unregistered function execution and validates arguments, but it is not an OS-level sandbox. Authentication, tenant isolation, rate limiting, distributed queues, PostgreSQL, model-independent structured output, streaming, and process isolation are not yet implemented. Do not expose this API publicly with sensitive data until those controls are added.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

Licensed under MIT.
