# ZAX-AI

**A practical, provider-agnostic foundation for building AI agents with Python.**

ZAX-AI is an early-stage open-source framework for API-based AI assistants with a clean provider interface, persistent conversation history, and an explicit tool registry.

## Features
- Python 3.11+, FastAPI, and Pydantic
- Mock and OpenAI-compatible provider adapters
- SQLite conversation storage
- Explicit allow-listed tool registry
- Environment-based configuration
- Pytest and Ruff CI

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn zax_ai.api:app --reload
```
Windows activation: `.venv\Scripts\activate`. API docs: http://127.0.0.1:8000/docs

The mock provider is the default, so no API key is required to try the starter API.

## Configuration
Set `ZAX_PROVIDER=mock` or `ZAX_PROVIDER=openai_compatible`. For the latter, configure `ZAX_API_KEY`, `ZAX_MODEL`, and optionally `ZAX_BASE_URL`. See [.env.example](.env.example).

## API
- `GET /health`
- `GET /agents`
- `GET /agents/{agent_id}`
- `POST /agents/{agent_id}/chat`
- `GET /tools`

Example:
```bash
curl -X POST http://127.0.0.1:8000/agents/default/chat -H "Content-Type: application/json" -d '{"message":"Hello, ZAX-AI!"}'
```

## Scope and security
This is an early starter release, not a production-hardened multi-tenant platform. Authentication, rate limiting, background jobs, migrations, PostgreSQL, advanced orchestration, and model-directed tool calling are not implemented. Tools are explicitly registered by application code; arbitrary tool execution is not exposed.

## Development
```bash
pip install -e ".[dev]"
ruff check .
pytest
```
See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under MIT.
