from fastapi import FastAPI, HTTPException

from zax_ai.config import get_settings
from zax_ai.providers.mock import MockProvider
from zax_ai.providers.openai_compatible import OpenAICompatibleProvider
from zax_ai.schemas import AgentInfo, ChatRequest, ChatResponse
from zax_ai.storage import ConversationStore
from zax_ai.tools import ToolRegistry

settings = get_settings()


def build_provider():
    """Build the configured LLM provider."""
    if settings.provider == "mock":
        return MockProvider()
    if settings.provider == "openai_compatible":
        return OpenAICompatibleProvider(
            api_key=settings.api_key,
            base_url=settings.base_url,
            model=settings.model,
        )
    raise ValueError(f"Unsupported provider: {settings.provider}")


provider = build_provider()
store = ConversationStore(settings.database_path)
tools = ToolRegistry()
app = FastAPI(title=settings.app_name, version="0.1.0")

AGENTS = {
    "default": AgentInfo(
        id="default",
        name="ZAX Assistant",
        description="A starter conversational agent using the configured provider.",
    )
}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name}


@app.get("/agents", response_model=list[AgentInfo])
async def list_agents() -> list[AgentInfo]:
    return list(AGENTS.values())


@app.get("/agents/{agent_id}", response_model=AgentInfo)
async def get_agent(agent_id: str) -> AgentInfo:
    if agent_id not in AGENTS:
        raise HTTPException(status_code=404, detail="Agent not found")
    return AGENTS[agent_id]


@app.post("/agents/{agent_id}/chat", response_model=ChatResponse)
async def chat(agent_id: str, request: ChatRequest) -> ChatResponse:
    if agent_id not in AGENTS:
        raise HTTPException(status_code=404, detail="Agent not found")

    conversation_id = request.conversation_id or store.new_conversation_id()
    store.add_message(conversation_id, agent_id, "user", request.message)

    try:
        answer = await provider.generate(
            request.message,
            system_prompt="You are ZAX Assistant. Be helpful, accurate, and concise.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="The configured model provider failed",
        ) from exc

    store.add_message(conversation_id, agent_id, "assistant", answer)
    return ChatResponse(
        agent_id=agent_id,
        conversation_id=conversation_id,
        message=answer,
        provider=provider.name,
        model=settings.model,
    )


@app.get("/tools")
async def list_tools() -> dict[str, list[str]]:
    return {"tools": tools.list_tools()}
