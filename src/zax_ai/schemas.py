from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=20_000)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=128)


class ChatResponse(BaseModel):
    agent_id: str
    conversation_id: str
    message: str
    provider: str
    model: str
    executed_tools: list[str] = Field(default_factory=list)


class AgentInfo(BaseModel):
    id: str
    name: str
    description: str
