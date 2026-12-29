from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    conversation_id: str | None = None

class ChatResponse(BaseModel):
    agent_id: str
    conversation_id: str
    message: str
    provider: str
    model: str

class AgentInfo(BaseModel):
    id: str
    name: str
    description: str
