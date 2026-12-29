from fastapi.testclient import TestClient
from zax_ai.api import app

client = TestClient(app)

def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_agents() -> None:
    response = client.get("/agents")
    assert response.status_code == 200
    assert response.json()[0]["id"] == "default"

def test_chat() -> None:
    response = client.post("/agents/default/chat", json={"message": "Hello"})
    assert response.status_code == 200
    assert response.json()["message"] == "ZAX-AI mock response: Hello"

def test_unknown_agent() -> None:
    response = client.post("/agents/missing/chat", json={"message": "Hello"})
    assert response.status_code == 404
