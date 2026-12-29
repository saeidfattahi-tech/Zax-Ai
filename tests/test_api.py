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


def test_get_agent() -> None:
    response = client.get("/agents/default")
    assert response.status_code == 200
    assert response.json()["name"] == "ZAX Assistant"


def test_unknown_agent() -> None:
    response = client.get("/agents/missing")
    assert response.status_code == 404


def test_chat_persists_conversation() -> None:
    response = client.post(
        "/agents/default/chat",
        json={"message": "Hello"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["message"] == "ZAX-AI mock response: Hello"
    assert payload["conversation_id"]
    assert payload["executed_tools"] == []

    messages = app.state.store.get_messages(payload["conversation_id"])
    assert [item["role"] for item in messages] == ["user", "assistant"]


def test_chat_rejects_blank_message() -> None:
    response = client.post(
        "/agents/default/chat",
        json={"message": "   "},
    )
    assert response.status_code == 422


def test_chat_rejects_unknown_agent() -> None:
    response = client.post(
        "/agents/missing/chat",
        json={"message": "Hello"},
    )
    assert response.status_code == 404


def test_tools_endpoint_is_available() -> None:
    response = client.get("/tools")
    assert response.status_code == 200
    assert response.json() == {"tools": []}
