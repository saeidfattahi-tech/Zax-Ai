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


def test_api_key_protects_routes_but_not_health() -> None:
    from zax_ai.api import create_app
    from zax_ai.config import Settings
    from zax_ai.storage import ConversationStore

    protected_app = create_app(
        settings=Settings(api_server_key="t" * 32, database_path=":memory:"),
        store=ConversationStore(":memory:"),
    )
    protected_client = TestClient(protected_app)

    assert protected_client.get("/health").status_code == 200
    assert protected_client.get("/agents").status_code == 401
    assert protected_client.get("/agents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert (
        protected_client.get(
            "/agents",
            headers={"X-API-Key": "t" * 32},
        ).status_code
        == 200
    )


def test_api_key_does_not_change_provider_credentials() -> None:
    from zax_ai.config import Settings

    settings = Settings(
        api_key="provider-secret",
        api_server_key="s" * 32,
    )

    assert settings.api_key == "provider-secret"
    assert settings.api_server_key == "server-secret"


def test_api_responses_include_security_and_request_headers() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.headers["x-request-id"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"


def test_unauthorized_response_includes_security_headers() -> None:
    from zax_ai.api import create_app
    from zax_ai.config import Settings
    from zax_ai.storage import ConversationStore

    protected_app = create_app(
        settings=Settings(api_server_key="t" * 32, database_path=":memory:"),
        store=ConversationStore(":memory:"),
    )
    response = TestClient(protected_app).get("/agents")

    assert response.status_code == 401
    assert response.headers["x-request-id"]
    assert response.headers["x-content-type-options"] == "nosniff"



def test_api_server_key_rejects_weak_secrets() -> None:
    import pytest
    from pydantic import ValidationError

    from zax_ai.config import Settings

    with pytest.raises(ValidationError, match="at least 32 characters"):
        Settings(api_server_key="short-secret")
