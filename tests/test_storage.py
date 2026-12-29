import sqlite3

from zax_ai.storage import ConversationStore


def test_in_memory_database_survives_multiple_connections() -> None:
    store = ConversationStore(":memory:")
    conversation_id = store.new_conversation_id()
    store.add_message(conversation_id, "default", "user", "hello")
    store.add_message(
        conversation_id,
        "default",
        "tool",
        "42",
        name="calculator",
        tool_call_id="call_1",
    )

    messages = store.get_messages(conversation_id)
    assert [message["role"] for message in messages] == ["user", "tool"]
    assert messages[1]["name"] == "calculator"
    assert messages[1]["tool_call_id"] == "call_1"


def test_migrates_legacy_message_table(tmp_path) -> None:
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            INSERT INTO messages (id, conversation_id, agent_id, role, content)
            VALUES ('m1', 'c1', 'default', 'user', 'old message')
            """
        )

    store = ConversationStore(str(database))
    store.add_message("c1", "default", "tool", "new result", tool_call_id="call_1")

    messages = store.get_messages("c1")
    assert messages[0]["content"] == "old message"
    assert messages[1]["role"] == "tool"
    assert messages[1]["tool_call_id"] == "call_1"
