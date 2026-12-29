import sqlite3
from pathlib import Path
from uuid import uuid4


class ConversationStore:
    """Small SQLite-backed message store for the starter application."""

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        if database_path != ":memory:":
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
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
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages (conversation_id, created_at, id)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def new_conversation_id(self) -> str:
        return str(uuid4())

    def add_message(
        self,
        conversation_id: str,
        agent_id: str,
        role: str,
        content: str,
    ) -> None:
        if role not in {"user", "assistant", "system"}:
            raise ValueError(f"Unsupported message role: {role}")

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, agent_id, role, content
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(uuid4()), conversation_id, agent_id, role, content),
            )

    def get_messages(self, conversation_id: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at, rowid
                """,
                (conversation_id,),
            ).fetchall()

        return [
            {"role": row["role"], "content": row["content"]}
            for row in rows
        ]
