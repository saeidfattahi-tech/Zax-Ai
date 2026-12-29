import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4


class ConversationStore:
    """SQLite message store with backward-compatible schema migration."""

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        self._memory_uri = (
            f"file:zax_ai_{uuid4().hex}?mode=memory&cache=shared"
            if database_path == ":memory:"
            else None
        )
        self._memory_anchor = (
            sqlite3.connect(self._memory_uri, uri=True, check_same_thread=False)
            if self._memory_uri
            else None
        )
        if database_path != ":memory:":
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._memory_uri:
            connection = sqlite3.connect(
                self._memory_uri,
                uri=True,
                timeout=10.0,
                check_same_thread=False,
            )
        else:
            connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            table = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages'"
            ).fetchone()
            if table is None:
                self._create_table(connection)
            elif "'tool'" not in (table["sql"] or ""):
                connection.execute("ALTER TABLE messages RENAME TO messages_legacy")
                self._create_table(connection)
                connection.execute(
                    """
                    INSERT INTO messages (id, conversation_id, agent_id, role, content, created_at)
                    SELECT id, conversation_id, agent_id, role, content, created_at
                    FROM messages_legacy
                    """
                )
                connection.execute("DROP TABLE messages_legacy")
            else:
                columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(messages)")
                }
                for column, declaration in (
                    ("metadata", "TEXT NOT NULL DEFAULT '{}'"),
                    ("name", "TEXT"),
                    ("tool_call_id", "TEXT"),
                ):
                    if column not in columns:
                        connection.execute(
                            f"ALTER TABLE messages ADD COLUMN {column} {declaration}"
                        )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages (conversation_id, created_at, id)
                """
            )

    @staticmethod
    def _create_table(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (
                    role IN ('user', 'assistant', 'system', 'tool')
                ),
                content TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT NOT NULL DEFAULT '{}',
                name TEXT,
                tool_call_id TEXT
            )
            """
        )

    def new_conversation_id(self) -> str:
        return str(uuid4())

    def add_message(
        self,
        conversation_id: str,
        agent_id: str,
        role: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        if role not in {"user", "assistant", "system", "tool"}:
            raise ValueError(f"Unsupported message role: {role}")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, agent_id, role, content,
                    metadata, name, tool_call_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    conversation_id,
                    agent_id,
                    role,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    name,
                    tool_call_id,
                ),
            )

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, metadata, name, tool_call_id
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at, rowid
                """,
                (conversation_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in rows:
            item: dict[str, Any] = {
                "role": row["role"],
                "content": row["content"],
            }
            if row["name"]:
                item["name"] = row["name"]
            if row["tool_call_id"]:
                item["tool_call_id"] = row["tool_call_id"]
            item.update(json.loads(row["metadata"] or "{}"))
            messages.append(item)
        return messages
