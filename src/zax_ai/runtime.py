import json
from typing import Any

from zax_ai.providers.base import ChatProvider, ToolCall
from zax_ai.storage import ConversationStore
from zax_ai.tools import ToolArgumentsError, ToolError, ToolNotFoundError, ToolRegistry


class AgentRuntime:
    """Bounded tool-calling loop with persistent conversational context."""

    def __init__(
        self,
        *,
        provider: ChatProvider,
        store: ConversationStore,
        tools: ToolRegistry,
        max_tool_rounds: int = 4,
        history_limit: int = 40,
    ) -> None:
        if max_tool_rounds < 0:
            raise ValueError("max_tool_rounds cannot be negative")
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        self.provider = provider
        self.store = store
        self.tools = tools
        self.max_tool_rounds = max_tool_rounds
        self.history_limit = history_limit

    async def run(
        self,
        *,
        agent_id: str,
        conversation_id: str,
        user_message: str,
        system_prompt: str,
    ) -> tuple[str, list[str]]:
        self.store.add_message(conversation_id, agent_id, "user", user_message)
        history = self._bounded_history(
            self.store.get_messages(conversation_id)[-self.history_limit :]
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *history,
        ]
        executed_tools: list[str] = []

        for round_index in range(self.max_tool_rounds + 1):
            completion = await self.provider.complete(
                messages,
                tools=self.tools.openai_schemas() or None,
            )
            if not completion.tool_calls:
                answer = completion.content or ""
                self.store.add_message(conversation_id, agent_id, "assistant", answer)
                return answer, executed_tools

            if round_index >= self.max_tool_rounds:
                answer = "I reached the configured tool-execution limit before finishing."
                self.store.add_message(conversation_id, agent_id, "assistant", answer)
                return answer, executed_tools

            assistant_message = self._assistant_tool_message(
                completion.content,
                completion.tool_calls,
            )
            messages.append(assistant_message)
            self.store.add_message(
                conversation_id,
                agent_id,
                "assistant",
                completion.content or "",
                metadata={"tool_calls": assistant_message["tool_calls"]},
            )

            for tool_call in completion.tool_calls:
                result, was_executed = await self._execute_tool(tool_call)
                if was_executed:
                    executed_tools.append(tool_call.name)
                tool_message = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "content": self._serialize_result(result),
                }
                messages.append(tool_message)
                self.store.add_message(
                    conversation_id,
                    agent_id,
                    "tool",
                    tool_message["content"],
                    name=tool_call.name,
                    tool_call_id=tool_call.id,
                )

        raise RuntimeError("Agent runtime exited unexpectedly")

    async def _execute_tool(self, tool_call: ToolCall) -> tuple[Any, bool]:
        try:
            result = await self.tools.execute(tool_call.name, tool_call.arguments)
            return result, True
        except (ToolNotFoundError, ToolArgumentsError):
            return {"error": "Tool is unavailable or its arguments were invalid"}, False
        except ToolError:
            return {"error": "Tool execution failed"}, True

    @staticmethod
    def _assistant_tool_message(
        content: str | None,
        tool_calls: tuple[ToolCall, ...],
    ) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            call.arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                }
                for call in tool_calls
            ],
        }

    @staticmethod
    def _serialize_result(result: Any) -> str:
        try:
            return json.dumps(result, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return json.dumps({"result": str(result)}, ensure_ascii=False)


    @staticmethod
    def _bounded_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Avoid sending orphaned tool results or incomplete tool-call groups."""
        bounded = list(history)
        while bounded:
            first = bounded[0]
            if first.get("role") == "tool":
                bounded.pop(0)
                continue
            if first.get("role") == "assistant" and first.get("tool_calls"):
                bounded.pop(0)
                while bounded and bounded[0].get("role") == "tool":
                    bounded.pop(0)
                continue
            break
        return bounded
