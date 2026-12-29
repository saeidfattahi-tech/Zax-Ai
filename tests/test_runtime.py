import asyncio

from zax_ai.providers.base import Completion, ToolCall
from zax_ai.providers.mock import MockProvider
from zax_ai.runtime import AgentRuntime
from zax_ai.storage import ConversationStore
from zax_ai.tools import ToolRegistry


def test_runtime_executes_registered_tool_and_persists_trace() -> None:
    provider = MockProvider(
        scripted=[
            Completion(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_sum_1",
                        name="sum",
                        arguments={"left": 2, "right": 3},
                    ),
                ),
            ),
            Completion(content="The result is 5."),
        ]
    )
    store = ConversationStore(":memory:")
    tools = ToolRegistry()
    tools.register(
        "sum",
        lambda left, right: left + right,
        description="Add two integers.",
        parameters={
            "type": "object",
            "properties": {"left": {"type": "integer"}, "right": {"type": "integer"}},
            "required": ["left", "right"],
            "additionalProperties": False,
        },
    )
    runtime = AgentRuntime(provider=provider, store=store, tools=tools)
    conversation_id = store.new_conversation_id()

    answer, executed = asyncio.run(
        runtime.run(
            agent_id="default",
            conversation_id=conversation_id,
            user_message="What is 2 + 3?",
            system_prompt="Be accurate.",
        )
    )

    assert answer == "The result is 5."
    assert executed == ["sum"]
    messages = store.get_messages(conversation_id)
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[2]["content"] == "5"
    assert messages[2]["tool_call_id"] == "call_sum_1"
    assert messages[1]["tool_calls"][0]["function"]["name"] == "sum"


def test_runtime_does_not_execute_unregistered_tools() -> None:
    provider = MockProvider(
        scripted=[
            Completion(
                content=None,
                tool_calls=(ToolCall(id="call_bad", name="delete_everything", arguments={}),),
            ),
            Completion(content="I could not run that tool."),
        ]
    )
    store = ConversationStore(":memory:")
    runtime = AgentRuntime(provider=provider, store=store, tools=ToolRegistry())
    conversation_id = store.new_conversation_id()

    answer, executed = asyncio.run(
        runtime.run(
            agent_id="default",
            conversation_id=conversation_id,
            user_message="Run a tool.",
            system_prompt="Be safe.",
        )
    )

    assert answer == "I could not run that tool."
    assert executed == []
    tool_result = store.get_messages(conversation_id)[2]
    assert tool_result["role"] == "tool"
    assert "Tool is unavailable" in tool_result["content"]


def test_runtime_enforces_tool_round_limit() -> None:
    provider = MockProvider(
        scripted=[
            Completion(
                content=None,
                tool_calls=(ToolCall(id="call_1", name="noop", arguments={}),),
            )
        ]
    )
    tools = ToolRegistry()
    tools.register("noop", lambda: "done")
    store = ConversationStore(":memory:")
    runtime = AgentRuntime(
        provider=provider,
        store=store,
        tools=tools,
        max_tool_rounds=0,
    )

    answer, executed = asyncio.run(
        runtime.run(
            agent_id="default",
            conversation_id=store.new_conversation_id(),
            user_message="Start.",
            system_prompt="Be concise.",
        )
    )

    assert "tool-execution limit" in answer
    assert executed == []


def test_history_trimming_keeps_complete_tool_call_groups() -> None:
    history = [
        {"role": "tool", "tool_call_id": "orphan", "content": "discard"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "complete", "type": "function"}],
        },
        {"role": "tool", "tool_call_id": "complete", "content": "42"},
        {"role": "assistant", "content": "The answer is 42."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "incomplete"}]},
        {"role": "user", "content": "Continue"},
    ]

    bounded = AgentRuntime._bounded_history(history)

    assert [message["role"] for message in bounded] == [
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert bounded[0]["tool_calls"][0]["id"] == "complete"


def test_tool_output_is_capped_before_entering_model_context() -> None:
    serialized = AgentRuntime._serialize_result("x" * 20_000)

    assert len(serialized) < 2_000
    assert '"truncated": true' in serialized
