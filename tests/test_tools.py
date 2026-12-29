import pytest

from zax_ai.tools import ToolArgumentsError, ToolRegistry


def test_register_and_call_tool() -> None:
    registry = ToolRegistry()
    registry.register(
        "sum",
        lambda left, right: left + right,
        parameters={
            "type": "object",
            "properties": {"left": {"type": "number"}, "right": {"type": "number"}},
            "required": ["left", "right"],
            "additionalProperties": False,
        },
    )

    assert registry.list_tools() == ["sum"]
    assert registry.call("sum", left=2, right=3) == 5


def test_duplicate_tool_is_rejected() -> None:
    registry = ToolRegistry()
    registry.register("echo", lambda: "ok")

    with pytest.raises(ValueError, match="duplicate"):
        registry.register("echo", lambda: "duplicate")


def test_unknown_tool_is_rejected() -> None:
    registry = ToolRegistry()

    with pytest.raises(KeyError, match="not registered"):
        registry.call("missing")


def test_non_callable_tool_is_rejected() -> None:
    registry = ToolRegistry()

    with pytest.raises(TypeError, match="callable"):
        registry.register("invalid", "not a function")


def test_schema_rejects_invalid_arguments() -> None:
    registry = ToolRegistry()
    registry.register(
        "multiply",
        lambda value: value * 2,
        parameters={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    )

    with pytest.raises(ToolArgumentsError):
        registry.call("multiply", value="not-an-integer")


def test_openai_schema_is_deterministic() -> None:
    registry = ToolRegistry()
    registry.register("zeta", lambda: None)
    registry.register("alpha", lambda: None)

    assert [item["function"]["name"] for item in registry.openai_schemas()] == [
        "alpha",
        "zeta",
    ]


def test_async_tool_timeout_is_reported_safely() -> None:
    import asyncio

    from zax_ai.tools import ToolError

    async def slow_tool() -> str:
        await asyncio.sleep(0.05)
        return "too late"

    registry = ToolRegistry()
    registry.register("slow", slow_tool, timeout_seconds=0.001)

    with pytest.raises(ToolError, match="time limit"):
        asyncio.run(registry.execute("slow", {}))



def test_registered_schema_is_isolated_from_caller_mutation() -> None:
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    registry = ToolRegistry()
    registry.register("echo", lambda value: value, parameters=schema)

    schema["properties"]["value"]["type"] = "string"
    exposed = registry.openai_schemas()
    exposed[0]["function"]["parameters"]["properties"]["value"]["type"] = "string"

    with pytest.raises(ToolArgumentsError):
        registry.call("echo", value="not-an-integer")
    tool_schema = registry.openai_schemas()[0]["function"]["parameters"]
    stored_type = tool_schema["properties"]["value"]["type"]
    assert stored_type == "integer"


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("-inf"), float("nan")])
def test_invalid_tool_timeouts_are_rejected(timeout: float) -> None:
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="finite number"):
        registry.register("slow", lambda: None, timeout_seconds=timeout)


def test_non_dictionary_schema_is_rejected() -> None:
    registry = ToolRegistry()

    with pytest.raises(TypeError, match="dictionary"):
        registry.register("invalid", lambda: None, parameters=[])
