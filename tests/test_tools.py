import pytest

from zax_ai.tools import ToolRegistry


def test_register_and_call_tool() -> None:
    registry = ToolRegistry()
    registry.register("sum", lambda left, right: left + right)

    assert registry.list_tools() == ["sum"]
    assert registry.call("sum", left=2, right=3) == 5


def test_duplicate_tool_is_rejected() -> None:
    registry = ToolRegistry()
    registry.register("echo", lambda value: value)

    with pytest.raises(ValueError, match="duplicate"):
        registry.register("echo", lambda value: value)


def test_unknown_tool_is_rejected() -> None:
    registry = ToolRegistry()

    with pytest.raises(KeyError, match="not registered"):
        registry.call("missing")


def test_non_callable_tool_is_rejected() -> None:
    registry = ToolRegistry()

    with pytest.raises(TypeError, match="callable"):
        registry.register("invalid", "not a function")
