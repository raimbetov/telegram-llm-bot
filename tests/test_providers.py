"""Provider translation: tool schemas and tool call/result round-trips."""

import json

import pytest

from llm.base import Message, ToolCall
from llm.providers import (
    _parse_arguments,
    _to_anthropic_messages,
    _to_openai_messages,
    _to_openai_tools,
)

CANONICAL_TOOL = {
    "name": "search_web",
    "description": "Search the web.",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}


class TestOpenAIToolSchema:
    """The original bug: OpenAI ignores `input_schema` and sees no parameters."""

    def test_schema_moves_to_parameters(self):
        function = _to_openai_tools([CANONICAL_TOOL])[0]["function"]
        assert function["parameters"] == CANONICAL_TOOL["input_schema"]
        assert "input_schema" not in function

    def test_required_arguments_survive(self):
        function = _to_openai_tools([CANONICAL_TOOL])[0]["function"]
        assert function["parameters"]["required"] == ["query"]

    def test_wrapped_as_function_type(self):
        assert _to_openai_tools([CANONICAL_TOOL])[0]["type"] == "function"

    def test_accepts_openai_native_shape_too(self):
        native = {"name": "t", "description": "d", "parameters": {"type": "object"}}
        function = _to_openai_tools([native])[0]["function"]
        assert function["parameters"] == {"type": "object"}

    def test_tool_without_schema_omits_parameters(self):
        function = _to_openai_tools([{"name": "ping", "description": "d"}])[0]["function"]
        assert "parameters" not in function


class TestOpenAIMessages:
    def test_assistant_keeps_tool_calls(self):
        tc = ToolCall(id="call_1", name="search_web", arguments={"query": "x"})
        out = _to_openai_messages([Message(role="assistant", content="", tool_calls=[tc])])
        assert out[0]["tool_calls"][0]["id"] == "call_1"
        assert json.loads(out[0]["tool_calls"][0]["function"]["arguments"]) == {"query": "x"}

    def test_empty_content_becomes_null(self):
        tc = ToolCall(id="c", name="n", arguments={})
        out = _to_openai_messages([Message(role="assistant", content="", tool_calls=[tc])])
        assert out[0]["content"] is None

    def test_tool_result_keyed_by_id(self):
        out = _to_openai_messages([Message(role="tool", content="r", tool_call_id="call_1")])
        assert out[0] == {"role": "tool", "tool_call_id": "call_1", "content": "r"}

    def test_plain_messages_pass_through(self):
        out = _to_openai_messages([Message(role="user", content="hi")])
        assert out == [{"role": "user", "content": "hi"}]


class TestAnthropicMessages:
    def test_system_is_not_a_message(self):
        out = _to_anthropic_messages([
            Message(role="system", content="s"),
            Message(role="user", content="u"),
        ])
        assert [m["role"] for m in out] == ["user"]

    def test_tool_use_and_result_blocks_pair_up(self):
        tc = ToolCall(id="tu_1", name="search_web", arguments={"query": "x"})
        out = _to_anthropic_messages([
            Message(role="user", content="go"),
            Message(role="assistant", content="", tool_calls=[tc]),
            Message(role="tool", content="result", tool_call_id="tu_1"),
        ])
        use = out[1]["content"][0]
        result = out[2]["content"][0]
        assert use["type"] == "tool_use" and use["id"] == "tu_1"
        assert result["type"] == "tool_result" and result["tool_use_id"] == "tu_1"

    def test_consecutive_tool_results_merge_into_one_turn(self):
        """Anthropic requires alternating roles; two results must share a turn."""
        calls = [
            ToolCall(id="a", name="search_web", arguments={}),
            ToolCall(id="b", name="fetch_url", arguments={}),
        ]
        out = _to_anthropic_messages([
            Message(role="user", content="go"),
            Message(role="assistant", content="", tool_calls=calls),
            Message(role="tool", content="r1", tool_call_id="a"),
            Message(role="tool", content="r2", tool_call_id="b"),
        ])
        assert [m["role"] for m in out] == ["user", "assistant", "user"]
        assert len(out[2]["content"]) == 2

    def test_consecutive_same_role_messages_merge(self):
        out = _to_anthropic_messages([
            Message(role="user", content="one"),
            Message(role="user", content="two"),
        ])
        assert len(out) == 1
        assert len(out[0]["content"]) == 2

    def test_no_empty_text_blocks(self):
        """Anthropic rejects a text block with an empty string."""
        tc = ToolCall(id="a", name="n", arguments={})
        out = _to_anthropic_messages([
            Message(role="user", content="go"),
            Message(role="assistant", content="", tool_calls=[tc]),
        ])
        blocks = [b for m in out for b in m["content"]]
        assert all(b.get("text") != "" for b in blocks)

    def test_roles_always_alternate(self):
        tc = ToolCall(id="a", name="n", arguments={})
        out = _to_anthropic_messages([
            Message(role="user", content="u1"),
            Message(role="assistant", content="a1"),
            Message(role="user", content="u2"),
            Message(role="assistant", content="", tool_calls=[tc]),
            Message(role="tool", content="r", tool_call_id="a"),
        ])
        roles = [m["role"] for m in out]
        assert all(a != b for a, b in zip(roles, roles[1:]))


class TestParseArguments:
    @pytest.mark.parametrize("raw,expected", [
        ('{"query": "x"}', {"query": "x"}),
        ("", {}),
        ("not json", {}),
        ("[1,2]", {}),      # valid JSON, wrong type
        (None, {}),
    ])
    def test_malformed_arguments_degrade_to_empty(self, raw, expected):
        assert _parse_arguments(raw) == expected
