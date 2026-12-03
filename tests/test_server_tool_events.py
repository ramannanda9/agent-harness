"""Server-tool events (web search, citations, stop reason) from both Anthropic clients."""

from __future__ import annotations

import json

import pytest

from harness.llm.anthropic import AnthropicLLM
from harness.llm.claude_code import ClaudeCodeLLM
from harness.llm.server_tools import ServerToolEvents
from tests.test_claude_code_llm import _Client, _Creds, _sse, _StreamResponse

try:
    import anthropic  # noqa: F401

    HAS_ANTHROPIC = True
except ImportError:  # CI installs [dev] only; the ClaudeCodeLLM tests still run there
    HAS_ANTHROPIC = False
needs_anthropic = pytest.mark.skipif(not HAS_ANTHROPIC, reason="anthropic SDK not installed")

WEB_SEARCH = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}

# A web search turn as the Messages API streams it: a line, the tool call with its query
# streamed as JSON, the results, then cited text, then the stop reason.
SEARCH_TURN = [
    {"type": "message_start", "message": {"usage": {"input_tokens": 7}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi. "}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "server_tool_use",
            "id": "srv_1",
            "name": "web_search",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"query": "india '},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": 'news"}'},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "content_block_start",
        "index": 2,
        "content_block": {
            "type": "web_search_tool_result",
            "tool_use_id": "srv_1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/a",
                    "title": "A",
                    "page_age": "December 3, 2026",
                    "encrypted_content": "xyz",
                }
            ],
        },
    },
    {"type": "content_block_stop", "index": 2},
    {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 3,
        "delta": {
            "type": "citations_delta",
            "citation": {
                "type": "web_search_result_location",
                "url": "https://example.com/a",
                "title": "A",
                "cited_text": "The thing happened.",
                "encrypted_index": "abc",
            },
        },
    },
    {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "It did."}},
    {"type": "content_block_stop", "index": 3},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}},
    {"type": "message_stop"},
]

EXPECTED = [
    {"type": "tool_use", "name": "web_search", "input": {"query": "india news"}},
    {
        "type": "tool_result",
        "name": "web_search",
        "results": [{"url": "https://example.com/a", "title": "A", "page_age": "December 3, 2026"}],
    },
    {
        "type": "citation",
        "url": "https://example.com/a",
        "title": "A",
        "cited_text": "The thing happened.",
    },
    {"type": "stop", "reason": "end_turn"},
]


def test_normalizer_reports_search_results_citations_and_stop() -> None:
    seen: list[dict] = []
    events = ServerToolEvents(seen.append)
    for event in SEARCH_TURN:
        events.feed(event)
    assert seen == EXPECTED


def test_normalizer_reports_tool_errors() -> None:
    seen: list[dict] = []
    events = ServerToolEvents(seen.append)
    events.feed(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": "unknown",
                "content": {
                    "type": "web_search_tool_result_error",
                    "error_code": "max_uses_exceeded",
                },
            },
        }
    )
    assert seen == [{"type": "tool_result", "name": "web_search", "error": "max_uses_exceeded"}]


# ── ClaudeCodeLLM ─────────────────────────────────────────────────────────────


async def test_claude_code_streams_text_and_reports_events() -> None:
    client = _Client([_StreamResponse(200, _sse(SEARCH_TURN))])
    llm = ClaudeCodeLLM(credential_provider=_Creds(), http_client=client, user_agent="t")
    seen: list[dict] = []
    text = [
        d
        async for d in llm.stream_complete(
            "sys", [{"role": "user", "content": "news?"}], tools=[WEB_SEARCH], on_event=seen.append
        )
    ]
    assert text == ["Hi. ", "It did."]
    assert seen == EXPECTED
    payload = client.calls[0]["json"]
    assert payload["tools"] == [WEB_SEARCH]
    assert "on_event" not in payload  # the callback never reaches the wire
    assert llm.SERVER_TOOL_EVENTS is True


async def test_claude_code_complete_reports_events_too() -> None:
    client = _Client([_StreamResponse(200, _sse(SEARCH_TURN))])
    llm = ClaudeCodeLLM(credential_provider=_Creds(), http_client=client, user_agent="t")
    seen: list[dict] = []
    res = await llm.complete("sys", [], tools=[WEB_SEARCH], on_event=seen.append)
    assert res["text"] == "Hi. It did."
    assert [e["type"] for e in seen] == ["tool_use", "tool_result", "citation", "stop"]
    json.dumps(client.calls[0]["json"])  # still a plain JSON payload


# ── AnthropicLLM ──────────────────────────────────────────────────────────────


class _Usage:
    input_tokens, output_tokens = 7, 9
    cache_read_input_tokens = cache_creation_input_tokens = 0


class _Final:
    def __init__(self, content=None, stop_reason="end_turn") -> None:
        self.content = content or []
        self.model = "claude-test"
        self.usage = _Usage()
        self.stop_reason = stop_reason


class _Event:
    """An SDK stream event: model_dump() gives the raw dict."""

    def __init__(self, raw: dict) -> None:
        self._raw = raw

    def model_dump(self) -> dict:
        return dict(self._raw)


class _Stream:
    def __init__(self, events: list[dict]) -> None:
        # The SDK interleaves helper events (e.g. "text") with the raw ones.
        self._events = []
        for e in events:
            self._events.append(_Event(e))
            delta = e.get("delta") or {}
            if delta.get("type") == "text_delta":
                self._events.append(_Event({"type": "text", "text": delta["text"]}))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for e in self._events:
            yield e

    @property
    def text_stream(self):  # the path without on_event
        async def gen():
            for e in self._events:
                raw = e.model_dump()
                if raw["type"] == "text":
                    yield raw["text"]

        return gen()

    async def get_final_message(self):
        return _Final()


class _Messages:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.final = _Final()

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        return _Stream(SEARCH_TURN)

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.final


def _anthropic(monkeypatch) -> tuple[AnthropicLLM, _Messages]:
    messages = _Messages()

    class _Client:
        def __init__(self, *a, **kw) -> None:
            self.messages = messages

    monkeypatch.setattr("anthropic.AsyncAnthropic", _Client)
    return AnthropicLLM(model="claude-test"), messages


@needs_anthropic
async def test_anthropic_streams_text_once_and_reports_events(monkeypatch) -> None:
    llm, messages = _anthropic(monkeypatch)
    seen: list[dict] = []
    text = [
        d async for d in llm.stream_complete("sys", [], tools=[WEB_SEARCH], on_event=seen.append)
    ]
    assert text == ["Hi. ", "It did."]  # not doubled by the SDK's helper "text" events
    assert seen == EXPECTED
    assert messages.calls[0]["tools"] == [WEB_SEARCH] and "on_event" not in messages.calls[0]


@needs_anthropic
async def test_anthropic_without_on_event_keeps_the_text_stream_path(monkeypatch) -> None:
    llm, messages = _anthropic(monkeypatch)
    text = [d async for d in llm.stream_complete("sys", [])]
    assert text == ["Hi. ", "It did."]
    assert "tools" not in messages.calls[0]


@needs_anthropic
async def test_anthropic_complete_replays_final_blocks_as_events(monkeypatch) -> None:
    llm, messages = _anthropic(monkeypatch)
    messages.final = _Final(
        [
            {
                "type": "server_tool_use",
                "id": "srv_1",
                "name": "web_search",
                "input": {"query": "india news"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srv_1",
                "content": [{"url": "https://example.com/a", "title": "A"}],
            },
            {
                "type": "text",
                "text": "It did.",
                "citations": [{"url": "https://example.com/a", "title": "A", "cited_text": "x"}],
            },
        ],
        stop_reason="pause_turn",
    )
    seen: list[dict] = []
    res = await llm.complete("sys", [], tools=[WEB_SEARCH], on_event=seen.append)
    assert res["text"] == "It did."
    assert seen == [
        {"type": "tool_use", "name": "web_search", "input": {"query": "india news"}},
        {
            "type": "tool_result",
            "name": "web_search",
            "results": [{"url": "https://example.com/a", "title": "A"}],
        },
        {"type": "citation", "url": "https://example.com/a", "title": "A", "cited_text": "x"},
        {"type": "stop", "reason": "pause_turn"},
    ]
    assert messages.calls[0]["tools"] == [WEB_SEARCH]
