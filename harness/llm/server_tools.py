"""Server-tool events from an Anthropic Messages stream, for callers that want more than text.

With server tools such as web search, the stream carries more than text: the tool call
(with its query), the results, and citations on the text that uses them. Both Anthropic
clients (`AnthropicLLM`, `ClaudeCodeLLM`) accept an optional ``on_event`` callback on
``stream_complete`` / ``complete`` and call it with these normalized dicts:

``{"type": "tool_use", "name": "web_search", "input": {"query": "..."}}``
    A server tool call, once its input is complete (just before the tool runs).
``{"type": "tool_result", "name": "web_search", "results": [{"url", "title", "page_age"}]}``
    Its results; ``{"type": "tool_result", "name": ..., "error": "max_uses_exceeded"}`` on error.
``{"type": "citation", "url": "...", "title": "...", "cited_text": "..."}``
    A source cited by the text being streamed.
``{"type": "stop", "reason": "end_turn" | "pause_turn" | "max_tokens" | ...}``
    Why the response ended. ``pause_turn`` means a long server-tool turn was cut short.

Text still arrives as the stream's string deltas; these events never carry text. Without
a callback, nothing here runs and the clients behave exactly as before.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

OnEvent = Callable[[dict[str, Any]], None]


class ServerToolEvents:
    """Feeds on raw stream events (as dicts) and calls ``on_event`` with normalized ones."""

    def __init__(self, on_event: OnEvent) -> None:
        self._on_event = on_event
        self._blocks: dict[int, dict[str, Any]] = {}  # open server_tool_use blocks by index
        self._names: dict[str, str] = {}  # tool_use_id -> tool name

    def feed(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "content_block_start":
            self._start(event.get("index"), event.get("content_block") or {})
        elif kind == "content_block_delta":
            self._delta(event.get("index"), event.get("delta") or {})
        elif kind == "content_block_stop":
            self._stop_block(event.get("index"))
        elif kind == "message_delta":
            reason = (event.get("delta") or {}).get("stop_reason")
            if reason:
                self._emit({"type": "stop", "reason": reason})

    def _start(self, index: Any, block: dict[str, Any]) -> None:
        btype = block.get("type")
        if btype == "server_tool_use":
            self._names[str(block.get("id"))] = str(block.get("name"))
            initial = block.get("input")
            self._blocks[index] = {
                "name": str(block.get("name")),
                "json": "",
                "input": initial if isinstance(initial, dict) and initial else None,
            }
        elif isinstance(btype, str) and btype.endswith("_tool_result"):
            name = self._names.get(
                str(block.get("tool_use_id")), btype.removesuffix("_tool_result")
            )
            content = block.get("content")
            if isinstance(content, dict):  # an error object instead of a result list
                self._emit(
                    {"type": "tool_result", "name": name, "error": content.get("error_code")}
                )
            elif isinstance(content, list):
                results = [
                    {k: r.get(k) for k in ("url", "title", "page_age") if r.get(k) is not None}
                    for r in content
                    if isinstance(r, dict) and r.get("url")
                ]
                self._emit({"type": "tool_result", "name": name, "results": results})
        elif btype == "text":
            for citation in block.get("citations") or []:
                self._citation(citation)

    def _delta(self, index: Any, delta: dict[str, Any]) -> None:
        dtype = delta.get("type")
        if dtype == "input_json_delta" and index in self._blocks:
            self._blocks[index]["json"] += str(delta.get("partial_json") or "")
        elif dtype == "citations_delta":
            self._citation(delta.get("citation") or {})

    def _stop_block(self, index: Any) -> None:
        block = self._blocks.pop(index, None)
        if block is None:
            return
        tool_input = block["input"]
        if block["json"]:
            try:
                tool_input = json.loads(block["json"])
            except json.JSONDecodeError:
                tool_input = {"raw": block["json"]}
        self._emit({"type": "tool_use", "name": block["name"], "input": tool_input or {}})

    def _citation(self, citation: dict[str, Any]) -> None:
        if not citation.get("url"):
            return
        self._emit(
            {
                "type": "citation",
                "url": citation["url"],
                "title": citation.get("title") or "",
                "cited_text": citation.get("cited_text") or "",
            }
        )

    def _emit(self, event: dict[str, Any]) -> None:
        self._on_event(event)
