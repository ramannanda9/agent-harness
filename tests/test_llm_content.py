"""Images in message content, and how each adapter sends them."""

from __future__ import annotations

import base64

import pytest

from harness.llm import anthropic, claude_code, openai, openai_codex
from harness.llm.content import (
    MAX_IMAGE_BYTES,
    ContentError,
    as_text,
    has_images,
    image_part,
    image_url_part,
    parts,
    text_part,
    to_anthropic,
    to_openai_chat,
    to_openai_responses,
)

PNG = b"\x89PNG\r\n\x1a\nfake"
B64 = base64.b64encode(PNG).decode()
ASK = [text_part("What does this diagram show?"), image_part(PNG, "image/png")]


def test_an_image_is_kept_as_base64_with_its_type() -> None:
    assert image_part(PNG, "image/png") == {"type": "image", "media_type": "image/png", "data": B64}
    assert image_part(B64, "image/jpg; charset=binary")["media_type"] == "image/jpeg"
    assert image_url_part(" https://x.example/a.png ") == {
        "type": "image",
        "url": "https://x.example/a.png",
    }


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: image_part(PNG, "image/svg+xml"), "images must be one of"),
        (lambda: image_part("not base64!", "image/png"), "bytes or base64"),
        (lambda: image_part(b"", "image/png"), "empty"),
        (lambda: image_part(b"x" * (MAX_IMAGE_BYTES + 1), "image/png"), "the limit is"),
        (lambda: image_url_part("file:///etc/passwd"), "must be http"),
        (lambda: parts([{"type": "audio"}]), "unknown content part"),
        (lambda: parts([3]), "must be a dict or str"),
    ],
)
def test_content_no_provider_would_take_is_refused(make, message) -> None:
    with pytest.raises(ContentError, match=message):
        make()


def test_text_content_reads_as_before() -> None:
    assert parts("hi") == [text_part("hi")]
    assert parts(None) == [text_part("")]
    assert parts(["a", {"type": "text", "text": "b"}]) == [text_part("a"), text_part("b")]
    assert as_text(ASK) == "What does this diagram show?\n[image]"
    assert as_text("plain") == "plain"
    assert has_images(ASK) and not has_images("plain") and not has_images([text_part("x")])


def test_each_provider_gets_its_own_image_blocks() -> None:
    assert to_anthropic(ASK) == [
        {"type": "text", "text": "What does this diagram show?"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}},
    ]
    assert to_anthropic([image_url_part("https://x.example/a.png")]) == [
        {"type": "image", "source": {"type": "url", "url": "https://x.example/a.png"}}
    ]
    assert to_openai_chat("plain") == "plain"
    assert to_openai_chat(ASK)[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{B64}"},
    }
    assert to_openai_responses(ASK, "user")[1] == {
        "type": "input_image",
        "image_url": f"data:image/png;base64,{B64}",
    }
    assert to_openai_responses(ASK, "assistant") == [
        {"type": "output_text", "text": "What does this diagram show?\n[image]"}
    ]


def test_anthropic_sends_the_image_and_caches_through_it() -> None:
    built = anthropic._build_messages(
        [{"role": "system", "content": "s"}, {"role": "user", "content": ASK}],
        prompt_caching=True,
    )
    blocks = built[0]["content"]
    assert [b["type"] for b in blocks] == ["text", "image"]
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}
    # JSON mode after an image: the reminder goes in its own text block
    reminded = anthropic._append_json_reminder(built)[0]["content"]
    assert [b["type"] for b in reminded] == ["text", "image", "text"]


def test_text_messages_build_exactly_as_before() -> None:
    built = anthropic._build_messages([{"role": "user", "content": "hi"}], prompt_caching=True)
    assert built == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}],
        }
    ]


def test_claude_code_sends_the_image() -> None:
    payload = claude_code._build_payload(
        model="m",
        system=None,
        messages=[{"role": "user", "content": ASK}],
        max_tokens=10,
        extra={},
        json_mode=True,
    )
    blocks = payload["messages"][0]["content"]
    assert blocks[1]["source"] == {"type": "base64", "media_type": "image/png", "data": B64}
    assert blocks[-1]["type"] == "text" and "JSON" in blocks[-1]["text"]


def test_openai_chat_and_codex_send_the_image() -> None:
    msgs = openai._prepend_system("s", [{"role": "user", "content": ASK}])
    assert msgs[0] == {"role": "system", "content": "s"}
    assert msgs[1]["content"][1]["type"] == "image_url"
    assert openai._prepend_system(None, [{"role": "user", "content": "hi"}]) == [
        {"role": "user", "content": "hi"}
    ]
    payload = openai_codex._build_payload(
        model="m", system=None, messages=[{"role": "user", "content": ASK}], extra={}
    )
    assert [c["type"] for c in payload["input"][0]["content"]] == ["input_text", "input_image"]


def test_fetch_image_blocks_reach_every_provider() -> None:
    """What the fetch_image tool returns (OpenAI's shape) used to be sent to Claude as
    its repr; now each provider gets a real image."""
    fetched = {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{B64}", "detail": "low"},
    }
    content = [text_part("Observation:"), fetched]
    assert has_images(content) and as_text(content) == "Observation:\n[image]"
    assert to_anthropic(content)[1]["source"] == {
        "type": "base64",
        "media_type": "image/png",
        "data": B64,
    }
    assert to_openai_chat(content)[1] is fetched  # untouched, detail and all
    native = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}
    assert parts([native]) == [image_part(PNG, "image/png")]
    assert parts([{"type": "image_url", "image_url": "https://x.example/a.png"}]) == [
        image_url_part("https://x.example/a.png")
    ]
    with pytest.raises(ContentError, match="must be base64"):
        parts([{"type": "image_url", "image_url": {"url": "data:image/png,rawbytes"}}])
