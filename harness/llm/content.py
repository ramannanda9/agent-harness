"""Message content beyond text: images.

A message's ``content`` is a string, or a list of parts:

    {"type": "text", "text": "What does this diagram show?"}
    {"type": "image", "media_type": "image/png", "data": "<base64>"}
    {"type": "image", "url": "https://example.com/arch.png"}

Build parts with :func:`text_part`, :func:`image_part` and :func:`image_url_part`; every
LLM adapter turns them into its provider's own blocks (Anthropic and Claude Code image
blocks, OpenAI ``image_url``, Codex ``input_image``). Plain strings work as before.

Provider-shaped blocks are read too: OpenAI's ``{"type": "image_url", ...}`` (what the
``fetch_image`` tool returns, so a ReAct agent sees its images on every provider) and
Anthropic's ``{"type": "image", "source": {...}}``.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any

IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # Anthropic's per-image limit (OpenAI's is larger)


class ContentError(ValueError):
    """A content part that no provider would accept."""


def text_part(text: str) -> dict[str, Any]:
    return {"type": "text", "text": str(text)}


def image_part(data: bytes | str, media_type: str) -> dict[str, Any]:
    """An image given inline: raw bytes, or already base64-encoded. At most
    MAX_IMAGE_BYTES, so it fits every provider."""
    media_type = media_type.split(";")[0].strip().lower()
    if media_type == "image/jpg":
        media_type = "image/jpeg"
    if media_type not in IMAGE_TYPES:
        raise ContentError(
            f"images must be one of {', '.join(sorted(IMAGE_TYPES))}; got {media_type!r}"
        )
    if isinstance(data, bytes | bytearray):
        raw = bytes(data)
        encoded = base64.b64encode(raw).decode("ascii")
    else:
        encoded = data.strip()
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ContentError("image data must be bytes or base64 text") from exc
    if not raw:
        raise ContentError("image data is empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ContentError(f"image is {len(raw)} bytes; the limit is {MAX_IMAGE_BYTES}")
    return {"type": "image", "media_type": media_type, "data": encoded}


def image_url_part(url: str) -> dict[str, Any]:
    """An image the provider downloads itself (http/https only)."""
    url = str(url).strip()
    if not url.startswith(("https://", "http://")):
        raise ContentError(f"image urls must be http(s); got {url[:60]!r}")
    return {"type": "image", "url": url}


def parts(content: Any) -> list[dict[str, Any]]:
    """Content as a list of checked parts. A string is one text part; any other non-list
    value becomes text via ``str()``, as adapters treated it before parts existed."""
    if isinstance(content, str):
        return [text_part(content)]
    if not isinstance(content, list):
        return [text_part("" if content is None else str(content))]
    out: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            out.append(text_part(part))
        elif not isinstance(part, dict):
            raise ContentError(f"a content part must be a dict or str; got {type(part).__name__}")
        elif part.get("type") == "text":
            out.append(text_part(part.get("text", "")))
        elif part.get("type") == "image" and "url" in part:
            out.append(image_url_part(part["url"]))
        elif part.get("type") == "image" and isinstance(part.get("source"), dict):
            src = part["source"]  # Anthropic's own block
            if src.get("type") == "url":
                out.append(image_url_part(src.get("url", "")))
            else:
                out.append(image_part(src.get("data") or "", str(src.get("media_type") or "")))
        elif part.get("type") == "image":
            out.append(image_part(part.get("data") or "", str(part.get("media_type") or "")))
        elif part.get("type") == "image_url":  # OpenAI's block, as fetch_image returns it
            out.append(_from_url(part.get("image_url")))
        else:
            raise ContentError(f"unknown content part type {part.get('type')!r}")
    return out


def _from_url(image_url: Any) -> dict[str, Any]:
    url = image_url.get("url", "") if isinstance(image_url, dict) else str(image_url or "")
    if url.startswith("data:"):
        head, _, data = url.partition(",")
        if not head.endswith(";base64"):
            raise ContentError("a data: image url must be base64")
        return image_part(data, head[len("data:") : -len(";base64")])
    return image_url_part(url)


def has_images(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(p, dict) and p.get("type") in ("image", "image_url") for p in content
    )


def as_text(content: Any) -> str:
    """The text of some content, an image standing as "[image]": for logs, token
    estimates and system prompts, which only carry text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    out = []
    for p in content:
        if isinstance(p, str):
            out.append(p)
        elif isinstance(p, dict) and p.get("type") == "text":
            out.append(str(p.get("text", "")))
        elif isinstance(p, dict) and p.get("type") in ("image", "image_url"):
            out.append("[image]")
    return "\n".join(out)


# ── per provider ──────────────────────────────────────────────────────────────


def to_anthropic(content: Any) -> list[dict[str, Any]]:
    """Anthropic Messages API blocks (also used by the Claude Code adapter)."""
    blocks: list[dict[str, Any]] = []
    for p in parts(content):
        if p["type"] == "text":
            blocks.append({"type": "text", "text": p["text"]})
        elif "url" in p:
            blocks.append({"type": "image", "source": {"type": "url", "url": p["url"]}})
        else:
            blocks.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": p["media_type"], "data": p["data"]},
                }
            )
    return blocks


def _data_url(p: dict[str, Any]) -> str:
    return p["url"] if "url" in p else f"data:{p['media_type']};base64,{p['data']}"


def to_openai_chat(content: Any) -> str | list[dict[str, Any]]:
    """OpenAI Chat Completions content: unchanged text, or text and image_url parts.
    Blocks already in OpenAI's shape pass through as they are (with their "detail")."""
    if not has_images(content):
        return as_text(content)
    out: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "image_url":
            out.append(item)
            continue
        for p in parts([item]):
            if p["type"] == "text":
                out.append({"type": "text", "text": p["text"]})
            else:
                out.append({"type": "image_url", "image_url": {"url": _data_url(p)}})
    return out


def to_openai_responses(content: Any, role: str) -> list[dict[str, Any]]:
    """OpenAI Responses API content items. Only input (non-assistant) messages carry
    images; an assistant's images, if any, are left as "[image]" text."""
    if role == "assistant":
        return [{"type": "output_text", "text": as_text(content)}]
    return [
        {"type": "input_text", "text": p["text"]}
        if p["type"] == "text"
        else {"type": "input_image", "image_url": _data_url(p)}
        for p in parts(content)
    ]
