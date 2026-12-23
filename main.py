"""Normalize prose periods before AstrBot decorates and segments LLM replies."""

from __future__ import annotations

import re
from itertools import groupby

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star
from astrbot.core.message.components import Plain

_PERIOD = "。"
_SPACE_AROUND_NEWLINE = re.compile(r"[ \t]*\r?\n[ \t]*")
_BLANK_RUN = re.compile(r"\n{3,}")
_CODE_SPAN = re.compile(
    r"^[ \t]{0,3}(?P<fence>`{3,})(?!`)[^`\r\n]*(?:\r?\n|\Z)"
    r".*?(?:^[ \t]{0,3}(?P=fence)`*[ \t]*(?=\r?$)|\Z)"
    r"|(?<![\\`])(?P<inline>`+)(?!`).*?(?<!`)(?P=inline)(?!`)",
    re.M | re.S,
)
_PROTOCOL_TAG_NAMES = (
    r"companion_[a-z0-9_]+|bili_whale_self_fact|system_reminder"
)
_PROTOCOL_TAG_RE = re.compile(
    rf"<(?P<self_tag>{_PROTOCOL_TAG_NAMES})\b[^<>]*/\s*>"
    rf"|<(?P<open_tag>{_PROTOCOL_TAG_NAMES})\b[^<>]*>[\s\S]*?(?:</(?P=open_tag)\s*>|\Z)"
    rf"|</(?P<close_tag>{_PROTOCOL_TAG_NAMES})\s*>",
    re.I,
)
_DELIMITER_PAIRS = {
    "“": "”",
    "‘": "’",
    "「": "」",
    "『": "』",
    "《": "》",
    "〈": "〉",
    "（": "）",
    "(": ")",
    "【": "】",
    '"': '"',
    "'": "'",
}
_TOKEN = re.compile(
    "["
    + re.escape(
        _PERIOD + "".join(_DELIMITER_PAIRS) + "".join(_DELIMITER_PAIRS.values())
    )
    + "]"
)


def _normalize_periods(text: str) -> str:
    """Turn prose periods into breaks, keeping balanced passages together.

    Args:
        text: Outgoing plain text.

    Returns:
        Normalized prose with code spans copied exactly from the input.
    """
    if not text or _PERIOD not in text:
        return text

    code = [match.span() for match in _CODE_SPAN.finditer(text)] if "`" in text else []
    starts = [0, *(end for _, end in code)]
    ends = [*(start for start, _ in code), len(text)]
    groups: list[tuple[str, int]] = []
    opened: set[int] = set()
    closed: set[int] = set()
    for start, end in zip(starts, ends, strict=True):
        for token in _TOKEN.finditer(text, start, end):
            char = token[0]
            if char == _PERIOD:
                continue
            pos = token.start()
            if pos > start and text[pos - 1] == "\\":
                continue
            if char in {"'", "’"} and start < pos < end - 1:
                previous, following = text[pos - 1], text[pos + 1]
                if (
                    previous.isascii()
                    and previous.isalnum()
                    and following.isascii()
                    and following.isalnum()
                ):
                    continue
            if groups and groups[-1][0] == char:
                _, opening = groups.pop()
                opened.add(opening)
                closed.add(pos)
            elif closer := _DELIMITER_PAIRS.get(char):
                groups.append((closer, pos))

    if not opened and not code:
        prose = _SPACE_AROUND_NEWLINE.sub("\n", text.replace(_PERIOD, "\n"))
        return _BLANK_RUN.sub("\n\n", prose).strip("\n")

    parts = []
    depth = 0
    changed = False
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        cursor = start
        fragment = []
        for token in _TOKEN.finditer(text, start, end):
            pos = token.start()
            if pos in opened:
                depth += 1
            elif pos in closed:
                depth -= 1
            elif token[0] == _PERIOD:
                if depth == 0:
                    fragment.extend((text[cursor:pos], "\n"))
                    cursor = pos + 1
                elif pos + 1 in closed:
                    close_end = pos + 1
                    while close_end in closed:
                        close_end += 1
                    fragment.extend((text[cursor:pos], text[pos + 1 : close_end]))
                    following = text[close_end : close_end + 1]
                    # Insert a break only after all enclosing pairs have closed.
                    if (
                        close_end - pos - 1 == depth
                        and following not in "\r\n，、：；,;:。！？!?"
                    ):
                        fragment.append("\n")
                    cursor = close_end
                else:
                    continue
                changed = True
        fragment.append(text[cursor:end])
        prose = _SPACE_AROUND_NEWLINE.sub("\n", "".join(fragment))
        prose = _BLANK_RUN.sub("\n\n", prose)
        if index == 0:
            prose = prose.lstrip("\n")
        if index == len(code):
            prose = prose.rstrip("\n")
        parts.append(prose)
        if index < len(code):
            code_start, code_end = code[index]
            parts.append(text[code_start:code_end])
    return "".join(parts) if changed else text


def _strip_protocol_tags(text: str) -> tuple[str, list[str]]:
    """Remove leaked internal protocol XML blocks outside code spans.

    Args:
        text: Outgoing plain text.

    Returns:
        A ``(cleaned_text, stripped_tags)`` tuple where ``stripped_tags`` lists
        the matched lower-cased tag names in encounter order.
    """
    if not text or "<" not in text:
        return text, []

    code = [match.span() for match in _CODE_SPAN.finditer(text)] if "`" in text else []
    starts = [0, *(end for _, end in code)]
    ends = [*(start for start, _ in code), len(text)]
    stripped_tags: list[str] = []
    parts: list[str] = []

    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        segment = text[start:end]
        segment_hits = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal segment_hits
            segment_hits += 1
            tag = match["self_tag"] or match["open_tag"] or match["close_tag"] or ""
            if tag:
                stripped_tags.append(tag.lower())
            return ""

        cleaned = _PROTOCOL_TAG_RE.sub(replace, segment)
        if segment_hits:
            cleaned = _SPACE_AROUND_NEWLINE.sub("\n", cleaned)
            cleaned = _BLANK_RUN.sub("\n\n", cleaned)
            if index == 0:
                cleaned = cleaned.lstrip(" \t\r\n")
            if index == len(code):
                cleaned = cleaned.rstrip(" \t\r\n")
        parts.append(cleaned)
        if index < len(code):
            code_start, code_end = code[index]
            parts.append(text[code_start:code_end])

    if not stripped_tags:
        return text, []
    return "".join(parts), stripped_tags


def _clean_prose(text: str) -> tuple[str, list[str]]:
    """Strip leaked protocol tags and normalize prose periods outside code."""
    cleaned, tags = _strip_protocol_tags(text)
    return _normalize_periods(cleaned), tags


class PunctGuardPlugin(Star):
    """Rewrite sentence periods and scrub leaked protocol tags on LLM replies."""

    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))

    @filter.on_decorating_result(priority=-40000)
    async def normalize_reply_punctuation(self, event: AstrMessageEvent) -> None:
        """Scrub leaked protocol tags and replace sentence periods with newlines."""
        if not self.enabled:
            return
        result = event.get_result()
        if result is None or not result.chain:
            return
        try:
            if not result.is_llm_result():
                return
        except Exception:
            return

        changed = False
        punct_changed = False
        scrubbed_tags: list[str] = []
        new_chain: list = []
        for is_plain, components in groupby(
            result.chain, key=lambda comp: isinstance(comp, Plain)
        ):
            if not is_plain:
                new_chain.extend(components)
                continue
            group = list(components)
            texts = [comp.text or "" for comp in group]
            original = "".join(texts)
            cleaned, tags = _strip_protocol_tags(original)
            normalized = _normalize_periods(cleaned)
            if tags:
                scrubbed_tags.extend(tags)
            if normalized != cleaned:
                punct_changed = True
            if normalized == original:
                new_chain.extend(group)
                continue
            changed = True
            if len(group) > 1:
                # Keep the original message boundaries when each component can
                # be normalized independently, accounting for sentence breaks.
                pieces = [_clean_prose(text)[0] for text in texts]
                if normalized in ("".join(pieces), "\n".join(pieces)):
                    for comp, piece in zip(group, pieces, strict=True):
                        if piece.strip():
                            comp.text = piece
                            new_chain.append(comp)
                    continue
            if normalized.strip():
                group[0].text = normalized
                new_chain.append(group[0])

        if not changed:
            return
        session = getattr(event, "unified_msg_origin", "") or "unknown"
        unique_tags = list(dict.fromkeys(scrubbed_tags))
        if not new_chain:
            if unique_tags:
                logger.info(
                    "[PunctGuard] Detected leaked protocol tags but kept chain to avoid empty reply: tags=%s session=%s",
                    ",".join(unique_tags),
                    session,
                )
            return
        result.chain = new_chain
        if unique_tags:
            logger.info(
                "[PunctGuard] Stripped leaked protocol tags: tags=%s session=%s",
                ",".join(unique_tags),
                session,
            )
        if punct_changed:
            logger.debug(
                "[PunctGuard] Normalized prose punctuation: session=%s",
                session,
            )
