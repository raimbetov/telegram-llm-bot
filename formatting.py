"""
Telegram message formatting.

Two problems this solves:

1. Telegram caps a message at 4096 characters and rejects anything longer.
   `max_tokens=4096` makes that limit reachable, so replies must be split.
2. LLMs emit Markdown. Telegram's own Markdown parsers are strict and choke on
   ordinary model output (an unmatched `*`, an underscore inside a URL), which
   fails the whole send. Converting to Telegram's HTML subset is safer because
   we control escaping: everything is escaped first, then only the tags we
   generate are unescaped.
"""

import html
import logging
import re
from typing import List

logger = logging.getLogger(__name__)

# Telegram's hard cap is 4096. CHUNK_LIMIT is the budget applied to the *source*
# Markdown; conversion then adds tags and escapes entities, so the rendered
# result can be larger. Use split_for_send() to get chunks whose rendered HTML
# is guaranteed to fit -- CHUNK_LIMIT alone does not guarantee it.
TELEGRAM_MAX_MESSAGE = 4096
CHUNK_LIMIT = 3500

# Smallest source budget split_for_send will fall back to. `&` -> `&amp;` is the
# worst case at 5x, so anything at or below 4096/5 fits however dense the text.
MIN_CHUNK_LIMIT = 800

_FENCE = re.compile(r"```[ \t]*(\w*)\n?(.*?)```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_STRIKE = re.compile(r"~~(.+?)~~", re.DOTALL)
# Italics only when the marker hugs the word, so `2 * 3 * 4` is left alone.
_ITALIC_STAR = re.compile(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])")
_ITALIC_UNDERSCORE = re.compile(r"(?<![\w_])_(?!\s)([^_\n]+?)(?<!\s)_(?![\w_])")
_HEADING = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_BULLET = re.compile(r"^([ \t]*)[*-][ \t]+", re.MULTILINE)

# \x00 cannot appear in Telegram text and survives html.escape untouched.
_PLACEHOLDER = "\x00{}\x00"


def markdown_to_html(text: str) -> str:
    """
    Convert the Markdown subset LLMs actually emit into Telegram HTML.

    Supported: fenced and inline code, bold, italic, strikethrough, links, and
    headings (rendered as bold). Everything else is escaped and passed through.
    """
    blocks: List[str] = []

    def stash(rendered: str) -> str:
        blocks.append(rendered)
        return _PLACEHOLDER.format(len(blocks) - 1)

    # Code comes out first so its contents never get Markdown-substituted.
    def fence(match: re.Match) -> str:
        body = html.escape(match.group(2))
        return stash(f"<pre><code>{body}</code></pre>")

    def inline(match: re.Match) -> str:
        return stash(f"<code>{html.escape(match.group(1))}</code>")

    text = _FENCE.sub(fence, text)
    text = _INLINE_CODE.sub(inline, text)

    text = html.escape(text)

    # Links before emphasis, so underscores inside URLs aren't read as italics.
    # The URL is NOT escaped again here: html.escape above already ran over the
    # whole string, and a second pass turns `?a=1&b=2` into `?a=1&amp;amp;b=2`,
    # which Telegram decodes back to a broken `&amp;` in the href. Only `"` is
    # still unescaped at this point, and it cannot appear in the matched URL
    # because _LINK stops at whitespace and `)`.
    text = _LINK.sub(lambda m: stash(f'<a href="{m.group(2)}">{m.group(1)}</a>'), text)

    text = _HEADING.sub(lambda m: f"<b>{m.group(2)}</b>", text)
    text = _BOLD.sub(r"<b>\1</b>", text)
    text = _STRIKE.sub(r"<s>\1</s>", text)
    text = _ITALIC_STAR.sub(r"<i>\1</i>", text)
    text = _ITALIC_UNDERSCORE.sub(r"<i>\1</i>", text)
    text = _BULLET.sub(r"\1• ", text)

    # Restore in reverse index order. A later stash can contain an earlier
    # placeholder -- inline code used as a link label produces
    # `<a href="...">\x000\x00</a>` as block 1 -- so replacing block 0 first
    # finds nothing, and re-inserting it afterwards would leave a raw NUL
    # placeholder in the sent message.
    for index in reversed(range(len(blocks))):
        text = text.replace(_PLACEHOLDER.format(index), blocks[index])

    return text


def split_message(text: str, limit: int = CHUNK_LIMIT) -> List[str]:
    """
    Split text into Telegram-sized chunks, breaking on line boundaries.

    A fenced code block spanning a split is closed at the end of one chunk and
    reopened at the start of the next, so neither half renders as broken
    Markdown once converted.

    Args:
        text: Message text to split
        limit: Maximum characters per chunk

    Returns:
        List of chunks, each within `limit` (plus fence overhead)
    """
    if len(text) <= limit:
        return [text]

    chunks: List[str] = []
    current: List[str] = []
    length = 0
    fence_open = False

    def flush(closing: bool) -> None:
        nonlocal current, length
        if not current:
            return
        if closing:
            current.append("```")
        chunks.append("\n".join(current))
        current = []
        length = 0

    for line in text.split("\n"):
        # A single line can exceed the limit on its own; hard-wrap it.
        pieces = [line[i:i + limit] for i in range(0, len(line), limit)] or [""]
        for piece in pieces:
            if current and length + len(piece) + 1 > limit:
                flush(closing=fence_open)
                if fence_open:
                    current.append("```")
                    length = 3
            current.append(piece)
            length += len(piece) + 1
            if piece.lstrip().startswith("```"):
                fence_open = not fence_open

    flush(closing=False)
    return [c for c in chunks if c.strip()]


def split_for_send(text: str, limit: int = TELEGRAM_MAX_MESSAGE) -> List[str]:
    """
    Split text so that each chunk's *rendered HTML* fits Telegram's limit.

    `split_message` budgets the source Markdown, but `markdown_to_html` escapes
    afterwards: a chunk that is all `&` grows fivefold. Splitting on the source
    length alone therefore produced chunks that Telegram rejected, and the
    caller silently fell back to unformatted plain text. This re-splits any
    chunk whose rendered form is still too large.

    Args:
        text: Message text in Markdown
        limit: Maximum rendered length per chunk

    Returns:
        List of Markdown chunks, each of which renders to <= limit characters
    """
    result: List[str] = []

    for chunk in split_message(text, CHUNK_LIMIT):
        if len(markdown_to_html(chunk)) <= limit:
            result.append(chunk)
            continue

        budget = CHUNK_LIMIT
        while budget > MIN_CHUNK_LIMIT:
            budget //= 2
            pieces = split_message(chunk, budget)
            if all(len(markdown_to_html(p)) <= limit for p in pieces):
                result.extend(pieces)
                break
        else:
            # Below MIN_CHUNK_LIMIT even a fully-escaped chunk fits.
            result.extend(split_message(chunk, MIN_CHUNK_LIMIT))

    return result
