"""Message chunking and Markdown -> Telegram HTML conversion."""

import pytest

from formatting import CHUNK_LIMIT, TELEGRAM_MAX_MESSAGE, markdown_to_html, split_message


class TestSplitMessage:
    def test_short_text_is_one_chunk(self):
        assert split_message("hello") == ["hello"]

    def test_long_text_respects_limit(self):
        text = "\n".join(f"line {i}" * 20 for i in range(500))
        chunks = split_message(text)
        assert len(chunks) > 1
        # Fence reopening can add a few chars; must still clear Telegram's cap.
        assert all(len(c) <= TELEGRAM_MAX_MESSAGE for c in chunks)

    def test_no_content_is_lost(self):
        text = "\n".join(f"line {i}" for i in range(2000))
        rejoined = "\n".join(split_message(text))
        for i in (0, 999, 1999):
            assert f"line {i}" in rejoined

    def test_single_overlong_line_is_hard_wrapped(self):
        chunks = split_message("x" * (CHUNK_LIMIT * 3))
        assert len(chunks) >= 3
        assert all(len(c) <= TELEGRAM_MAX_MESSAGE for c in chunks)

    def test_code_fence_is_closed_and_reopened_across_a_split(self):
        body = "\n".join(f"code line {i}" for i in range(600))
        chunks = split_message(f"intro\n```python\n{body}\n```")
        assert len(chunks) > 1
        # Every chunk must contain an even number of fences to render cleanly.
        for chunk in chunks:
            assert chunk.count("```") % 2 == 0

    def test_no_empty_chunks(self):
        chunks = split_message("\n" * 5000)
        assert all(c.strip() for c in chunks)


class TestMarkdownToHtml:
    def test_bold_and_italic(self):
        assert markdown_to_html("**bold**") == "<b>bold</b>"
        assert markdown_to_html("*it*") == "<i>it</i>"
        assert markdown_to_html("_it_") == "<i>it</i>"

    def test_html_is_escaped(self):
        assert markdown_to_html("<script>alert(1)</script>") == (
            "&lt;script&gt;alert(1)&lt;/script&gt;"
        )

    def test_ampersand_escaped_once(self):
        assert markdown_to_html("Tom & Jerry") == "Tom &amp; Jerry"

    def test_inline_code_contents_are_escaped_not_parsed(self):
        assert markdown_to_html("`a <b> **c**`") == "<code>a &lt;b&gt; **c**</code>"

    def test_fenced_block_becomes_pre_code(self):
        out = markdown_to_html("```python\nx = 1 < 2\n```")
        assert out.startswith("<pre><code>")
        assert "1 &lt; 2" in out

    def test_link_conversion(self):
        assert markdown_to_html("[site](https://example.com)") == (
            '<a href="https://example.com">site</a>'
        )

    def test_underscores_in_urls_are_not_italics(self):
        out = markdown_to_html("[x](https://example.com/a_b_c)")
        assert "<i>" not in out
        assert "a_b_c" in out

    def test_multiplication_is_not_italics(self):
        assert markdown_to_html("2 * 3 * 4") == "2 * 3 * 4"

    def test_snake_case_is_not_italics(self):
        assert "<i>" not in markdown_to_html("call some_function_name now")

    def test_heading_becomes_bold(self):
        assert markdown_to_html("## Title") == "<b>Title</b>"

    def test_strikethrough(self):
        assert markdown_to_html("~~gone~~") == "<s>gone</s>"

    def test_bullets_become_dots(self):
        assert markdown_to_html("- one\n- two") == "• one\n• two"

    def test_search_result_shape_survives(self):
        """The exact format format_search_results() produces."""
        out = markdown_to_html(
            "**Search results for: x** (via tavily)\n\n"
            "1. **Some Title**\n   https://example.com/a_b\n   snippet & more\n"
        )
        assert "<b>Some Title</b>" in out
        assert "&amp;" in out
        assert out.count("<b>") == out.count("</b>")

    def test_unmatched_marker_does_not_produce_stray_tags(self):
        out = markdown_to_html("a * b")
        assert "<i>" not in out and "</i>" not in out
