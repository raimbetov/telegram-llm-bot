"""
Conversation history persistence.

History was previously in-memory only, so every restart or redeploy wiped every
chat. This stores it in SQLite instead.

Deployment note: on Railway (and most PaaS) the container filesystem is
ephemeral, so `DB_PATH` must point at a mounted volume for this to survive a
redeploy. Without a volume it still survives ordinary process restarts and
crashes, which is the common case.
"""

import json
import logging
import sqlite3
import threading
from typing import List, Optional

from llm.base import Message, ToolCall

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    chat_id      INTEGER NOT NULL,
    seq          INTEGER NOT NULL,
    role         TEXT    NOT NULL,
    content      TEXT    NOT NULL DEFAULT '',
    tool_calls   TEXT,
    tool_call_id TEXT,
    name         TEXT,
    PRIMARY KEY (chat_id, seq)
);
"""


class HistoryStore:
    """
    SQLite-backed conversation history.

    Histories are short (bounded by MAX_HISTORY_TURNS), so a chat's rows are
    rewritten wholesale on every append. That keeps trimming logic in one place
    -- the store never has to reason about which messages were dropped.
    """

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        # Chats whose saved rows could not be read, so must not be overwritten.
        self._unread = set()
        # check_same_thread=False: writes can arrive from asyncio worker threads.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        logger.info(f"History store ready at {path}")

    def load(self, chat_id: int) -> List[Message]:
        """
        Load a chat's persisted history, oldest first.

        Returns an empty list if the database can't be read. History is a
        convenience, not correctness -- a corrupt file or a volume that vanished
        after a redeploy should cost the chat its backlog, not fail every
        message in it forever.

        The chat is then marked unread, and replace() leaves its rows alone
        until a later load() succeeds. Otherwise one failed read would look like
        an empty chat, and the next message would overwrite the real history.
        """
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT role, content, tool_calls, tool_call_id, name "
                    "FROM messages WHERE chat_id = ? ORDER BY seq",
                    (chat_id,),
                ).fetchall()
        except sqlite3.Error as e:
            logger.error(f"Could not load history for chat {chat_id}: {e}")
            self._unread.add(chat_id)
            return []
        self._unread.discard(chat_id)

        messages = []
        for role, content, tool_calls, tool_call_id, name in rows:
            messages.append(
                Message(
                    role=role,
                    content=content or "",
                    tool_calls=_decode_tool_calls(tool_calls),
                    tool_call_id=tool_call_id,
                    name=name,
                )
            )
        return messages

    def is_unread(self, chat_id: int) -> bool:
        """Whether the last attempt to read this chat's history failed."""
        return chat_id in self._unread

    def replace(self, chat_id: int, messages: List[Message]) -> None:
        """Replace a chat's stored history, unless it holds rows we couldn't read."""
        if chat_id in self._unread:
            logger.warning(
                f"Not saving history for chat {chat_id}: its stored history "
                f"could not be read and would be overwritten"
            )
            return
        rows = [
            (
                chat_id,
                seq,
                msg.role,
                msg.content or "",
                _encode_tool_calls(msg.tool_calls),
                msg.tool_call_id,
                msg.name,
            )
            for seq, msg in enumerate(messages)
        ]
        try:
            with self._lock, self._conn:
                self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
                self._conn.executemany(
                    "INSERT INTO messages "
                    "(chat_id, seq, role, content, tool_calls, tool_call_id, name) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
        except sqlite3.Error as e:
            # History is a convenience, not correctness -- never take the bot
            # down because the disk is unhappy.
            logger.error(f"Could not persist history for chat {chat_id}: {e}")

    def clear(self, chat_id: int) -> None:
        """Drop a chat's stored history."""
        try:
            with self._lock, self._conn:
                self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            self._unread.discard(chat_id)
        except sqlite3.Error as e:
            logger.error(f"Could not clear history for chat {chat_id}: {e}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _encode_tool_calls(tool_calls: Optional[List[ToolCall]]) -> Optional[str]:
    if not tool_calls:
        return None
    return json.dumps(
        [{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in tool_calls]
    )


def _decode_tool_calls(raw: Optional[str]) -> Optional[List[ToolCall]]:
    if not raw:
        return None
    try:
        return [
            ToolCall(id=item["id"], name=item["name"], arguments=item.get("arguments") or {})
            for item in json.loads(raw)
        ]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        # A half-written tool call would desync the provider round-trip; drop it.
        logger.warning(f"Discarding unreadable tool_calls row: {e}")
        return None
