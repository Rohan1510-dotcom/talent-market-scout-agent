"""Long-term memory: a LangGraph Store that remembers user preferences across runs.

The checkpointer remembers *one run* (so a paused thread can resume); the Store
remembers *the user* across threads and process restarts. We keep it in SQLite
so preferences survive restarting the CLI or the web app.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / ".data" / "memory.sqlite"


def open_store(path: Path | str = DEFAULT_STORE_PATH) -> SqliteStore:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store


def _ns(user_id: str) -> tuple[str, str]:
    return ("preferences", user_id or "default")


def load_preferences(store: BaseStore | None, user_id: str) -> dict:
    if store is None:
        return {}
    item = store.get(_ns(user_id), "defaults")
    return dict(item.value) if item else {}


def save_preferences(store: BaseStore | None, user_id: str, updates: dict) -> None:
    if store is None:
        return
    prefs = load_preferences(store, user_id)
    prefs.update({k: v for k, v in updates.items() if v})
    store.put(_ns(user_id), "defaults", prefs)


def clear_preferences(store: BaseStore | None, user_id: str) -> None:
    if store is not None:
        store.delete(_ns(user_id), "defaults")
