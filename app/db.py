"""SQLite schema and connections for persistent FPL plans."""
from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "fpl.db"
DEFAULT_USER_ID = 123

_INIT_LOCK = threading.Lock()

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS teams (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL REFERENCES users(user_id),
        player_id INTEGER NOT NULL, purchase_price REAL NOT NULL,
        selling_price REAL NOT NULL, is_captain INTEGER DEFAULT 0,
        is_vice_captain INTEGER DEFAULT 0, bench_order INTEGER,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS team_meta (
        user_id INTEGER PRIMARY KEY REFERENCES users(user_id),
        bank_balance REAL DEFAULT 0.0, free_transfers INTEGER DEFAULT 1,
        fpl_team_id INTEGER, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
)

_SCHEMA = ";\n".join(stmt.strip() for stmt in _SCHEMA_STATEMENTS) + ";\n"

_META_COLUMNS = {
    "original_squad_json": "TEXT", "original_bank": "REAL", "original_ft": "INTEGER",
    "season": "TEXT", "imported_gw": "INTEGER", "plan_gw": "INTEGER",
    "imported_at": "TEXT", "plan_deadline": "TEXT", "active_chip": "TEXT",
    "wildcard": "INTEGER NOT NULL DEFAULT 0",
    "transfers_made": "INTEGER NOT NULL DEFAULT 0",
    "initial_free_transfers": "INTEGER NOT NULL DEFAULT 1",
    "finances_confirmed": "INTEGER NOT NULL DEFAULT 0",
    "history_json": "TEXT NOT NULL DEFAULT '[]'",
    "baseline_json": "TEXT", "revision": "INTEGER NOT NULL DEFAULT 0",
}

_REQUIRED_TABLES = {"users", "teams", "team_meta"}


@contextmanager
def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _schema_ready(conn: sqlite3.Connection) -> bool:
    tables = {
        row["name"]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    if not _REQUIRED_TABLES.issubset(tables):
        return False
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(team_meta)")}
    if not set(_META_COLUMNS).issubset(columns):
        return False
    user_exists = conn.execute(
        "SELECT 1 FROM users WHERE user_id = ? LIMIT 1", (DEFAULT_USER_ID,)
    ).fetchone()
    if not user_exists:
        return False
    index_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'teams_user_player' LIMIT 1"
    ).fetchone()
    if not index_exists:
        duplicates = conn.execute(
            "SELECT 1 FROM teams GROUP BY user_id, player_id HAVING COUNT(*) > 1 LIMIT 1"
        ).fetchone()
        if not duplicates:
            return False
    return True


def init_db() -> None:
    """Migrate without changing existing ownership or inventing a demo squad."""
    with _INIT_LOCK:
        for attempt in range(4):
            try:
                with get_conn() as conn:
                    if _schema_ready(conn):
                        return
                    conn.execute("BEGIN IMMEDIATE")
                    for stmt in _SCHEMA_STATEMENTS:
                        conn.execute(stmt)
                    columns = {r["name"] for r in conn.execute("PRAGMA table_info(team_meta)")}
                    for name, sql_type in _META_COLUMNS.items():
                        if name not in columns:
                            conn.execute(f"ALTER TABLE team_meta ADD COLUMN {name} {sql_type}")
                    conn.execute(
                        "INSERT OR IGNORE INTO users (user_id, username) VALUES (?, ?)",
                        (DEFAULT_USER_ID, "theodor"),
                    )
                    # Keep corrupt legacy rows available for diagnosis/reimport. A unique
                    # index cannot be installed over those rows; mutation validation still
                    # rejects them, and the next startup after reimport installs the index.
                    duplicates = conn.execute(
                        "SELECT 1 FROM teams GROUP BY user_id, player_id HAVING COUNT(*) > 1 LIMIT 1"
                    ).fetchone()
                    if not duplicates:
                        conn.execute(
                            "CREATE UNIQUE INDEX IF NOT EXISTS teams_user_player "
                            "ON teams(user_id, player_id)"
                        )
                return
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if attempt < 3 and ("locked" in msg or "busy" in msg):
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise


def get_default_user_id() -> int:
    return DEFAULT_USER_ID
