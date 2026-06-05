"""State backends for EMA statistics and monthly usage aggregates.

Two interchangeable implementations behind :class:`StateBackend`:

* :class:`InMemoryBackend` - default; nothing persists across processes.
* :class:`SQLiteBackend`   - used when ``OptimizerConfig.state_path`` is set;
  a local SQLite database (WAL mode) keeps EMA stats and monthly usage.

Only the standard library is used.
"""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .types import ModelStats


@dataclass
class UsageRecord:
    """Per (user, project, month) spend aggregate."""

    calls: int = 0
    spent_usd: float = 0.0
    spent_ils: float = 0.0


class StateBackend(ABC):
    """Persistence interface for EMA stats and usage aggregates."""

    @abstractmethod
    def load_model_stats(self, key: str) -> Optional[ModelStats]:
        ...

    @abstractmethod
    def save_model_stats(self, key: str, stats: ModelStats) -> None:
        ...

    @abstractmethod
    def load_usage(self, user_id: str, project_id: str, month: str) -> UsageRecord:
        ...

    @abstractmethod
    def add_usage(
        self,
        user_id: str,
        project_id: str,
        month: str,
        spent_usd: float,
        spent_ils: float,
    ) -> UsageRecord:
        ...

    def close(self) -> None:  # optional override
        ...


class InMemoryBackend(StateBackend):
    """Process-local state. Lost when the interpreter exits."""

    def __init__(self) -> None:
        self._stats: Dict[str, ModelStats] = {}
        self._usage: Dict[Tuple[str, str, str], UsageRecord] = {}

    def load_model_stats(self, key: str) -> Optional[ModelStats]:
        stats = self._stats.get(key)
        if stats is None:
            return None
        # Return a copy so callers mutate their own instance.
        return ModelStats(
            count=stats.count,
            ema_ratio=stats.ema_ratio,
            ema_variance=stats.ema_variance,
            last_ratio=stats.last_ratio,
        )

    def save_model_stats(self, key: str, stats: ModelStats) -> None:
        self._stats[key] = stats

    def load_usage(self, user_id: str, project_id: str, month: str) -> UsageRecord:
        rec = self._usage.get((user_id, project_id, month))
        if rec is None:
            return UsageRecord()
        return UsageRecord(rec.calls, rec.spent_usd, rec.spent_ils)

    def add_usage(
        self,
        user_id: str,
        project_id: str,
        month: str,
        spent_usd: float,
        spent_ils: float,
    ) -> UsageRecord:
        key = (user_id, project_id, month)
        rec = self._usage.get(key) or UsageRecord()
        rec = UsageRecord(
            calls=rec.calls + 1,
            spent_usd=rec.spent_usd + spent_usd,
            spent_ils=rec.spent_ils + spent_ils,
        )
        self._usage[key] = rec
        return UsageRecord(rec.calls, rec.spent_usd, rec.spent_ils)


class SQLiteBackend(StateBackend):
    """SQLite-backed state with WAL mode for safe concurrent reads.

    Schema
    ------
    ``model_stats(key, count, ema_ratio, ema_variance, last_ratio)``
        One row per EMA key (see :meth:`CallContext.key`).
    ``usage(user_id, project_id, month, calls, spent_usd, spent_ils)``
        One row per (user, project, YYYY-MM) spend aggregate.
    """

    def __init__(self, path: str) -> None:
        # check_same_thread=False keeps the sync wrapper usable from a thread
        # pool; writes are serialized by SQLite's own locking.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS model_stats (
                key           TEXT PRIMARY KEY,
                count         INTEGER NOT NULL DEFAULT 0,
                ema_ratio     REAL    NOT NULL DEFAULT 0,
                ema_variance  REAL    NOT NULL DEFAULT 0,
                last_ratio    REAL    NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS usage (
                user_id     TEXT NOT NULL,
                project_id  TEXT NOT NULL,
                month       TEXT NOT NULL,
                calls       INTEGER NOT NULL DEFAULT 0,
                spent_usd   REAL    NOT NULL DEFAULT 0,
                spent_ils   REAL    NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, project_id, month)
            );
            """
        )
        self._conn.commit()

    def load_model_stats(self, key: str) -> Optional[ModelStats]:
        row = self._conn.execute(
            "SELECT count, ema_ratio, ema_variance, last_ratio "
            "FROM model_stats WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return ModelStats(
            count=row["count"],
            ema_ratio=row["ema_ratio"],
            ema_variance=row["ema_variance"],
            last_ratio=row["last_ratio"],
        )

    def save_model_stats(self, key: str, stats: ModelStats) -> None:
        self._conn.execute(
            """
            INSERT INTO model_stats (key, count, ema_ratio, ema_variance, last_ratio)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                count        = excluded.count,
                ema_ratio    = excluded.ema_ratio,
                ema_variance = excluded.ema_variance,
                last_ratio   = excluded.last_ratio
            """,
            (key, stats.count, stats.ema_ratio, stats.ema_variance, stats.last_ratio),
        )
        self._conn.commit()

    def load_usage(self, user_id: str, project_id: str, month: str) -> UsageRecord:
        row = self._conn.execute(
            "SELECT calls, spent_usd, spent_ils FROM usage "
            "WHERE user_id = ? AND project_id = ? AND month = ?",
            (user_id, project_id, month),
        ).fetchone()
        if row is None:
            return UsageRecord()
        return UsageRecord(row["calls"], row["spent_usd"], row["spent_ils"])

    def add_usage(
        self,
        user_id: str,
        project_id: str,
        month: str,
        spent_usd: float,
        spent_ils: float,
    ) -> UsageRecord:
        self._conn.execute(
            """
            INSERT INTO usage (user_id, project_id, month, calls, spent_usd, spent_ils)
            VALUES (?, ?, ?, 1, ?, ?)
            ON CONFLICT(user_id, project_id, month) DO UPDATE SET
                calls     = calls + 1,
                spent_usd = spent_usd + excluded.spent_usd,
                spent_ils = spent_ils + excluded.spent_ils
            """,
            (user_id, project_id, month, spent_usd, spent_ils),
        )
        self._conn.commit()
        return self.load_usage(user_id, project_id, month)

    def close(self) -> None:
        self._conn.close()


def make_backend(state_path: Optional[str]) -> StateBackend:
    """Factory: SQLite when a path is given, otherwise in-memory."""
    if state_path:
        return SQLiteBackend(state_path)
    return InMemoryBackend()
