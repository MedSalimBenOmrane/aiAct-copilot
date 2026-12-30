"""Quotas et plafonds dans PostgreSQL (SQLAlchemy 2 async, psycopg), table `api_usage`
(migration Alembic 0001). Mêmes règles que `MemoryQuotaStore` (`api.quota.decide`).

Atomicité : chaque réservation prend un verrou consultatif de transaction
(`pg_advisory_xact_lock`) ; deux réservations ne se croisent jamais, même avec plusieurs
conteneurs.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from aiact.api.quota import Limits, decide

LOCK_KEY = 21_2026  # verrou consultatif des réservations (T-21)
_COUNTED = "CASE WHEN status = 'reserved' THEN reserved_usd ELSE coalesce(spent_usd, 0) END"


def async_url(url: str) -> str:
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def make_engine(url: str, *, schema: str | None = None, pool_size: int = 5) -> AsyncEngine:
    args: dict[str, Any] = {"options": f"-csearch_path={schema}"} if schema else {}
    return create_async_engine(async_url(url), pool_size=pool_size, connect_args=args)


class PostgresQuotaStore:
    def __init__(self, engine: AsyncEngine, limits: Limits) -> None:
        self.engine = engine
        self.limits = limits

    async def _expire(self, conn: Any, now: datetime) -> None:
        await conn.execute(
            text("UPDATE api_usage SET status = 'expired', spent_usd = reserved_usd, "
                 "settled_at = :now WHERE status = 'reserved' AND expires_at < :now"),
            {"now": now},
        )  # fmt: skip

    async def reserve(self, request_id: str, user_hash: str, usd: float, now: datetime) -> None:
        day = now.date()
        async with self.engine.begin() as conn:
            await conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": LOCK_KEY})
            await self._expire(conn, now)
            row = (
                await conn.execute(
                    text(f"""
                    SELECT
                      EXISTS (SELECT 1 FROM api_usage WHERE request_id = :rid),
                      coalesce((SELECT sum({_COUNTED}) FROM api_usage), 0),
                      coalesce((SELECT sum({_COUNTED}) FROM api_usage WHERE day = :day), 0),
                      (SELECT count(*) FROM api_usage
                        WHERE user_hash = :u AND status = 'reserved'),
                      (SELECT count(*) FROM api_usage WHERE user_hash = :u AND day = :day)
                    """),
                    {"rid": request_id, "day": day, "u": user_hash},
                )
            ).one()
            decide(duplicate=bool(row[0]), total_usd=float(row[1]), day_usd=float(row[2]),
                   user_open=int(row[3]), user_today=int(row[4]), usd=usd,
                   limits=self.limits, now=now)  # fmt: skip
            await conn.execute(
                text("INSERT INTO api_usage (request_id, user_hash, day, reserved_usd, status, "
                     "created_at, expires_at) VALUES (:rid, :u, :day, :usd, 'reserved', :now, "
                     ":exp)"),
                {"rid": request_id, "u": user_hash, "day": day, "usd": usd, "now": now,
                 "exp": now + timedelta(seconds=self.limits.reservation_ttl_s)},
            )  # fmt: skip

    async def settle(self, request_id: str, spent_usd: float, status: str) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(
                text("UPDATE api_usage SET spent_usd = :s, status = :st, settled_at = now() "
                     "WHERE request_id = :rid AND status = 'reserved'"),
                {"s": spent_usd, "st": status, "rid": request_id},
            )  # fmt: skip

    async def totals(self, now: datetime) -> dict[str, float]:
        async with self.engine.begin() as conn:
            await self._expire(conn, now)
            row = (
                await conn.execute(
                    text(f"SELECT coalesce(sum({_COUNTED}), 0), coalesce(sum({_COUNTED}) "
                         "FILTER (WHERE day = :day), 0) FROM api_usage"),
                    {"day": now.date()},
                )
            ).one()  # fmt: skip
        return {"total_usd": float(row[0]), "day_usd": float(row[1])}
