"""Mêmes tests de quotas sur PostgreSQL (migration Alembic dans un schéma jetable)."""

import os
import uuid

import pytest

from tests.api import test_quota as base

pytestmark = pytest.mark.integration


@pytest.fixture
def make_store():
    import psycopg
    from alembic.config import Config

    from aiact.adapters.storage.quota_pg import PostgresQuotaStore, make_engine
    from aiact.config import AI_SYSTEM_ROOT, database_url, load_config
    from alembic import command

    url = database_url(load_config())
    try:
        psycopg.connect(url).close()
    except psycopg.OperationalError:
        if os.environ.get("AIACT_REQUIRE_DB") == "1":
            raise
        pytest.skip("PostgreSQL injoignable : docker compose up -d")
    engines, schemas = [], []

    def factory():
        schema = f"t21_{uuid.uuid4().hex[:10]}"
        cfg = Config(str(AI_SYSTEM_ROOT / "alembic.ini"))
        cfg.attributes.update(url=url, schema=schema)
        command.upgrade(cfg, "head")
        schemas.append(schema)
        engine = make_engine(url, schema=schema)
        engines.append(engine)
        return PostgresQuotaStore(engine, base.LIMITS)

    yield factory
    with psycopg.connect(url, autocommit=True) as conn:
        for s in schemas:
            conn.execute(f'DROP SCHEMA "{s}" CASCADE')


test_duplicate_request_id_never_reserves_twice = base.test_duplicate_request_id_never_reserves_twice
test_one_question_in_progress_per_user = base.test_one_question_in_progress_per_user
test_ten_questions_per_user_per_day = base.test_ten_questions_per_user_per_day
test_daily_budget_counts_reservations_then_real_cost = (
    base.test_daily_budget_counts_reservations_then_real_cost
)
test_total_budget_never_resets_by_itself = base.test_total_budget_never_resets_by_itself
test_crashed_reservation_expires_and_stays_counted_at_worst_case = (
    base.test_crashed_reservation_expires_and_stays_counted_at_worst_case
)


async def test_simultaneous_reservations_are_serialized(make_store) -> None:
    """20 réservations simultanées du même utilisateur : une seule passe (1 en cours)."""
    import asyncio

    from aiact.api.quota import QuotaRefused

    s = make_store()

    async def one(i):
        try:
            await s.reserve(f"r{i}", "same-user", 0.06, base.NOW)
            return "ok"
        except QuotaRefused as e:
            return e.kind

    out = await asyncio.gather(*(one(i) for i in range(20)))
    assert out.count("ok") == 1 and out.count("user_busy") == 19
    await s.engine.dispose()
