"""Quotas et plafonds : mêmes règles pour la mémoire (ici) et PostgreSQL (test_quota_pg)."""

from datetime import UTC, datetime, timedelta

import pytest

from aiact.api.quota import Limits, MemoryQuotaStore, QuotaRefused, seconds_to_utc_midnight

LIMITS = Limits(daily_budget_usd=2.0, total_budget_usd=20.0, user_daily_questions=10,
                user_in_progress=1, reservation_ttl_s=300)  # fmt: skip
NOW = datetime(2026, 12, 30, 22, 0, tzinfo=UTC)


async def refused(store, *args) -> QuotaRefused:
    with pytest.raises(QuotaRefused) as e:
        await store.reserve(*args)
    return e.value


def store_factory():
    return MemoryQuotaStore(LIMITS)


@pytest.fixture
def make_store():
    return store_factory


async def test_duplicate_request_id_never_reserves_twice(make_store) -> None:
    s = make_store()
    await s.reserve("r1", "u1", 0.06, NOW)
    await s.settle("r1", 0.01, "done")
    assert (await refused(s, "r1", "u1", 0.06, NOW)).kind == "duplicate"


async def test_one_question_in_progress_per_user(make_store) -> None:
    s = make_store()
    await s.reserve("r1", "u1", 0.06, NOW)
    e = await refused(s, "r2", "u1", 0.06, NOW)
    assert e.kind == "user_busy"
    await s.reserve("r3", "u2", 0.06, NOW)  # un autre utilisateur passe
    await s.settle("r1", 0.01, "done")
    await s.reserve("r2", "u1", 0.06, NOW)


async def test_ten_questions_per_user_per_day(make_store) -> None:
    s = make_store()
    for i in range(10):
        await s.reserve(f"r{i}", "u1", 0.01, NOW)
        await s.settle(f"r{i}", 0.01, "done")
    e = await refused(s, "r10", "u1", 0.01, NOW)
    assert e.kind == "user_daily" and e.retry_after_s == 2 * 3600
    await s.reserve("next-day", "u1", 0.01, NOW + timedelta(hours=3))


async def test_daily_budget_counts_reservations_then_real_cost(make_store) -> None:
    s = make_store()
    for i in range(33):  # 33 x 0,06 $ réservés = 1,98 $
        await s.reserve(f"r{i}", f"u{i}", 0.06, NOW)
    e = await refused(s, "x", "ux", 0.06, NOW)
    assert e.kind == "daily_budget" and e.retry_after_s == seconds_to_utc_midnight(NOW)
    for i in range(33):
        await s.settle(f"r{i}", 0.012, "done")  # réglées au coût réel
    await s.reserve("x", "ux", 0.06, NOW)
    t = await s.totals(NOW)
    assert t["day_usd"] == pytest.approx(33 * 0.012 + 0.06)


async def test_total_budget_never_resets_by_itself(make_store) -> None:
    s = make_store()
    day = NOW
    for d in range(10):  # 10 jours à 2 $ : 20 $ au total
        for i in range(4):
            rid = f"d{d}-{i}"
            await s.reserve(rid, f"u{d}{i}", 0.5, day)
            await s.settle(rid, 0.5, "done")
        day += timedelta(days=1)
    e = await refused(s, "late", "new", 0.06, day + timedelta(days=30))
    assert e.kind == "total_budget" and e.retry_after_s is None


async def test_crashed_reservation_expires_and_stays_counted_at_worst_case(make_store) -> None:
    s = make_store()
    await s.reserve("crash", "u1", 0.08, NOW)
    assert (await refused(s, "r2", "u1", 0.06, NOW + timedelta(seconds=10))).kind == "user_busy"
    later = NOW + timedelta(seconds=301)
    await s.reserve("r2", "u1", 0.06, later)  # la réservation orpheline a expiré
    assert (await s.totals(later))["total_usd"] == pytest.approx(0.08 + 0.06)
    await s.settle("crash", 0.0, "done")  # un règlement tardif ne réécrit pas l'expiration
    assert (await s.totals(later))["total_usd"] == pytest.approx(0.14)
