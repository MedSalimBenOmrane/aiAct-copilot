"""Phase 4 (T-28) : verrou du protocole."""

from pathlib import Path

import pytest

from aiact.evaluation.phase4 import check_lock, load_protocol, write_lock


class TestLock:
    def test_lock_then_check(self, tmp_path: Path) -> None:
        lock = tmp_path / "p.lock.json"
        written = write_lock({"a": 1}, lock, gold_hash="g", confirm_hash="c")
        assert check_lock({"a": 1}, lock)["protocol_hash"] == written["protocol_hash"]

    def test_check_refuses_modified_protocol(self, tmp_path: Path) -> None:
        lock = tmp_path / "p.lock.json"
        write_lock({"a": 1}, lock, gold_hash="g", confirm_hash="c")
        with pytest.raises(RuntimeError, match="modifié"):
            check_lock({"a": 2}, lock)

    def test_relock_with_other_content_refused(self, tmp_path: Path) -> None:
        lock = tmp_path / "p.lock.json"
        write_lock({"a": 1}, lock, gold_hash="g", confirm_hash="c")
        with pytest.raises(RuntimeError, match="déjà verrouillé"):
            write_lock({"a": 2}, lock, gold_hash="g", confirm_hash="c")

    def test_check_without_lock(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="non verrouillé"):
            check_lock({"a": 1}, tmp_path / "absent.json")


def test_protocol_rules_are_written() -> None:
    proto = load_protocol()
    assert proto["split"] == "dev"
    assert proto["adoption"]["min_gain"] == 0.03
    assert proto["budget_usd"] == 5.0
    assert proto["step_C"]["additions_max_tokens"] == 1000
    assert proto["step_D"]["judge"] == "none"


# ------------------------------------------------------------------ étape A : fonctions pures
from aiact.domain.models import Chunk  # noqa: E402
from aiact.evaluation.phase4 import (  # noqa: E402
    alternate_union,
    compare_to_reference,
    decide_adoption,
    recall_row,
    rrf_fuse,
)


def _chunk(cid: str, units: tuple[str, ...], n: int = 10) -> Chunk:
    return Chunk(id=cid, source="AIA", text=cid, units=units, n_tokens=n)


class TestFusion:
    def test_rrf_rank_only_ties_by_id(self) -> None:
        assert rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], rrf_k=60) == ["a", "b", "c", "d"]

    def test_rrf_depth_limits_each_ranking(self) -> None:
        assert rrf_fuse([["a", "b"], ["c", "d"]], rrf_k=60, depth=1) == ["a", "c"]

    def test_alternate_union_dedups(self) -> None:
        assert alternate_union(["a", "b", "c"], ["b", "x"]) == ["a", "b", "x", "c"]


class TestRecall:
    def test_recall_counts_articles_in_token_window(self) -> None:
        cmap = {
            "p1": _chunk("p1", ("AIA:art5(1)(a)",), 10),
            "p2": _chunk("p2", ("RGPD:art9(1)",), 10),
            "p3": _chunk("p3", ("AIA:art6(3)",), 10),
        }
        gold = {"AIA:art5", "RGPD:art9", "AIA:art6"}
        row = recall_row(gold, ["p1", "p2", "p3"], cmap, tokens=20)
        assert row["recall"] == 2 / 3 and not row["complete"]
        assert row["missing"] == ["AIA:art6"]


class TestDecision:
    def test_compare_and_adopt(self) -> None:
        ref = [0.5] * 30
        good = [0.6] * 30
        same = [0.5] * 29 + [0.6]
        cmp = compare_to_reference({"ref": ref, "good": good, "same": same}, "ref", seed=1)
        assert cmp["good"]["significant"] and cmp["good"]["diff"] == pytest.approx(0.1)
        assert not cmp["same"]["significant"]
        d = decide_adoption(cmp, "ref", min_gain=0.03)
        assert d["winner"] == "good" and d["adopted"] == ["good"]

    def test_gain_without_significance_is_runner_up(self) -> None:
        cmp = {
            "ref": {"mean": 0.5, "diff": 0.0, "low": 0.0, "high": 0.0, "significant": False},
            "x": {"mean": 0.54, "diff": 0.04, "low": -0.01, "high": 0.09, "significant": False},
        }
        d = decide_adoption(cmp, "ref", min_gain=0.03)
        assert d["winner"] == "ref" and d["runner_up"] == "x"


def test_dense_rank_ties_by_id() -> None:
    import numpy as np

    from aiact.evaluation.phase4 import dense_rank

    m = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert dense_rank(m, np.array([2.0, 0.0]), ["b", "a", "c"], 3) == ["a", "b", "c"]


# ------------------------------------------------------------------ étape B : fonctions pures
from aiact.evaluation.phase4 import (  # noqa: E402
    balanced_window,
    parse_query_plan,
    routing_errors,
    split_budget,
)


def _c(cid: str, act: str, n: int = 10) -> Chunk:
    return Chunk(id=cid, source=act, text=cid, units=(f"{act}:art1(1)",), n_tokens=n)


class TestBalancedWindow:
    def test_half_each_then_leftover(self) -> None:
        cmap = {i: _c(i, "AIA") for i in ("a1", "a2", "a3", "a4")} | {"r1": _c("r1", "RGPD")}
        ids = ["a1", "a2", "a3", "a4", "r1"]
        # 40 tokens : 20 pour chaque règlement ; le RGPD n'en utilise que 10, l'AI Act reprend 10
        assert balanced_window(ids, cmap, tokens=40, max_n=200) == ["a1", "a2", "a3", "r1"]

    def test_without_rgpd_takes_all(self) -> None:
        cmap = {i: _c(i, "AIA") for i in ("a1", "a2", "a3")}
        assert balanced_window(["a1", "a2", "a3"], cmap, tokens=30, max_n=200) == ["a1", "a2", "a3"]


class TestQueryPlan:
    def test_parses_json_in_text(self) -> None:
        text = 'Voici : {"acts": ["RGPD", "AIA", "X"], "queries": ["q1", "q2", "q3", "q4"]}'
        plan = parse_query_plan(text)
        assert plan == {"acts": ["AIA", "RGPD"], "queries": ["q1", "q2", "q3"], "parsed": True}

    def test_unparsable_falls_back_to_both_acts(self) -> None:
        assert parse_query_plan("pas de json") == {
            "acts": ["AIA", "RGPD"],
            "queries": [],
            "parsed": False,
        }

    def test_routing_errors(self) -> None:
        assert routing_errors(["AIA"], {"AIA", "RGPD"}) == {"missed": ["RGPD"], "extra": []}


class TestSplitBudget:
    def test_equal_share_then_leftover_by_score(self) -> None:
        cmap = {i: _c(i, "AIA") for i in ("a1", "a2", "a3")} | {"r1": _c("r1", "RGPD")}
        ranked = {"AIA": [("a1", 0.9), ("a2", 0.8), ("a3", 0.1)], "RGPD": [("r1", 0.5)]}
        # 30 tokens : 15 chacun -> a1, r1 ; reste 10 -> a2 (meilleur score restant)
        assert split_budget(ranked, cmap, budget=30) == ["a1", "a2", "r1"]


# ------------------------------------------------------------------ étape C : fonctions pures
from aiact.evaluation.phase4 import (  # noqa: E402
    add_within_budget,
    annex_iii_addition,
    cross_references,
    defined_terms,
    definition_additions,
)


class TestCrossReferences:
    def test_same_act_rgpd_and_annex(self) -> None:
        text = (
            "visé à l'article 6, paragraphe 2, conformément au paragraphe 3, à l'annexe III, "
            "et à l'article 35 du règlement (UE) 2016/679, "
            "ou à l'article 27 de la directive (UE) 2016/680"
        )
        refs = cross_references(text, act="AIA", article="AIA:art27")
        assert refs == ["AIA:art6(2)", "AIA:art27(3)", "AIA:annIII", "RGPD:art35"]

    def test_add_within_budget_skips_what_does_not_fit(self) -> None:
        cmap = {"x": _c("x", "AIA", 600), "y": _c("y", "AIA", 600), "z": _c("z", "AIA", 300)}
        assert add_within_budget(["x", "y", "z"], cmap, limit=1000) == ["x", "z"]


class TestDefinitions:
    def test_terms_and_matching(self) -> None:
        texts = {
            "AIA:art3(14)": "14) «composant de sécurité», un composant ...",
            "AIA:art3(60)": "60) «hypertrucage», une image ...",
            "RGPD:art4(4)": "4) «profilage», toute forme ...",
        }
        terms = defined_terms(texts)
        assert terms["AIA:art3(14)"] == "composant de sécurité"
        hits = definition_additions("Un composant de sécurité de jouet ?", terms)
        assert hits == ["AIA:art3(14)"]

    def test_annex_iii_only_when_art6_or_annex_in_context(self) -> None:
        cmap = {
            "p6": Chunk(id="p6", source="AIA", text="", units=("AIA:art6(2)",), n_tokens=10),
            "pa": Chunk(id="pa", source="AIA", text="", units=("AIA:annIII(4)",), n_tokens=10),
            "px": Chunk(id="px", source="AIA", text="", units=("AIA:art50(1)",), n_tokens=10),
        }
        assert annex_iii_addition(["p6"], ["p6", "px", "pa"], cmap) == ["pa"]
        assert annex_iii_addition(["px"], ["px", "pa"], cmap) == []


def test_trim_for_additions() -> None:
    from aiact.evaluation.phase4 import with_additions

    cmap = {i: _c(i, "AIA", 10) for i in ("a", "b", "c", "x")}
    assert with_additions(["a", "b", "c"], ["x"], cmap, budget=30) == ["a", "b", "x"]
    assert with_additions(["a"], ["x"], cmap, budget=30) == ["a", "x"]


def test_parallel_map_keeps_order_and_wall_time() -> None:
    import time

    from aiact.evaluation.phase4 import parallel_map

    def slow(x: int) -> int:
        time.sleep(0.2)
        return x * 2

    start = time.perf_counter()
    assert parallel_map(slow, [1, 2, 3]) == [2, 4, 6]
    assert time.perf_counter() - start < 0.5


def test_locked_ledger_is_thread_safe(tmp_path) -> None:
    from aiact.evaluation.phase4 import LockedLedger, parallel_map

    ledger = LockedLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    parallel_map(lambda i: ledger.record("m", 0.01, 1), range(20))
    assert len(ledger.rows()) == 20


def test_decide_d_simplest_within_003() -> None:
    from aiact.evaluation.phase4 import decide_d

    fin = [
        {"name": "ref", "budget": 4000},
        {"name": "big", "budget": 12000},
        {"name": "route", "budget": 4000},
        {"name": "slow", "budget": 12000},
    ]
    s = {
        "ref": {"recall": 0.78, "llm_calls": 1, "eliminated_by": []},
        "big": {"recall": 0.85, "llm_calls": 1, "eliminated_by": []},
        "route": {"recall": 0.87, "llm_calls": 2, "eliminated_by": []},
        "slow": {"recall": 0.95, "llm_calls": 2, "eliminated_by": ["latency"]},
    }
    d = decide_d(fin, s)
    assert d["winner"] == "big" and d["eliminated"] == {"slow": ["latency"]}
