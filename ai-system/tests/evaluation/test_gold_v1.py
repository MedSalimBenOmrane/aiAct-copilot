"""Intégrité du jeu figé gold-v1 (fichier versionné, empreinte dans son manifeste)."""

from collections import Counter

import pytest

from aiact.evaluation.gold import GOLD_V1_PATH, check_gold, coverage_gaps, load_gold, verify_frozen

pytestmark = pytest.mark.skipif(not GOLD_V1_PATH.exists(), reason="gold-v1 pas encore figé")


def test_file_matches_its_manifest() -> None:
    manifest = verify_frozen(GOLD_V1_PATH)
    assert (manifest["n_dev"], manifest["n_test"]) == (80, 40)


def test_split_is_valid_and_balanced() -> None:
    questions = load_gold(GOLD_V1_PATH)
    check_gold(questions, require_split=True)
    assert Counter(q.split for q in questions) == {"dev": 80, "test": 40}
    # Seul le régime « minimal » (une seule question) ne peut pas être des deux côtés.
    assert [g.split(" ")[0] for g in coverage_gaps(questions)] == ["classification/minimal"]
