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
