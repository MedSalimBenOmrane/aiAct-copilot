"""Jeu de confirmation de la phase 4 : gel, empreinte, usage unique."""

import json
from pathlib import Path

import pytest

from aiact.evaluation.confirmation import (
    ConfirmationUsedError,
    freeze_confirmation,
    load_confirmation,
)
from aiact.evaluation.gold import GoldQuestion, dump_gold


def _q(i: int, status: str = "validated") -> GoldQuestion:
    return GoldQuestion(
        id=f"c{i:03d}", question=f"question {i}", lang="fr", type="multi_article",
        units=("AIA:art26(2)", "AIA:art14(4)"), key_points=("k (AIA:art26(2)).",),
        reference_answer="r (AIA:art26(2)).", status=status,
    )  # fmt: skip


def _drafts(tmp_path: Path, qs: list[GoldQuestion]) -> Path:
    path = tmp_path / "drafts.yaml"
    dump_gold(qs, path)
    return path


class TestFreeze:
    def test_writes_file_and_manifest(self, tmp_path: Path) -> None:
        target = tmp_path / "confirm.yaml"
        manifest = freeze_confirmation(_drafts(tmp_path, [_q(1), _q(2)]), target)
        assert target.exists()
        assert manifest["n_questions"] == 2
        assert manifest["by_type"] == {"multi_article": 2}
        saved = json.loads((tmp_path / "confirm.manifest.json").read_text(encoding="utf-8"))
        assert saved["file_sha256"] == manifest["file_sha256"]

    def test_refuses_unaccepted_questions(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="c002"):
            freeze_confirmation(
                _drafts(tmp_path, [_q(1), _q(2, status="disputed")]), tmp_path / "c.yaml"
            )

    def test_refuses_to_overwrite(self, tmp_path: Path) -> None:
        target = tmp_path / "c.yaml"
        freeze_confirmation(_drafts(tmp_path, [_q(1)]), target)
        with pytest.raises(FileExistsError):
            freeze_confirmation(_drafts(tmp_path, [_q(1)]), target)


class TestLoad:
    def test_refuses_without_purpose(self, tmp_path: Path) -> None:
        target = tmp_path / "c.yaml"
        freeze_confirmation(_drafts(tmp_path, [_q(1)]), target)
        with pytest.raises(ValueError, match="purpose"):
            load_confirmation(target, purpose=" ", usage_log=tmp_path / "use.jsonl")

    def test_used_once_then_refused(self, tmp_path: Path) -> None:
        target, log = tmp_path / "c.yaml", tmp_path / "use.jsonl"
        freeze_confirmation(_drafts(tmp_path, [_q(1), _q(2)]), target)
        qs = load_confirmation(target, purpose="étape D", usage_log=log)
        assert [q.id for q in qs] == ["c001", "c002"]
        assert json.loads(log.read_text(encoding="utf-8").splitlines()[0])["n_questions"] == 2
        with pytest.raises(ConfirmationUsedError):
            load_confirmation(target, purpose="encore", usage_log=log)

    def test_detects_modified_file(self, tmp_path: Path) -> None:
        target = tmp_path / "c.yaml"
        freeze_confirmation(_drafts(tmp_path, [_q(1)]), target)
        target.write_text(target.read_text(encoding="utf-8") + "\n# modifié\n", encoding="utf-8")
        with pytest.raises(ValueError, match="empreinte"):
            load_confirmation(target, purpose="étape D", usage_log=tmp_path / "use.jsonl")


def test_confirm_v2_shares_the_usage_log_of_v1() -> None:
    from aiact.evaluation import confirmation as c

    # confirm-v2 contient les 40 questions de confirm-v1 : un seul usage pour les deux
    assert c.CONFIRM_V2_PATH.name == "confirm_v2.yaml"
    assert c.load_confirmation.__kwdefaults__["usage_log"] == c.CONFIRM_USAGE_LOG


def test_hash_ignores_line_endings(tmp_path: Path) -> None:
    from aiact.evaluation.confirmation import _sha256

    lf, crlf = tmp_path / "lf.yaml", tmp_path / "crlf.yaml"
    lf.write_bytes(b"a: 1\nb: 2\n")
    crlf.write_bytes(b"a: 1\r\nb: 2\r\n")
    assert _sha256(lf) == _sha256(crlf)  # Git stocke en LF, Windows extrait en CRLF


def test_real_frozen_sets_match_their_manifest() -> None:
    import json

    from aiact.evaluation import confirmation as c
    from aiact.evaluation.gold import manifest_path

    for path in (c.CONFIRM_V1_PATH, c.CONFIRM_V2_PATH):
        manifest = json.loads(manifest_path(path).read_text(encoding="utf-8"))
        assert c._sha256(path) == manifest["file_sha256"], path.name
