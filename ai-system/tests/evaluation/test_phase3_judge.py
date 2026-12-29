"""Phase 3, juge v2 : prompt, réserve du lot 2."""

from aiact.evaluation.phase3_judge import lot2_pool, system_prompt

SENT = "Les passages fournis ne permettent pas de répondre à cette question."


def test_system_prompt_contains_shared_instructions() -> None:
    proto = {
        "instructions": "CONSIGNES",
        "prompts": {"v2.0": {"preamble": "PRE", "format": "FMT"}},
    }
    assert system_prompt(proto, "v2.0") == "PRE\n\nCONSIGNES\n\nFMT"


def test_lot2_pool_excludes_lot1_out_of_corpus_refusals_and_judge_errors() -> None:
    base = {"model": "m", "prompt": "A", "type": "factual", "answer": "Oui [1].", "judge": {"x": 1}}
    rows = [
        {**base, "question_id": "g1"},  # gardée
        {**base, "question_id": "g2"},  # lot 1
        {**base, "question_id": "o1", "type": "out_of_corpus"},
        {**base, "question_id": "g3", "answer": SENT},
        {**base, "question_id": "g4", "judge": None, "judge_error": "JudgeParseError"},
        {**base, "question_id": "g5", "error": "Throttling"},
    ]
    lot1 = {"r01": {"model": "m", "prompt": "A", "question_id": "g2"}}
    assert [r["question_id"] for r in lot2_pool(rows, lot1, SENT)] == ["g1"]
