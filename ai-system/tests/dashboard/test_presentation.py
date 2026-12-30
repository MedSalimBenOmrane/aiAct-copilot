"""Présentation (T-27) : rendu de chaque page, chiffres identiques aux rapports, aucune
fuite du split test, aucune dépendance coûteuse ou secrète à l'exécution."""

import ast
import gzip
import json
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from aiact.evaluation import dashboard_export as ex

ROOT = Path(__file__).parents[2]
DASH = ROOT / "dashboard"
DATA = DASH / "data"
REPORTS = ROOT / "eval" / "reports"
ADR = ROOT.parent / "docs" / "adr"
VIEWS = sorted((DASH / "views").glob("*.py"))
# Sorties brutes des campagnes (eval/runs/, ignoré par git : réponses complètes, coûts par
# appel). Absentes d'un clone neuf, donc de la CI : les tests qui les relisent sautent alors.
RAW_RUNS = [
    "phase1_indexation/decision.json",
    "phase2_reranking/decision.json",
    "phase2_reranking/checkpoint.jsonl",
    "phase2c/decide.json",
    "phase2c/cost_ledger.jsonl",
    "phase2c/cpu_embedding.json",
    "phase3/decision_fallback.json",
    "phase3/results.jsonl",
    "phase3/kappa.json",
    "phase3/cost_ledger.jsonl",
    "phase3/judge_v2/kappa2.json",
    "phase3/judge_v2/cost_ledger.jsonl",
    "t14/hnsw_vs_exact.json",
]
_MISSING_RUNS = [f for f in RAW_RUNS if not (ROOT / "eval" / "runs" / f).is_file()]
needs_raw_runs = pytest.mark.skipif(
    bool(_MISSING_RUNS),
    reason="sorties brutes eval/runs/ absentes (non versionnées, clone neuf ou CI) : "
    + ", ".join(_MISSING_RUNS[:3])
    + ("…" if len(_MISSING_RUNS) > 3 else ""),
)
FORBIDDEN = {
    "aiact",
    "mlflow",
    "boto3",
    "botocore",
    "sqlalchemy",
    "psycopg",
    "asyncpg",
    "torch",
    "sentence_transformers",
    "transformers",
    "requests",
    "httpx",
    "os",
}


def _json(name: str):
    if name.endswith(".gz"):
        with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads((DATA / name).read_text("utf-8"))


def _fr(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _text(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.caption]
    parts += [e.body for kind in ("success", "warning", "info") for e in getattr(at, kind)]
    parts += [str(m.value) for m in at.metric] + [m.label for m in at.metric]
    return "\n".join(map(str, parts))


@pytest.fixture(scope="module")
def pages() -> dict[str, AppTest]:
    out = {}
    for view in VIEWS:
        at = AppTest.from_file(str(DASH / "app.py"), default_timeout=60)
        at.run()
        at.switch_page(f"views/{view.name}")
        at.run()
        out[view.stem] = at
    return out


# --- rendu ----------------------------------------------------------------------------------


def test_six_pages(pages):
    assert set(pages) == {
        "accueil",
        "architecture",
        "comparaison",
        "evaluation",
        "explorateur",
        "limites",
    }


@pytest.mark.parametrize("view", [v.stem for v in VIEWS])
def test_each_page_renders_without_error(pages, view):
    assert not pages[view].exception, pages[view].exception
    assert pages[view].title


# --- chiffres affichés = chiffres des rapports ------------------------------------------------


def test_phase3_figures_match_report(pages):
    report = (REPORTS / "phase3_report.md").read_text("utf-8")
    p3 = _json("phase3.json")
    win = next(r for r in p3["rows"] if r["id"] == p3["winner"])
    shown = f"{_fr(win['score'])} [{_fr(win['low'])} ; {_fr(win['high'])}]"
    assert shown in report
    for r in p3["rows"]:
        assert re.search(rf"{_fr(r['score'])} \[{_fr(r['low'])} ; {_fr(r['high'])}\]", report)
    k = p3["judge_kappa"]
    assert f"**{_fr(k['claims']['kappa'], 2)}**" in report
    assert f"**{_fr(k['key_points']['kappa'], 2)}**" in report
    assert _fr(win["score"]) in _text(pages["accueil"])
    page = _text(pages["comparaison"])
    assert "règle de secours" in page and "juge IA n'a pas été validé" in page
    assert "pas de différence mesurable" in page  # Gemma A face à Gemma B


def test_phase3_judge_v1_is_folded_and_indicative(pages):
    at = pages["comparaison"]
    labels = [e.label for e in at.expander]
    assert any("indicatif" in lab for lab in labels)
    p3 = _json("phase3.json")
    report = (REPORTS / "phase3_report.md").read_text("utf-8")
    best = max(p3["judge_v1_indicative"], key=lambda v: v["composite"])
    assert _fr(best["composite"]) in report


def test_phase2_figures_match_report():
    report = (REPORTS / "phase2c_report.md").read_text("utf-8")
    p2 = _json("phase2.json")
    for r in p2["rows"]:
        if r["source"] == "phase 2c":
            assert f"{_fr(r['composite'])} [{_fr(r['low'])} ; {_fr(r['high'])}]" in report
    adr2 = (ADR / "ADR-002-phase2-reranking.md").read_text("utf-8")
    cohere = next(r for r in p2["rows"] if r["id"] == p2["winner"])
    assert f"{_fr(cohere['cost_per_1000_usd'], 1)} $ pour 1 000 questions" in adr2


def test_phase1_figures_match_adr():
    adr1 = (ADR / "ADR-001-phase1-indexation.md").read_text("utf-8")
    p1 = _json("phase1.json")
    rows = {r["id"]: r for r in p1["rows"]}
    assert len(rows) == 28
    for name in p1["finalists"]:
        r = rows[name]
        assert f"Composite : {_fr(r['composite'])} [{_fr(r['low'])} ; {_fr(r['high'])}]" in adr1


def test_costs_match_reports():
    c = _json("costs.json")
    p2c = next(p for p in c["phases"] if p["phase"].startswith("Phase 2c"))
    adr2 = (ADR / "ADR-002-phase2-reranking.md").read_text("utf-8")
    assert f"coûté {_fr(p2c['usd'], 2)} $ en tout" in adr2
    p3 = sum(p["usd"] for p in c["phases"] if p["phase"].startswith("Phase 3"))
    assert f"{_fr(p3, 2)} $" in (REPORTS / "phase3_report.md").read_text("utf-8")


def test_judge_kappas_match_calibration_report(pages):
    report = (REPORTS / "phase3_judge_calibration.md").read_text("utf-8")
    j = _json("evaluation.json")["judge"]
    for v in (j["v1"]["faithful"], j["v1"]["complete"]):
        assert _fr(v["kappa"], 2) in report
    page = _text(pages["evaluation"])
    assert "accord entre deux IA" in page.replace("**", "").replace("\n", " ")
    assert "validation humaine" not in page.replace("sans validation humaine", "")


@needs_raw_runs
def test_exported_data_is_up_to_date():
    """Les fichiers versionnés sont ce que produit le script (aucun chiffre à la main)."""
    fresh = {
        "phase1.json": ex.export_phase1(),
        "phase2.json": ex.export_phase2(),
        "phase3.json": ex.export_phase3(),
        "evaluation.json": ex.export_evaluation(),
        "costs.json": ex.export_costs(),
        "architecture.json": ex.export_architecture(),
    }
    for name, payload in fresh.items():
        assert json.loads(json.dumps(payload, ensure_ascii=False)) == _json(name), name


# --- confidentialité du split test ------------------------------------------------------------


def test_no_test_question_in_dashboard_data():
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold

    test = [q for q in load_gold(GOLD_V1_PATH) if q.split == "test"]
    assert len(test) == 40
    blob = "\n".join(
        (
            gzip.decompress(p.read_bytes()).decode("utf-8")
            if p.suffix == ".gz"
            else p.read_text("utf-8")
        )
        for p in DATA.iterdir()
    )
    for q in test:
        assert f'"{q.id}"' not in blob, q.id
        assert q.question[:60] not in blob, q.id
    explorer = _json("explorer.json.gz")
    assert len(explorer["questions"]) == 80
    assert {q.id for q in test}.isdisjoint(q["id"] for q in explorer["questions"])


# --- lecture seule ----------------------------------------------------------------------------


def test_dashboard_imports_nothing_costly_or_secret():
    for path in [DASH / "app.py", DASH / "common.py", *VIEWS]:
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for n in names:
                assert n.split(".")[0] not in FORBIDDEN, (path.name, n)


def test_deployment_files():
    req = (DASH / "requirements.txt").read_text("utf-8")
    assert "streamlit==" in req and "aiact" not in req and "torch" not in req
    root_cfg = ROOT.parent / ".streamlit" / "config.toml"
    assert root_cfg.read_text("utf-8") == (DASH / ".streamlit" / "config.toml").read_text("utf-8")
    assert sum(p.stat().st_size for p in DATA.iterdir()) < 1_000_000


# --- relecture (phrases exactes, comptages) ---------------------------------------------------

WRONG = [
    "un facteur à la fois",
    "on garde le moins cher",
    "jamais modifiés ensuite",
    "chacune faite une seule fois",
    "ne sont pas publiées",
    "480 réponses",
    "version française officielle",
    "les 3 meilleures",
]


def _all_text(at: AppTest) -> str:
    parts = [_text(at)] + [e.label for e in at.expander] + [e.label for e in at.toggle]
    return "\n".join(parts).replace("**", "").replace("\n", " ")


@pytest.mark.parametrize("view", [v.stem for v in VIEWS])
def test_no_inexact_sentence(pages, view):
    text = _all_text(pages[view]).lower()
    for phrase in WRONG:
        assert phrase not in text, (view, phrase)


def test_home_shows_author_status_and_configurations(pages):
    text = _all_text(pages["accueil"])
    assert "Mohamed Salim Ben Omrane" in text
    assert "github.com/MedSalimBenOmrane/aiAct-copilot" in text
    assert "linkedin.com/in/salim-ben-omrane-15a015287" in text
    assert "agent, l'API et le site web" in text
    labels = [m.label for m in pages["accueil"].metric]
    assert "Configurations comparées" in labels
    assert "Réponses justes (score)" in labels
    assert any(str(m.value).endswith("sur 1") for m in pages["accueil"].metric)


@needs_raw_runs
def test_configurations_counted_once():
    rows = (
        len(_json("phase1.json")["rows"])
        + len(
            json.loads((ROOT / "eval/runs/phase2_reranking/decision.json").read_text("utf-8"))[
                "candidates"
            ]
        )
        + len(json.loads((ROOT / "eval/runs/phase2c/decide.json").read_text("utf-8"))["table"])
        + len(_json("phase3.json")["rows"])
    )
    # reprises : 3 trios « sans reranker » (phase 2 = phase 1), « aucun » et Qwen3 (2c = phase 2)
    assert _json("summary.json")["key_figures"]["configurations"] == rows - 3 - 2


def test_phase1_finalists_and_rule_are_explained(pages):
    p1 = _json("phase1.json")
    assert sorted(p1["ranks"].values()) == [1, 2, 6]
    text = _all_text(pages["comparaison"])
    assert "1re, 2e, 6e" in text and "Écart documenté" in text and "la 6e" in text


def test_judge_v1_coverage(pages):
    c = _json("phase3.json")["judge_v1_coverage"]
    assert c["judged"] + c["full_refusals"] + c["judge_errors"] == c["answers"] == 480
    assert f"jugé {c['judged']} réponses" in _all_text(pages["limites"])


def test_latin_article_suffix():
    assert ex.latin_suffix("AI Act, art. 4a, § 2") == "AI Act, art. 4 bis, § 2"
    assert ex.latin_suffix("AI Act, art. 60b") == "AI Act, art. 60 ter"
    assert ex.latin_suffix("AI Act, annexe III, point 5") == "AI Act, annexe III, point 5"


def test_ci_chart_respects_x_domain():
    import sys

    import pandas as pd

    sys.path.insert(0, str(DASH))
    from common import ci_chart

    df = pd.DataFrame({"n": ["a", "b"], "v": [0.5, 0.6], "lo": [0.4, 0.5], "hi": [0.6, 0.7]})
    spec = ci_chart(
        df,
        label="n",
        value="v",
        low="lo",
        high="hi",
        group="n",
        groups=["a", "b"],
        x_title="x",
        tooltip=[],
        x_domain=(0.3, 0.8),
    ).to_dict()
    domains = [lay["encoding"]["x"]["scale"]["domain"] for lay in spec["layer"]]
    assert domains and all(d == [0.3, 0.8] for d in domains)


def test_none_reranker_is_not_local():
    rows = {r["id"]: r for r in _json("phase2.json")["rows"]}
    assert rows["none"]["where"] == "—"


def test_root_readme_matches_exported_figures():
    readme = (ROOT.parent / "README.md").read_text("utf-8")
    k = _json("summary.json")["key_figures"]
    win = next(r for r in _json("phase3.json")["rows"] if r["id"] == _json("phase3.json")["winner"])
    assert f"| Configurations comparées | {k['configurations']} " in readme
    assert f"{k['article_recall_4000'] * 100:.0f} %" in readme
    assert f"{win['score']:.3f}".replace(".", ",") + " sur 1" in readme
    assert f"{k['cost_per_1000_usd']:.2f}".replace(".", ",") + " $ pour 1 000" in readme
    assert (ROOT.parent / "docs/img/accueil.jpg").stat().st_size < 300_000
    assert "Démo en ligne" in readme
    assert "linkedin.com/in/salim-ben-omrane-15a015287" in readme


def _vega_charts(at: AppTest) -> list:
    out = []

    def walk(node) -> None:
        if getattr(node, "type", None) == "vega_lite_chart":
            out.append(node.proto)
        children = getattr(node, "children", None)
        if isinstance(children, dict):
            for child in children.values():
                walk(child)

    walk(at._tree)
    return out


def _color_domains(spec: dict) -> list[tuple[str, list]]:
    found = []
    for layer in [spec, *spec.get("layer", [])]:
        color = layer.get("encoding", {}).get("color", {})
        if "field" in color and "domain" in color.get("scale", {}):
            found.append((color["field"], color["scale"]["domain"]))
    return found


def test_every_phase2_row_is_drawn(pages):
    """Chaque ligne du tableau de la phase 2 a sa catégorie dans la palette des deux
    graphiques : une catégorie hors du domaine de couleur n'est pas tracée."""
    import pyarrow as pa

    names = {r["name"] for r in _json("phase2.json")["rows"]}
    checked = 0
    for proto in _vega_charts(pages["comparaison"]):
        spec = json.loads(proto.spec)
        domains = [d for f, d in _color_domains(spec) if f == "où"]
        if not domains:
            continue
        drawn: set[str] = set()
        for ds in proto.datasets:
            table = pa.ipc.open_stream(ds.data.data).read_all().to_pandas()
            if {"name", "où"} <= set(table.columns):
                drawn |= set(table.loc[table["où"].isin(domains[0]), "name"])
        assert drawn == names, names - drawn
        checked += 1
    assert checked >= 2  # graphique IC et nuage qualité-latence
