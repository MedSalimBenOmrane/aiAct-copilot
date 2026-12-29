"""Calibrage du juge : notation humaine à l'aveugle de 30 réponses (oui / non).

- `select_items` : 10 réponses par LLM, 5 par prompt, environ moitié bonnes et moitié
  mauvaises selon le juge, tirées au hasard (graine fixe),
  mélangées et renommées r01…r30. La correspondance (modèle, prompt, verdict du juge) reste
  dans un fichier clé séparé, que l'annotateur n'ouvre pas.
- `render_html` : page locale autonome (aucun serveur, aucune donnée envoyée) qui montre la
  question, les extraits, la réponse et les éléments attendus, sans le nom du modèle, le
  prompt ni l'avis du juge. Deux questions oui / non par réponse, alignées sur les deux
  verdicts du juge groupé :
    1. toutes les affirmations sont-elles soutenues par les extraits ? (fidélité = 1)
    2. la réponse contient-elle tous les éléments attendus ? (couverture = 1)
  Les notes sont gardées dans le navigateur et exportées en JSON.
- `kappa_report` : kappa de Cohen humain / juge pour chaque question ; objectif ≥ 0,6.
"""

import html
import json
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from aiact.evaluation.answers import parse_citations
from aiact.evaluation.judge import cohen_kappa

CRITERIA = {
    "faithful": "Toutes les affirmations de la réponse sont-elles soutenues par les extraits ?",
    "complete": "La réponse contient-elle tous les éléments attendus ?",
}


def judge_labels(judge: Mapping[str, Any]) -> dict[str, bool | None]:
    """Verdicts binaires du juge : fidélité = 1 (refus sans affirmation : fidèle) ;
    couverture = 1 (None s'il n'y a pas d'élément attendu, ex. hors corpus)."""
    f, c = judge.get("faithfulness"), judge.get("coverage")
    return {
        "faithful": True if f is None else f >= 1.0,
        "complete": None if c is None else c >= 1.0,
    }


def _is_good(judge: Mapping[str, Any]) -> bool:
    labels = judge_labels(judge)
    return bool(labels["faithful"]) and labels["complete"] is not False


def select_items(
    answers: Sequence[Mapping[str, Any]], *, per_model: int = 10, seed: int = 2026
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """10 réponses par LLM, réparties entre les prompts ; environ moitié « bonnes », moitié
    « mauvaises » selon le juge (sinon le kappa n'a pas de sens). Les refus complets, que
    le juge n'évalue pas, sont exclus."""
    rng = random.Random(seed)
    judged = [a for a in answers if a.get("judge")]
    models = sorted({a["model"] for a in judged})
    prompts = sorted({a["prompt"] for a in judged})
    chosen: list[Mapping[str, Any]] = []
    cell = 0
    for m in models:
        for i, p in enumerate(prompts):
            share = per_model // len(prompts) + (i < per_model % len(prompts))
            pool = [a for a in judged if a["model"] == m and a["prompt"] == p]
            if len(pool) < share:
                raise ValueError(f"pas assez de réponses évaluées pour {m} / {p}")
            good = [a for a in pool if _is_good(a["judge"])]
            bad = [a for a in pool if not _is_good(a["judge"])]
            want = (share + (cell % 2 == 0)) // 2 if share % 2 else share // 2
            n_good = min(len(good), max(want, share - len(bad)))
            chosen += rng.sample(good, n_good) + rng.sample(bad, share - n_good)
            cell += 1
    rng.shuffle(chosen)
    items, key = [], {}
    for n, a in enumerate(chosen, start=1):
        rid = f"r{n:02d}"
        cited = sorted({c for c in parse_citations(a["answer"]) if 1 <= c <= len(a["passages"])})
        items.append(
            {
                "id": rid,
                "question": a["question"],
                "answer": a["answer"],
                "passages": [p["text"] for p in a["passages"]],
                "cited": cited,
                "key_points": list(a.get("key_points", [])),
            }
        )
        key[rid] = {
            "model": a["model"],
            "prompt": a["prompt"],
            "question_id": a["question_id"],
            "judge": judge_labels(a["judge"]),
        }
    return items, key


def _item_html(item: Mapping[str, Any]) -> str:
    e = html.escape
    cited = set(item.get("cited", []))
    shown = (
        "".join(
            f"<p><b>[{i}]</b> {e(t)}</p>" for i, t in enumerate(item["passages"], 1) if i in cited
        )
        or "<p>(aucun extrait cité)</p>"
    )
    folded = "".join(
        f"<p><b>[{i}]</b> {e(t)}</p>" for i, t in enumerate(item["passages"], 1) if i not in cited
    )
    kps = "".join(f"<li>{e(k)}</li>" for k in item["key_points"]) or "<li>(aucun)</li>"
    rid = e(item["id"])
    questions = "".join(
        f'<p class="q">{e(label)}<br>'
        f'<label><input type="radio" name="{c}-{rid}" value="oui"> oui</label> '
        f'<label><input type="radio" name="{c}-{rid}" value="non"> non</label></p>'
        for c, label in CRITERIA.items()
    )
    return (
        f'<section id="{rid}"><h2>{rid}</h2><p><b>Question :</b> {e(item["question"])}</p>'
        f"<p><b>Extraits cités :</b></p>{shown}"
        f"<details><summary>Autres extraits ({len(item['passages']) - len(cited)})</summary>"
        f"{folded}</details>"
        f'<div class="answer">{e(item["answer"])}</div>'
        f"<p><b>Éléments attendus :</b></p><ul>{kps}</ul>{questions}</section>"
    )


_PAGE = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>Calibrage du juge (aveugle)</title>
<style>body{font-family:system-ui,sans-serif;max-width:60rem;margin:auto;padding:1rem;
line-height:1.45}section{border-top:2px solid #888;padding:.5rem 0 1rem}
.answer{white-space:pre-wrap;background:#f3f3f3;padding:.75rem;border-radius:4px}
.q{margin:.6rem 0}details p{font-size:.9em}#bar{position:sticky;top:0;background:#fff;
padding:.5rem 0;border-bottom:1px solid #ccc}</style></head><body>
<div id="bar"><b>Calibrage du juge</b> : notez chaque réponse par oui ou non.
<span id="count"></span> <button id="export">Exporter les notes (JSON)</button>
<label>Importer un export précédent : <input type="file" id="import" accept=".json"></label>
<br><small>Les notes sont gardées dans ce navigateur : vous pouvez fermer la page et reprendre
plus tard. Exportez de temps en temps par sécurité.</small></div>
__ITEMS__
<script>
const KEY = "aiact-phase3-annotations";
const notes = JSON.parse(localStorage.getItem(KEY) || "{}");
const radios = document.querySelectorAll("input[type=radio]");
function refresh() {
  const done = Object.values(notes).filter(n => Object.keys(n).length === 2).length;
  document.getElementById("count").textContent = done + " / __N__ réponses notées";
}
radios.forEach(r => {
  const [crit, id] = r.name.split("-");
  if (notes[id] && notes[id][crit] === (r.value === "oui")) r.checked = true;
  r.addEventListener("change", () => {
    notes[id] = notes[id] || {};
    notes[id][crit] = r.value === "oui";
    localStorage.setItem(KEY, JSON.stringify(notes));
    refresh();
  });
});
document.getElementById("export").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(notes, null, 1)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "annotations.json";
  a.click();
});
document.getElementById("import").addEventListener("change", ev => {
  const file = ev.target.files[0];
  if (!file) return;
  file.text().then(t => {
    Object.assign(notes, JSON.parse(t));
    localStorage.setItem(KEY, JSON.stringify(notes));
    location.reload();
  });
});
refresh();
</script></body></html>
"""


def render_html(items: Sequence[Mapping[str, Any]]) -> str:
    body = "\n".join(_item_html(i) for i in items)
    return _PAGE.replace("__ITEMS__", body).replace("__N__", str(len(items)))


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _kappa_ci(h: Sequence[bool], j: Sequence[bool], *, seed: int, n: int = 2000) -> list[float]:
    rng = random.Random(seed)
    idx = range(len(h))
    values = sorted(
        cohen_kappa([h[i] for i in s], [j[i] for i in s])
        for s in ([rng.choice(idx) for _ in idx] for _ in range(n))
    )
    return [values[int(0.025 * n)], values[int(0.975 * n) - 1]]


def kappa_report(
    human: Mapping[str, Mapping[str, bool]],
    key: Mapping[str, Any],
    *,
    min_kappa: float,
    seed: int = 2026,
) -> dict[str, Any]:
    """Kappa de Cohen (IC 95 % par bootstrap) et accord brut (IC 95 % de Wilson), pour
    chacune des deux questions."""
    report: dict[str, Any] = {}
    for crit in CRITERIA:
        pairs = [
            (human[i][crit], key[i]["judge"][crit])
            for i in key
            if i in human and crit in human[i] and key[i]["judge"][crit] is not None
        ]
        if not pairs:
            report[crit] = {"n": 0, "kappa": None}
            continue
        h, j = zip(*pairs, strict=True)
        agree = sum(a == b for a, b in pairs)
        report[crit] = {
            "n": len(pairs),
            "kappa": cohen_kappa(h, j),
            "kappa_ci": _kappa_ci(h, j, seed=seed),
            "agreement": agree / len(pairs),
            "agreement_ci": list(_wilson(agree, len(pairs))),
        }
    report["passed"] = all(
        report[c]["kappa"] is not None and report[c]["kappa"] >= min_kappa for c in CRITERIA
    )
    report["annotated"] = len(human)
    return report


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


# --- Lot 2 : notes par affirmation et par élément attendu -------------------------------

UNITS = {
    "claims": ("Affirmations (découpage du juge)", "soutenue par les extraits ?"),
    "key_points": ("Éléments attendus", "présent dans la réponse ?"),
}


def _detail_html(item: Mapping[str, Any]) -> str:
    e = html.escape
    cited = set(item.get("cited", []))
    shown = (
        "".join(
            f"<p><b>[{i}]</b> {e(t)}</p>" for i, t in enumerate(item["passages"], 1) if i in cited
        )
        or "<p>(aucun extrait cité)</p>"
    )
    folded = "".join(
        f"<p><b>[{i}]</b> {e(t)}</p>" for i, t in enumerate(item["passages"], 1) if i not in cited
    )
    rid = e(item["id"])
    blocks = ""
    for unit, (title, ask) in UNITS.items():
        rows = (
            "".join(
                f"<li>{e(text)}<br><small>{ask}</small> "
                f'<label><input type="radio" name="{unit}-{rid}-{n}" value="oui"> oui</label> '
                f'<label><input type="radio" name="{unit}-{rid}-{n}" value="non"> non</label></li>'
                for n, text in enumerate(item[unit])
            )
            or "<li>(aucun)</li>"
        )
        blocks += f'<p><b>{title} :</b></p><ol start="1">{rows}</ol>'
    return (
        f'<section id="{rid}"><h2>{rid}</h2><p><b>Question :</b> {e(item["question"])}</p>'
        f"<p><b>Extraits cités :</b></p>{shown}"
        f"<details><summary>Autres extraits ({len(item['passages']) - len(cited)})</summary>"
        f"{folded}</details>"
        f'<div class="answer">{e(item["answer"])}</div>{blocks}</section>'
    )


_DETAIL_SCRIPT = """<script>
const KEY = "aiact-phase3-lot2";
const TOTAL = __UNITS__;
const notes = JSON.parse(localStorage.getItem(KEY) || "{}");
function refresh() {
  let done = 0;
  for (const id in notes) for (const u in notes[id]) done += Object.keys(notes[id][u]).length;
  document.getElementById("count").textContent = done + " / " + TOTAL + " notes";
}
document.querySelectorAll("input[type=radio]").forEach(r => {
  const [unit, id, n] = r.name.split("-");
  if (notes[id] && notes[id][unit] && notes[id][unit][n] === (r.value === "oui")) r.checked = true;
  r.addEventListener("change", () => {
    notes[id] = notes[id] || {claims: {}, key_points: {}};
    notes[id][unit] = notes[id][unit] || {};
    notes[id][unit][n] = r.value === "oui";
    localStorage.setItem(KEY, JSON.stringify(notes));
    refresh();
  });
});
document.getElementById("export").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(notes, null, 1)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "annotations.json";
  a.click();
});
document.getElementById("import").addEventListener("change", ev => {
  const file = ev.target.files[0];
  if (!file) return;
  file.text().then(t => {
    Object.assign(notes, JSON.parse(t));
    localStorage.setItem(KEY, JSON.stringify(notes));
    location.reload();
  });
});
refresh();
</script></body></html>
"""


def render_detail_html(items: Sequence[Mapping[str, Any]], instructions: str) -> str:
    """Page du lot 2 : consignes en haut, puis chaque affirmation (découpage du juge, sans
    son avis) et chaque élément attendu à noter oui / non. Reprise possible (navigateur,
    import d'un export)."""
    head = _PAGE.split("__ITEMS__")[0]
    head = head.replace("Calibrage du juge (aveugle)", "Vérification du juge v2 (aveugle)")
    head = head.replace(
        "<b>Calibrage du juge</b> : notez chaque réponse par oui ou non.",
        "<b>Vérification du juge v2</b> : notez chaque affirmation et chaque élément.",
    )
    consignes = "<br>".join(html.escape(line) for line in instructions.splitlines())
    body = "\n".join(_detail_html(i) for i in items)
    units = sum(len(i["claims"]) + len(i["key_points"]) for i in items)
    return (
        f'{head}<section id="consignes"><h2>Consignes</h2><p>{consignes}</p></section>\n'
        f"{body}\n{_DETAIL_SCRIPT.replace('__UNITS__', str(units))}"
    )


def _pooled(rids: Sequence[str], pairs: Mapping[str, list[tuple[bool, bool]]]) -> list:
    return [p for r in rids for p in pairs[r]]


def detail_kappa_report(
    human: Mapping[str, Mapping[str, Mapping[str, bool]]],
    key: Mapping[str, Mapping[str, Any]],
    *,
    min_kappa: float,
    seed: int = 2026,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Kappa annotateur / juge sur les affirmations et sur les éléments attendus, toutes
    réponses confondues ; IC 95 % par bootstrap sur les réponses. Seules les réponses
    entièrement notées comptent (`missing` sinon). Kappa par réponse entière : indicatif."""
    done = [
        r
        for r in sorted(key)
        if r in human and all(len(human[r].get(u, {})) == len(key[r][u]) for u in UNITS)
    ]
    report: dict[str, Any] = {"missing": [r for r in sorted(key) if r not in done]}
    rng = random.Random(seed)
    boots = [[rng.choice(done) for _ in done] for _ in range(n_boot)] if done else []
    for unit in UNITS:
        pairs = {
            r: [(bool(human[r][unit][str(i)]), bool(j)) for i, j in enumerate(key[r][unit])]
            for r in done
        }
        flat = _pooled(done, pairs)
        if not flat:
            report[unit] = {"n": 0, "kappa": None}
            continue
        h, j = zip(*flat, strict=True)
        values = sorted(
            cohen_kappa(*zip(*s, strict=True)) for s in (_pooled(b, pairs) for b in boots) if s
        )
        agree = sum(a == b for a, b in flat)
        report[unit] = {
            "n": len(flat),
            "kappa": cohen_kappa(h, j),
            "kappa_ci": [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]],
            "agreement": agree / len(flat),
            "agreement_ci": list(_wilson(agree, len(flat))),
        }
    whole = {}
    for crit, unit in (("faithful", "claims"), ("complete", "key_points")):
        rows = [r for r in done if key[r][unit]]
        hv = [all(human[r][unit][str(i)] for i in range(len(key[r][unit]))) for r in rows]
        jv = [all(key[r][unit]) for r in rows]
        whole[crit] = {
            "n": len(rows),
            "kappa": cohen_kappa(hv, jv) if rows else None,
            "kappa_ci": _kappa_ci(hv, jv, seed=seed) if rows else None,
            "agreement": sum(a == b for a, b in zip(hv, jv, strict=True)) / len(rows)
            if rows
            else None,
        }
    report["answer_level"] = whole
    report["passed"] = all(
        report[u].get("kappa") is not None and report[u]["kappa"] >= min_kappa for u in UNITS
    )
    report["annotated"] = len(done)
    return report
