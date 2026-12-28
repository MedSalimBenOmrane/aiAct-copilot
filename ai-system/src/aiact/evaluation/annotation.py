"""Calibrage du juge : notation humaine à l'aveugle de 30 réponses (oui / non).

- `select_items` : 10 réponses par LLM, 5 par prompt, tirées au hasard (graine fixe),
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
import random
from collections.abc import Mapping, Sequence
from typing import Any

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


def select_items(
    answers: Sequence[Mapping[str, Any]], *, per_model: int = 10, seed: int = 2026
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    models = sorted({a["model"] for a in answers})
    prompts = sorted({a["prompt"] for a in answers})
    chosen: list[Mapping[str, Any]] = []
    for m in models:
        for i, p in enumerate(prompts):
            share = per_model // len(prompts) + (i < per_model % len(prompts))
            pool = [a for a in answers if a["model"] == m and a["prompt"] == p]
            if len(pool) < share:
                raise ValueError(f"pas assez de réponses pour {m} / {p}")
            chosen += rng.sample(pool, share)
    rng.shuffle(chosen)
    items, key = [], {}
    for n, a in enumerate(chosen, start=1):
        rid = f"r{n:02d}"
        items.append(
            {
                "id": rid,
                "question": a["question"],
                "answer": a["answer"],
                "passages": [p["text"] for p in a["passages"]],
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
    passages = "".join(f"<p><b>[{i}]</b> {e(t)}</p>" for i, t in enumerate(item["passages"], 1))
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
        f"<details><summary>Extraits ({len(item['passages'])})</summary>{passages}</details>"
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
<span id="count"></span> <button id="export">Exporter les notes (JSON)</button></div>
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
refresh();
</script></body></html>
"""


def render_html(items: Sequence[Mapping[str, Any]]) -> str:
    body = "\n".join(_item_html(i) for i in items)
    return _PAGE.replace("__ITEMS__", body).replace("__N__", str(len(items)))


def kappa_report(
    human: Mapping[str, Mapping[str, bool]], key: Mapping[str, Any], *, min_kappa: float
) -> dict[str, Any]:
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
        agree = sum(a == b for a, b in pairs) / len(pairs)
        report[crit] = {"n": len(pairs), "kappa": cohen_kappa(h, j), "agreement": agree}
    report["passed"] = all(
        report[c]["kappa"] is not None and report[c]["kappa"] >= min_kappa for c in CRITERIA
    )
    report["annotated"] = len(human)
    return report


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)
