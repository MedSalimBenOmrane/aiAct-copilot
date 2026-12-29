"""Outils communs de la présentation : lecture des données exportées, format français,
graphiques (méthode dataviz : palette de référence validée, marques fines, survol).

Lecture seule : uniquement les fichiers de `dashboard/data/` (aucun appel, aucune base)."""

import gzip
import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"

# Auteur (affichage). LinkedIn : à renseigner (None = « lien à venir »).
AUTHOR = {
    "name": "Mohamed Salim Ben Omrane",
    "github": "https://github.com/MedSalimBenOmrane/aiAct-copilot",
    "linkedin": "https://www.linkedin.com/in/salim-ben-omrane-15a015287/",
}

# Palette de référence (skill dataviz, mode clair validé) : emplacements dans l'ordre fixe.
SERIES = ["#257de0", "#f47230", "#00b894"]  # bleu, orange, aqua (3 premiers : tous couples OK)
TEXT_SECONDARY = "#666666"
NEUTRAL = "#8c8c8c"  # gris des références (« sans reranker ») : contraste 3,4:1 sur blanc
GRID = "#e6e6e6"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"  # statut : toujours avec icône et libellé

# Libellés d'axe à la française : 0.25 → « 0,25 ».
FR_LABEL = "replace(format(datum.value, ''), '.', ',')"

NOT_SIGNIFICANT = "pas de différence mesurable"


@st.cache_data
def load(name: str) -> Any:
    path = DATA / name
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def fr(x: float | None, digits: int = 3) -> str:
    """0.7540 → « 0,754 » (virgule décimale, espace fine pour les milliers)."""
    if x is None:
        return "—"
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(x: float | None, digits: int = 0) -> str:
    return "—" if x is None else fr(100 * x, digits) + " %"


def ci(low: float, high: float, digits: int = 3) -> str:
    return f"[{fr(low, digits)} ; {fr(high, digits)}]"


def signed(x: float, digits: int = 3) -> str:
    return ("+" if x >= 0 else "−") + fr(abs(x), digits)


def gap_text(diff: float, low: float, high: float, significant: bool) -> str:
    """Écart au meilleur, avec la formule imposée quand il n'est pas significatif."""
    core = f"écart {signed(diff)} {ci(low, high)}"
    return f"{core} : {NOT_SIGNIFICANT}" if not significant else f"{core} : écart significatif"


def _axis() -> dict[str, Any]:
    return {
        "gridColor": GRID,
        "domainColor": GRID,
        "tickColor": GRID,
        "labelColor": "#191919",
        "titleColor": TEXT_SECONDARY,
        "labelFontSize": 12,
        "titleFontSize": 12,
    }


def ci_chart(
    df: pd.DataFrame,
    *,
    label: str,
    value: str,
    low: str,
    high: str,
    group: str,
    groups: list[str],
    x_title: str,
    tooltip: list[alt.Tooltip],
    x_domain: tuple[float, float] | None = None,
    threshold: float | None = None,
    row: int = 30,
    top_axis: bool = False,
    order: list[str] | None = None,
    label_limit: int = 380,
    colors: list[str] | None = None,
) -> alt.Chart:
    """Point (moyenne) et trait (IC 95 %) par ligne ; couleur = rôle ou entité (ordre fixe
    de la palette), légende en haut ; survol sur le trait et le point."""
    scale = alt.Scale(domain=groups, range=colors or SERIES[: len(groups)])
    color = alt.Color(
        f"{group}:N",
        scale=scale,
        legend=alt.Legend(orient="top", columns=2, title=None),
    )
    xscale = alt.Scale(domain=list(x_domain)) if x_domain else alt.Scale(zero=False)
    xaxis = alt.Axis(
        tickCount=6, orient="top" if top_axis else "bottom", labelExpr=FR_LABEL, labelFlush=False
    )
    y = alt.Y(
        f"{label}:N",
        sort=order or alt.EncodingSortField(field=value, order="descending"),
        title=None,
        axis=alt.Axis(labelLimit=label_limit, labelOverlap=False),
    )
    base = alt.Chart(df).encode(y=y, tooltip=tooltip)
    # Toutes les couches portent la même échelle x : sinon Vega-Lite fusionne un domaine
    # par défaut (qui part de 0) et ignore x_domain.
    hit = base.mark_rule(strokeWidth=14, opacity=0).encode(
        x=alt.X(f"{low}:Q", scale=xscale, axis=xaxis), x2=f"{high}:Q"
    )
    rules = base.mark_rule(strokeWidth=2).encode(
        x=alt.X(f"{low}:Q", title=x_title, scale=xscale, axis=xaxis), x2=f"{high}:Q", color=color
    )
    points = base.mark_circle(size=110, opacity=1, stroke="white", strokeWidth=2).encode(
        x=alt.X(f"{value}:Q", scale=xscale, axis=xaxis), color=color
    )
    layers = [hit, rules, points]
    if threshold is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"t": [threshold]}))
            .mark_rule(color=TEXT_SECONDARY, strokeWidth=1)
            .encode(x=alt.X("t:Q", scale=xscale, axis=xaxis))
        )
    # La hauteur inclut légende et axes (autosize « fit » de Streamlit) : marge de 120 px.
    height = row * df[label].nunique() + 120
    return (
        alt.layer(*layers)
        .properties(height=height)
        .configure_axis(**_axis())
        .configure_view(stroke=None)
    )


def bar_chart(
    df: pd.DataFrame, *, label: str, value: str, x_title: str, digits: int = 0
) -> alt.Chart:
    """Barres horizontales fines, une seule série, valeur écrite au bout (peu de barres)."""
    df = df.assign(_text=[fr(v, digits) for v in df[value]])
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=360)),
        x=alt.X(f"{value}:Q", title=x_title, axis=alt.Axis(labelExpr=FR_LABEL, tickCount=5)),
        tooltip=[alt.Tooltip(f"{label}:N", title=" "), alt.Tooltip("_text:N", title="Valeur")],
    )
    bars = base.mark_bar(color=SERIES[0], cornerRadiusEnd=4, height=16)
    text = base.mark_text(align="left", dx=6, color="#191919").encode(text="_text:N")
    return (
        (bars + text)
        .properties(height=34 * len(df) + 60)
        .configure_axis(**_axis())
        .configure_view(stroke=None)
    )


def duration(seconds: float | None) -> str:
    """0,376 s → « 376 ms » ; 2,76 s → « 2,8 s »."""
    if seconds is None:
        return "—"
    return f"{fr(seconds * 1000, 0)} ms" if seconds < 1 else f"{fr(seconds, 1)} s"


def status(ok: bool, yes: str = "respecté", no: str = "manqué") -> str:
    return f"✅ {yes}" if ok else f"❌ {no}"
