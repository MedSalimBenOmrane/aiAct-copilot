"""Tableau de bord des phases d'évaluation (lit MLflow).

    cd ai-system
    uv run streamlit run eval/dashboard.py

Comparaison des candidats (composite et IC 95 %), décision de gel, scores par
question, coût et latence. Lecture seule : rien n'est recalculé ici.
"""

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from aiact.config import load_config
from aiact.evaluation.dashboard_data import decision, list_phases, per_question_table, runs_table
from aiact.evaluation.tracking import MlflowTracker

SERIES = "#257de0"  # palette de référence, catégorie 1 (une seule série par graphique)
SEQUENTIAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # bleu, clair → foncé
TEXT_SECONDARY = "#666666"

st.set_page_config(page_title="AI Act Copilot — évaluation", layout="wide")


def tracker() -> MlflowTracker:
    # AIACT_TRACKING_DIR : autre dossier MLflow (tests, copie d'une autre machine).
    return _tracker(os.environ.get("AIACT_TRACKING_DIR"))


@st.cache_resource
def _tracker(override: str | None) -> MlflowTracker:  # un tracker par dossier MLflow
    if override:
        base = Path(override)
        return MlflowTracker(base / "mlflow.db", base / "mlruns")
    return MlflowTracker.from_config(load_config())


st.title("Évaluation d'AI Act Copilot")
phases = list_phases(tracker())
if not phases:
    st.info("Aucune phase enregistrée dans MLflow pour l'instant.")
    st.stop()

phase = st.selectbox("Phase", phases, index=len(phases) - 1)
runs = runs_table(tracker(), phase)
dec = decision(tracker(), phase)

if dec is not None:
    cols = st.columns(3)
    cols[0].metric("Gagnant", dec["winner"])
    cols[1].metric("Meilleur score", dec["best"])
    cols[2].metric("Finalistes", ", ".join(dec["finalists"]))
    st.caption(dec["reason"])
    if dec.get("notice"):
        st.warning(dec["notice"])
    if dec["excluded"]:
        st.warning(
            "Exclus par les garde-fous : "
            + "; ".join(f"{k} ({', '.join(v)})" for k, v in dec["excluded"].items())
        )

score_label = (dec or {}).get("score_label") or "Score composite moyen"
st.subheader(f"{score_label} et IC 95 %")
base = alt.Chart(runs).encode(
    y=alt.Y("candidate:N", sort="-x", title=None),
    tooltip=[
        alt.Tooltip("candidate:N", title="Candidat"),
        alt.Tooltip("role:N", title="Rôle"),
        alt.Tooltip("composite:Q", title="Composite", format=".3f"),
        alt.Tooltip("composite_ci_low:Q", title="IC bas", format=".3f"),
        alt.Tooltip("composite_ci_high:Q", title="IC haut", format=".3f"),
        alt.Tooltip("p_holm:Q", title="p (Holm) vs meilleur", format=".3f"),
    ],
)
intervals = base.mark_rule(color=SERIES, strokeWidth=2).encode(
    x=alt.X("composite_ci_low:Q", title="Composite", scale=alt.Scale(domain=[0, 1])),
    x2="composite_ci_high:Q",
)
points = base.mark_circle(color=SERIES, size=90, opacity=1, stroke="white", strokeWidth=2).encode(
    x="composite:Q"
)
st.altair_chart(intervals + points, width="stretch")

if dec is not None and dec.get("indicative"):
    with st.expander("Notes du juge v1 : indicatif, juge non validé"):
        st.caption(
            "Composite 0,40 couverture + 0,40 fidélité + 0,20 précision des citations. "
            "Ces notes ne décident de rien : le juge a échoué au calibrage. "
            "Questions manquantes : " + (", ".join(dec.get("indicative_missing", [])) or "aucune")
        )
        st.dataframe(pd.DataFrame(dec["indicative"]), width="stretch", hide_index=True)

st.subheader("Tableau de comparaison")
st.dataframe(runs.drop(columns=["run_id"]), width="stretch", hide_index=True)

st.subheader("Coût et latence")
scatter = (
    alt.Chart(runs)
    .mark_circle(color=SERIES, size=90, opacity=1, stroke="white", strokeWidth=2)
    .encode(
        x=alt.X("latency_s:Q", title="Latence moyenne par question (s)"),
        y=alt.Y("composite:Q", title="Composite", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("candidate:N", title="Candidat"),
            alt.Tooltip("latency_s:Q", title="Latence (s)", format=".4f"),
            alt.Tooltip("cost_eur:Q", title="Coût (EUR)", format=".5f"),
            alt.Tooltip("composite:Q", title="Composite", format=".3f"),
        ],
    )
)
labels = scatter.mark_text(align="left", dx=8, color=TEXT_SECONDARY).encode(text="candidate:N")
st.altair_chart(scatter + labels, width="stretch")

st.subheader("Scores par question")
per_q = per_question_table(tracker(), runs)
metric_options = [
    c
    for c in per_q.columns
    if c not in {"candidate", "question_id", "type", "lang", "cost_eur", "latency_s"}
]
filters = st.columns(3)
metric = filters[0].selectbox("Métrique", metric_options, index=metric_options.index("composite"))
types = filters[1].multiselect("Type", sorted(per_q["type"].unique()))
langs = filters[2].multiselect("Langue", sorted(per_q["lang"].unique()))
view = per_q
if types:
    view = view[view["type"].isin(types)]
if langs:
    view = view[view["lang"].isin(langs)]
heatmap = (
    alt.Chart(view)
    .mark_rect(stroke="white", strokeWidth=2)
    .encode(
        x=alt.X("question_id:N", title="Question"),
        y=alt.Y("candidate:N", title=None),
        color=alt.Color(
            f"{metric}:Q",
            title=metric,
            scale=alt.Scale(range=SEQUENTIAL, domain=[0, 1]),
        ),
        tooltip=["candidate:N", "question_id:N", "type:N", "lang:N", f"{metric}:Q"],
    )
)
st.altair_chart(heatmap, width="stretch")
with st.expander("Tableau des scores par question"):
    st.dataframe(view, width="stretch", hide_index=True)
