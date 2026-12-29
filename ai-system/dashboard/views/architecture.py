import streamlit as st
from common import duration, load

s = load("summary.json")
arch = load("architecture.json")

st.title("Architecture")
st.subheader("Le parcours d'une question")

steps = s["pipeline"]
cols = st.columns(len(steps))
for i, (col, p) in enumerate(zip(cols, steps, strict=True), 1):
    with col.container(border=True):
        st.markdown(f"**{i}. {p['step']}**")
        st.markdown(p["what"])
        if p["latency_s"] is not None:
            st.caption(f"⏱ {duration(p['latency_s'])} (médiane)")
st.caption("Question → 1 → 2 → 3 → 4 → 5 → réponse citée")
st.markdown(
    "La question est transformée en vecteur, comparée aux passages des deux textes, puis "
    "un **reranker** remet les meilleurs candidats dans l'ordre. Le LLM ne reçoit que les "
    "extraits retenus, numérotés ; il cite ces numéros, que le système convertit en articles."
)

st.subheader("Architecture hexagonale : 5 ports, des adaptateurs interchangeables")
ports = arch["ports"]
text, graph = st.columns([2, 3], gap="large")
text.markdown(
    "Le cœur du système ne dépend que d'**interfaces** (ports). Chaque implémentation "
    "(adaptateur) se branche dessus : on a pu comparer des dizaines de variantes sans "
    "toucher au cœur. Un port n'existe que là où l'implémentation change vraiment.\n\n"
    + "\n".join(
        f"- **{p['name']}** : " + ", ".join(a["class"] for a in p["adapters"]) for p in ports
    )
)
lines = []
for i, p in enumerate(ports):
    lines.append(
        f'p{i} [label="{p["name"]}" shape=box style="rounded,filled" '
        'fillcolor="#257de0" fontcolor="white" color="#257de0"];'
    )
    lines.append(f'core -> p{i} [dir=none color="#257de0"];')
    for j, a in enumerate(p["adapters"]):
        lines.append(f'a{i}_{j} [label="{a["class"]}"];')
        lines.append(f"p{i} -> a{i}_{j} [dir=back arrowtail=empty];")
graph.graphviz_chart(
    """digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.06; ranksep=0.5;
  node [shape=box style="rounded" color="#666666" fontname="Helvetica" fontsize=10
        fontcolor="#191919"];
  edge [color="#666666" arrowsize=0.7];
  core [label="Cœur\\n(domaine)" shape=hexagon style="filled" fillcolor="#eef5fd"
        color="#257de0" fontsize=12];
"""
    + "\n".join(lines)
    + "\n}",
    width="stretch",
)

with st.expander("Détail technique : ports et adaptateurs"):
    for p in ports:
        st.markdown(f"**{p['name']}** : {p['doc']}")
        st.dataframe(
            [
                {"Adaptateur": a["class"], "Module": a["module"], "Rôle": a["doc"]}
                for a in p["adapters"]
            ],
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "Sans port : le stockage pgvector et le comptage des tokens (une seule implémentation)."
        " Code : `ai-system/src/aiact/domain/ports.py` et `ai-system/src/aiact/adapters/`."
    )
