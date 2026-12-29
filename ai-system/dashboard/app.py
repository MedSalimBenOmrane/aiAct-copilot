"""Présentation du projet AI Act Copilot (lecture seule).

    cd ai-system
    uv run streamlit run dashboard/app.py

Ne lit que `dashboard/data/` (exporté par `python -m aiact.evaluation.dashboard_export`) :
aucun appel à AWS, aucun modèle, aucune clé, aucune base, pas de MLflow.
"""

import streamlit as st

st.set_page_config(page_title="AI Act Copilot : présentation", page_icon="⚖️", layout="wide")

PAGES = [
    st.Page("views/accueil.py", title="Accueil", icon="🏠", default=True),
    st.Page("views/architecture.py", title="Architecture", icon="🧩"),
    st.Page("views/comparaison.py", title="Comparaison des composants", icon="📊"),
    st.Page("views/evaluation.py", title="Évaluation", icon="🧪"),
    st.Page("views/explorateur.py", title="Explorateur", icon="🔎"),
    st.Page("views/limites.py", title="Limites et coûts", icon="⚠️"),
]
st.navigation(PAGES).run()
