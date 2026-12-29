import streamlit as st
from common import AUTHOR, duration, fr, load, pct

s = load("summary.json")
k = s["key_figures"]
p3 = load("phase3.json")
win = next(r for r in p3["rows"] if r["id"] == p3["winner"])

st.title("AI Act Copilot")
st.markdown(
    "Un assistant qui répond aux questions sur le **règlement européen sur l'IA** (AI Act) "
    "et le **RGPD**, en citant les articles sur lesquels il s'appuie."
)
linkedin = f"[LinkedIn]({AUTHOR['linkedin']})" if AUTHOR["linkedin"] else "LinkedIn : lien à venir"
st.markdown(f"Projet de **{AUTHOR['name']}** · [code sur GitHub]({AUTHOR['github']}) · {linkedin}")
st.info(
    "**État du projet** : l'étude d'évaluation (recherche, reranker, LLM) est terminée. "
    "À venir : l'agent, l'API et le site web."
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Le problème")
    st.markdown(
        "Ces deux textes font des centaines d'articles et de considérants. Un assistant "
        "généraliste répond vite, mais invente parfois des articles ou mélange les régimes : "
        "en droit, une réponse sans source vérifiable ne vaut rien."
    )
with c2:
    st.subheader("La solution")
    st.markdown(
        "Un pipeline **RAG** (recherche puis génération) sur les textes français "
        "publiés sur EUR-Lex. Chaque brique a été choisie par des **essais mesurés**, comparés "
        "avec des intervalles de confiance, selon des règles écrites avant les essais."
    )

st.subheader("4 chiffres clés")
m = st.columns(4)
m[0].metric(
    "Configurations comparées",
    k["configurations"],
    help="Configurations différentes essayées dans les trois phases (découpage, embeddings, "
    "recherche, reranker, LLM et prompt), chacune comptée une fois, sur "
    f"{k['questions']} questions figées",
)
m[1].metric(
    "Articles attendus retrouvés",
    pct(k["article_recall_4000"]),
    help="Part des articles attendus présents dans les extraits donnés au LLM (dev)",
)
m[2].metric(
    "Réponses justes (score)",
    f"{fr(win['score'])} sur 1",
    help="Citations, refus et classification justes : score de la règle de secours, sans "
    "juge IA, de 0 à 1 (questions de mise au point)",
)
m[3].metric(
    "Coût pour 1 000 questions",
    fr(k["cost_per_1000_usd"], 2) + " $",
    help="Reranker et LLM dans le cloud ; l'encodage et la recherche tournent en local",
)

st.subheader("Le pipeline retenu")
rows = [
    {
        "Étape": f"{i}. {p['step']}",
        "Choix": p["what"],
        "Latence médiane": duration(p["latency_s"]),
    }
    for i, p in enumerate(s["pipeline"], 1)
]
st.dataframe(rows, hide_index=True, width="stretch")
st.caption(
    f"Latence totale : environ {fr(k['latency_sum_medians_s'], 1)} s (somme des médianes). "
    "Chiffres mesurés sur les 80 questions de mise au point ; les 40 questions de test n'ont "
    "jamais servi à choisir, et ne sont pas montrées ici."
)

with st.expander("Comment lire cette présentation"):
    st.markdown(
        "- **Architecture** : le trajet d'une question et l'organisation du code.\n"
        "- **Comparaison des composants** : les trois phases d'évaluation, avec IC à 95 %.\n"
        "- **Évaluation** : le jeu de test, les mesures, les règles et l'histoire du juge IA.\n"
        "- **Explorateur** : une question, ses passages et les réponses des LLM.\n"
        "- **Limites et coûts** : ce que ces chiffres ne prouvent pas, et ce qu'ils ont coûté."
    )
    st.caption(f"Données exportées depuis le commit {s['source_commit']}.")
