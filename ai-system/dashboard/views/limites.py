import pandas as pd
import streamlit as st
from common import bar_chart, fr, load

c = load("costs.json")
ev = load("evaluation.json")

st.title("Limites et coûts")
st.subheader("Ce que ces chiffres ne prouvent pas")
st.markdown(
    f"- **Jeu de test et annotations faits par une IA.** Les {ev['gold']['total']} questions, "
    "leurs articles attendus et les annotations du juge ont été produits par une IA "
    "(Claude), sans relecture par un juriste. Les accords mesurés sont des **accords entre "
    "deux IA**.\n"
    "- **Aucune validation humaine.** Ni des réponses, ni du jeu de test.\n"
    "- **Fidélité non mesurée.** Le juge IA n'a pas été validé : on sait si les réponses "
    "citent les bons articles, pas si chaque phrase est fidèle aux extraits.\n"
    "- **Petit échantillon.** 80 questions de mise au point : les intervalles de confiance "
    "sont larges et beaucoup d'écarts ne sont pas mesurables.\n"
    "- **Résultat final en attente.** Les 40 questions de test ne servent qu'une fois, à la "
    "fin ; tous les chiffres affichés ici viennent de la mise au point.\n"
    "- **Écart de production.** En production, la recherche passe par pgvector, dont l'ordre "
    "diffère parfois un peu de la recherche en mémoire évaluée ; le test final passera par "
    "pgvector.\n"
    "- **Pas un avis juridique.** L'outil aide à trouver et lire les textes."
)

st.subheader("Ce que l'évaluation a coûté")
df = pd.DataFrame(c["phases"])
st.markdown(
    f"**{fr(c['total_usd'], 2)} $** au total pour les trois phases. Le découpage, les "
    "embeddings et les rerankers locaux tournent sur GPU local (0 $) ; seuls les modèles du "
    "cloud (Bedrock) sont payants."
)
st.altair_chart(
    bar_chart(df, label="phase", value="usd", x_title="Dépense (dollars US)", digits=2),
    width="stretch",
)
st.dataframe(
    pd.DataFrame(
        {
            "Phase": df["phase"],
            "Où": df["where"],
            "Dépense": df["usd"].map(lambda v: f"{fr(v, 2)} $"),
        }
    ),
    hide_index=True,
    width="stretch",
)
cov = load("phase3.json")["judge_v1_coverage"]
st.caption(
    "Montants lus dans les registres de coûts des essais ; reranker cloud étalonné sur la "
    f"facturation réelle. Le juge v1 coûte cher : il a jugé {cov['judged']} réponses sur "
    f"{cov['answers']} ({cov['full_refusals']} refus complets exclus, "
    f"{cov['judge_errors']} erreur du juge)."
)
