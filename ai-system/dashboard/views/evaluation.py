import altair as alt
import pandas as pd
import streamlit as st
from common import bar_chart, ci, ci_chart, fr, load, pct

ev = load("evaluation.json")
p1, p2, p3 = load("phase1.json"), load("phase2.json"), load("phase3.json")
TB = {
    "peak_vram_gb": "VRAM",
    "dim": "dimension",
    "latency": "latence",
    "false_refusal": "faux refus",
    "cost": "coût",
}
g = ev["gold"]
TYPES = {
    "classification": "Classification d'un système d'IA",
    "factual": "Question factuelle",
    "multi_article": "Plusieurs articles",
    "cross_act": "AI Act et RGPD croisés",
    "out_of_corpus": "Hors corpus (refus attendu)",
    "definition": "Définition",
}

st.title("Évaluation")

st.subheader(f"Un jeu de test figé de {g['total']} questions")
c1, c2 = st.columns([1, 1])
with c1:
    st.markdown(
        f"- **{g['splits']['dev']} questions de mise au point** : toutes les comparaisons "
        "de cette présentation.\n"
        f"- **{g['splits']['test']} questions de test**, mises de côté : elles ne servent "
        "qu'une fois, à la fin, pour le rapport. Rien n'en est montré ici.\n"
        f"- Langues (mise au point) : {g['dev_langs']['fr']} en français, "
        f"{g['dev_langs']['en']} en anglais.\n"
        f"- Chaque question indique les articles attendus ; {g['dev_types']['out_of_corpus']} "
        "sont hors corpus : la bonne réponse est un refus."
    )
with c2:
    df = pd.DataFrame([{"type": TYPES[k], "n": v} for k, v in g["dev_types"].items()])
    st.altair_chart(
        bar_chart(df, label="type", value="n", x_title="Questions de mise au point", digits=0),
        width="stretch",
    )

st.subheader("Ce qu'on mesure")
st.markdown(
    "- **Recherche** (phases 1 et 2) : part des articles et paragraphes attendus présents "
    "dans les extraits que lira le LLM (4 000 tokens), et leur rang (nDCG).\n"
    "- **Réponse** (phase 3) : citations justes, refus à bon escient, classification "
    "correcte du système d'IA, réponses tronquées, latence, coût."
)

st.subheader("Des règles fixées avant les essais")
st.markdown(
    "Poids du score, garde-fous et règle de décision sont **écrits et commités avant** "
    "chaque phase. Chaque candidat est comparé au meilleur par bootstrap apparié (IC 95 %) "
    f"et test de Wilcoxon, corrigé par Holm (α = {fr(ev['alpha'], 2)}). Sans différence "
    "mesurable, chaque phase a sa règle de départage :\n"
    "- **phase 1** : la configuration la plus légère ("
    + ", puis ".join(TB[t] for t in p1["tiebreak"])
    + ") ;\n- **phase 2** : "
    + ", puis ".join(TB[t] for t in p2["rule_phase2"]["tiebreak"])
    + f" ; en phase 2c, latence p95 ≤ {fr(p2['rule_phase2c']['latency_p95_max_s'], 0)} s et "
    "gain significatif face à « aucun » ;\n"
    f"- **phase 3** : égalité si l'écart est aussi inférieur à {fr(p3['tie_max_diff'], 2)}, "
    "puis " + ", puis ".join(TB[t] for t in p3["tiebreak"]) + ".\n\n"
    "Les écarts au protocole sont documentés : 3e finaliste ajouté en phase 1 (ADR-001), "
    "juge v2 puis règle de secours en phase 3 (ADR-003)."
)
with st.expander("Détail technique : les poids"):
    st.markdown(
        "Phases 1 et 2 : "
        + " + ".join(f"{fr(v, 2)} × `{k}`" for k, v in ev["phase1_weights"].items())
        + ".  \nPhase 3 (avec juge) : "
        + " + ".join(f"{fr(v, 2)} × `{k}`" for k, v in ev["phase3_weights"].items())
        + "."
    )

st.subheader("L'histoire du juge IA non validé")
j = ev["judge"]
st.markdown(
    "Pour noter la **fidélité** (la réponse dit-elle seulement ce que disent les extraits ?) "
    "et la **complétude**, on prévoyait un juge LLM. Règle fixée d'avance : il n'est utilisé "
    "que si son accord avec un annotateur atteint un **kappa de Cohen ≥ "
    f"{fr(j['min_kappa'], 1)}**. "
    "L'annotateur est lui-même une IA (Claude, à l'aveugle) : c'est un **accord entre deux "
    "IA**, sans validation humaine."
)
steps = st.columns(3)
steps[0].markdown(
    "**1. Juge v1** sur 30 réponses  \n"
    f"Fidélité : kappa {fr(j['v1']['faithful']['kappa'], 2)}  \n"
    f"Complétude : kappa {fr(j['v1']['complete']['kappa'], 2)}  \n❌ sous le seuil"
)
steps[1].markdown(
    "**2. Juge v2** : consignes réécrites, preuves citées exigées, 2 juges × 2 prompts "
    f"essayés ; retenu : {j['selected']['judge']}, prompt {j['selected']['prompt']}"
)
steps[2].markdown(
    "**3. Vérification sur 30 nouvelles réponses**  \n"
    f"Affirmations : kappa {fr(j['lot2']['claims']['kappa'], 2)}  \n"
    f"Éléments attendus : kappa {fr(j['lot2']['key_points']['kappa'], 2)}  \n"
    "❌ sous le seuil : **règle de secours**"
)
kdf = pd.DataFrame(
    [
        {"mesure": "v1 · fidélité", "étape": "juge v1", **_k}
        for _k in [
            {
                "k": j["v1"]["faithful"]["kappa"],
                "lo": j["v1"]["faithful"]["kappa_ci"][0],
                "hi": j["v1"]["faithful"]["kappa_ci"][1],
            }
        ]
    ]
    + [
        {
            "mesure": "v1 · complétude",
            "étape": "juge v1",
            "k": j["v1"]["complete"]["kappa"],
            "lo": j["v1"]["complete"]["kappa_ci"][0],
            "hi": j["v1"]["complete"]["kappa_ci"][1],
        },
        {
            "mesure": "v2 · affirmations",
            "étape": "juge v2 (vérification)",
            "k": j["lot2"]["claims"]["kappa"],
            "lo": j["lot2"]["claims"]["kappa_ci"][0],
            "hi": j["lot2"]["claims"]["kappa_ci"][1],
        },
        {
            "mesure": "v2 · éléments attendus",
            "étape": "juge v2 (vérification)",
            "k": j["lot2"]["key_points"]["kappa"],
            "lo": j["lot2"]["key_points"]["kappa_ci"][0],
            "hi": j["lot2"]["key_points"]["kappa_ci"][1],
        },
    ]
)
kdf["ic"] = [ci(a, b, 2) for a, b in zip(kdf["lo"], kdf["hi"], strict=True)]
st.altair_chart(
    ci_chart(
        kdf,
        label="mesure",
        value="k",
        low="lo",
        high="hi",
        group="étape",
        groups=["juge v1", "juge v2 (vérification)"],
        x_title="Kappa de Cohen (IC 95 %) ; trait gris : seuil 0,6",
        x_domain=(-0.4, 1.0),
        order=list(kdf["mesure"]),
        threshold=j["min_kappa"],
        tooltip=[
            alt.Tooltip("mesure:N", title="Mesure"),
            alt.Tooltip("k:Q", title="Kappa", format=".2f"),
            alt.Tooltip("ic:N", title="IC 95 %"),
        ],
    ),
    width="stretch",
)
st.info(
    "Conséquence : le LLM a été choisi sans juge, avec la règle de secours écrite **avant** "
    "la vérification (citations, refus, classification). La fidélité des réponses n'est "
    "donc pas mesurée : c'est la principale limite de ce travail."
)
with st.expander("Détail technique : mise au point du juge v2 (lot 1)"):
    st.dataframe(
        [
            {
                "Juge": t["judge"],
                "Prompt": t["prompt"],
                "Kappa fidélité": fr(t["faithful"], 2),
                "Kappa complétude": fr(t["complete"], 2),
            }
            for t in j["tuning"]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Accord brut au lot 2 : "
        f"{pct(j['lot2']['claims']['agreement'])} sur les affirmations, "
        f"{pct(j['lot2']['key_points']['agreement'])} sur les éléments attendus. "
        "Le kappa corrige l'accord dû au hasard, élevé ici car la plupart des affirmations "
        "sont justes."
    )
