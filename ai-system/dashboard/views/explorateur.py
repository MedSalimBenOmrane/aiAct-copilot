import streamlit as st
from common import fr, load

x = load("explorer.json.gz")
P = x["passages"]
TYPES = {
    "classification": "classification",
    "factual": "factuelle",
    "multi_article": "plusieurs articles",
    "cross_act": "AI Act et RGPD",
    "out_of_corpus": "hors corpus",
    "definition": "définition",
}
RISK = {
    "prohibited": "pratique interdite",
    "high_risk": "haut risque",
    "transparency": "obligation de transparence",
    "minimal": "risque minimal",
    "not_ai_system": "pas un système d'IA",
    "not_gpai": "pas un modèle d'IA à usage général",
}
REFUSAL = {"answer": "répond", "full": "refuse", "partial": "refus partiel"}
qs = {q["id"]: q for q in x["questions"]}


def short(text: str, n: int = 90) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def article(label: str) -> str:
    """« AI Act, art. 5, § 1, point c) » → « AI Act, art. 5 » (comparaison au niveau article)."""
    return label.split(", §")[0].split(", point")[0]


st.title("Explorateur")
st.caption(
    "Questions de mise au point uniquement : les 40 questions de test n'ont jamais servi à "
    "choisir, et ne sont pas montrées ici. "
    "Réponses et passages lus depuis le cache des essais."
)
qid = st.selectbox(
    "Question",
    list(qs),
    format_func=lambda i: f"{i} · {TYPES[qs[i]['type']]} · {short(qs[i]['question'])}",
)
q = qs[qid]
st.markdown(f"> {q['question']}")
exp = ", ".join(q["expected"]) if q["expected"] else "aucun : question hors corpus, refus attendu"
st.markdown(f"**Articles attendus** : {exp}")
if q["expected_risk"]:
    st.markdown(
        "**Classification attendue** : " + ", ".join(RISK.get(r, r) for r in q["expected_risk"])
    )

expected = {article(lab) for lab in q["expected"]}


def hit(labels: list[str]) -> str:
    return "✅ " if expected & {article(lab) for lab in labels} else ""


st.subheader("Les passages, avant et après le reranker")
SHOWN = 5


def passages(items: list[dict], title, key: str) -> None:
    """Les SHOWN premiers passages, le reste replié derrière un interrupteur (les
    expanders de Streamlit ne s'imbriquent pas)."""
    rest = len(items) - SHOWN
    more = rest > 0 and st.toggle(f"Voir les {rest} autres", key=key)
    for p in items if more else items[:SHOWN]:
        lab = P[p["id"]]["labels"]
        with st.expander(f"{hit(lab)}{title(p)} · {', '.join(lab)}"):
            st.write(P[p["id"]]["text"])


before, after = st.columns(2)
with before:
    st.markdown(f"**Avant** : recherche dense seule ({len(q['before'])} passages, rang dense)")
    passages(q["before"], lambda p: f"#{p['rank']}", f"before-{qid}")
with after:
    st.markdown(f"**Après** : reranker ({len(q['after'])} extraits numérotés, envoyés au LLM)")
    passages(
        q["after"],
        lambda p: (
            f"[{p['n']}] · "
            + (f"rang dense {p['dense_rank']}" if p["dense_rank"] else "hors top dense")
        ),
        f"after-{qid}",
    )
st.caption(
    "✅ : passage d'un article attendu (comparaison au niveau de l'article). "
    f"Les deux colonnes tiennent dans {x['token_budget']} "
    f"tokens ; textes tronqués à {x['max_chars']} caractères."
)

st.subheader("Les réponses des 6 couples LLM × prompt")
st.caption("Prompt A : libre · prompt B : strict.")
# Sélecteur à boutons (passe à la ligne sur un écran étroit : les 6 choix restent visibles).
names = {
    a["pair"]: a["name"].replace(" (libre)", "").replace(" (strict)", "") for a in q["answers"]
}
pick = st.radio("Réponse de", list(names), format_func=names.get, horizontal=True, key="pair")
for a in [a for a in q["answers"] if a["pair"] == pick]:
    with st.container():
        m = st.columns(3)
        m[0].metric("Score (règle de secours)", fr(a["score"], 2))
        m[1].metric("Comportement", REFUSAL.get(a["refusal"], a["refusal"]))
        m[2].metric("Classification", RISK.get(a["classification"], a["classification"] or "—"))
        st.markdown(a["text"])
        if a["cited"]:
            st.markdown(
                "**Citations** : "
                + " ; ".join(
                    f"[{c['n']}] → {hit(c['labels'])}{', '.join(c['labels'])}" for c in a["cited"]
                )
            )
        else:
            st.markdown("**Citations** : aucune")
