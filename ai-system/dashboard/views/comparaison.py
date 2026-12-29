import math

import altair as alt
import pandas as pd
import streamlit as st
from common import (
    FR_LABEL,
    NEUTRAL,
    NOT_SIGNIFICANT,
    SERIES,
    _axis,
    ci,
    ci_chart,
    duration,
    fr,
    gap_text,
    load,
    pct,
    signed,
)

NAMES = {
    "paragraph_header": "paragraphe + en-tête",
    "paragraph": "paragraphe",
    "fixed": "fenêtre fixe",
    "article": "article entier",
    "qwen3-0.6b": "Qwen3-Embedding-0.6B",
    "e5-large-instruct": "e5-large-instruct",
    "bge-m3": "BGE-M3",
    "—": "aucun (lexical)",
    "dense": "dense",
    "hybrid_rrf": "hybride (RRF)",
    "bm25": "BM25",
}
METHODS = ["dense", "hybride (RRF)", "BM25"]
SHORT = {  # libellés courts du graphique (écrans étroits) ; noms complets au survol
    "paragraph_header": "¶ + en-tête",
    "paragraph": "paragraphe",
    "fixed": "fenêtre fixe",
    "article": "article",
    "qwen3-0.6b": "Qwen3-0.6B",
    "e5-large-instruct": "e5-large",
    "bge-m3": "BGE-M3",
    "—": "lexical",
    "dense": "dense",
    "hybrid_rrf": "hybride",
    "bm25": "BM25",
}
TIEBREAK = {"false_refusal": "faux refus", "cost": "coût"}
TIEBREAKS = {"peak_vram_gb": "VRAM", "dim": "dimension des vecteurs", "latency": "latence"}
TOP = 10

st.title("Comparaison des composants")
st.markdown(
    "Trois phases, **une étape du pipeline à la fois** : découpage, embeddings et méthode de "
    "recherche croisés (phase 1), puis le reranker (phase 2), puis le LLM et le prompt "
    "(phase 3). Chaque candidat est comparé au meilleur (bootstrap apparié, Wilcoxon, "
    f"correction de Holm). Quand l'écart n'est pas significatif, on l'écrit « **{NOT_SIGNIFICANT}"
    "** » et la règle de départage de la phase s'applique (voir chaque onglet). Mesures sur "
    "les 80 questions de mise au point."
)
st.caption(
    "Règles écrites avant les essais. Les écarts au protocole sont documentés : 3e finaliste "
    "ajouté en phase 1 (ADR-001), juge v2 puis règle de secours en phase 3 (ADR-003)."
)
t1, t2, t3 = st.tabs(["Phase 1 : indexation", "Phase 2 : reranker", "Phase 3 : LLM × prompt"])

# --- Phase 1 ------------------------------------------------------------------------------
with t1:
    p1 = load("phase1.json")
    df = pd.DataFrame(p1["rows"])
    for c in ("chunking", "embedding", "method"):
        df[c] = df[c].map(NAMES)
    df["config"] = df["chunking"] + " · " + df["embedding"] + " · " + df["method"]
    df["court"] = [
        " · ".join(SHORT[x] for x in (r.chunking, r.embedding, r.method))
        for r in pd.DataFrame(p1["rows"]).itertuples()
    ]
    df["rang"] = range(1, len(df) + 1)
    df["ic"] = [ci(a, b) for a, b in zip(df["low"], df["high"], strict=True)]
    df["verdict"] = [
        "meilleur"
        if r.id == p1["best"]
        else (NOT_SIGNIFICANT if not r.significant else "moins bon")
        for r in df.itertuples()
    ]
    final_label = " · ".join(NAMES[x] for x in p1["final"].split("__"))
    ranks = sorted(p1["ranks"].values())
    rule_rank = p1["ranks"][p1["rule_winner"]]
    added = ", ".join(f"la {p1['ranks'][a]}e" for a in p1["added"])
    st.success(
        f"**{p1['n']} configurations ; finalistes : "
        + ", ".join(f"{r}e" if r > 1 else "1re" for r in ranks)
        + f". Retenu après la phase 2 : {final_label}.**"
    )
    st.markdown(
        f"Règle écrite avant les essais : au plus {p1['max_finalists']} finalistes, le meilleur "
        "score (1re) et, parmi les configurations sans différence mesurable avec lui, la plus "
        "légère (départage : "
        + ", puis ".join(TIEBREAKS[t] for t in p1["tiebreak"])
        + f") : ici la {rule_rank}e. **Écart documenté** (ADR-001) : {added} a été ajoutée "
        "comme 3e finaliste, car le départage entre les configurations e5 tenait à un écart de "
        "latence de l'ordre du bruit de mesure. La phase 2 a tranché avec le reranker."
    )
    f = st.columns(3)
    sel_c = f[0].multiselect("Découpage", sorted(df["chunking"].unique()), placeholder="tous")
    sel_e = f[1].multiselect("Embeddings", sorted(df["embedding"].unique()), placeholder="tous")
    sel_m = f[2].multiselect("Recherche", METHODS, placeholder="toutes")
    keep = pd.Series(True, index=df.index)
    for col, sel in (("chunking", sel_c), ("embedding", sel_e), ("method", sel_m)):
        if sel:
            keep &= df[col].isin(sel)
    view = df[keep].assign(famille=lambda d: d["method"].str.replace(" (RRF)", ""))
    filtered = bool(sel_c or sel_e or sel_m)
    if not filtered and len(view) > TOP and not st.toggle(f"Tout voir ({len(view)} lignes)"):
        view = view.head(TOP)
        st.caption(f"Les {TOP} meilleures configurations ; le reste avec « Tout voir ».")
    if view.empty:
        st.info("Aucune configuration ne correspond à ces filtres.")
    else:
        st.altair_chart(
            ci_chart(
                view,
                label="court",
                value="composite",
                low="low",
                high="high",
                group="famille",
                groups=["dense", "hybride", "BM25"],
                x_title="Score composite (IC 95 %)",
                x_domain=(
                    math.floor(view["low"].min() * 20) / 20,
                    math.ceil(view["high"].max() * 20) / 20,
                ),
                row=24,
                top_axis=True,
                label_limit=220,
                tooltip=[
                    alt.Tooltip("rang:Q", title="Rang"),
                    alt.Tooltip("config:N", title="Configuration"),
                    alt.Tooltip("composite:Q", title="Score", format=".3f"),
                    alt.Tooltip("ic:N", title="IC 95 %"),
                    alt.Tooltip("verdict:N", title="Face au meilleur"),
                ],
            ),
            width="stretch",
        )
        with st.expander("Tableau des configurations"):
            st.dataframe(
                pd.DataFrame(
                    {
                        "Rang": view["rang"],
                        "Configuration": view["config"],
                        "Score": view["composite"].map(fr),
                        "IC 95 %": view["ic"],
                        "Articles retrouvés": view["article_recall_4000"].map(pct),
                        "Écart au meilleur": view["diff_vs_best"].map(signed),
                        "Verdict": view["verdict"],
                    }
                ),
                hide_index=True,
                width="stretch",
            )
    with st.expander("Détail technique : score composite et garde-fous"):
        w = p1["weights"]
        st.markdown(
            "Score composite = "
            + " + ".join(f"{fr(v, 2)} × `{k}`" for k, v in w.items())
            + " (fixé avant les essais). Garde-fou : "
            + ", ".join(f"`{g['metric']}` ≥ {fr(g['min'], 2)}" for g in p1["guardrails"])
            + f". Seuil de significativité α = {fr(p1['alpha'], 2)}."
        )

# --- Phase 2 ------------------------------------------------------------------------------
with t2:
    p2 = load("phase2.json")
    rows = p2["rows"]
    win = next(r for r in rows if r["id"] == p2["winner"])
    ref = next(r for r in rows if r["id"] == p2["reference"])
    vs_ref = p2["vs_reference"][p2["winner"]]
    ref_sig = not (vs_ref["low"] <= 0 <= vs_ref["high"])
    none_test = p2["vs_none"][p2["winner"]]
    st.success(
        f"**Retenu : {win['name']}.** Face à {ref['name']} (local) : "
        f"{gap_text(vs_ref['diff'], vs_ref['low'], vs_ref['high'], ref_sig)}, mais "
        f"{fr(ref['latency_median_s'] / win['latency_median_s'], 0)} fois plus rapide "
        "en latence médiane. Sans reranker, on perd "
        f"{fr(none_test['diff'])} point de score (écart significatif)."
    )
    r2, r2c = p2["rule_phase2"], p2["rule_phase2c"]
    tol = r2["tiebreak_tolerance"]["latency"]
    st.markdown(
        "Règles écrites avant les essais. **Phase 2** (rerankers locaux) : meilleur score ; s'il "
        "n'y a pas de différence mesurable, départage par la "
        + " puis la ".join(TIEBREAKS[t] for t in r2["tiebreak"])
        + f" (tolérance de {pct(tol)} sur la latence). **Phase 2c** (cloud) : latence p95 ≤ "
        f"{fr(r2c['latency_p95_max_s'], 0)} s, gain significatif face à « aucun », puis "
        "meilleur score parmi les modèles cloud."
    )
    df = pd.DataFrame(rows)
    df["ic"] = [ci(a, b) for a, b in zip(df["low"], df["high"], strict=True)]
    # Couleur par famille ; « aucun » (où = « — ») en gris neutre, comme référence.
    df["où"] = ["sans reranker" if w == "—" else w.split(" ")[0] for w in df["where"]]
    groups = ["local", "cloud", "sans reranker"]
    colors = [SERIES[0], SERIES[1], NEUTRAL]
    left, right = st.container(), st.container()
    with left:
        st.markdown("**Qualité** (score composite, IC 95 %)")
        st.altair_chart(
            ci_chart(
                df,
                label="name",
                value="composite",
                low="low",
                high="high",
                group="où",
                groups=groups,
                colors=colors,
                x_title="Score composite",
                x_domain=(0.3, 0.8),
                row=34,
                tooltip=[
                    alt.Tooltip("name:N", title="Reranker"),
                    alt.Tooltip("composite:Q", title="Score", format=".3f"),
                    alt.Tooltip("ic:N", title="IC 95 %"),
                    alt.Tooltip("where:N", title="Où"),
                ],
            ),
            width="stretch",
        )
    with right:
        st.markdown("**Qualité face à la latence** (médiane par question, échelle log)")
        base = alt.Chart(df).encode(
            x=alt.X(
                "latency_median_s:Q",
                scale=alt.Scale(type="log", domain=[0.001, 40]),
                title="Latence médiane (s, échelle log)",
                axis=alt.Axis(values=[0.001, 0.01, 0.1, 1, 10], labelExpr=FR_LABEL),
            ),
            y=alt.Y(
                "composite:Q",
                scale=alt.Scale(domain=[0.35, 0.75]),
                title="Score composite",
                axis=alt.Axis(labelExpr=FR_LABEL),
            ),
            tooltip=[
                alt.Tooltip("name:N", title="Reranker"),
                alt.Tooltip("composite:Q", title="Score", format=".3f"),
                alt.Tooltip("latency_median_s:Q", title="Latence médiane (s)", format=".3f"),
                alt.Tooltip("cost_per_1000_usd:Q", title="Coût / 1000 q ($)", format=".2f"),
            ],
        )
        color = alt.Color(
            "où:N",
            scale=alt.Scale(domain=groups, range=colors),
            legend=alt.Legend(orient="top", title=None),
        )
        pts = base.mark_circle(size=120, opacity=1, stroke="white", strokeWidth=2).encode(
            color=color
        )
        # Étiquettes directes : au-dessus ou au-dessous en alternance dans le groupe de tête
        # (points proches), alignées à droite près du bord droit.
        order = df.sort_values("latency_median_s")
        top = order[order["composite"] > order["composite"].max() - 0.03].index
        df["below"] = False
        df.loc[top[1::2], "below"] = True
        df["right"] = df["latency_median_s"] > 5
        layers = [pts]
        for below in (False, True):
            for right in (False, True):
                sub = df[(df["below"] == below) & (df["right"] == right)]
                if sub.empty:
                    continue
                layers.append(
                    alt.Chart(sub)
                    .mark_text(
                        align="right" if right else "left",
                        dx=-8 if right else 8,
                        dy=14 if below else -10,
                        fontSize=11,
                        color="#191919",
                    )
                    .encode(x="latency_median_s:Q", y="composite:Q", text="name:N")
                )
        st.altair_chart(
            alt.layer(*layers)
            .properties(height=300)
            .configure_axis(**_axis())
            .configure_view(stroke=None),
            width="stretch",
        )
    st.dataframe(
        pd.DataFrame(
            {
                "Reranker": df["name"],
                "Où": df["where"],
                "Score": df["composite"].map(fr),
                "IC 95 %": df["ic"],
                "Articles": df["article_recall_4000"].map(pct),
                "Latence méd.": df["latency_median_s"].map(duration),
                "Latence p95": df["latency_p95_s"].map(duration),
                "Coût / 1000 q": df["cost_per_1000_usd"].map(lambda x: f"{fr(x, 2)} $"),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    names = {r["id"]: r["name"] for r in rows}
    excl = "; ".join(f"{names[k]} exclu ({v.replace('.', ',')})" for k, v in p2["excluded"].items())
    st.caption(
        f"Garde-fou de latence : {excl}. Coûts cloud réels (étalonnés sur la "
        "facturation) ; les modèles locaux ne coûtent que la machine."
    )
    with st.expander("Détail technique"):
        st.markdown(
            f"Trio figé de la phase 1 : `{p2['trio'][0]}` × `{p2['trio'][1]}`, recherche dense. "
            f"Le reranker lit au plus {p2['window']['rerank_max']} passages "
            f"({p2['window']['rerank_tokens']} tokens). Latences mesurées sur le GPU de "
            "développement pour les modèles locaux, depuis Bedrock (Francfort) pour le cloud. "
            "BGE et mMARCO viennent de la phase 2 (rerankers locaux), les quatre autres de la "
            "phase 2c, sur les mêmes 80 questions."
        )
        for r in rows:
            if "vs_qwen3_significant" in r:
                st.markdown(
                    f"- {r['name']} face à {ref['name']} : écart significatif "
                    f"(p Holm = {fr(r['vs_qwen3_p_holm'], 4)})"
                    if r["vs_qwen3_significant"]
                    else f"- {r['name']} face à {ref['name']} : {NOT_SIGNIFICANT}"
                )

# --- Phase 3 ------------------------------------------------------------------------------
with t3:
    p3 = load("phase3.json")
    rows = p3["rows"]
    win = next(r for r in rows if r["id"] == p3["winner"])
    runner = next(r for r in rows if r["id"] in p3["tied"] and r["id"] != p3["winner"])
    st.warning(
        "**Le juge IA n'a pas été validé** : son accord avec l'annotateur (une autre IA) est "
        f"resté sous le seuil (kappa {fr(p3['judge_kappa']['claims']['kappa'], 2)} et "
        f"{fr(p3['judge_kappa']['key_points']['kappa'], 2)}, pour 0,6 exigé). Le choix repose "
        "donc sur la **règle de secours**, fixée avant de connaître ce résultat : un score "
        "sans juge, calculé sur les citations, les refus et la classification."
    )
    gap = gap_text(
        runner["diff_vs_best"], runner["diff_low"], runner["diff_high"], runner["significant"]
    )
    st.success(
        f"**Retenu : {win['name']}.** Face à {runner['name']} : {gap}"
        f" ; départage par les faux refus ({pct(win['false_refusal'])} contre "
        f"{pct(runner['false_refusal'], 1)})."
    )
    st.markdown(
        "Règle écrite avant les essais : le meilleur score l'emporte, sauf égalité (écart non "
        f"significatif **et** inférieur à {fr(p3['tie_max_diff'], 2)}), départagée alors par les "
        + ", puis le ".join(TIEBREAK[t] for t in p3["tiebreak"])
        + "."
    )
    df = pd.DataFrame(rows)
    df["ic"] = [ci(a, b) for a, b in zip(df["low"], df["high"], strict=True)]
    models = list(dict.fromkeys(df.sort_values("score", ascending=False)["model"]))
    df["verdict"] = [
        "retenu"
        if r.id == p3["winner"]
        else (
            "exclu (garde-fou)"
            if r.violations
            else (NOT_SIGNIFICANT if not r.significant else "moins bon")
        )
        for r in df.itertuples()
    ]
    st.markdown("**Score de la règle de secours (sans juge)**, IC 95 %")
    st.altair_chart(
        ci_chart(
            df,
            label="name",
            value="score",
            low="low",
            high="high",
            group="model",
            groups=models,
            x_title="Score de la règle de secours",
            x_domain=(0.4, 0.9),
            tooltip=[
                alt.Tooltip("name:N", title="Couple"),
                alt.Tooltip("score:Q", title="Score", format=".3f"),
                alt.Tooltip("ic:N", title="IC 95 %"),
                alt.Tooltip("verdict:N", title="Verdict"),
            ],
        ),
        width="stretch",
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Couple": df["name"],
                "Score": df["score"].map(fr),
                "IC 95 %": df["ic"],
                "Verdict": df["verdict"],
                "Latence méd.": df["latency_median"].map(lambda x: f"{fr(x, 1)} s"),
                "Coût / 1000 q": df["cost_per_1000"].map(lambda x: f"{fr(x, 2)} $"),
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("**Garde-fous** (fixés avant les essais)")
    gl = {
        "correct_refusal": "Refus justes",
        "false_refusal": "Faux refus",
        "citations_valid": "Citations OK",
        "truncated": "Tronquées",
        "classification_macro_f1": "Macro-F1",
    }
    table = []
    for r in rows:
        line = {"Couple": f"{r['model']} · {r['prompt'][0]}"}
        for g in p3["guardrails"]:
            key = "macro_f1" if g["metric"] == "classification_macro_f1" else g["metric"]
            rule = (
                f"≥ {pct(g['min'])}"
                if "min" in g
                else f"≤ {pct(g['max'])}"
                if "max" in g
                else f"≥ {fr(g['flag_if_below'], 1)}"
            )
            val = fr(r[key], 2) if key == "macro_f1" else pct(r[key])
            mark = (
                "❌"
                if g["metric"] in r["violations"]
                else "⚠️"
                if g["metric"] in r["flags"]
                else "✅"
            )
            line[f"{gl[g['metric']]} {rule}"] = f"{mark} {val}"
        table.append(line)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("✅ respecté · ⚠️ signalé (sous 0,5, sans exclusion) · ❌ manqué : couple exclu.")

    with st.expander("Notes du juge v1 : indicatif, juge non validé"):
        st.caption(
            "**Indicatif.** Ce juge n'a pas atteint l'accord exigé : ces notes n'ont servi à "
            "aucune décision. Elles sont montrées pour la transparence."
        )
        st.dataframe(
            [
                {
                    "Couple": v["name"],
                    "Composite (indicatif)": fr(v["composite"]),
                    "Complétude (indicatif)": fr(v["coverage"]),
                    "Fidélité (indicatif)": fr(v["faithfulness"]),
                    "Réponses notées": v["n"],
                }
                for v in sorted(p3["judge_v1_indicative"], key=lambda v: -v["composite"])
            ],
            hide_index=True,
            width="stretch",
        )
    with st.expander("Détail technique : la règle de secours"):
        st.markdown(
            "- Question dans le corpus : F1 des articles cités face aux articles attendus "
            "(considérants exclus) ; pour une classification, moyenne de ce F1 et de la "
            "classification exacte. Faux refus = 0.\n"
            "- Question hors corpus : 1 si le modèle refuse entièrement, 0 sinon.\n"
            f"- Égalité si l'écart est non significatif **et** inférieur à "
            f"{fr(p3['tie_max_diff'], 2)} ; départage : "
            + ", puis ".join(
                {"false_refusal": "faux refus", "cost": "coût"}[t] for t in p3["tiebreak"]
            )
            + "."
        )
        st.caption(
            "Pires erreurs du couple retenu : "
            + ", ".join(e["question_id"] for e in p3["winner_errors"])
            + " (questions de mise au point, voir l'explorateur)."
        )
