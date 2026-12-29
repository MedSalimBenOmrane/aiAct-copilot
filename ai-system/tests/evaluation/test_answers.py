import pytest

from aiact.evaluation.answers import (
    citation_metrics,
    cited_units,
    macro_f1,
    parse_classification,
    unit_label,
)

PASSAGES = [
    {"units": ["AIA:art6(3)"]},
    {"units": ["AIA:annIII(1)(a)", "AIA:annIII(1)(b)"]},
    {"units": ["RGPD:rec26"]},
]


def test_unit_labels_in_french() -> None:
    assert unit_label("AIA:art6(3)") == "AI Act, art. 6, § 3"
    assert unit_label("AIA:art5") == "AI Act, art. 5"
    assert unit_label("AIA:art5(1)(a)") == "AI Act, art. 5, § 1, point a)"
    assert unit_label("AIA:annIII(1)(a)") == "AI Act, annexe III, point 1 a)"
    assert unit_label("RGPD:rec26") == "RGPD, considérant 26"


def test_citations_are_converted_to_units() -> None:
    assert cited_units([2, 1, 2], PASSAGES) == [
        "AIA:annIII(1)(a)",
        "AIA:annIII(1)(b)",
        "AIA:art6(3)",
    ]
    assert cited_units([9], PASSAGES) == []  # numéro inexistant ignoré


def test_citation_metrics() -> None:
    m = citation_metrics("Oui [1]. Aussi [2]. Et [9].", PASSAGES, ["AIA:art6(2)"])
    assert m["n_citations"] == 3
    assert m["citations_valid"] is False  # [9] n'existe pas
    assert m["citation_precision"] == pytest.approx(1 / 2)  # [1] -> art. 6, attendu
    assert m["citation_recall"] == 1.0  # article 6 cité
    none = citation_metrics("Sans citation.", PASSAGES, ["AIA:art6(2)"])
    assert none["citations_valid"] is False and none["citation_precision"] == 0.0


def test_classification_line() -> None:
    assert parse_classification("Texte [1].\nClassification : haut risque") == "high_risk"
    assert parse_classification("classification: Pas un système d'IA.") == "not_ai_system"
    assert parse_classification("Classification : risque minimal\n") == "minimal"
    assert parse_classification("Pas de ligne.") is None
    assert parse_classification("Classification : inconnue") is None


def test_macro_f1_over_gold_labels() -> None:
    gold = ["minimal", "minimal", "high_risk", "prohibited"]
    pred = ["minimal", "high_risk", "high_risk", None]
    # minimal : P=1, R=0,5 -> 0,667 ; high_risk : P=0,5, R=1 -> 0,667 ; prohibited : 0
    assert macro_f1(gold, pred) == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)


def test_classification_line_in_markdown_bold() -> None:
    assert parse_classification("---\n**Classification : interdit**") == "prohibited"
    assert parse_classification("*Classification* : _haut risque_") == "high_risk"


SENT = "Les passages fournis ne permettent pas de répondre à cette question."


def test_refusal_kinds() -> None:
    from aiact.evaluation.answers import refusal_kind

    assert refusal_kind(SENT, SENT) == "full"
    assert refusal_kind(SENT + "\nIl manque le régime applicable au télétravail.", SENT) == "full"
    assert (
        refusal_kind(
            "Les passages fournis ne permettent pas de répondre directement à votre question.", SENT
        )
        == "full"
    )
    assert refusal_kind("Les extraits fournis ne permettent pas d'y répondre.", SENT) == "full"
    partial = (
        "Les passages fournis ne permettent pas de répondre directement à votre question. "
        "Cependant, voici des éléments. L'article 88 encadre le travail [17]."
    )
    assert refusal_kind(partial, SENT) == "partial"
    assert refusal_kind(SENT + " Toutefois, l'article 5 s'applique [2].", SENT) == "partial"
    assert refusal_kind("Les passages fournis permettent de répondre. Oui [1].", SENT) == "answer"
    assert refusal_kind("Oui, c'est interdit [1].", SENT) == "answer"


def test_recitals_are_neutral_in_citation_precision() -> None:
    passages = [{"units": ["AIA:art5(1)"]}, {"units": ["AIA:rec31"]}, {"units": ["AIA:art6(1)"]}]
    m = citation_metrics("A [1]. B [2]. C [3].", passages, ["AIA:art5(1)"])
    assert m["citation_precision"] == 0.5  # [1] juste, [3] faux, [2] considérant neutre
    assert m["recital_share"] == pytest.approx(1 / 3)
    only = citation_metrics("B [2].", passages, ["AIA:art5(1)"])
    assert only["citation_precision"] == 0.0 and only["recital_share"] == 1.0


def test_refusal_with_explanation_only_is_full() -> None:
    from aiact.evaluation.answers import refusal_kind

    explained = (
        SENT + "\n\nEn effet, les extraits concernent les règles d'entreprise. Aucune "
        "mention n'est faite du télétravail. La question n'est pas abordée."
    )
    assert refusal_kind(explained, SENT) == "full"
    answered = SENT + " Il manque le texte. Néanmoins, l'employeur peut l'imposer par accord."
    assert refusal_kind(answered, SENT) == "partial"
    classified = SENT + "\nClassification : haut risque"
    assert refusal_kind(classified, SENT) == "partial"


def test_refusal_variants_without_the_official_verb() -> None:
    from aiact.evaluation.answers import refusal_kind

    for opener in (
        "Les passages fournis ne contiennent pas d'informations spécifiques sur le CRA.",
        "Les passages fournis ne contiennent aucune information concernant l'annexe XVI.",
        "Les passages fournis ne contiennent aucune mention de l'article 120.",
        "Les passages fournis ne mentionnent pas spécifiquement l'article 5, point m).",
        "Les extraits fournis ne précisent pas le montant exact.",
    ):
        assert refusal_kind(opener + " Il manque le texte concerné.", SENT) == "full", opener
    told = "Les extraits fournis ne précisent pas le montant. Le fournisseur paie [1]."
    assert refusal_kind(told, SENT) == "partial"
    assert refusal_kind("Les extraits précisent que le fournisseur paie [1].", SENT) == "answer"


def test_citations_with_point_suffix() -> None:
    from aiact.evaluation.answers import parse_citations

    assert parse_citations("selon [8a] et [1.d], puis [3(b)] et [2, 4, 5h]") == [8, 1, 3, 2, 4, 5]
    assert parse_citations("les points [a], [i] et [...] ne sont pas des extraits") == []


def test_strip_classification_line() -> None:
    from aiact.evaluation.answers import has_classification, strip_classification

    text = "Le système est interdit [1].\n\n**Classification : interdit**\n"
    assert strip_classification(text).strip() == "Le système est interdit [1]."
    assert has_classification(text) and not has_classification("Aucune ligne.")
