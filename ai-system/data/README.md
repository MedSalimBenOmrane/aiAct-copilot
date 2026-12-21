# Données du corpus (chantier A)

| Dossier | Contenu | Produit par |
| --- | --- | --- |
| `raw/` | Documents EUR-Lex tels que servis (XHTML, français) + `manifest.json` | `python -m aiact.ingestion.download` |
| `processed/` | `units.jsonl` (unités juridiques) + `corpus_manifest.json` | `python -m aiact.ingestion.build` |
| `reports/` | `corpus_v1_report.md` : comptes, unités connues, tirage de 10 unités avec URL, unités modifiées par 2026/1744 | `python -m aiact.ingestion.report` |

Les sources sont déclarées dans `config/corpus.yaml`. Ces dossiers sont versionnés ;
les fichiers de `raw/` sont gardés octet pour octet (`.gitattributes`) pour que les
empreintes SHA-256 du manifeste restent vérifiables (`download --offline`).

## Sources

| CELEX | Rôle | Remarque |
| --- | --- | --- |
| `02024R1689-20260727` | AI Act consolidé : articles, annexes | Intègre le règlement (UE) 2026/1744 (►M1) et le rectificatif `32024R1689R(01)` (►C1) |
| `32024R1689` | AI Act, texte d'origine (JO) | Seule source des considérants (absents des versions consolidées) |
| `02016R0679-20160504` | RGPD consolidé : articles | Intègre le rectificatif du JO L 127 du 23.5.2018 (`32016R0679R(02)`, ►C1) |
| `32016R0679` | RGPD, texte d'origine (JO) | Seule source des considérants |
| `32026R1744` | Omnibus numérique | Contrôle uniquement, jamais indexé |

Limite connue : les considérants viennent du texte d'origine publié au JO ; les
rectificatifs qui toucheraient des considérants ne sont pas appliqués.

## Avis sur la source et la réutilisation

Textes : © Union européenne, https://eur-lex.europa.eu/, 1998-2026.

Réutilisation conforme à la décision 2011/833/UE de la Commission du 12 décembre 2011
relative à la réutilisation des documents de la Commission : la source est citée
ci-dessus, et le sens des documents n'est pas dénaturé.

Modifications apportées dans `processed/` : découpage en unités (articles,
paragraphes, points, considérants, annexes et points d'annexe), suppression des
marqueurs de consolidation (►M1, ▼B…) dont l'origine est conservée dans le
champ `modified_by`, normalisation Unicode (NFC), des espaces et des apostrophes.

Seuls les actes publiés au *Journal officiel de l'Union européenne* font foi.
Les versions consolidées sont un outil de documentation sans effet juridique.
