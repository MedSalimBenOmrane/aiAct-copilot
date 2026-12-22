# Données du corpus (chantier A)

| Dossier | Contenu | Produit par |
| --- | --- | --- |
| `raw/` | Documents EUR-Lex tels que servis (XHTML, français) + `manifest.json` | `python -m aiact.ingestion.download` |
| `processed/` | `units.jsonl` (unités juridiques) + `corpus_manifest.json` | `python -m aiact.ingestion.build` |
| `reports/` | `corpus_v1_report.md` : comptes, unités connues, tirage de 10 unités avec URL, unités modifiées par 2026/1744 | `python -m aiact.ingestion.report` |
| `guidelines/` | Lignes directrices de la Commission (PDF) + `manifest.json` + `cases.md` (cas pratiques avec leur page ; extraction automatique + `cases_curated.yaml`, cas relevés à la lecture). **Hors corpus** : jamais dans `units.jsonl` ni dans un index (`tests/ingestion/test_guidelines_isolation.py`) | `python -m aiact.ingestion.guidelines` |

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

## Lignes directrices de la Commission (`guidelines/`)

Documents déclarés dans `config/guidelines.yaml`, téléchargés depuis
https://digital-strategy.ec.europa.eu/ (fichiers servis par `ec.europa.eu/newsroom`) :
définition du système d'IA (C(2025) 5053), pratiques interdites (C(2025) 5052),
modèles d'IA à usage général (C(2025) 7719), projet de lignes directrices sur la
classification à haut risque (article 6, 19.5.2026, en anglais seulement, trois parties)
et lignes directrices définitives sur l'article 50 (C(2026) 7702). Version française
quand elle existe.

© Union européenne. Réutilisation conforme à la décision 2011/833/UE ; ces documents
n'ont pas de valeur juridique contraignante (seule la Cour de justice interprète le
règlement). Ils servent uniquement à écrire des cas pratiques pour le jeu de test.
