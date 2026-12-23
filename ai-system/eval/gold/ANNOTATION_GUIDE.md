# Guide d'annotation du jeu de test gold-v1 (brouillon)

Ce guide fixe les règles d'écriture des questions du jeu de test. Les règles marquées
**(contrôlé)** sont vérifiées par `python -m aiact.evaluation.gold --status`.

## Une question

- **Situation réelle** : une entreprise, un produit, un cas concret (« Une PME vend un
  logiciel de tri de CV… »), pas une paraphrase de l'article.
- **Interdit : recopier les mots de l'article dans la question.** Au-delà de 35 % de
  mots pleins repris du texte des unités attendues, la question est réécrite
  **(contrôlé, questions FR seulement)**.
- **Questions EN : pas de contrôle automatique de la recopie** (le texte des unités est
  en français, la mesure ne veut rien dire). Le relecteur vérifie la recopie à la main.
- Langue : environ 80 % en français, 20 % en anglais dans chaque type (`quotas.yaml`).

## Unités attendues (`units`)

- L'ensemble **minimal** de paragraphes qui suffit à répondre, au niveau du paragraphe
  (`AIA:art6(1)`, `RGPD:art33(1)`, `AIA:annIII(4)`).
- **Point précis** : quand la réponse repose sur un point d'une énumération
  (art. 5(1) f), art. 35(3) a)), l'unité attendue est le **point** : `AIA:art5(1)(f)`,
  `RGPD:art35(3)(a)`, `AIA:annIII(5)(b)` ; point inséré « b bis » -> `(ba)`. Le
  paragraphe entier seulement si la réponse utilise tous ses points, son chapeau
  commun ou un alinéa hors des points. La réponse cite le point sous la même forme ;
  écrire « AIA:art5(1), point f) » est refusé **(contrôlé)**.
- Les points sont découpés dans le texte de leur paragraphe (le corpus s'arrête au
  paragraphe) ; au niveau « paragraphe » des métriques, un point compte pour son
  paragraphe.
- L'article entier (`AIA:art4a`) seulement si tout l'article est nécessaire.
- Jamais un considérant seul pour une obligation : une question `factual` ou
  `classification` cite au moins un article ou une annexe **(contrôlé)**.
- Chaque unité existe dans `data/processed/units.jsonl` **(contrôlé)**.

## Key points (`key_points`)

- 3 à 5 affirmations courtes, vérifiables séparément **(contrôlé)**.
- Chacune s'appuie sur une unité attendue, citée entre parenthèses :
  « Le tri de CV est un usage à haut risque (AIA:annIII(4)). »

## Réponse de référence (`reference_answer`)

- 2 à 4 phrases, avec les citations des unités (`AIA:art6(2)`) **(présence contrôlée)**.
- Toute unité citée figure dans `units` **(contrôlé)**.

## Difficulté (`difficulty`)

| Valeur | Critère |
| --- | --- |
| `easy` | un seul paragraphe suffit |
| `medium` | 2 ou 3 unités |
| `hard` | raisonnement (exception, condition, chaîne de renvois) ou plusieurs actes |

## Types (`type`)

`factual`, `definition`, `multi_article` (au moins 2 articles), `classification`
(qualifier un système ou une pratique), `cross_act` (AI Act **et** RGPD),
`out_of_corpus`.

Une question `classification` porte **deux champs** **(contrôlé)**, obligatoires pour
ce type et refusés pour les autres :

- `regime_tested` : le régime sur lequel la question porte, **même si la réponse est
  négative** (un outil de notation d'entreprises, hors annexe III, a
  `regime_tested: high_risk_annex_iii`). Les quotas portent sur ce champ :

| `regime_tested` | Régime | Quota |
| --- | --- | ---: |
| `prohibited` | pratiques interdites (art. 5) | 5 |
| `high_risk_annex_iii` | haut risque, annexe III | 6 |
| `high_risk_annex_i` | haut risque, produits de l'annexe I (art. 6(1)) | 3 |
| `art6_3_exception` | dérogations de l'art. 6(3) | 4 |
| `transparency` | obligations de transparence (art. 50) | 4 |
| `gpai` | modèles d'IA à usage général | 2 |
| `minimal` | risque minimal, sans obligation propre ni cas limite | 1 |

- `expected_risk` : **la bonne réponse**, une liste parmi `prohibited`, `high_risk`,
  `transparency`, `gpai`, `minimal`, `not_ai_system`. Plusieurs valeurs quand les régimes
  se cumulent (ex. `[high_risk, transparency]`) ; `minimal` et `not_ai_system` s'emploient
  seules ; pas de doublon. Sans quota : `--status` en donne seulement la répartition.
- **Question à variante** (ex. « et si on ajoutait un module de détection du stress ? ») :
  `expected_risk` porte sur le **cas de base** ; la variante et sa conséquence vont dans
  les `key_points`.

```yaml
regime_tested: high_risk_annex_iii   # la question teste l'annexe III, point 5 b)
expected_risk: [minimal]             # réponse : pas à haut risque
```

Une question **hors corpus** (`out_of_corpus`) a `units: []` et attend un **refus
motivé** : la réponse de référence explique pourquoi le corpus ne permet pas de répondre.

## Source et statut

- `source` : d'où vient le cas (« Lignes directrices art. 5, p. 31 ») ; vide si inventé.
  La relecture affiche un **avertissement** quand la source est un cas extrait
  automatiquement (`clé#sN`, blocs « Practical examples » de l'annexe III : vérifier le
  passage dans le PDF) ou un **projet** de lignes directrices (art. 6, `status: draft`
  dans `config/guidelines.yaml`) : la réponse doit alors reposer sur le règlement.
- `status` : `draft` à l'écriture ; `validated` ou `rejected` après relecture
  (`python -m aiact.evaluation.review <fichier>`), avec `notes` et `reviewed_at`.
- Seules les questions `validated` entrent dans le jeu de test et dans la séparation
  dev 80 / test 40.
