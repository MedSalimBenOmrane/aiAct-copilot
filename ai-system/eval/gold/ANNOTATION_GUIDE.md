# Guide d'annotation du jeu de test gold-v1 (brouillon)

Ce guide fixe les règles d'écriture des questions du jeu de test. Les règles marquées
**(contrôlé)** sont vérifiées par `python -m aiact.evaluation.gold --status`.

## Une question

- **Situation réelle** : une entreprise, un produit, un cas concret (« Une PME vend un
  logiciel de tri de CV… »), pas une paraphrase de l'article.
- **Interdit : recopier les mots de l'article dans la question.** Au-delà de 35 % de
  mots pleins repris du texte des unités attendues, la question est réécrite
  **(contrôlé)**.
- Langue : environ 80 % en français, 20 % en anglais dans chaque type (`quotas.yaml`).

## Unités attendues (`units`)

- L'ensemble **minimal** de paragraphes qui suffit à répondre, au niveau du paragraphe
  (`AIA:art6(1)`, `RGPD:art33(1)`, `AIA:annIII(4)`).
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

Une question **hors corpus** (`out_of_corpus`) a `units: []` et attend un **refus
motivé** : la réponse de référence explique pourquoi le corpus ne permet pas de répondre.

## Source et statut

- `source` : d'où vient le cas (« Lignes directrices art. 5, p. 31 ») ; vide si inventé.
- `status` : `draft` à l'écriture ; `validated` ou `rejected` après relecture
  (`python -m aiact.evaluation.review <fichier>`), avec `notes` et `reviewed_at`.
- Seules les questions `validated` entrent dans le jeu de test et dans la séparation
  dev 80 / test 40.
