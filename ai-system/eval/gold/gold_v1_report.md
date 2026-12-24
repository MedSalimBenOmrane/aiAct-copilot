# Bilan du jeu de test

Questions générées et contre-vérifiées par IA de la même famille (Claude : un sous-agent
neuf par question, à l'aveugle puis sur la fiche), sans validation humaine complète ;
`validated` est réservé aux décisions de l'utilisateur.

Fichiers : gold_v1.yaml
Questions : 120 (objectif 120) ; Modèles vides : 0

## Statuts

| statut | questions |
|---|---:|
| draft | 0 |
| cross_checked | 120 |
| disputed | 0 |
| validated | 0 |
| rejected | 0 |

Taux d'accord avant toute correction : 86/120 (72 %)
Taux brut, questions du corpus : 66/100 (66 %)
Taux brut, questions hors corpus : 20/20 (100 %)
Passage 2 (questions recontrôlées après correction) : 32/37 (86 %)
Passage 3 (questions recontrôlées après correction) : 8/8 (100 %)
Accord actuel (dernier passage de chaque question) : 120/120 (100 %)

| type | langue | quota | draft | cross_checked | disputed | validated | rejected | écart (acceptées − quota) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| factual | fr | 20 | 0 | 20 | 0 | 0 | 0 | 0 |
| factual | en | 5 | 0 | 5 | 0 | 0 | 0 | 0 |
| definition | fr | 8 | 0 | 8 | 0 | 0 | 0 | 0 |
| definition | en | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| multi_article | fr | 16 | 0 | 16 | 0 | 0 | 0 | 0 |
| multi_article | en | 4 | 0 | 4 | 0 | 0 | 0 | 0 |
| classification | fr | 20 | 0 | 20 | 0 | 0 | 0 | 0 |
| classification | en | 5 | 0 | 5 | 0 | 0 | 0 | 0 |
| cross_act | fr | 16 | 0 | 16 | 0 | 0 | 0 | 0 |
| cross_act | en | 4 | 0 | 4 | 0 | 0 | 0 | 0 |
| out_of_corpus | fr | 16 | 0 | 16 | 0 | 0 | 0 | 0 |
| out_of_corpus | en | 4 | 0 | 4 | 0 | 0 | 0 | 0 |
| **total** | | 120 | 0 | 120 | 0 | 0 | 0 | 0 |

## Classification par régime testé

| regime_tested | quota | draft | cross_checked | disputed | validated | rejected | écart (acceptées − quota) |
|---|---:|---:|---:|---:|---:|---:|---:|
| prohibited | 5 | 0 | 5 | 0 | 0 | 0 | 0 |
| high_risk_annex_iii | 6 | 0 | 6 | 0 | 0 | 0 | 0 |
| high_risk_annex_i | 3 | 0 | 3 | 0 | 0 | 0 | 0 |
| art6_3_exception | 4 | 0 | 4 | 0 | 0 | 0 | 0 |
| transparency | 4 | 0 | 4 | 0 | 0 | 0 | 0 |
| gpai | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| minimal | 1 | 0 | 1 | 0 | 0 | 0 | 0 |

## Réponse attendue (expected_risk)

Une question à régimes cumulés compte dans chacune de ses valeurs.

| expected_risk | draft | cross_checked | disputed | validated | rejected |
|---|---:|---:|---:|---:|---:|
| prohibited | 0 | 3 | 0 | 0 | 0 |
| high_risk | 0 | 6 | 0 | 0 | 0 |
| transparency | 0 | 3 | 0 | 0 | 0 |
| gpai | 0 | 1 | 0 | 0 | 0 |
| minimal | 0 | 10 | 0 | 0 | 0 |
| not_ai_system | 0 | 1 | 0 | 0 | 0 |
| not_gpai | 0 | 1 | 0 | 0 | 0 |

## Séparation dev / test

| type | langue | dev | test |
|---|---|---:|---:|
| classification | fr | 14 | 6 |
| classification | en | 3 | 2 |
| cross_act | fr | 11 | 5 |
| cross_act | en | 2 | 2 |
| definition | fr | 6 | 2 |
| definition | en | 1 | 1 |
| factual | fr | 13 | 7 |
| factual | en | 3 | 2 |
| multi_article | fr | 11 | 5 |
| multi_article | en | 3 | 1 |
| out_of_corpus | fr | 11 | 5 |
| out_of_corpus | en | 2 | 2 |
| **total** | | 80 | 40 |

| champ | valeur | dev | test |
|---|---|---:|---:|
| refusal_reason | nonexistent_provision | 4 | 1 |
| refusal_reason | not_in_corpus | 3 | 1 |
| refusal_reason | other_law | 6 | 5 |
| regime_tested | art6_3_exception | 3 | 1 |
| regime_tested | gpai | 1 | 1 |
| regime_tested | high_risk_annex_i | 2 | 1 |
| regime_tested | high_risk_annex_iii | 4 | 2 |
| regime_tested | minimal | 1 | 0 |
| regime_tested | prohibited | 3 | 2 |
| regime_tested | transparency | 3 | 1 |

Sous-groupes absents d'un côté (1) :

- classification/minimal (1 question(s)) absent de : test

## Erreurs d'annotation (0)

Aucune.

## Recopie au-dessus de 0.35 (0)

Aucune.

Questions EN non contrôlées (24) : relecture manuelle de la recopie.

## Plus de 5 unités attendues, R5 (0)

Aucune.
