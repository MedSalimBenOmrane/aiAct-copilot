# Phase 1 : découpage × embeddings × recherche (rapport, split dev)

Date : 2026-12-24. Protocole verrouillé : `config/phase1_indexation.lock.json`
(protocol_hash `5a6eed49cde1`, données dev `147c8c705e40`).
Code : commit `8d77d90`. Résultats détaillés dans MLflow
(expérience `phase1_indexation`) et `eval/runs/phase1_indexation/`.

Jeu de test : gold-v1, split **dev** seulement (80 questions, dont 67 du corpus qui
comptent pour la recherche ; les 13 hors corpus n'ont pas d'unité attendue). Questions
générées et contre-vérifiées par IA de la même famille (Claude), sans validation humaine
complète. Le split test n'a pas été utilisé.

## Mesures préalables des modèles (fp16, RTX 2000 Ada, passages de 384 tokens)

Pic de VRAM = `torch.cuda.max_memory_reserved` (poids compris, contexte CUDA non compté,
environ 0,3 à 0,5 Go de plus), passages les plus longs, lot `hardware.batch_size` = 8.
Aucun modèle refusé (limite 4 Go). Passages tronqués (tokenizer du modèle) :

| modèle | longueur max | lot | VRAM (Go) | paragraphe | paragraphe + en-tête | article | fenêtre 384 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bge-m3 | 8192 | 8 | 2.63 | 0/1712 | 0/1753 | 0/585 | 0/677 |
| e5-large-instruct | 512 | 8 | 1.18 | 0/1712 | 0/1753 | 140/585 | 0/677 |
| qwen3-0.6b | 32768 | 8 | 3.60 | 0/1712 | 0/1753 | 0/585 | 0/677 |

- **e5-large-instruct tronque 140 articles entiers sur 585** (512 tokens maximum) : vraie
  limite du modèle, qui pèse sur les configurations « article » d'e5.
- Qwen3-0.6B est à 3,60 Go au pic (contre 3,21 Go lors de la première mesure, autres
  passages les plus longs) : avec le contexte CUDA, il est proche de la limite de la
  GTX 1050 Ti ; à mesurer sur la machine finale avant tout choix.
- Durée mesurée de la phase : environ 14 minutes sur cette machine (estimation 824 s).

## Corrections faites avant le verrouillage, et leur effet sur le contrôle du budget

Contrôle du budget : fenêtre fixe + BM25, dev, 67 questions, rappel moyen.

| | rappel article 2000 / 4000 / 6000 | rappel paragraphe 2000 / 4000 / 6000 |
|---|---|---|
| avant (fenêtre 512/64, BM25 de référence) | 0,080 / 0,152 / 0,219 | 0,061 / 0,079 / 0,129 |
| après (fenêtre 384/48, BM25 français) | 0,152 / 0,296 / 0,393 | 0,081 / 0,146 / 0,206 |

Raisons du changement :

1. **BM25** : l'adaptateur de référence découpait en mots sans analyse (ni mots vides, ni
   racinisation, élisions comprises dans les mots) ; il passe à l'analyse française
   standard (minuscules, élisions, mots vides et racinisation Snowball). De plus,
   `rank_bm25` remplace l'idf négative des mots présents dans plus de la moitié des
   passages par un plancher epsilon × idf moyenne, si bien qu'un mot très fréquent peut
   peser plus qu'un mot présent dans la moitié des passages ; on applique la pondération
   de Lucene (idf toujours positive et décroissante, k1 = 1,2, b = 0,75). Réglage unique,
   choisi sans essai sur dev.
2. **Taille des passages** : 384 tokens (chevauchement 48), la plus grande taille parmi
   448 / 384 / 320 qui laisse au plus 1 % de passages tronqués pour e5 (448 : 4,8 % des
   fenêtres tronquées ; 384 : 0 %). Choix fait sur les troncatures, pas sur les scores.
   Une fenêtre fixe plus courte tient aussi plus de passages dans le même budget.

Contrôles du nouveau BM25 : le texte exact de chacun des 677 passages le retrouve au rang 1 ;
rappel article à 4000 tokens 0,297 (FR, 55 questions) et 0,292 (EN, 12). Sur 5 échecs
examinés (g001, g003, g004, g005, g007), la cause est la recherche, pas la métrique : les
passages pertinents portent bien leurs unités (aucune unité sans son texte dans un passage
de fenêtre fixe) mais sont classés loin (rangs 12 à 111) ; ces questions sont des mises
en situation qui partagent peu de mots avec le texte de loi (g003, en anglais : 1 terme
commun sur 34). Aucun budget n'est saturé (< 0,95) : le budget de 4000 tokens est conservé.

## Les 28 configurations (dev, 67 questions du corpus), triées par composite

| # | configuration | composite [IC 95 %] | rappel art. @4000 | rappel par. @4000 | nDCG@10 | rappel art. @20 | Δ vs meilleur [IC 95 %] | p Holm | ex aequo | VRAM (Go) | latence (ms) |
|---:|---|---|---:|---:|---:|---:|---|---:|:-:|---:|---:|
| 1 | paragraph_header__qwen3-0.6b__dense | 0.550 [0.468 ; 0.630] | 0.654 | 0.514 | 0.378 | 0.662 | — | — | oui | 3.60 | 3.5 |
| 2 | paragraph_header__e5-large-instruct__dense | 0.531 [0.447 ; 0.617] | 0.609 | 0.518 | 0.389 | 0.632 | -0.019 [-0.096 ; +0.060] | 1.000 | oui | 1.18 | 3.5 |
| 3 | paragraph_header__qwen3-0.6b__hybrid | 0.520 [0.445 ; 0.593] | 0.642 | 0.499 | 0.299 | 0.659 | -0.030 [-0.100 ; +0.037] | 1.000 | oui | 3.60 | 55.6 |
| 4 | paragraph__bge-m3__dense | 0.499 [0.419 ; 0.578] | 0.596 | 0.481 | 0.324 | 0.601 | -0.051 [-0.123 ; +0.022] | 0.206 | oui | 2.63 | 61.2 |
| 5 | paragraph_header__bge-m3__dense | 0.494 [0.411 ; 0.577] | 0.595 | 0.487 | 0.300 | 0.632 | -0.056 [-0.137 ; +0.023] | 0.271 | oui | 2.63 | 3.2 |
| 6 | fixed__e5-large-instruct__dense | 0.485 [0.401 ; 0.570] | 0.547 | 0.474 | 0.374 | 0.716 | -0.065 [-0.160 ; +0.026] | 1.000 | oui | 1.18 | 2.4 |
| 7 | paragraph__qwen3-0.6b__dense | 0.482 [0.396 ; 0.567] | 0.575 | 0.478 | 0.302 | 0.604 | -0.068 [-0.123 ; -0.012] | 0.056 | oui | 3.60 | 260.5 |
| 8 | paragraph__qwen3-0.6b__hybrid | 0.476 [0.395 ; 0.557] | 0.592 | 0.450 | 0.270 | 0.606 | -0.074 [-0.150 ; +0.001] | 0.114 | oui | 3.60 | 36.5 |
| 9 | paragraph_header__bge-m3__hybrid | 0.452 [0.370 ; 0.533] | 0.562 | 0.421 | 0.263 | 0.570 | -0.098 [-0.181 ; -0.018] | 0.114 | oui | 2.63 | 25.6 |
| 10 | fixed__e5-large-instruct__hybrid | 0.436 [0.350 ; 0.522] | 0.529 | 0.380 | 0.305 | 0.704 | -0.114 [-0.210 ; -0.024] | 0.271 | oui | 1.18 | 9.5 |
| 11 | paragraph_header__e5-large-instruct__hybrid | 0.434 [0.355 ; 0.514] | 0.542 | 0.381 | 0.271 | 0.622 | -0.116 [-0.203 ; -0.032] | 0.114 | oui | 1.18 | 56.5 |
| 12 | paragraph__bge-m3__hybrid | 0.424 [0.344 ; 0.506] | 0.537 | 0.380 | 0.242 | 0.573 | -0.126 [-0.211 ; -0.040] | 0.015 |  | 2.63 | 8.6 |
| 13 | fixed__qwen3-0.6b__dense | 0.376 [0.289 ; 0.465] | 0.440 | 0.375 | 0.250 | 0.570 | -0.174 [-0.240 ; -0.112] | 0.000 |  | 3.60 | 2.4 |
| 14 | fixed__bge-m3__dense | 0.375 [0.294 ; 0.457] | 0.443 | 0.337 | 0.279 | 0.591 | -0.175 [-0.265 ; -0.087] | 0.006 |  | 2.63 | 2.0 |
| 15 | paragraph__e5-large-instruct__dense | 0.369 [0.287 ; 0.454] | 0.450 | 0.326 | 0.250 | 0.485 | -0.181 [-0.270 ; -0.096] | 0.007 |  | 1.18 | 67.8 |
| 16 | fixed__qwen3-0.6b__hybrid | 0.358 [0.276 ; 0.444] | 0.445 | 0.306 | 0.236 | 0.612 | -0.192 [-0.280 ; -0.109] | 0.002 |  | 3.60 | 29.5 |
| 17 | article__e5-large-instruct__dense | 0.338 [0.251 ; 0.430] | 0.338 | 0.345 | 0.329 | 0.597 | -0.212 [-0.297 ; -0.128] | 0.001 |  | 1.18 | 2.1 |
| 18 | article__e5-large-instruct__hybrid | 0.318 [0.234 ; 0.410] | 0.321 | 0.323 | 0.308 | 0.701 | -0.232 [-0.324 ; -0.143] | 0.001 |  | 1.18 | 13.4 |
| 19 | paragraph__e5-large-instruct__hybrid | 0.314 [0.240 ; 0.393] | 0.412 | 0.239 | 0.194 | 0.461 | -0.236 [-0.333 ; -0.145] | 0.000 |  | 1.18 | 41.4 |
| 20 | article__bge-m3__hybrid | 0.314 [0.229 ; 0.403] | 0.325 | 0.324 | 0.283 | 0.601 | -0.236 [-0.333 ; -0.140] | 0.000 |  | 2.63 | 44.0 |
| 21 | fixed__bge-m3__hybrid | 0.313 [0.227 ; 0.398] | 0.382 | 0.301 | 0.189 | 0.552 | -0.237 [-0.336 ; -0.140] | 0.000 |  | 2.63 | 20.0 |
| 22 | article__bge-m3__dense | 0.307 [0.224 ; 0.391] | 0.326 | 0.330 | 0.247 | 0.527 | -0.243 [-0.318 ; -0.170] | 0.000 |  | 2.63 | 2.1 |
| 23 | article__qwen3-0.6b__hybrid | 0.306 [0.229 ; 0.387] | 0.321 | 0.316 | 0.267 | 0.632 | -0.244 [-0.334 ; -0.156] | 0.000 |  | 3.60 | 36.0 |
| 24 | paragraph_header__bm25 | 0.271 [0.191 ; 0.357] | 0.353 | 0.198 | 0.181 | 0.403 | -0.279 [-0.382 ; -0.178] | 0.000 |  | 0.00 | 3.8 |
| 25 | paragraph__bm25 | 0.265 [0.185 ; 0.350] | 0.335 | 0.206 | 0.183 | 0.346 | -0.285 [-0.387 ; -0.185] | 0.000 |  | 0.00 | 3.6 |
| 26 | article__qwen3-0.6b__dense | 0.262 [0.181 ; 0.348] | 0.279 | 0.279 | 0.212 | 0.512 | -0.288 [-0.367 ; -0.213] | 0.000 |  | 3.60 | 2.2 |
| 27 | fixed__bm25 | 0.221 [0.150 ; 0.297] | 0.296 | 0.146 | 0.146 | 0.445 | -0.329 [-0.425 ; -0.234] | 0.000 |  | 0.00 | 3.4 |
| 28 | article__bm25 | 0.154 [0.088 ; 0.229] | 0.158 | 0.160 | 0.141 | 0.424 | -0.396 [-0.489 ; -0.304] | 0.000 |  | 0.00 | 2.5 |

Meilleur composite : **paragraph_header__qwen3-0.6b__dense**. Gagnant : **fixed__e5-large-instruct__dense**. Finalistes : fixed__e5-large-instruct__dense, paragraph_header__qwen3-0.6b__dense.

Raison : fixed__e5-large-instruct__dense retenu au lieu de paragraph_header__qwen3-0.6b__dense : écart non significatif (Δ = -0.0646, IC 95 % [-0.1599, +0.0257], p Holm = 1.000), départage : peak_vram_gb, dim, latency

Ex aequo avec le meilleur (11) : paragraph_header__qwen3-0.6b__dense, paragraph_header__e5-large-instruct__dense, paragraph_header__qwen3-0.6b__hybrid, paragraph__bge-m3__dense, paragraph_header__bge-m3__dense, fixed__e5-large-instruct__dense, paragraph__qwen3-0.6b__dense, paragraph__qwen3-0.6b__hybrid, paragraph_header__bge-m3__hybrid, fixed__e5-large-instruct__hybrid, paragraph_header__e5-large-instruct__hybrid.

## Rappel article à 4000 tokens par langue et par type de question

| groupe | n | fixed__e5-large-instruct__dense | paragraph_header__qwen3-0.6b__dense | fixed__bm25 | paragraph__bm25 |
|---|---:|---:|---:|---:|---:|
| langue en | 12 | 0.569 | 0.694 | 0.292 | 0.278 |
| langue fr | 55 | 0.542 | 0.645 | 0.297 | 0.347 |
| type classification | 17 | 0.676 | 0.686 | 0.216 | 0.314 |
| type cross_act | 13 | 0.385 | 0.372 | 0.282 | 0.237 |
| type definition | 7 | 0.357 | 0.857 | 0.571 | 0.786 |
| type factual | 16 | 0.719 | 0.781 | 0.406 | 0.344 |
| type multi_article | 14 | 0.440 | 0.631 | 0.143 | 0.214 |

## Effet de l'en-tête (paragraph_header − paragraph)

Analyse exploratoire, hors règle de décision : Holm sur ces 7 comparaisons.

| comparaison | Δ composite (B − A) [IC 95 %] | p Wilcoxon | p Holm |
|---|---|---:|---:|
| bm25 | +0.007 [-0.028 ; +0.041] | 0.616 | 0.886 |
| bge-m3 dense | -0.005 [-0.050 ; +0.039] | 0.295 | 0.886 |
| bge-m3 hybrid | +0.028 [-0.028 ; +0.086] | 0.337 | 0.886 |
| e5-large-instruct dense | +0.162 [+0.088 ; +0.242] | 0.000 | 0.001 |
| e5-large-instruct hybrid | +0.120 [+0.049 ; +0.194] | 0.001 | 0.007 |
| qwen3-0.6b dense | +0.068 [+0.012 ; +0.123] | 0.006 | 0.028 |
| qwen3-0.6b hybrid | +0.044 [+0.003 ; +0.089] | 0.106 | 0.424 |

Δ moyen : +0.061 ; positif dans 6/7 cas.

## Apport de l'hybride face au dense (hybrid − dense)

Analyse exploratoire, hors règle de décision : Holm sur ces 12 comparaisons.

| comparaison | Δ composite (B − A) [IC 95 %] | p Wilcoxon | p Holm |
|---|---|---:|---:|
| paragraph bge-m3 | -0.075 [-0.139 ; -0.015] | 0.014 | 0.154 |
| paragraph_header bge-m3 | -0.042 [-0.110 ; +0.022] | 0.386 | 1.000 |
| article bge-m3 | +0.007 [-0.061 ; +0.074] | 0.234 | 1.000 |
| fixed bge-m3 | -0.062 [-0.153 ; +0.026] | 0.052 | 0.469 |
| paragraph e5-large-instruct | -0.055 [-0.135 ; +0.023] | 0.095 | 0.759 |
| paragraph_header e5-large-instruct | -0.097 [-0.172 ; -0.027] | 0.002 | 0.020 |
| article e5-large-instruct | -0.019 [-0.111 ; +0.070] | 0.363 | 1.000 |
| fixed e5-large-instruct | -0.050 [-0.141 ; +0.038] | 0.180 | 1.000 |
| paragraph qwen3-0.6b | -0.006 [-0.079 ; +0.063] | 0.655 | 1.000 |
| paragraph_header qwen3-0.6b | -0.030 [-0.100 ; +0.037] | 0.404 | 1.000 |
| article qwen3-0.6b | +0.044 [-0.038 ; +0.122] | 0.024 | 0.239 |
| fixed qwen3-0.6b | -0.018 [-0.106 ; +0.067] | 0.602 | 1.000 |

Δ moyen : -0.034 ; positif dans 2/12 cas.



## Remarques (aucun réglage modifié après le lancement)

- **Le départage final tient à la latence, qui n'est pas fiable à ce niveau.** Les
  11 ex aequo ne diffèrent pas en dimension (1024 pour les trois modèles) ; la VRAM
  écarte bge-m3 et Qwen3 au profit des quatre configurations e5 (1,18 Go) ; la latence
  départage ensuite fixed__e5 dense (2,4 ms) et paragraph_header__e5 dense (3,5 ms) :
  environ 1 ms d'écart, du même ordre que le bruit de mesure (latences moyennes très
  dispersées, jusqu'à 260 ms pour paragraph__qwen3 dense). C'est la règle verrouillée,
  appliquée telle quelle ; la phase 2 départagera de toute façon les deux finalistes.
- Le meilleur composite (paragraph_header__qwen3 dense, 0,550) n'est pas
  significativement meilleur que le gagnant (Δ = -0,065, IC 95 % [-0,160 ; +0,026]).
- Avec 67 questions, les intervalles sont larges (environ ± 0,08 sur le composite) :
  11 configurations sur 28 restent statistiquement à égalité avec la meilleure.
- Définitions (7 questions) : 0,357 pour le gagnant contre 0,857 pour
  paragraph_header__qwen3 dense ; effectif trop faible pour conclure.
- L'hybride RRF n'apporte rien face au dense ici (Δ moyen -0,034, 2 cas positifs sur 12,
  une seule différence significative après Holm, en défaveur de l'hybride) : le BM25
  reste nettement en dessous du dense et tire la fusion vers le bas.
- L'en-tête aide les modèles denses à instruction (e5 +0,162 et Qwen3 +0,068,
  significatifs après Holm), pas bge-m3 ni BM25.
