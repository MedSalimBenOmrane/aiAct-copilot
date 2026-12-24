# Phase 2 : rerankers sur les trios figés (rapport, split dev)

Date : 2026-12-24. Protocole verrouillé : `config/phase2_reranking.lock.json`
(protocol_hash `9e87403091a3`, données dev `147c8c705e40`, les mêmes qu'en
phase 1). Code : commit `d68f3a8`. Détails dans MLflow (expériences
`phase2_ceiling`, `phase2_probe`, `phase2_reranking`) et `eval/runs/phase2_reranking/`.

Jeu de test : gold-v1, split **dev** seulement (80 questions, dont 67 du corpus). Le split
test n'a pas été utilisé. Mêmes composite, budget de 4000 tokens, garde-fou et règle
statistique qu'en phase 1 ; départage : VRAM au pic, puis latence (écart < 20 % = égalité,
tranchée par le composite).

## Fenêtre du reranker (correction faite avant le verrouillage)

Le protocole initial donnait au reranker les 50 premiers passages. Avant tout lancement,
l'utilisateur l'a remplacé par une quantité de texte égale pour les 3 finalistes :
**19 000 tokens** (passages entiers, au plus 200), soit la taille médiane des 50 premiers
passages de fixed · e5 · dense sur les 80 questions de dev, arrondie au millier.
Raison : à nombre de passages égal, les passages longs couvrent plus d'articles ; c'est la
logique du budget de tokens égal de la phase 1. Aucun score de reranker n'avait été vu.
Une première sonde, lancée sur les paires du top 50, a été interrompue et refaite sur les
paires de la fenêtre.

Plafond de rappel article (sans reranker, dev, 67 questions) :

| finaliste | @20 | @50 | @100 | fenêtre de 19 000 tokens | passages dans la fenêtre (médiane) |
|---|---:|---:|---:|---:|---:|
| fixed · e5 · dense | 0,716 | 0,845 | 0,909 | 0,845 | 49 |
| paragraph_header · qwen3 · dense | 0,662 | 0,789 | 0,847 | 0,847 | 95 |
| paragraph_header · e5 · dense | 0,632 | 0,736 | 0,796 | 0,776 | 70 |

## Modèles, troncatures, VRAM et contrôles

Pic de VRAM = `torch.cuda.max_memory_reserved` (poids compris, contexte CUDA non compté),
fp16, RTX 2000 Ada. Lots : le plus grand parmi 8, 4, 2, 1 qui laisse le pic sous 3,5 Go,
mesuré sur les 50 paires les plus longues. Paires = (question, passage) de la fenêtre des
3 finalistes sur dev. Contrôle : sur 5 paires évidentes, le bon passage obtient un meilleur
score qu'un passage sans rapport.

| reranker | révision | licence | longueur max | paires tronquées | seul : Go (lot) | avec e5 : Go (lot) | avec Qwen3-Embedding : Go (lot) | contrôles |
|---|---|---|---:|---:|---:|---:|---:|---:|
| mmarco-minilm | `1427fd652930` | apache-2.0 | 512 | 85/17733 | 0.28 (lot 8) | 1.33 (lot 8) | 2.44 (lot 8) | 5/5 |
| bge-reranker-v2-m3 | `953dc6f6f85a` | apache-2.0 | 8192 | 0/17733 | 2.53 (lot 8) | 3.48 (lot 2) | 3.40 (lot 8) | 5/5 |
| qwen3-reranker-0.6b | `e61197ed4502` | apache-2.0 | 40960 | 0/17733 | 3.41 (lot 4) | 3.41 (séquentiel, lot 4) | 3.38 (lot 4) | 5/5 |

- Embedding seul à la requête (« aucun ») : e5 1.09 Go,
  Qwen3-Embedding 1.15 Go.
- **Qwen3-Reranker + e5 ne tiennent à deux à aucun lot** sous 3,5 Go : sur la machine finale,
  ils se chargent l'un après l'autre ; leur empreinte est le maximum des deux (3,41 Go).
  Sur la machine de développement (8 Go), le run les a gardés chargés ensemble.
- Les lots mesurés dépendent du couple (bge : lot 2 avec e5, lot 8 avec Qwen3-Embedding) ;
  le run a utilisé ces lots (`hardware.rerank_batch_size`). Près du seuil de 3,5 Go, la
  mesure du pic réservé est sensible à l'allocateur : ces écarts sont à prendre avec prudence.
- mmarco (512 tokens) tronque 85 paires sur 17 733 (0,5 %) ; bge et Qwen n'en tronquent aucune.
- Qwen3-Reranker : intégration CrossEncoder publiée dans le dépôt Qwen à la révision figée,
  instruction de recherche de la phase 1. Contrôlée contre le code de référence du dépôt
  (transformers, probabilité « yes ») : écart maximal de probabilité
  0.0009 sur 10 paires.

## Les 12 configurations (dev, 67 questions du corpus), triées par composite

| # | configuration | composite [IC 95 %] | rappel art. @4000 | rappel par. @4000 | nDCG@10 | rappel art. @20 | Δ vs meilleur [IC 95 %] | p Holm | ex aequo | VRAM (Go) | latence moy. (ms) | passages reçus (méd.) |
|---:|---|---|---:|---:|---:|---:|---|---:|:-:|---:|---:|---:|
| 1 | paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b | 0.674 [0.605 ; 0.740] | 0.782 | 0.669 | 0.461 | 0.795 | — | — | oui | 3.38 | 10974 | 97 |
| 2 | paragraph_header__e5-large-instruct__qwen3-reranker-0.6b | 0.624 [0.543 ; 0.703] | 0.709 | 0.615 | 0.464 | 0.721 | -0.050 [-0.110 ; +0.006] | 0.707 | oui | 3.41 | 10525 | 71 |
| 3 | paragraph_header__qwen3-0.6b__bge-reranker-v2-m3 | 0.584 [0.507 ; 0.663] | 0.674 | 0.574 | 0.414 | 0.703 | -0.090 [-0.139 ; -0.043] | 0.003 |  | 3.40 | 3361 | 97 |
| 4 | paragraph_header__qwen3-0.6b__none | 0.550 [0.468 ; 0.630] | 0.654 | 0.514 | 0.378 | 0.662 | -0.124 [-0.192 ; -0.060] | 0.008 |  | 1.15 | 4 | 97 |
| 5 | fixed__e5-large-instruct__qwen3-reranker-0.6b | 0.541 [0.456 ; 0.623] | 0.636 | 0.525 | 0.369 | 0.767 | -0.133 [-0.197 ; -0.074] | 0.001 |  | 3.41 | 9738 | 49 |
| 6 | paragraph_header__e5-large-instruct__none | 0.531 [0.447 ; 0.617] | 0.609 | 0.518 | 0.389 | 0.632 | -0.142 [-0.219 ; -0.070] | 0.012 |  | 1.09 | 3 | 71 |
| 7 | fixed__e5-large-instruct__bge-reranker-v2-m3 | 0.528 [0.447 ; 0.609] | 0.617 | 0.532 | 0.346 | 0.728 | -0.146 [-0.209 ; -0.084] | 0.000 |  | 3.48 | 2677 | 49 |
| 8 | paragraph_header__e5-large-instruct__bge-reranker-v2-m3 | 0.505 [0.417 ; 0.592] | 0.576 | 0.492 | 0.376 | 0.633 | -0.169 [-0.237 ; -0.104] | 0.000 |  | 3.48 | 3759 | 71 |
| 9 | fixed__e5-large-instruct__none | 0.485 [0.401 ; 0.570] | 0.547 | 0.474 | 0.374 | 0.716 | -0.188 [-0.275 ; -0.108] | 0.002 |  | 1.09 | 2 | 49 |
| 10 | paragraph_header__qwen3-0.6b__mmarco-minilm | 0.405 [0.321 ; 0.493] | 0.498 | 0.374 | 0.252 | 0.573 | -0.269 [-0.343 ; -0.198] | 0.000 |  | 2.44 | 831 | 97 |
| 11 | fixed__e5-large-instruct__mmarco-minilm | 0.401 [0.319 ; 0.485] | 0.483 | 0.395 | 0.245 | 0.699 | -0.273 [-0.354 ; -0.193] | 0.000 |  | 1.33 | 310 | 49 |
| 12 | paragraph_header__e5-large-instruct__mmarco-minilm | 0.379 [0.301 ; 0.458] | 0.484 | 0.301 | 0.248 | 0.570 | -0.295 [-0.373 ; -0.221] | 0.000 |  | 1.33 | 593 | 71 |

Meilleur composite : **paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b**. Gagnant : **paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b**.

Raison : paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b : meilleur score composite parmi les candidats éligibles

Ex aequo avec le meilleur (2) : paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b, paragraph_header__e5-large-instruct__qwen3-reranker-0.6b.

## Gain de chaque reranker face à « aucun », par finaliste

Analyse exploratoire, hors règle de décision : Holm sur ces 9 comparaisons.

| finaliste | reranker | Δ composite [IC 95 %] | Δ rappel art. @4000 | Δ nDCG@10 | p Wilcoxon | p Holm |
|---|---|---|---:|---:|---:|---:|
| fixed__e5-large-instruct | mmarco-minilm | -0.084 [-0.182 ; +0.016] | -0.065 | -0.129 | 0.034 | 0.170 |
| fixed__e5-large-instruct | bge-reranker-v2-m3 | +0.042 [-0.039 ; +0.126] | +0.070 | -0.028 | 0.480 | 1.000 |
| fixed__e5-large-instruct | qwen3-reranker-0.6b | +0.056 [-0.025 ; +0.141] | +0.088 | -0.004 | 0.876 | 1.000 |
| paragraph_header__qwen3-0.6b | mmarco-minilm | -0.145 [-0.225 ; -0.068] | -0.157 | -0.126 | 0.000 | 0.001 |
| paragraph_header__qwen3-0.6b | bge-reranker-v2-m3 | +0.034 [-0.025 ; +0.097] | +0.020 | +0.037 | 0.597 | 1.000 |
| paragraph_header__qwen3-0.6b | qwen3-reranker-0.6b | +0.124 [+0.060 ; +0.192] | +0.128 | +0.084 | 0.003 | 0.019 |
| paragraph_header__e5-large-instruct | mmarco-minilm | -0.152 [-0.228 ; -0.080] | -0.126 | -0.141 | 0.000 | 0.001 |
| paragraph_header__e5-large-instruct | bge-reranker-v2-m3 | -0.027 [-0.093 ; +0.038] | -0.034 | -0.013 | 0.597 | 1.000 |
| paragraph_header__e5-large-instruct | qwen3-reranker-0.6b | +0.093 [+0.042 ; +0.146] | +0.100 | +0.075 | 0.004 | 0.026 |

## Latence par question (80 questions de dev)

Recherche (vecteur de requête en cache) + reranking de la fenêtre ; RTX 2000 Ada, fp16.

| configuration | totale médiane (ms) | totale p95 (ms) | reranking médiane (ms) | reranking p95 (ms) |
|---|---:|---:|---:|---:|
| paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b | 10937 | 11844 | 10934 | 11841 |
| paragraph_header__e5-large-instruct__qwen3-reranker-0.6b | 10500 | 11362 | 10497 | 11359 |
| paragraph_header__qwen3-0.6b__bge-reranker-v2-m3 | 3385 | 3720 | 3381 | 3716 |
| paragraph_header__qwen3-0.6b__none | 3 | 5 | 0 | 0 |
| fixed__e5-large-instruct__qwen3-reranker-0.6b | 9764 | 10393 | 9762 | 10391 |
| paragraph_header__e5-large-instruct__none | 3 | 4 | 0 | 0 |
| fixed__e5-large-instruct__bge-reranker-v2-m3 | 2662 | 2855 | 2660 | 2853 |
| paragraph_header__e5-large-instruct__bge-reranker-v2-m3 | 3662 | 5078 | 3658 | 5075 |
| fixed__e5-large-instruct__none | 2 | 2 | 0 | 0 |
| paragraph_header__qwen3-0.6b__mmarco-minilm | 692 | 1961 | 688 | 1957 |
| fixed__e5-large-instruct__mmarco-minilm | 291 | 391 | 289 | 390 |
| paragraph_header__e5-large-instruct__mmarco-minilm | 468 | 1359 | 465 | 1356 |

## Rappel article à 4000 tokens par type de question (et par langue)

| groupe | n | paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b | fixed__e5-large-instruct__none | paragraph_header__qwen3-0.6b__none | paragraph_header__e5-large-instruct__none |
|---|---:|---:|---:|---:|---:|
| langue en | 12 | 0.799 | 0.569 | 0.694 | 0.694 |
| langue fr | 55 | 0.779 | 0.542 | 0.645 | 0.591 |
| type classification | 17 | 0.706 | 0.676 | 0.686 | 0.627 |
| type cross_act | 13 | 0.455 | 0.385 | 0.372 | 0.474 |
| type definition | 7 | 0.929 | 0.357 | 0.857 | 0.357 |
| type factual | 16 | 1.000 | 0.719 | 0.781 | 0.906 |
| type multi_article | 14 | 0.857 | 0.440 | 0.631 | 0.500 |


## Remarques (aucun réglage modifié après le lancement)

- **Gagnant : paragraph_header · Qwen3-Embedding · Qwen3-Reranker** (0,674 [0,605 ; 0,740]),
  qui est aussi le meilleur composite. Seul paragraph_header · e5 · Qwen3-Reranker reste à
  égalité statistique (Δ = −0,050, IC 95 % [−0,110 ; +0,006]) ; le départage par la VRAM
  (3,38 contre 3,41 Go, écart de l'ordre du bruit de mesure) et le composite désignent le même gagnant.
- **Seul Qwen3-Reranker apporte un gain significatif**, sur les deux finalistes
  paragraph_header (+0,124 avec Qwen3-Embedding, +0,093 avec e5, après Holm). Sur la fenêtre
  fixe, aucun reranker n'est significatif. bge-reranker-v2-m3 ne fait pas mieux que « aucun » ;
  mmarco dégrade nettement les résultats (−0,08 à −0,15).
- **Latence : point bloquant pour la suite.** Qwen3-Reranker prend environ 11 s par question
  (médiane, p95 11,8 s) pour reranker 97 passages sur la RTX 2000 Ada ; bge environ 3,4 s.
  La GTX 1050 Ti de la machine finale sera nettement plus lente. Ce coût n'entre pas dans le
  départage, qui ne compare la latence qu'entre ex aequo.
- **VRAM : marge faible.** 3,38 Go au pic sans le contexte CUDA (environ 0,3 à 0,5 Go de plus)
  pour le gagnant : proche des 4 Go de la GTX 1050 Ti, à mesurer sur la machine finale.
- Le gain de Qwen3-Reranker porte surtout sur les questions multi-articles, factuelles et de
  définition ; les questions inter-règlements (cross_act) restent faibles (0,455).
- Avec 67 questions, les intervalles restent larges ; 7 questions de définition seulement.
