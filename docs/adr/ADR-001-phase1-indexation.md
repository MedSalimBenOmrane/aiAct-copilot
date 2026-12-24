# ADR-001 : découpage, embeddings et méthode de recherche (phase 1)

- Statut : **brouillon**, à valider par l'utilisateur
- Date : 2026-12-24
- Ticket : T-12
- Rapport : `ai-system/eval/reports/phase1_report.md`
- Protocole verrouillé : `ai-system/config/phase1_indexation.lock.json`

## Contexte

La phase 1 compare, par la recherche seule (ni reranker, ni sélecteur, ni LLM), 28
configurations fournies par l'utilisateur :
- 4 découpages : paragraphe, paragraphe + en-tête, article entier, fenêtre fixe ;
- 3 modèles d'embedding locaux : bge-m3, multilingual-e5-large-instruct, Qwen3-Embedding-0.6B ;
- 3 méthodes : BM25, dense, hybride RRF.

L'évaluation porte sur le split dev de gold-v1 (67 questions du corpus). Les questions ont
été générées et contre-vérifiées par IA de la même famille, sans validation humaine complète.

Contraintes :
- la machine finale est une GTX 1050 Ti avec 4 Go de VRAM ;
- un seul facteur change à la fois ;
- les poids, garde-fous et règles sont écrits avant les essais.

## Décision proposée

Deux trios passent en phase 2, comme le prévoit le protocole (`max_finalists: 2`). C'est la
phase 2 qui les départagera :

1. **fixed + e5-large-instruct + dense**, gagnant par départage. Passages en fenêtre fixe de
   384 tokens, chevauchement 48. Pic de VRAM : 1,18 Go. Composite : 0,485 [0,401 ; 0,570].
2. **paragraph_header + Qwen3-Embedding-0.6B + dense**, meilleur composite. Pic de VRAM :
   3,60 Go. Composite : 0,550 [0,468 ; 0,630].

L'écart entre les deux n'est pas significatif : Δ = −0,065, IC 95 % [−0,160 ; +0,026],
p Holm = 1,000.

En commun aux deux trios :
- budget de 4000 tokens ;
- recherche dense exacte, à indexer ensuite dans pgvector ;
- vecteurs normalisés de dimension 1024.

## Justification

- **Règle verrouillée** :
  - meilleur composite parmi les candidats éligibles, défini comme 0,50 × rappel article
    + 0,25 × rappel paragraphe (tous deux à 4000 tokens) + 0,25 × nDCG@10 ;
  - Wilcoxon apparié et correction de Holm ;
  - parmi les ex aequo, départage par pic de VRAM, puis dimension, puis latence (décision
    du 17/12). Onze configurations sont à égalité statistique avec la meilleure.
- **Aucun modèle refusé** : les trois tiennent sous 4 Go avec un lot de 8. Qwen3 est le
  plus proche de la limite.
- **Méthode** : le dense domine. L'hybride RRF n'apporte rien en moyenne (Δ = −0,034), et
  BM25 reste loin derrière, même avec l'analyse française.
- **En-tête** : il aide les modèles à instruction (e5 +0,162, Qwen3 +0,068, tous deux
  significatifs).

## Points ouverts, à trancher par l'utilisateur

- **Latence et départage** : le départage final tient à environ 1 ms de latence, ce qui est
  de l'ordre du bruit. La règle a été appliquée telle quelle. La phase 2 portera sur les
  deux finalistes.
- **Limite d'e5** : e5 tronque les articles entiers (140 sur 585) à cause de sa limite de
  512 tokens. C'est sans effet sur le finaliste e5, qui utilise des fenêtres de 384 tokens.
- **Qwen3 sur la machine finale** : son pic de 3,60 Go, plus le contexte CUDA, est proche
  de 4 Go. Il faut le mesurer sur la GTX 1050 Ti avant un choix définitif.
- **Taille du jeu** : avec 67 questions, les intervalles sont larges, et la catégorie
  définitions ne compte que 7 questions.

## Conséquences

- **Index** : le trio retenu à l'issue de la phase 2 sera indexé dans pgvector. Les
  vecteurs déjà calculés sont réutilisables tels quels (cache `.npy` float32, portable).
- **Phase 2** : rerankers sur les deux finalistes, « sans reranker » compris.
- **Code** : les changements adoptés pendant la phase restent en place dans le code :
  - BM25 avec l'analyse française et la pondération de Lucene ;
  - taille de passage de 384 tokens ;
  - départage configurable.
