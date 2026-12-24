# ADR-002 : reranker (phase 2)

- Statut : **brouillon**, à valider par l'utilisateur
- Date : 2026-12-24
- Rapport : `ai-system/eval/reports/phase2_report.md`
- Protocole verrouillé : `ai-system/config/phase2_reranking.lock.json`
- Précédent : ADR-001 (trois trios finalistes)

## Contexte

La phase 2 compare 4 rerankers fournis par l'utilisateur sur les 3 trios figés par l'ADR-001,
soit 12 configurations :
- **rerankers** : aucun, mmarco-mMiniLMv2-L12, bge-reranker-v2-m3, Qwen3-Reranker-0.6B ;
- **trios** : fixed · e5, paragraph_header · Qwen3-Embedding, paragraph_header · e5 ; tous en
  recherche dense.

L'évaluation porte sur le split dev de gold-v1 (67 questions du corpus), avec le même
composite, le même budget de 4000 tokens et la même règle statistique qu'en phase 1.

Fenêtre du reranker :
- chaque trio donne au reranker 19 000 tokens de passages entiers, au plus 200 ;
- cette valeur a été fixée par l'utilisateur avant tout lancement, à la place de
  « 50 passages », pour donner la même quantité de texte à chaque trio.

Départage :
- VRAM au pic, puis latence ;
- un écart de latence inférieur à 20 % compte comme une égalité, tranchée alors par le
  composite.

## Décision proposée

**paragraph_header + Qwen3-Embedding-0.6B + dense + Qwen3-Reranker-0.6B.** Le reranker reçoit
une fenêtre de 19 000 tokens, puis le budget de 4000 tokens s'applique.

- **Composite** : 0,674 [0,605 ; 0,740], meilleur score des 12 configurations.
- **Égalité statistique** : un seul autre candidat, paragraph_header · e5 · Qwen3-Reranker
  (0,624 ; Δ = −0,050, IC 95 % [−0,110 ; +0,006]).
- **Départage** : la VRAM et le composite désignent le même gagnant.
- **Gain face à « aucun »** sur le même trio : +0,124 [+0,060 ; +0,192], p Holm = 0,019.
  Le rappel article à 4000 tokens passe de 0,654 à 0,782.
- **Ressources** : pic de VRAM de 3,38 Go sans le contexte CUDA. Qwen3-Reranker tourne avec
  un lot de 4.

## Justification

- **Règle verrouillée** : meilleur composite, puis Wilcoxon et Holm face au meilleur. Le
  gagnant est le meilleur composite ; aucun départage n'a été nécessaire pour le désigner.
- **Seul Qwen3-Reranker apporte un gain significatif**, sur les deux trios paragraph_header.
  bge-reranker-v2-m3 n'est pas meilleur que « aucun », et mmarco dégrade les résultats.
- **Les trois modèles** sont sous licence Apache-2.0, à révision figée. Les contrôles sont
  réussis :
  - le bon passage obtient le meilleur score sur 5 paires sur 5 ;
  - le format de Qwen est conforme au code de référence (écart de probabilité ≤ 0,001).

## Points ouverts, à trancher par l'utilisateur

- **Latence : point bloquant.** Le reranking prend environ 11 s par question (médiane, p95
  11,8 s) pour environ 97 passages sur la RTX 2000 Ada. La GTX 1050 Ti sera plus lente. Le
  protocole ne compare la latence qu'entre candidats ex aequo, ce qui ne règle pas ce coût.
  Pistes possibles, chacune nécessitant un nouvel essai et ton accord :
  - réduire la fenêtre ;
  - un moteur d'inférence plus rapide ;
  - accepter ce délai pour un usage non interactif.
- **VRAM** : 3,38 Go, plus le contexte CUDA, c'est proche de 4 Go. Qwen3-Reranker ne tient
  avec e5 qu'en chargement séquentiel. À mesurer sur la machine finale.
- **Seconde configuration** : paragraph_header · e5 · Qwen3-Reranker est à égalité
  statistique. Elle consomme un peu moins de mémoire pour l'embedding, mais exige le
  chargement séquentiel sur 4 Go.

## Limites

- 67 questions du corpus seulement : les intervalles sont larges. La catégorie définitions
  ne compte que 7 questions.
- Questions rédigées par IA, en majorité sous forme de mises en situation.
- La fenêtre de 19 000 tokens a été calculée sur le split dev, mais à partir de la seule
  recherche, sans aucun score de reranker.
- Les lots et les pics de VRAM sont mesurés près du seuil de 3,5 Go. Le pic réservé dépend
  de l'allocateur, et les petits écarts de VRAM ne sont pas significatifs.

## Conséquences

- **Index** : le trio paragraph_header · Qwen3-Embedding · dense est à indexer dans pgvector.
  Les vecteurs déjà calculés sont réutilisables.
- **Phase 3** : LLM et prompts sur les passages réordonnés par Qwen3-Reranker. Ces passages
  sont mis en cache (cache de reranking de la phase 2).
- **Configuration** : `hardware.rerank_batch_size` contient le lot mesuré pour chaque couple
  embedding + reranker.
