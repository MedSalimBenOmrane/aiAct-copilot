# T-28 — Phase 4 de l'étude : améliorer la recherche (plan validé le 2026-12-30)

**Statut : fermé le 2026-12-30.** Décision : ADR-004 (acceptée). Rapport : `ai-system/eval/reports/phase4_report.md`.

L'agent (T-18) est reporté. Les phases 1 à 3 ne sont pas refaites. Pas de publication Streamlit.

## 0. Constat vérifié sur les caches (dev, 67 questions du corpus, comptage par article)

- 124 articles attendus ; 86 arrivent au LLM ; 38 manquent ; 40 questions sur 67 complètes ;
  Gemma 4 31B (prompt A) cite 79 des 86 articles présents.
- Les 38 perdus : 27 absents de la fenêtre de 19 000 tokens (Qwen3-Embedding dense) ;
  11 dans la fenêtre mais écartés par Cohere Rerank 3.5 et le budget de 4 000 tokens.
- Par type : croisées 19 (dont 16 hors fenêtre), classification 12 (8), multi-articles 5 (3),
  définition 1, factuelle 1. Par règlement : 21 AI Act, 17 RGPD.
- Les plus perdus : AIA art. 3 (7), AIA annexe III (6), RGPD art. 9 (3).

## 1. Accès et prix (API AWS, lus le 2026-12-30)

- Cohere Embed v4 : profil `eu.cohere.embed-v4:0` (traitement dans l'UE), 0,12 $ / M tokens.
- Titan Text Embeddings V2 : à la demande à eu-central-1, 0,20 $ / M tokens (API de prix).
- Corpus : 1 753 passages, 290 000 tokens o200k.
- Cohere Rerank 3.5 : 2 $ / 1 000 requêtes (une passe du dev : 0,46 $ en phase 2c).
- Gemma 4 31B : 0,168 $ / 0,48 $ par M tokens (entrée / sortie).

## 2. Déroulement

1. Commit du plan et de CLAUDE.md (embeddings cloud autorisés via Bedrock UE ; phase 4).
2. 40 questions de confirmation (20 croisées, 10 classifications, 10 multi-articles), même guide
   et même contre-vérification que gold-v1 (« accord entre deux IA »), figées avant tout essai,
   sans regarder ce que trouve la recherche. Elles ne servent qu'une fois, à l'étape D.
3. Protocole `ai-system/config/phase4_retrieval.yaml` écrit, verrouillé et commité.
4. Étapes A, B et C enchaînées ; arrêt avant l'étape D.

## 3. Étapes

- A (toutes les mesures dans la fenêtre de 19 000 tokens, avant le reranker ; rappel à
  30 000 tokens donné à titre indicatif) : Qwen3 (référence) ; Cohere Embed v4 ; Titan V2 ;
  RRF des deux meilleurs embeddings ; union dense + BM25. Reranking payé pour le gagnant seul.
  Embeddings à égalité : le cloud gagne si la borne basse de l'IC 95 % de l'écart avec Qwen3
  est au-dessus de -0,03 (il supprime PyTorch en production).
- B (gagnant de A, mesure au LLM, budget 4 000) : fenêtre équilibrée (moitié AI Act, moitié
  RGPD, un seul reranking) ; Gemma décide (règlements visés + 2 ou 3 requêtes juridiques, un
  seul appel) puis un reranking par règlement, erreurs de Gemma mesurées ; reformulation seule ;
  combinaisons.
- C (gagnant de B) : budget 4 000 / 8 000 / 12 000, on retient le plus petit à moins de 0,03
  du meilleur ; renvois entre articles ; définitions et points de l'annexe III. Les ajouts
  comptent dans le budget, 1 000 tokens au plus.
- D : réponses de Gemma, prompt A, référence et deux meilleures solutions, score sans juge de
  la phase 3 (citations, refus, classification). Aucun juge payé.

## 4. Règles

- Mesure principale : rappel des articles ; puis questions complètes ; puis résultats par type.
- Bootstrap apparié IC 95 % (10 000 tirages, graine 2026), Wilcoxon par question, Holm ; chaque
  candidat comparé à la référence.
- Adopté seulement si significatif après Holm ET au moins +0,03 de rappel. À +0,03 sans
  significativité : non adopté, peut être le deuxième finaliste de D. À égalité, le plus simple,
  puis celui sans GPU ni PyTorch.
- D : aucune baisse significative du score, aucun garde-fou manqué ; latence de bout en bout
  (question -> réponse complète, LLM compris) : 5 s en médiane, 12 s au p95 ; temps avant le
  LLM donné à part.
- Confirmation : le gagnant est confirmé si, sur les 40 nouvelles questions, son rappel dépasse
  celui de la référence d'au moins 0,03, sans baisse significative du score ni garde-fou manqué.
  Sinon on garde la référence et on l'écrit.
- Règles générales uniquement ; aucune règle tirée d'une question de dev ; les 40 questions de
  test restent fermées.
- Hexagonal : adaptateurs ou décorateurs derrière les ports Embedder et Retriever.
- Budget : 5 $ pour toute la phase, registre `eval/runs/phase4/cost_ledger.jsonl`, caches.
