# ADR-004 : amélioration de la recherche (phase 4)

- Statut : **brouillon**, proposé le 2026-12-30, en attente de l'accord de l'utilisateur
- Ticket : T-28
- Date : 2026-12-30
- Rapport : `ai-system/eval/reports/phase4_report.md`
- Protocoles :
  - `ai-system/config/phase4_retrieval.yaml` et `.lock.json`
  - `ai-system/config/phase4_amendment_1.yaml`
- Précédents :
  - ADR-001 (Qwen3-Embedding-0.6B, découpage par paragraphe, recherche dense) ;
  - ADR-002 (Cohere Rerank 3.5) ;
  - ADR-003 (Gemma 4 31B, prompt A)

## Contexte

Sur les 67 questions de dev du corpus, 38 des 124 articles attendus n'arrivaient pas au LLM :
- 27 étaient hors de la fenêtre de recherche ;
- 11 étaient écartés par le reranker et le budget de 4 000 tokens.

Les questions croisées (AI Act + RGPD) étaient les plus touchées. La phase 4 compare des
ajouts à la recherche, un facteur à la fois, sans refaire les phases 1 à 3 :
- **A :** embeddings cloud et fusions ;
- **B :** requêtes ;
- **C :** composition du contexte ;
- **D :** réponses de Gemma.

Le protocole a été verrouillé avant tout appel payant. Un amendement décidé par
l'utilisateur, ajoutant un quatrième finaliste et la règle de D, a été commité avant D.

## Décision

**On garde la chaîne actuelle, sans changement :**
- Qwen3-Embedding-0.6B en recherche dense, fenêtre de 19 000 tokens ;
- Cohere Rerank 3.5 ;
- contexte de 4 000 tokens ;
- Gemma 4 31B avec le prompt A.

- Elle est la seule à respecter la latence totale : 3,6 s en médiane et 7,3 s au p95, pour une limite de 5 s et de 12 s.
- Les trois autres finalistes ont un meilleur rappel, sans baisse significative du score sans juge :

  | Finaliste | Rappel au LLM | Articles perdus retrouvés | Latence médiane | Autre garde-fou |
  |---|---|---|---|---|
  | Cohere, 12 000 | +0,072 | 13 sur 38 | 5,5 s | — |
  | Cohere, routage + reformulation, 4 000 | +0,039 | 13 sur 38 | 5,9 s | — |
  | Cohere, routage + reformulation, 12 000 | +0,124 | 21 sur 38 | 6,7 s | refus corrects manqués : 9 sur 13 |

- Le gagnant étant la référence, le jeu de confirmation (40 questions) n'a pas été utilisé. Il reste disponible une fois.

## Conséquences

- La production ne change pas : PyTorch et le GPU restent nécessaires pour Qwen3 sur la machine finale.
- Résultats utiles pour la suite, qui ne sont pas des décisions :
  - le budget de contexte (12 000) et le routage par règlement avec reformulation améliorent nettement le rappel, en particulier sur les questions croisées (0,47 → 0,87) ;
  - leur coût est en latence : contexte trois fois plus long, ou un appel de plus à Gemma ;
  - l'exécution parallèle ramène le temps avant le LLM du routage de 3,0 à 2,4 s en médiane, mais pas sous la limite totale.
- Code ajouté et testé :
  - adaptateur `BedrockEmbedder` (Cohere Embed v4, Titan V2), derrière le port `Embedder` ;
  - fusion RRF, union dense + BM25, fenêtre équilibrée, routage et reformulation, composition du contexte, exécution parallèle.

  Ce code n'est pas branché sur la production.
- Coût de la phase : 2,60 $ au registre, soit environ 2,18 $ réels estimés, sur un budget de 5 $.

## Alternatives écartées

- **Cohere Embed v4 seul (4 000) :** meilleur dans la fenêtre (+0,025, non significatif), mais −0,022 au LLM.
- **Titan V2 :** −0,056.
- **RRF Cohere + Qwen3 :** aucun gain.
- **Union dense + BM25 :** +0,025, non significatif.
- **Fenêtre équilibrée, routage seul, reformulation seule :** gains de +0,007 à +0,039, non significatifs.
- **Renvois entre articles :** −0,010. **Définitions et annexe III :** +0,026, non significatif.

## Points ouverts (à trancher par l'utilisateur)

- La limite de 5 s en médiane est l'unique cause d'élimination des n° 2 et 3. Les deux sont juste au-dessus (5,5 et 5,9 s).
- Un éventuel essai futur de limite de temps sur la reformulation, avec repli sur la question d'origine, demanderait une nouvelle décision. La règle de l'amendement ne le prévoit pas : le n° 4 n'est pas éliminé seulement par la latence.
