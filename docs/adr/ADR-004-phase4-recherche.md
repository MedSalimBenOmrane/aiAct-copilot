# ADR-004 : amélioration de la recherche (phase 4)

- Statut : **acceptée** le 2026-12-30 (décision produit de l'utilisateur : solution 2), après la
  mesure du temps jusqu'au premier mot (condition d'acceptation remplie)
- Ticket : T-28, fermé le 2026-12-30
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

**Décision produit de l'utilisateur (2026-12-30) : la base devient la solution 2.**
- Cohere Embed v4 (`eu.cohere.embed-v4:0`), une seule recherche dense, fenêtre de 19 000 tokens ;
- Cohere Rerank 3.5 ;
- contexte de 12 000 tokens ;
- Gemma 4 31B, prompt A.

**Ce que disait la règle verrouillée.** La règle de l'étape D (amendement n° 1, fixée avant
D) désignait la **référence** (Qwen3, 4 000 tokens). Les trois autres finalistes étaient
éliminés par la limite de 5 s de latence totale en médiane ; la solution 2 était à 5,53 s.

**Ce qui change, et quand.** L'utilisateur juge cette limite arbitraire et la remplace
**après avoir vu les résultats de dev** :
- premier mot affiché en 3 s au plus en médiane (réponse en streaming) ;
- réponse complète en 12 s au plus au p95.

Ce changement de critère après coup est un écart à la méthode. Il est écrit ici tel quel.

Résultats de la solution 2 sur dev, face à la référence :
- rappel au LLM 0,852 contre 0,780 (+0,072 [+0,025 ; +0,127], p Holm 0,12) ;
- 49 questions complètes contre 40 ; 13 des 38 articles perdus retrouvés ;
- score sans juge 0,776 contre 0,754 (+0,022, non significatif) ;
- tous les garde-fous respectés (refus corrects 0,92) ;
- réponse complète : 5,53 s en médiane, 10,08 s au p95.

**Conditions.**
- Acceptation : temps jusqu'au premier mot mesuré en streaming sur 20 questions de dev, 3 s au plus en médiane. **Remplie** (voir plus bas).
- Le gain reste **à confirmer** sur les 40 questions de confirmation, jamais utilisées.
- La **référence reste le repli**. L'index Qwen3 n'est pas supprimé.

**Mesure du premier mot (2026-12-30).** Solution 2 sans cache :
- chaîne mesurée : embedding Cohere de la question, recherche, Cohere Rerank 3.5, contexte de 12 000 tokens, puis Gemma prompt A en streaming ;
- 20 questions de dev tirées au sort (graine 2026) ; `ai-system/eval/runs/phase4/first_token.json`.

| Mesure | Médiane | p95 | Limite |
|---|---|---|---|
| Premier mot affiché | **1,57 s** | 2,42 s | 3 s en médiane |
| Réponse complète | 4,74 s | **8,41 s** | 12 s au p95 |
| Avant le LLM | 0,63 s | 1,16 s | — |
| Premier mot de Gemma seul | 0,92 s | 1,77 s | — |

- Les 20 réponses se terminent normalement ; aucun nouvel essai.
- Une première série avait été interrompue par le réseau : un pare-feu Fortinet remplaçait le certificat TLS d'AWS. La vérification SSL n'a pas été désactivée.
- Une deuxième série contenait un flux vide, compté à tort comme une réponse. Le code le traite maintenant comme un échec à réessayer, et la série a été refaite entièrement. Seule la troisième série est gardée.

**Index.** Le corpus est indexé avec Cohere Embed v4 dans pgvector :
- index `paragraph_header__cohere-embed-v4` : 1 753 passages, 1 536 dimensions ;
- l'index Qwen3 (`paragraph_header__qwen3-0.6b`) est conservé pour le repli ;
- contrôle : sur 5 questions de dev, mêmes 20 premiers passages que la recherche en mémoire.

## Conséquences

- La production passe à Cohere Embed v4 : la recherche n'a plus besoin de PyTorch ni du GPU. Qwen3 reste le repli.
- Le gain reste à confirmer sur le jeu de confirmation, une seule fois (prévu dans T-18).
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
