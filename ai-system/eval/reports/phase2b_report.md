# Phase 2b : fenêtre interactive du reranker (rapport intermédiaire, arrêt au contrôle 1)

Date : 2026-12-25. Protocole : `config/phase2b_window.yaml` (commit 0be6ee2, écrit avant tout
score de fenêtre réduite). Trio : paragraph_header · Qwen3-Embedding-0.6B · dense ; reranker
Qwen3-Reranker-0.6B ; split dev, 67 questions du corpus.

## Contrôle 1 : accélération sans changer les scores, ÉCHEC (seuil 0,001)

Accélération : paires triées par longueur, lots limités à 2700 tokens complément compris
(`hardware.rerank_batch_tokens`), SDPA (déjà actif), fp16.

- Reranking de la fenêtre de 19 000 tokens : médiane **3,26 s**, p95 3,45 s, contre 10,9 s
  (médiane) en phase 2, sur 67 questions (RTX 2000 Ada Laptop).
- Écart de probabilité avec les scores en cache, 6412 paires : maximum **0,019**, moyenne
  0,0011. Le seuil de 0,001 n'est pas tenu : arrêt, conformément au protocole. Aucune
  mesure de fenêtre ni aucun composite de fenêtre réduite n'a été calculé.

## Diagnostic (6 questions, 562 paires ; aucun réglage modifié)

| comparaison | écart max | écart moyen |
|---|---:|---:|
| calcul de la phase 2 (lots de 4) refait dans un autre ordre, contre le cache | 0,0077 | 0,00003 |
| une paire par lot (sans complément), contre le cache | 0,0097 | 0,0011 |
| accéléré, contre le cache | 0,0098 | 0,0010 |
| accéléré, contre une paire par lot | 0,0098 | 0,0010 |

En fp16, le score d'une paire dépend de la composition de son lot (complément à gauche) :
les scores de la phase 2 portent eux-mêmes un bruit de l'ordre de 0,01. Le seuil de 0,001
est inatteignable en fp16 pour toute façon de former les lots, y compris le calcul d'origine.

## Arrêt définitif (2026-12-26)

La phase 2b est arrêtée sans être reprise, sur décision de l'utilisateur : en production, le
reranker sera un service cloud (Amazon Bedrock) ; les rerankers locaux ne servent plus qu'à
l'étude d'ablation. **La latence de Qwen3-Reranker n'est donc plus un critère de
production.** Rien n'est supprimé : protocole (`config/phase2b_window.yaml`), code
(lots par nombre de tokens, `aiact.evaluation.bench`, `aiact.evaluation.phase2b`) et ce
rapport restent en place. Aucun score de fenêtre réduite n'a été calculé. Suite : phase 2c.
