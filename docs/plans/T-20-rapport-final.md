# T-20 : rapport final sur le jeu de test (protocole)

- Statut : **protocole écrit le 2026-12-30, non verrouillé**. Le jeu de test n'a jamais été ouvert :
  - `ai-system/eval/gold/test_usage.jsonl` n'existe pas ;
  - empreinte du split dans `gold_v1.manifest.json` : `test_hash` 133ee419….
- Fin de T-20 : tag annoté `v0.1.0-phase1-ai` (réservé par le plan T-21), après accord sur le rapport.
- Précédents :
  - ADR-004 (solution 2) ;
  - ADR-005 (agent, T-18) ;
  - code de confirmation de T-18 (`aiact.evaluation.t18_confirm`).

## 1. Objet : un constat, pas un choix

Mesurer une seule fois, sur 40 questions jamais vues, ce que valent les trois systèmes. Le résultat est publié tel quel. **Rien n'est modifié après les résultats, bons ou mauvais :**
- ni l'agent, ni ses réglages ;
- ni la décision de l'ADR-005 ;
- ni ce protocole.

Si l'agent fait moins bien que la solution 2 sur le test, c'est écrit dans le rapport et dans l'ADR-005 (section « Constat sur le jeu de test »), sans changer la décision. On n'en tire ni nouvel essai ni réglage. Une suite éventuelle passerait par un nouveau ticket, avec un nouveau jeu de questions.

Ce test apporte la comparaison **agent contre solution 2 sur des questions jamais vues**. Elle manque dans l'ADR-005 : la confirmation comparait l'agent à la référence d'origine.

## 2. Le jeu de test

Il s'agit du split `test` de gold-v1 : 40 questions, figées par la graine 2026. La composition ci-dessous vient du rapport déjà versionné (`eval/gold/gold_v1_report.md`), pas des questions elles-mêmes.

| Type | Questions (fr + en) |
|---|---|
| classification | 8 (6 + 2) |
| cross_act (croisées) | 7 (5 + 2) |
| definition | 3 (2 + 1) |
| factual | 9 (7 + 2) |
| multi_article | 6 (5 + 1) |
| out_of_corpus (hors corpus) | 7 (5 + 2) |

Cela fait 33 questions du corpus, sur lesquelles le rappel est mesuré, et 7 questions hors corpus, sur lesquelles on mesure les refus.

Limites connues avant l'ouverture :
- Les échantillons par type sont petits (3 à 9 questions). Les résultats par type sont descriptifs et n'ont pas de test de significativité.
- Il n'y a aucune question de classification « risque minimal ».
- Les questions et les réponses attendues sont écrites et contre-vérifiées par des IA (accord entre deux IA).

Accès au jeu :
- uniquement par `select_split(..., "test", allow_test=True, purpose="T-20 : rapport final")` ;
- l'usage est journalisé dans `eval/gold/test_usage.jsonl`, qui est versionné, et une seconde utilisation est refusée ;
- l'empreinte des 40 questions chargées doit être égale au `test_hash` du manifeste, sinon c'est l'arrêt.

## 3. Les trois systèmes

Les trois tournent sur les mêmes 40 questions, une seule fois, dans cet ordre pour chaque question : agent, solution 2, référence.

**1. Agent.** C'est le système de l'ADR-005 :
- avenants n° 1 à 3 ;
- Gemma 4 31B au niveau Priority pour l'analyse, la réponse et la 2e tentative ;
- repli sur Nova 2 Lite ;
- même code que le service T-21 (commit enregistré au verrouillage).

La recherche dense passe par pgvector, comme dans l'API, et comme annoncé dans l'ADR-001 et l'ADR-003 (« le test final passera par pgvector »). La vérification G2 (`t21_check --g2`, sur dev uniquement) est relancée juste avant le verrouillage. Si les fenêtres ne sont plus identiques, on s'arrête et je te demande.

**2. Solution 2.** C'est le système de l'ADR-004 :
- Cohere Embed v4 et une recherche dense, fenêtre de 19 000 tokens ;
- Cohere Rerank 3.5, 12 000 tokens ;
- Gemma 4 31B, prompt A ;
- même code que le finaliste `cohere-12000` de la phase 4, dont les réponses de dev ont servi de comparaison dans l'ADR-005.

Recherche dense par pgvector, comme pour l'agent. Gemma reste au niveau **Standard**, comme mesuré dans l'ADR-004 et dans la comparaison de dev de l'ADR-005 (point à confirmer, voir la section 10).

**3. Référence d'origine.** C'est le système de la confirmation de T-18 :
- Qwen3-Embedding-0.6B ;
- Cohere Rerank 3.5, 4 000 tokens ;
- Gemma 4 31B, prompt A, niveau Standard.

Le vecteur de la question est calculé en local (GPU de la machine de développement). Cela fait partie de la définition de la référence, et ses vecteurs de passages sont déjà en cache. Sa recherche reste en mémoire, comme en confirmation, car l'index pgvector ne contient que les vecteurs Cohere.

**Retiré :** la mesure sur GTX 1050 Ti. Le service retenu est entièrement dans le cloud (embeddings, reranker et LLM sur Bedrock). La latence de la référence, qui dépend du GPU local, est publiée à titre indicatif seulement.

## 4. Mesures (les mêmes qu'en T-18)

Pour chaque système :
- **Score sans juge** de la phase 3 (`phase3_decision.fallback_score` : citations, refus, classifications), sur les 40 questions, avec son intervalle de confiance à 95 %.
- **Rappel** des articles attendus dans les passages remis au LLM, sur les 33 questions du corpus. On compte aussi les questions complètes (rappel de 1).
- **Garde-fous** de T-18, inchangés :
  - refus corrects ≥ 0,80 ;
  - faux refus ≤ 0,15 ;
  - citations valides ≥ 0,90 ;
  - réponses tronquées ≤ 0,05 ;
  - macro-F1 de classification, signalé sous 0,50 (8 questions seulement, donc un signal et non une décision).
- **Résultats par type** : rappel, questions complètes, score, refus.
- **Latence** :
  - pour l'agent : premier texte affiché (médiane) et réponse complète (médiane et p95) ;
  - pour la solution 2 et la référence : réponse complète (sans streaming, comme en T-18) ;
  - les limites de l'ADR-004 (3 s en médiane, 12 s au p95) sont rappelées, mais ne décident rien.
- **Coût** : total par système et coût pour 1 000 questions.
- Pour l'agent seulement, comme en T-18 :
  - routes (simple ou croisée) ;
  - replis (reranker, Nova, analyse) question par question ;
  - 2es tentatives, remplacements, avis, refus hors sujet ;
  - classifications affichées.

**Comparaisons** :
- trois paires sur le score : agent − solution 2, agent − référence, solution 2 − référence ;
- pour chaque paire :
  - bootstrap apparié (IC à 95 %, 10 000 tirages, graine 2026) ;
  - Wilcoxon apparié bilatéral par question ;
  - correction de Holm sur les trois paires, alpha 0,05 ;
- les écarts de rappel (bootstrap apparié) sont donnés pour les mêmes paires ;
- les questions gagnées et perdues de l'agent face à chacun des deux autres sont listées.

Aucune règle de décision : le protocole ne prévoit rien qui « gagne ».

## 5. Exécution

Le code de confirmation de T-18 est réutilisé tel quel :
- `Checkpoint` et `run_resumable` : après une panne ou un arrêt de budget, la même exécution reprend sans refaire une question déjà répondue. Une erreur technique est relancée (3 essais au plus). Une réponse obtenue n'est jamais refaite, même mauvaise.
- `budget_guard` : avant chaque question et chaque système, le runner s'arrête proprement s'il reste moins de la réserve.
- `check_identity` : le commit, les verrous et l'identifiant d'exécution doivent rester les mêmes du début à la fin. Si le fichier de résultat existe déjà, le runner refuse de tourner.

Ce qui est propre à T-20 :
- un registre de coût séparé, `eval/runs/t20/cost_ledger.jsonl`, qui part de zéro ;
- un runner court, `aiact.evaluation.t20`, qui ajoute la solution 2 aux deux systèmes de `t18_confirm.build_systems` ;
- les résultats sont écrits dans `eval/runs/t20/`, qui n'est pas versionné, avec un run MLflow.

Les réponses obtenues avec un repli restent valables. Les replis sont comptés et publiés.

## 6. Budget

- **Plafond : 1,50 $** pour tout T-20 (répétition comprise).
- **Réserve de 0,10 $** avant chaque système et chaque question. Elle couvre le pire cas d'une question de l'agent, entre 0,063 et 0,085 $.
- Estimation au 2026-12-30, à partir de T-18 et T-21 :

| Poste | Estimation |
|---|---|
| Agent | 40 × 0,0105 $ ≈ 0,42 $ |
| Solution 2 | 40 × 0,006 $ ≈ 0,24 $ |
| Référence | 40 × 0,0055 $ ≈ 0,22 $ |
| Répétition (3 questions de dev) et G2 | ≈ 0,07 $ |
| **Total** | **≈ 0,95 $** ; environ 1,25 $ au pire |

C'est un plafond, pas un objectif de dépense. Si l'arrêt de budget survient, l'exécution est reprise seulement avec ton accord explicite, sans relever le plafond de moi-même.

## 7. Contrôles avant d'ouvrir le jeu

1. Les verrous de T-18 sont intacts (`check_locks`) et la CI est verte sur le commit utilisé.
2. G2 est relancé sur dev : fenêtres identiques entre pgvector et la recherche en mémoire.
3. Répétition réelle sur 3 questions de dev (graine 2026), avec les trois systèmes, en passant par le registre de T-20. Le jeu de test n'est pas touché.
4. Les certificats SSL d'Amazon sont vérifiés sur `bedrock-mantle.eu-central-1.api.aws` et `bedrock-runtime.eu-central-1.amazonaws.com`.
5. Verrouillage : `config/t20_final.yaml` et `.lock.json` (empreinte du protocole, commit, `test_hash`, `gold_hash` de dev, empreintes des verrous de T-18).

## 8. Rapport

- `ai-system/eval/reports/t20_final_report.md` :
  - les trois systèmes, toutes les mesures de la section 4 ;
  - limites ;
  - coût réel ;
  - erreurs techniques et replis.
- ADR-005 : une section « Constat sur le jeu de test » est ajoutée. La décision n'est pas modifiée.
- README racine et tableau de bord : les chiffres du test sont ajoutés, marqués « 40 questions, une seule fois ». Les réponses et les questions du test ne sont jamais publiées, seulement des agrégats.

## 9. Étapes après ton accord sur ce protocole

1. `config/t20_final.yaml`, puis le runner `t20.py` en TDD (simulé, sans appel payant). Commit et push, CI verte.
2. Contrôles 1 à 4 de la section 7.
3. Verrouillage (contrôle 5). Commit et push, **puis arrêt pour ton accord avant d'ouvrir le jeu.**
4. Une seule exécution sur les 40 questions.
5. Rapport, ADR-005, README. Commit et push, CI verte, puis tag `v0.1.0-phase1-ai` après ton accord.

## 10. Point à confirmer avant le verrouillage

- **Niveau de service de la solution 2.** Ma proposition : Standard, pour que la solution 2 soit celle de l'ADR-004 et de la comparaison de dev de l'ADR-005. Le score et le rappel ne dépendent pas du niveau ; seules la latence et le coût en dépendent. L'autre option, Priority, isolerait l'apport de l'agent sur la latence, mais la solution 2 ne serait plus celle qui a été mesurée.
