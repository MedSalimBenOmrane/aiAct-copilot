# Phase 2c : rerankers cloud Bedrock (rapport, split dev)

Date : 2026-12-26. Protocole : `config/phase2c_cloud.yaml` (commit 5f18ee9, écrit avant tout
appel payant). Trio : paragraph_header · Qwen3-Embedding-0.6B · dense ; fenêtre de
19 000 tokens ; split dev.

## Déroulement

- 2026-12-26 : premier appel refusé par AWS (`ValidationException`, HTTP 403, « Your account
  is currently being verified ») ; phase arrêtée.
- 2026-12-28 : un appel à chaque modèle à Francfort, tous deux acceptés (15:19 UTC) ;
  contrôles, run et décision lancés sans changer aucun réglage du protocole.
- Le premier run s'est arrêté sur le quota de Bedrock (`ThrottlingException`). Correction de
  la MESURE, sans toucher au protocole : l'adaptateur attend et réessaie hors chronométrage
  (nouveaux essais de botocore désactivés), et seule la durée de l'appel réussi compte. Les
  réponses du run interrompu, dont la latence pouvait inclure les attentes de botocore, sont
  conservées dans le cache mais pas réutilisées (la clé de cache porte la méthode de mesure).

## Contrôles (5 paires évidentes en français)

| modèle | réussies | scores (bon / sans rapport) |
|---|---:|---|
| Cohere Rerank 3.5 | 5/5 | 0,71/0,03 ; 0,92/0,03 ; 0,93/0,01 ; 0,71/0,06 ; 0,90/0,12 |
| Amazon Rerank 1.0 | 5/5 | 0,25/0,00 ; 0,90/0,00 ; 0,99/0,00 ; 0,23/0,00 ; 0,94/0,00 |

Amazon Rerank 1.0 réussit les contrôles en français ; la prise en charge du français reste
sans garantie écrite d'AWS.

## Documentation AWS vérifiée

| modèle | français | limite | prix | eu-central-1 |
|---|---|---|---|---|
| cohere.rerank-v3-5:0 | oui (Cohere : plus de 100 langues, français cité) | contexte 4K tokens | ~2 $ / 1000 requêtes (via AWS Marketplace) | oui, en région |
| amazon.rerank-v1:0 | **non documenté** (aucune liste de langues publiée par AWS) | non publiée | ~1 $ / 1000 requêtes | oui, en région |

Une requête facturée couvre jusqu'à 100 morceaux de passage ; l'API accepte jusqu'à 1000
passages par appel. Amazon Rerank 1.0 n'est pas écarté faute de preuve qu'il ne gère pas le
français : il n'est admis que s'il réussit les 5 paires de contrôle en français.

Sources : [modèles et régions de l'API Rerank](https://docs.aws.amazon.com/bedrock/latest/userguide/rerank-supported.html),
[fiche Cohere Rerank 3.5](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-cohere-rerank-3-5.html),
[API Rerank](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html),
[tarifs Bedrock](https://aws.amazon.com/bedrock/pricing/),
[annonce Cohere Rerank 3.5](https://cohere.com/blog/rerank-3pt5),
[Amazon Bedrock pricing explained (Caylent)](https://caylent.com/blog/amazon-bedrock-pricing-explained).

## Tableau des quatre lignes (dev, 67 questions du corpus)

Latence par question = recherche (vecteur de requête en cache) + reranking ; pour le cloud,
appel réseau depuis cette machine vers eu-central-1, mesuré sans cache, attentes de quota
exclues. Coût par 1000 questions : estimation du registre (voir le coût réel plus bas).

| ligne | composite [IC 95 %] | rappel article @4000 | latence médiane | latence p95 |
|---|---|---:|---:|---:|
| aucun | 0,550 [0,468 ; 0,630] | 0,654 | 3 ms | 5 ms |
| Qwen3-Reranker (local, GPU) | 0,674 [0,605 ; 0,740] | 0,782 | 10,94 s | 11,84 s |
| **Cohere Rerank 3.5** | **0,681 [0,614 ; 0,745]** | 0,780 | 0,38 s | **2,48 s** |
| Amazon Rerank 1.0 | 0,672 [0,598 ; 0,741] | 0,779 | 1,44 s | 3,15 s |

## Décision (règle du protocole)

- Gain face à « aucun » (Wilcoxon, Holm sur les 2 modèles cloud) : Cohere +0,131
  [+0,072 ; +0,195], p Holm = 0,0002 ; Amazon +0,122 [+0,058 ; +0,191], p Holm = 0,006.
  Tous deux significatifs.
- Amazon Rerank 1.0 est écarté : latence p95 3,15 s > 3 s.
- **Retenu : Cohere Rerank 3.5** (seul éligible).
- Écart avec Qwen3-Reranker (« prix payé en qualité ») : Cohere **+0,007 [−0,028 ; +0,042]** ;
  Amazon −0,002 [−0,047 ; +0,042]. Les intervalles contiennent 0 : pas de différence
  mesurable avec Qwen (ce qui ne permet pas de dire « meilleur que Qwen »).

## Coût

- Coût réel, lu dans CloudWatch (métrique SearchUnits, eu-central-1, du 26 au 28/12) :
  Cohere 325 unités = 0,650 $ ; Amazon 272 unités = 0,272 $ ; **total 0,922 $** (contrôles,
  run interrompu et run complet compris ; relevé du 28/12, la métrique arrive avec du
  retard), sous le plafond de 2 $.
- Le registre estimait 0,658 $ : il sous-estimait d'un facteur 1,41 (Cohere) et 1,37
  (Amazon). Corrigé depuis : étalonnage sur CloudWatch et marge de sécurité de 1,25
  (`cloud:` dans `config/default.yaml`).
- Coût réel par question avec Cohere : environ 1,9 unité, soit **~3,9 $ pour 1000
  questions** (au lieu des 2,8 $ estimés) ; Amazon ~1,8 $ pour 1000 questions.

## Mesures faites sans AWS

- Coût estimé AVANT le run (fenêtre de 19 000 tokens, 97 passages en médiane, 1,39 requête facturée par
  question en moyenne) : Cohere ~2,8 $ / 1000 questions, Amazon ~1,4 $ ; run complet des
  80 questions ~0,33 $ pour les deux.
- Qwen3-Embedding sur CPU (fp32, 16 threads, machine de développement), une question à
  chaud : médiane 0,34 s, p95 0,51 s, max 0,55 s (30 questions).
