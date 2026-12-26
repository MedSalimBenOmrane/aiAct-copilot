# Phase 2c : rerankers cloud Bedrock (rapport intermédiaire, bloqué par AWS)

Date : 2026-12-26. Protocole : `config/phase2c_cloud.yaml` (commit 5f18ee9, écrit avant tout
appel payant). Trio : paragraph_header · Qwen3-Embedding-0.6B · dense ; fenêtre de
19 000 tokens ; split dev.

## État : arrêt avant les contrôles

Premier appel à l'API Rerank (eu-central-1, cohere.rerank-v3-5:0) refusé par AWS :
`ValidationException` (HTTP 403), « Your account is currently being verified ». Aucun
reranking cloud n'a été obtenu. Le registre de coûts compte au plus 0,004 $ (estimation
prudente ; un appel refusé n'est en principe pas facturé). Conformément à la consigne,
tout le reste est prêt et la phase s'arrête là.

Pour reprendre, une fois le compte vérifié :
    uv run python -m aiact.evaluation.phase2c --controls
    uv run python -m aiact.evaluation.phase2c --run
    uv run python -m aiact.evaluation.phase2c --decide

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

## Mesures faites sans AWS

- Coût estimé (fenêtre de 19 000 tokens, 97 passages en médiane, 1,39 requête facturée par
  question en moyenne) : Cohere ~2,8 $ / 1000 questions, Amazon ~1,4 $ ; run complet des
  80 questions ~0,33 $ pour les deux.
- Qwen3-Embedding sur CPU (fp32, 16 threads, machine de développement), une question à
  chaud : médiane 0,34 s, p95 0,51 s, max 0,55 s (30 questions).

## Tableau des quatre lignes (dev, 67 questions du corpus)

| ligne | composite [IC 95 %] | rappel article @4000 | latence médiane | latence p95 |
|---|---|---:|---:|---:|
| aucun | 0,550 [0,468 ; 0,630] | 0,654 | 3 ms | 5 ms |
| Qwen3-Reranker (local, GPU) | 0,674 [0,605 ; 0,740] | 0,782 | 10,9 s | 11,8 s |
| Cohere Rerank 3.5 | en attente (compte AWS) | — | — | — |
| Amazon Rerank 1.0 | en attente (compte AWS) | — | — | — |

Les deux premières lignes viennent de la phase 2 (mêmes trio, fenêtre et passages). Leur
latence n'inclut pas l'encodage de la requête (vecteur en cache, GPU).
