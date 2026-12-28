# Phase 3 : préparation (LLM × prompts), sans appel payant

Date : 2026-12-28. Protocole : `config/phase3_generation.yaml` (**non verrouillé**).
L'utilisateur choisit les candidats, le juge, et valide le composite et les garde-fous
avant tout appel payant.

## Passages figés

- Source : cache de la phase 2c, sans aucun appel. Trio validé + Cohere Rerank 3.5 ; on garde
  les premiers passages entiers dans 4 000 tokens, le même budget que la métrique des
  phases 1 et 2.
- Commande : `uv run python -m aiact.evaluation.phase3 --freeze`.
- Résultat :
  - 80 questions de dev ;
  - passages par question : médiane 19,5, minimum 12 ;
  - tokens par question : médiane 3 902 (o200k), maximum 4 000.
- Fichier : `eval/runs/phase3/passages_dev.json`, non versionné comme tous les résultats.
- Empreinte SHA-256 : `025075a4…e6f9c`, écrite dans le YAML et vérifiée avant chaque essai.

## Catalogue : Bedrock, traitement dans l'UE

Sources :
- liste des modèles : `ListFoundationModels` et `ListInferenceProfiles`, relevées le
  2026-12-28 sur eu-central-1, eu-west-1, eu-west-3 et eu-north-1 ;
- prix : API Price List d'AWS, prix à la demande.

Les profils `eu.` restent dans l'UE. Londres est exclu, car hors UE.

| modèle | famille | id Bedrock | région | $ / M entrée | $ / M sortie | phase (160 réponses) |
|---|---|---|---|---:|---:|---:|
| Ministral 3 3B | Mistral | mistral.ministral-3-3b-instruct | Irlande | 0,12 | 0,12 | 0,11 $ |
| Ministral 3 8B | Mistral | mistral.ministral-3-8b-instruct | Irlande | 0,18 | 0,18 | 0,17 $ |
| Ministral 3 14B | Mistral | mistral.ministral-3-14b-instruct | Irlande | 0,23 | 0,23 | 0,21 $ |
| Magistral Small 1.2 (raisonnement) | Mistral | mistral.magistral-small-2509 | Irlande | 0,59 | 1,76 | 0,63 $ |
| Pixtral Large 25.02 | Mistral | eu.mistral.pixtral-large-2502-v1:0 | UE | 2,00 | 6,00 | 2,12 $ |
| Mistral Large 24.02 (ancien) | Mistral | mistral.mistral-large-2402-v1:0 | Paris | 5,20 | 15,60 | 5,51 $ |
| Nova Micro | Nova | eu.amazon.nova-micro-v1:0 | UE | 0,046 | 0,184 | 0,05 $ |
| Nova Lite | Nova | eu.amazon.nova-lite-v1:0 | UE | 0,078 | 0,312 | 0,09 $ |
| Nova 2 Lite (raisonnement) | Nova | eu.amazon.nova-2-lite-v1:0 | UE | 0,429 | 3,597 | 0,60 $ |
| Nova Pro | Nova | eu.amazon.nova-pro-v1:0 | UE | 1,05 | 4,20 | 1,18 $ |
| Claude Haiku 5.5 | Claude | eu.anthropic.claude-haiku-5-5 | UE | 0,11 | 0,55 | 0,13 $ |

Remarques sur le catalogue :
- **Biais Claude** : le jeu de test (questions et éléments attendus) a été écrit par Claude. Un
  candidat Claude pourrait être avantagé par un style familier ; il faut le signaler au
  rapport.
- Prix de Haiku 5.5 : c'est le prix d'Anthropic (0,10 / 0,50 $) plus 10 % pour un point
  d'accès régional. Haiku 5.5 n'apparaît pas dans l'API Price List : prix à confirmer sur
  la page Bedrock.
- Mistral Large 3 est facturé à Francfort, mais seulement via le point d'accès
  `bedrock-mantle`, absent de la liste `bedrock-runtime`. Je l'ai écarté pour garder un seul
  adaptateur.

Liens :
- prix Bedrock : https://aws.amazon.com/bedrock/pricing/
- modèles par région : https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html
- profils d'inférence : https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html
- prix Anthropic : https://platform.claude.com/docs/en/about-claude/pricing

## Juge proposé

Il doit être d'une famille différente de tous les candidats (Mistral, Nova, Claude) et de
Qwen (embeddings et reranker local).
- **gpt-oss-120b** (OpenAI, modèle ouvert) : `openai.gpt-oss-120b-1:0`, à la demande à
  **Francfort**, 0,20 / 0,79 $ par million de tokens. C'est un modèle à raisonnement : son
  raisonnement est payé en tokens de sortie, et l'adaptateur ignore les blocs de
  raisonnement.
- Repli : **Gemma 3 27B** (Google) : `google.gemma-3-27b-it`, Irlande, 0,27 / 0,45 $.
- Calibration : 30 réponses annotées à la main, kappa ≥ 0,6. Coût : 0,31 $.

## Prompts

Le texte complet est dans le YAML. Les deux prompts ont le même modèle de message
utilisateur et la même phrase de refus, ce qui permet de détecter un refus sans juge.
- **A, réponse libre avec citations** : reformulation autorisée, citations [n], refus si la
  réponse n'est pas dans les extraits.
- **B, réponse stricte** : uniquement les extraits, une phrase par affirmation et une citation
  par phrase, refus si les extraits ne suffisent pas.

## Estimation du coût (`phase3 --estimate`)

Hypothèses, écrites dans le YAML :
- tokenizer des modèles = 1,3 × o200k ;
- 400 tokens de sortie par réponse ;
- 8 affirmations par réponse ;
- 150 tokens de raisonnement du juge par appel.

Sur cette base :
- **génération** : 5 400 tokens d'entrée par réponse ; 160 réponses par modèle
  (80 questions × 2 prompts) ;
- **juge** : environ 43 000 tokens d'entrée par réponse, soit **0,010 $** avec gpt-oss-120b.
  Le juge actuel renvoie les passages à chaque affirmation, et c'est lui qui domine le coût.

Exemple avec 6 candidats économiques : Ministral 3B, 8B et 14B ; Nova Micro et Lite ; Haiku 5.5.

| poste | juge actuel | juge groupé (1 appel pour toutes les affirmations) |
|---|---:|---:|
| génération (6 × 160 réponses) | 0,77 $ | 0,77 $ |
| juge (960 réponses) | 9,9 $ | ~2,2 $ |
| calibration du juge (30) | 0,31 $ | ~0,07 $ |
| test final (40 questions, gagnant) | ~0,5 $ | ~0,2 $ |
| **total** | **~11,5 $** | **~3,3 $** |
| total avec une marge de 50 % | ~17 $ | ~5 $ |

Le budget restant est d'environ 55 $, démo comprise. Le juge groupé change la méthode du juge.
C'est permis avant la calibration, mais c'est une décision à prendre.

Les registres de coûts bloquent avant le plafond :
- LLM : coût réel calculé sur l'usage renvoyé par Bedrock, et contrôle du pire cas avant
  chaque appel ;
- reranker : étalonnage sur CloudWatch et marge de 1,25.
