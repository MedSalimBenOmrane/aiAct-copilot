# ADR-003 : LLM et prompt de génération (phase 3)

- Statut : **brouillon**, en attente de la validation de l'utilisateur
- Date : 2026-12-29
- Rapports :
  - `ai-system/eval/reports/phase3_report.md`
  - `ai-system/eval/reports/phase3_judge_calibration.md`
  - `ai-system/eval/reports/phase3_preparation.md`
- Protocoles :
  - `ai-system/config/phase3_generation.yaml` et `.lock.json`
  - `ai-system/config/phase3_judge_v2.yaml` et `.lock.json`
  - `ai-system/config/phase3_fallback.yaml`
- Précédents : ADR-001 (découpage, embeddings, recherche), ADR-002 (reranker Cohere Rerank 3.5)

## Contexte

La phase 3 compare 3 LLM (fournis par l'utilisateur) × 2 prompts sur les 80 questions de
dev, avec les passages figés de la phase 2c. Le protocole (poids, garde-fous, règle) a été
verrouillé avant tout appel.

Le juge LLM, nécessaire au score composite (couverture et fidélité), n'a **pas été
validé** :
- v1 (DeepSeek v3.2) : kappa 0,05 en fidélité, 0,51 en complétude (lot 1, 30 réponses) ;
- v2 (consignes communes, preuves citées et vérifiées) : sur 30 réponses jamais notées,
  kappa 0,30 sur 173 affirmations et 0,43 sur 116 éléments attendus, sous le seuil de 0,6
  fixé d'avance.

Ce sont des **accords entre deux IA** (annotateur : Claude Opus 5.6) ; il n'y a aucune
validation humaine. Comme convenu avant la vérification, la décision suit la **règle de
secours sans juge**, commitée avant le calcul du kappa.

## Décision

**LLM : Gemma 4 31B (`google.gemma-4-31b`), via bedrock-mantle à Francfort (eu-central-1).
Prompt : A (libre), température 0, 800 tokens au plus.**

- Score de secours 0,754 [0,688 ; 0,816], le meilleur des 5 couples éligibles.
- Égalité avec Gemma 4 31B / prompt B (écart −0,027, non significatif, < 0,03), départagée
  par les refus à tort : 0 sur 67 (A) contre 2 sur 67 (B).
- Garde-fous respectés : refus corrects hors corpus 0,85, refus à tort 0,00, citations
  valides 1,00, réponses coupées 0, macro-F1 0,72 [0,52 ; 0,98].
- Les notes du juge v1 (indicatif, juge non validé) placent aussi Gemma A en tête.

## Coûts et latence

| Mesure | Gemma 4 31B / A |
|---|---|
| Coût LLM pour 1 000 questions | 0,86 $ (réel, usage renvoyé par Bedrock) |
| Latence de génération | médiane 2,8 s, p95 6,8 s |
| Prix | 0,168 $ / 0,48 $ par million de tokens (entrée / sortie) |

À ajouter au reranker Cohere de l'ADR-002 (3,9 $ pour 1 000 questions). Le prompt B est
deux fois plus rapide (médiane 1,4 s) pour un score équivalent, au prix de 2 refus à tort.

## Données envoyées hors de l'application

La question de l'utilisateur et les passages du corpus (textes publics de l'AI Act et du
RGPD) sont envoyés à Amazon Bedrock à Francfort (eu-central-1), point d'accès
bedrock-mantle (compatible OpenAI, signé SigV4). Rien d'autre.

## Limites

- **Juge non validé** : le choix repose sur les citations, les refus et la classification.
  Ni la fidélité ni la couverture du contenu ne sont mesurées de façon fiable. Une réponse
  peut bien citer et mal raisonner.
- **Jeu de test et annotations faits par Claude**, sans validation humaine ; échantillons
  de calibrage équilibrés exprès.
- **Claude Haiku 5.5 retiré** (biais de famille avec le jeu de test) ; Mistral Large 3
  écarté (pas de source AWS dans l'UE).
- **Fin de vie de Ministral 3 14B** le 2027-04-25 : sans effet sur ce choix.
- Gemma via bedrock-mantle n'apparaît pas dans CloudWatch : coût à confirmer sur la
  facture. Date de fin de vie de Gemma 4 31B sur Bedrock non vérifiée.
- Gemma A ajoute une ligne « Classification » à 53 % des réponses qui n'en demandent pas.
- Questions croisées AI Act / RGPD : score 0,47, le plus faible.

## Points ouverts

1. Validation humaine d'un échantillon (au moins les 30 réponses du lot 2) pour savoir
   lequel des deux annotateurs IA a raison, avant de réutiliser un juge LLM.
2. Classification non demandée : à traiter quand le routeur sera codé (pas avant la
   demande de l'utilisateur).
3. Rapport final sur le jeu de test (40 questions), une seule fois.
4. Vérifier la fin de vie de Gemma 4 31B et le coût réel sur la facture AWS.

## Conséquences

- Le service de génération utilise Gemma 4 31B, prompt A, via l'adaptateur `MantleLLM`.
- Aucun juge LLM n'est utilisé en production ; les mesures sans juge restent la référence
  de suivi jusqu'à une validation humaine.
