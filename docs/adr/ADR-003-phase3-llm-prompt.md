# ADR-003 : LLM et prompt de génération (phase 3)

- Statut : **acceptée** le 2026-12-29 par l'utilisateur
- Tickets : T-16 (calibrage du juge) et T-17 (LLM × prompts), fermés ; suites dans T-18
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

**Modèle de repli : Nova 2 Lite (`eu.amazon.nova-2-lite-v1:0`, profil UE, appelé depuis
Stockholm) avec le prompt B**, si Gemma 4 31B est indisponible. Score de secours 0,651
[0,573 ; 0,728], significativement sous Gemma A (écart −0,103, p Holm 0,006) ; garde-fous
respectés ; 1,98 $ pour 1 000 questions, latence médiane 1,2 s.

## Fin de vie

Fiche AWS du modèle (consultée le 2026-12-29) :
<https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-31b.html>

- Cycle de vie : *Active* ; lancé le 31 mars 2026 ; pas encore de date de fin de vie.
- **Fin de vie au plus tôt le 31 mars 2027** (« EOL no sooner than: March 31, 2027 »).
- Période « legacy » d'au moins 6 mois, ouverte par l'annonce de la date de fin de vie :
  plus de nouveaux clients, et les clients existants peuvent perdre l'accès après 15 jours
  sans usage. D'après la politique AWS, seules les dates de la fiche du modèle comptent.
- Disponible à Francfort (eu-central-1) en région seulement, sans profil inter-régions ;
  uniquement via bedrock-mantle (pas de Converse ni d'InvokeModel).
- Politique applicable : celle des modèles lancés avant le 7 septembre 2026 (page liée par
  la fiche, non relue ici).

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

- **Ordre de pgvector** : en production, la recherche exacte passe par pgvector, dont
  l'ordre diffère parfois de la recherche en mémoire qui a produit les passages évalués
  (99,8 % de la fenêtre du reranker identique). Écart accepté, non corrigé ; le test final
  (T-20) passera par pgvector.
- **Le juge IA n'est pas validé** (kappa 0,30 et 0,43, accord entre deux IA) : la fidélité
  et la complétude du texte ne sont donc pas mesurées de façon fiable. Le choix repose sur
  les citations, les refus et la classification ; une réponse peut bien citer et mal
  raisonner.
- **Jeu de test et annotations faits par Claude**, sans validation humaine ; échantillons
  de calibrage équilibrés exprès.
- **Claude Haiku 5.5 retiré** (biais de famille avec le jeu de test) ; Mistral Large 3
  écarté (pas de source AWS dans l'UE).
- **Fin de vie de Ministral 3 14B** le 2027-04-25 : sans effet sur ce choix.
- Gemma via bedrock-mantle n'apparaît pas dans CloudWatch : coût à confirmer sur la
  facture.
- Fin de vie de Gemma 4 31B possible dès le 31 mars 2027 (voir plus haut) ; repli prévu
  sur Nova 2 Lite.
- Gemma A ajoute une ligne « Classification » à 53 % des réponses qui n'en demandent pas.
- Questions croisées AI Act / RGPD : score 0,47, le plus faible.

## Points ouverts

1. **T-18, classification non demandée** : l'application masquera la ligne
   « Classification : X » quand la question ne demande pas de classer un système. Le prompt
   et les résultats de la phase 3 ne changent pas.
2. **T-18, questions croisées AI Act / RGPD** (score 0,47) : recherche par règlement dans
   l'agent, comme prévu à l'ADR-002.
3. Validation humaine d'un échantillon (au moins les 30 réponses du lot 2) pour savoir
   lequel des deux annotateurs IA a raison, avant de réutiliser un juge LLM.
4. Rapport final sur le jeu de test (40 questions), une seule fois.
5. Coût réel de Gemma sur la facture AWS ; surveiller l'annonce de fin de vie.

## Conséquences

- Le service de génération utilise Gemma 4 31B, prompt A, via l'adaptateur `MantleLLM` ;
  repli sur Nova 2 Lite, prompt B, via `BedrockLLM` (Converse).
- Recherche : exacte dans pgvector, sans index HNSW (T-14, fermé :
  `ai-system/eval/reports/t14_hnsw_report.md`).
- Aucun juge LLM n'est utilisé en production ; les mesures sans juge restent la référence
  de suivi jusqu'à une validation humaine.
