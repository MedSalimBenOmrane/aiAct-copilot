# ADR-002 : reranker (phases 2, 2b et 2c)

- Statut : **brouillon**. Le trio est validé ; le choix du modèle cloud attend la phase 2c,
  bloquée par AWS
- Dates : 2026-12-24 (phase 2), 2026-12-25 (phase 2b), 2026-12-26 (phase 2c)
- Rapports :
  - `ai-system/eval/reports/phase2_report.md`
  - `ai-system/eval/reports/phase2b_report.md`
  - `ai-system/eval/reports/phase2c_report.md`
- Protocoles :
  - `ai-system/config/phase2_reranking.lock.json`
  - `ai-system/config/phase2b_window.yaml`
  - `ai-system/config/phase2c_cloud.yaml`
- Précédent : ADR-001

## Contexte

**Phase 2.** Elle a comparé 4 rerankers locaux sur les 3 trios de l'ADR-001, soit 12
configurations sur dev. Le reranker reçoit une fenêtre de 19 000 tokens.
- Meilleur résultat : paragraph_header · Qwen3-Embedding · dense · Qwen3-Reranker-0.6B, avec un
  composite de 0,674 [0,605 ; 0,740].
- Gain face à « aucun » : +0,124 [+0,060 ; +0,192].
- Coût : environ 11 s par question sur le GPU de développement.

**Phase 2b.** Elle cherchait une fenêtre interactive. Elle s'est arrêtée dès le premier
contrôle : en fp16, les scores dépendent de la façon dont les passages sont regroupés en lots
(écart de probabilité jusqu'à 0,01), ce qui rend le seuil de 0,001 inatteignable. La
méthode accélérée ramène le reranking de 10,9 s à 3,3 s sans dégrader les scores.

**Décision de l'utilisateur (2026-12-26).** En production, le reranker sera un service cloud,
Amazon Bedrock. Les rerankers locaux ne servent plus qu'à l'étude d'ablation, et la latence de
Qwen3-Reranker n'est donc plus un critère de production.

## Décision

1. **Trio de recherche validé** : paragraph_header (passages de 384 tokens) · Qwen3-Embedding-0.6B
   · recherche dense. Il est à indexer dans pgvector.
2. **Reranker de production** : un service cloud Amazon Bedrock, dans la région **eu-central-1**
   (Francfort), avec une fenêtre de 19 000 tokens et au plus 200 passages. Les candidats sont
   cohere.rerank-v3-5:0 et amazon.rerank-v1:0. **Le choix entre les deux reste à faire** par la
   règle de la phase 2c, écrite avant les scores :
   - les 5 paires de contrôle en français doivent être réussies ;
   - la latence p95 doit être d'au plus 3 s ;
   - le gain face à « aucun » doit être significatif (Holm) ;
   - parmi les modèles qui passent, le meilleur composite l'emporte ;
   - si aucun ne passe, il n'y a pas de reranker cloud et la décision revient à l'utilisateur.
3. **Référence locale** : Qwen3-Reranker-0.6B, avec la même fenêtre, sert de point de
   comparaison pour l'ablation. L'écart cloud − Qwen, avec son IC 95 %, mesurera la qualité
   perdue en passant au cloud.
4. **Option d'analyse approfondie** : la fenêtre de 19 000 tokens reste documentée comme option
   non interactive. Elle correspond au réglage de la phase 2.

## Coûts et latence

**Coût cloud estimé pour 1 000 questions**, avec une fenêtre de 19 000 tokens et 97 passages en
médiane :
- Cohere Rerank 3.5 : environ **2,8 $** ;
- Amazon Rerank 1.0 : environ **1,4 $**.

Ce calcul suppose environ 1,4 requête facturée par question, en moyenne (une requête couvre
jusqu'à 100 morceaux de passage). L'estimation est prudente ; le coût réel sera lu sur la
facture AWS (métrique SearchUnits). Cohere est facturé via AWS Marketplace. Les tarifs ont été
vérifiés le 2026-12-26.

**Latence de l'encodage de la requête sur CPU.** Qwen3-Embedding devra tourner sur Fargate,
sans GPU. Sur le CPU de développement (fp32, 16 threads), il faut **0,34 s** en médiane et
0,51 s au p95 par question. Fargate dispose de moins de vCPU : la mesure est à refaire sur
place.

**Latence du reranker cloud.** Elle n'est pas encore mesurée, à cause du blocage AWS décrit
plus bas. Latence de référence de Qwen3-Reranker sur le GPU local : 10,9 s en médiane, 11,8 s
au p95. Avec la méthode accélérée de la phase 2b, elle tombe à 3,3 s en médiane.

## Données envoyées hors de l'application

Les questions des utilisateurs et les passages de loi seront envoyés à **AWS Bedrock à
Francfort** (eu-central-1). Les données restent donc dans l'Union européenne, mais elles
sortent de notre infrastructure.

Au regard du RGPD, une question peut contenir des données personnelles : AWS agit alors comme
sous-traitant. Il faut un accord de traitement des données (DPA AWS) et une mention dans la
politique de confidentialité. Aucune donnée personnelle ne doit apparaître dans les journaux
(règle du projet).

Pour l'évaluation, les questions de gold-v1 sont fictives et ne contiennent aucune donnée
personnelle.

## Limites

- **Amazon Rerank 1.0** : AWS ne publie pas la liste de ses langues, et la prise en charge du
  français n'est garantie par aucun document. Le modèle n'est admis que s'il réussit les 5
  paires de contrôle en français, ce qui reste un contrôle faible.
- **Questions croisées** : les questions qui mêlent les deux règlements restent faibles, avec
  un rappel article de 0,455 même avec Qwen3-Reranker. Elles seront traitées dans l'agent
  (T-18) par une recherche par règlement.
- **Taille du jeu** : 67 questions seulement, rédigées par IA ; les intervalles sont larges.
- **Bruit du fp16** : environ 0,01 de probabilité sur les scores locaux.
- **Phase 2b** : arrêtée sans résultat sur les fenêtres réduites.

## Points ouverts

- **Lancer la phase 2c** dès que le compte AWS est vérifié. Le run complet est estimé à
  environ 0,33 $, sous le budget de 2 $.
- **Mesurer sur la machine finale** l'encodage sur Fargate (CPU) et la latence de bout en bout.

## Conséquences

- **Adaptateur** : `BedrockReranker` est branché derrière le port `Reranker`. Les réponses sont
  mises en cache, et le coût est enregistré par question et plafonné par un registre.
- **Phase 3** : LLM et prompts sur les passages réordonnés par le reranker cloud retenu. Ils
  seront mis en cache.
