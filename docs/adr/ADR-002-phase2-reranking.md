# ADR-002 : reranker (phases 2, 2b et 2c)

- Statut : **acceptée** le 2026-12-28 par l'utilisateur
- Ticket : T-15 (fermé)
- Dates : 2026-12-24 (phase 2), 2026-12-25 (phase 2b), 2026-12-26 et 2026-12-28 (phase 2c)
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
2. **Reranker de production : Cohere Rerank 3.5** (cohere.rerank-v3-5:0) sur Amazon Bedrock,
   région **eu-central-1** (Francfort), fenêtre de 19 000 tokens, au plus 200 passages.
   Désigné par la règle de la phase 2c, écrite avant les scores : contrôles en français
   réussis (5/5), latence p95 de 2,48 s (≤ 3 s), gain face à « aucun » de +0,131
   [+0,072 ; +0,195] (p Holm = 0,0002), composite 0,681 [0,614 ; 0,745].
   Amazon Rerank 1.0 (composite 0,672, gain significatif lui aussi) est écarté : p95 de
   3,15 s, au-dessus de 3 s.
3. **Référence locale** : Qwen3-Reranker-0.6B, avec la même fenêtre, pour l'ablation.
   Écart Cohere − Qwen : +0,007 [−0,028 ; +0,042]. L'intervalle contient 0 : **pas de
   différence mesurable avec Qwen**. Cela ne permet pas de dire que Cohere est meilleur.
4. **Option d'analyse approfondie** : la fenêtre de 19 000 tokens reste documentée comme option
   non interactive. Elle correspond au réglage de la phase 2.
5. **Repli si Cohere est en panne ou limité par le quota** : le service garde l'ordre de la
   recherche dense pour la fenêtre, c'est-à-dire la ligne « aucun » (composite 0,550 sur dev,
   contre 0,681 avec Cohere). Le repli s'applique dans trois cas :
   - une erreur ou un délai dépassé à l'appel de Cohere ;
   - un refus pour quota (`ThrottlingException`) ;
   - un service indisponible.

   En interactif, le service n'attend pas la levée du quota. Chaque repli est écrit dans les
   logs : un événement `rerank_fallback` avec le modèle, la cause et l'identifiant de requête
   AWS, sans le texte de la question (aucune donnée personnelle dans les logs). Le taux de repli
   est suivi comme indicateur de production.

## Coûts et latence

**Coût réel** (CloudWatch, SearchUnits) : environ 1,9 unité par question avec Cohere, soit
**3,9 $ pour 1 000 questions** (Amazon : environ 1,8 $). La phase 2c a coûté 0,92 $ en tout.
Cohere est facturé via AWS Marketplace et couvert par les crédits AWS de l'utilisateur.

**Pourquoi 3,9 $ au lieu des 2,8 $ estimés.** Une unité facturée couvre 100 morceaux de
passage. L'estimation supposait qu'un passage faisait un morceau par tranche de 500 tokens,
requête comprise, avec des tokens comptés par o200k. Elle prévoyait donc environ 1,4 unité par
question, pour 97 passages en médiane. Bedrock en a facturé environ 1,9, soit à peu près deux
morceaux par passage. AWS ne publie pas sa règle exacte de découpage. Les causes probables sont
le tokenizer propre au modèle, qui produit plus de tokens qu'o200k en français, et des morceaux
plus courts que 500 tokens. Le registre de coûts est désormais étalonné sur CloudWatch, avec une
marge de sécurité.

**Latence de l'encodage de la requête sur CPU.** Qwen3-Embedding devra tourner sur Fargate,
sans GPU. Sur le CPU de développement (fp32, 16 threads), il faut **0,34 s** en médiane et
0,51 s au p95 par question. Fargate dispose de moins de vCPU : la mesure est à refaire sur
place.

**Latence du reranker cloud** (depuis la machine de développement vers Francfort, sans cache,
attentes de quota exclues) : Cohere 0,38 s en médiane, 2,48 s au p95. Le quota de requêtes
de Bedrock a été atteint pendant le run : à dimensionner pour la production. Référence :
Qwen3-Reranker sur GPU local, 10,9 s en médiane.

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

- **Mesurer sur Fargate** l'encodage de la requête (CPU) et la latence de bout en bout.
- **Quota Bedrock** : la limite de requêtes par minute a été atteinte en évaluation ; à
  vérifier, voire à faire relever, avant la production.

## Conséquences

- **Repli** : à implémenter dans le service, à partir de `BedrockReranker`. Il n'est pas encore
  codé.
- **Adaptateur** : `BedrockReranker` est branché derrière le port `Reranker`. Les réponses sont
  mises en cache, et le coût est enregistré par question et plafonné par un registre.
- **Phase 3** : LLM et prompts sur les passages réordonnés par le reranker cloud retenu. Ils
  seront mis en cache.
