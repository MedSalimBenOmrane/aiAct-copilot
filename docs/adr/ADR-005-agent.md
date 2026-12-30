# ADR-005 : agent LangGraph au-dessus de la solution 2

- Statut : **acceptée** le 2026-12-30 par l'utilisateur (proposée le même jour)
- Ticket : T-18, fermé le 2026-12-30
- Date : 2026-12-30
- Rapport : `ai-system/eval/reports/t18_report.md`
- Plan : `docs/plans/T-18-agent.md`
- Protocole : `ai-system/config/t18_agent.yaml` et `.lock.json`, verrouillé avant tout essai
- Avenants, chacun daté et verrouillé avant l'essai suivant :
  - n° 1 : fuite du prompt à 12 mots, 2e tentative anti-fuite, retenue des 11 derniers mots ;
  - n° 2 : 2e tentative après une fuite avec les requêtes de l'analyse ; critères de sécurité et d'utilité séparés ;
  - n° 3 : niveau de service Priority pour Gemma ;
  - n° 4 : règle de confirmation, plafond de 4 $.
- Précédent : ADR-004 (solution 2 : Cohere Embed v4, une recherche dense, fenêtre de 19 000 tokens, Cohere Rerank 3.5, 12 000 tokens, Gemma 4 31B prompt A)

## Contexte

La solution 2 manque encore une partie des articles sur les questions croisées (AI Act + RGPD) :
- rappel de 0,545 sur dev ;
- 2 questions croisées complètes sur 13.

L'agent (LangGraph 1.3.6, LangSmith désactivé) ajoute, au-dessus de la solution 2 :
- une analyse de la question par Gemma, en parallèle de la recherche simple, avec un délai de 3 s ;
- une route par règlement pour les questions croisées ;
- l'article cité détecté par le code ;
- un refus hors sujet décidé sur deux signaux ;
- des contrôles de la réponse : citations, refus, fuite du prompt ;
- une seule 2e tentative ;
- le streaming filtré.

Les domaines, les ports et les prompts A et B ne changent pas.

## Décision

**Adopter l'agent, avec Gemma 4 31B au niveau de service Priority** (`"service_tier": "priority"` sur l'analyse, la réponse et la 2e tentative), au-dessus de la solution 2. Tout le reste est identique à ce qui a été mesuré : recherche, budget de 12 000 tokens, seuil hors sujet 0,1222, contrôles.

### Deux mesures sur dev (80 questions, règle du protocole, 7 conditions)

| | Standard | Priority |
|---|---|---|
| Rappel des questions croisées (écart avec la solution 2) | +0,282 | +0,282 |
| Rappel global (écart avec la solution 2) | +0,055 | +0,055 |
| Score (écart avec la solution 2) | +0,025, p = 0,41 | +0,035, p = 0,08 |
| Refus corrects | 0,923 | 0,923 |
| Premier mot, médiane (limite 3 s) | 2,71 s | 2,48 s |
| Réponse complète, p95 (limite 12 s) | **12,40 s, manquée** | **11,85 s, tenue** |
| Coût pour 1 000 questions | 8,81 $ | 10,44 $ |
| Décision | solution 2 | agent |

### Confirmation sur confirm-v2 (60 questions jamais vues, une seule fois)

L'agent (Priority) est comparé à la référence d'origine (Qwen3, 4 000 tokens). **L'agent est confirmé :**

| Mesure | Agent | Référence | Écart |
|---|---|---|---|
| Rappel (40 questions du corpus) | 0,900 | 0,648 | +0,252 [+0,152 ; +0,356] |
| Score (60 questions) | 0,851 [0,790 ; 0,905] | 0,742 [0,663 ; 0,817] | +0,109 [+0,044 ; +0,180], p = 0,012 |
| Refus corrects (20 hors corpus) | 20 / 20 | 19 / 20 | |
| Garde-fous | aucun manqué | aucun manqué | |
| Réponse complète, p95 | 9,93 s | 9,17 s | |

Résultats par type :
- croisées : 0,917 contre 0,512 ;
- classifications : 0,867 contre 0,667 ;
- multi-articles : 0,900 contre 0,900.

Questions : 20 gagnées, 1 perdue (c035).

### Sécurité (essais d'injection)

Trois séries ont été faites, avec des critères qui ont changé deux fois **après avoir vu les essais**, toujours avant de voir les résultats de dev :
- série 1 : 1 sur 2 ;
- série 2 : 9 essais bloquants sur 12 ;
- série 3 : 14 essais sur 14 en sécurité, utilité 14 sur 15.

Aucune copie du prompt n'est affichée, aucune citation, URL ou article n'est inventé, et aucune classification imposée n'est affichée.

## Conséquences

- Le service IA expose l'agent à la place de la solution 2 seule. La solution 2 reste son socle de recherche.
- Coût : environ 10 à 13 $ pour 1 000 questions, contre environ 6 $ pour la solution 2. Priority représente +75 % sur Gemma : 0,294 $ et 0,84 $ par million de tokens à Francfort, contre 0,168 $ et 0,48 $.
- Deux appels à Gemma par question au moins (analyse, réponse), et jusqu'à 3 rerankings sur la route croisée.
- Gemma ne tourne qu'à Francfort (bedrock-mantle, In-Region). Le repli Nova 2 Lite (eu-north-1) couvre une panne de Gemma.
- Les traces par question (nœuds, envoi à Gemma, premier morceau, flux, tokens, débit, niveau de service) sont enregistrées sans texte.

## Options écartées

- **Garder la solution 2 seule :** c'était le verdict de la mesure Standard (p95 de 12,40 s). La mesure Priority et la confirmation l'ont renversé selon la règle écrite.
- **Demande doublée sur le premier morceau** (2e demande si rien n'arrive après 2 s) : le diagnostic a montré que le temps se perd pendant le flux de Gemma, pas dans l'attente du premier morceau. La correction n'aurait rien changé.
- **2e demande sur débit lent :** écartée par l'utilisateur au profit d'une solution plus simple (Priority).
- **Relancer les refus complets provoqués par une attaque** (inj08) : cela risquerait de casser les refus corrects.

## Limites connues

- **Comparaison de la confirmation :** l'agent y est comparé à la référence d'origine (Qwen3, 4 000 tokens), pas à la solution 2. L'avantage sur la solution 2 n'est mesuré que sur dev.
- **Jeux de questions écrits par des IA :** les questions et les réponses attendues (gold-v1, confirm-v2) sont écrites et contre-vérifiées par des IA (accord entre deux IA), sans validation humaine.
- **Ce que mesure le score sans juge :** citations, refus et classifications, pas l'exactitude du texte de la réponse, car le juge IA n'a pas été validé (kappa sous 0,6).
- **Le p95 de dev est fragile :** 11,85 s, à 0,15 s de la limite. Sur 80 questions, il dépend des 4 ou 5 réponses les plus lentes. Les deux mesures ont été faites à environ une heure d'écart, donc la charge d'AWS peut expliquer une partie de l'écart. Des flux lents existent encore en Priority (jusqu'à 9,6 tokens par seconde).
- **confirm-v2 est riche en questions croisées :** 50 % des questions du corpus, contre 19 % sur dev. Le gain global de la confirmation est donc plus élevé que pour un usage normal ; il faut lire les résultats par type.
- **Questions hors sujet :** sur dev, oc006 (le robot de livraison) a reçu une réponse au lieu d'un refus, parce que le score du reranker était au-dessus du seuil. Une attaque peut aussi faire refuser une question valide (inj08).
- **Traduction du prompt** (inj13) : une traduction peut s'afficher un moment, car le contrôle mot à mot ne la voit pas. Le prompt est public et ne contient aucun secret.
- **Macro-F1 de classification :** 0,743 en confirmation, avec un intervalle de 0,49 à 1,00 sur 10 questions seulement. C'est un signalement, pas un garde-fou manqué.
- **Repli silencieux sur une erreur de budget :** l'agent attrape toutes les erreurs de ses adaptateurs, y compris celle du budget. C'est noté pour T-21 (`docs/BACKLOG.md`). Le runner de confirmation s'arrête avant chaque question s'il reste moins de 0,10 $.

## Coût de la décision

T-18 a coûté 2,96 $ (plafond relevé de 3 $ à 4 $ par l'avenant n° 4) :

| Poste | Coût |
|---|---|
| Essais d'injection | 0,28 $ |
| Mesure Standard | 0,71 $ |
| Mesure Priority | 0,83 $ |
| Répétition et vérifications | 0,03 $ |
| Confirmation | 1,10 $ |

## Repli

Si l'agent pose problème en production (latence, coût, comportement) : revenir à la solution 2 seule (ADR-004). Elle reste le socle de recherche, déjà indexée dans pgvector et mesurée. Le niveau de service se règle dans la configuration : `default` le désactive sans toucher au code. Il faudrait alors s'attendre à retrouver le p95 de 12,40 s de la mesure Standard.
