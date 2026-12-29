# Phase 3 : calibrage du juge

Tous les accords ci-dessous sont des **accords entre deux IA** : l'annotateur est Claude
(Opus 5.6), à l'aveugle, sans relecture humaine. Le jeu de test a lui aussi été écrit par
Claude, donc annotateur et éléments attendus ne sont pas indépendants. Les échantillons de
30 réponses sont équilibrés exprès (moitié bonnes, moitié mauvaises selon le juge v1).

Aucun score par modèle n'a été calculé ni vu à ce stade.

## 1. Juge v1 : échec

DeepSeek v3.2, juge groupé, consignes courtes (protocole `phase3_generation.yaml`). Lot 1 :
30 réponses, 10 par LLM, 5 par prompt, notées oui / non par réponse entière.

| Calcul | Question | n | Kappa [IC 95 %] | Accord brut [IC 95 %] |
|---|---|---:|---|---|
| Principal | Fidélité | 30 | **0,05** [−0,29 ; 0,41] | 0,60 [0,42 ; 0,75] |
| Principal | Complétude | 27 | **0,51** [0,24 ; 0,78] | 0,74 [0,55 ; 0,87] |
| Ligne « Classification » non comptée | Fidélité | 30 | 0,26 [−0,13 ; 0,63] | 0,73 [0,56 ; 0,86] |
| Hors corpus exclus | Complétude | 27 | 0,51 (identique : le juge ne note pas ces 3 réponses) | 0,74 |

Seuil exigé : 0,6. Causes principales : le juge ne traitait pas la ligne « Classification »
comme une affirmation, rejetait les applications au cas posé, acceptait des connaissances
extérieures et comptait comme présents des éléments incomplets (délais, qualificatifs).

## 2. Corrections de mesure (avant tout score)

- Refus : variantes « ne contiennent pas / aucune … », « ne mentionnent pas », « ne
  précisent pas »… reconnues. 9 réponses changent, toutes hors corpus : 8 deviennent des
  refus complets, 1 un refus partiel.
- Citations `[8a]`, `[1.d]`, `[3(b)]` lues comme `[8]`, `[1]`, `[3]`.
- Nouvelle mesure rapportée : classification ajoutée alors que la question n'en demande pas.

## 3. Juge v2 : mise au point sur le lot 1

Consignes communes au juge et à l'annotateur (`phase3_judge_v2.yaml`). Le juge cite, pour
chaque élément attendu, le passage de la réponse qui le prouve ; le code vérifie que ce
passage figure dans la réponse, sinon l'élément est absent. Ligne « Classification »
retirée avant le jugement. Une seule nouvelle demande si la sortie est inutilisable.
Références : fidélité = variante « Classification non comptée » ; complétude = notes telles
quelles.

| Juge | Prompt | Kappa fidélité [IC] | Kappa complétude [IC] | Coût |
|---|---|---|---|---:|
| Qwen3 235B A22B 2507 | v2.0 | 0,44 [0,00 ; 0,84] | 0,43 [0,12 ; 0,71] | 0,047 $ |
| Qwen3 235B A22B 2507 | v2.1 | 0,44 [0,00 ; 0,84] | 0,51 [0,24 ; 0,78] | 0,048 $ |
| **DeepSeek v3.2** | **v2.0** | **0,52** [−0,03 ; 0,89] | **0,47** [0,12 ; 0,78] | 0,145 $ |
| DeepSeek v3.2 | v2.1 | 0,36 [−0,10 ; 0,76] | 0,63 [0,35 ; 0,92] | 0,149 $ |

Règle fixée d'avance : meilleur min(kappa fidélité, kappa complétude), puis le moins cher.
Retenu : **DeepSeek v3.2, prompt v2.0**. Aucune version n'atteint 0,6 sur le lot 1. Les IC
sont très larges : il n'y a que 6 « non » en fidélité. Deux versions sur trois ont été
utilisées ; une troisième aurait surtout ajusté le juge au bruit de 30 réponses.

Limite à noter pour Qwen : sa famille est déjà présente dans le projet (embeddings de la
phase 1, pour la recherche seulement). Il n'est pas retenu à cause de ses kappas, pas de sa
famille.

## 4. Vérification sur le lot 2 (préparée, pas encore notée)

- 30 réponses jamais notées : 10 par LLM, 5 par prompt, 15 bonnes et 15 mauvaises selon le
  juge v1 ; ni refus complet, ni question hors corpus, ni réponse du lot 1.
- 173 affirmations (découpage du juge retenu, affiché sans son avis) et 116 éléments
  attendus, notés un par un.
- Critère fixé d'avance : kappa ≥ 0,6 sur les affirmations ET sur les éléments, IC 95 % par
  bootstrap sur les réponses ; kappa par réponse entière à titre indicatif.
- Si la vérification échoue : on arrête d'ajuster le juge ; la décision se fait sur les
  mesures sans juge (citations, refus, macro-F1) ; les notes du juge restent indicatives.

## 5. Coûts

| Poste | Coût |
|---|---:|
| Campagne (génération + juge v1) et essai | 2,49 $ |
| Mise au point du juge v2 et préparation du lot 2 (plafond 0,60 $) | 0,55 $ |
| **Total phase 3** | **3,04 $** |
