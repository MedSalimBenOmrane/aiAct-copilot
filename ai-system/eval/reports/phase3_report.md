# Phase 3 : LLM × prompts (rapport)

- Dates : 2026-12-28 (campagne), 2026-12-29 (calibrage du juge, décision)
- Protocoles :
  - `config/phase3_generation.yaml` et `phase3_generation.lock.json` (verrouillé avant la campagne) ;
  - `config/phase3_judge_v2.yaml` et `phase3_judge_v2.lock.json` (juge v2) ;
  - `config/phase3_fallback.yaml` (règle de secours, commitée avant le kappa du lot 2).
- Calibrage détaillé : `eval/reports/phase3_judge_calibration.md`
- Archive : `eval/archives/phase3_dev.tar.gz` (réponses, verdicts, notes)

**Tous les accords mesurés ici sont des accords entre deux IA.** Aucune validation humaine.

## 1. Résultat

**Gagnant : Gemma 4 31B avec le prompt A (libre)**, selon la règle de secours (sans juge),
car le juge n'a pas été validé.

- Score de secours : 0,754 [0,688 ; 0,816] sur les 80 questions de dev.
- Deuxième : Gemma 4 31B, prompt B. Écart −0,027 [−0,092 ; +0,034], p Holm = 0,33.
  L'écart n'est pas significatif et reste sous 0,03 : égalité. Départage par les refus à
  tort : 0 sur 67 pour A, 2 sur 67 pour B.
- Tous les autres couples éligibles sont significativement moins bons (p Holm ≤ 0,021).

## 2. Ce qui a été fait

1. **Candidats** (fournis par l'utilisateur) : Ministral 3 14B (Irlande), Nova 2 Lite
   (profil UE, Stockholm), Gemma 4 31B (Francfort, point d'accès bedrock-mantle). Claude
   Haiku 5.5 retiré (jeu de test écrit par Claude) ; Mistral Large 3 écarté faute de source
   AWS dans l'UE.
2. **Prompts** : A (libre, structuré) et B (strict : une citation par phrase). Température
   0, 800 tokens au plus, mêmes passages figés (Cohere Rerank 3.5, 4 000 tokens).
3. **Protocole verrouillé** avant tout appel : poids 0,40 couverture / 0,40 fidélité /
   0,20 précision des citations, garde-fous, règle de décision.
4. **Campagne** : 480 réponses (3 × 2 × 80), juge v1 DeepSeek v3.2 (groupé), 2,41 $.
   Aucune erreur d'API ; une sortie du juge inutilisable (g068, Ministral B).
5. **Calibrage du juge : échec** (section 3).
6. **Corrections de mesure** faites avant tout score : variantes de refus, citations
   `[8a]` / `[1.d]`, classifications non demandées mesurées.
7. **Décision** par la règle de secours, fixée et commitée avant le kappa du lot 2.

## 3. Calibrage du juge : deux échecs

| Étape | Juge | Unité | Kappa [IC 95 %] | Accord brut [IC 95 %] |
|---|---|---|---|---|
| v1, lot 1 | DeepSeek v3.2 | fidélité (réponse) | **0,05** [−0,29 ; 0,41] | 0,60 [0,42 ; 0,75] |
| v1, lot 1 | DeepSeek v3.2 | complétude (réponse) | **0,51** [0,24 ; 0,78] | 0,74 [0,55 ; 0,87] |
| v2, mise au point lot 1 | DeepSeek v3.2, v2.0 (retenu) | fidélité / complétude | 0,52 / 0,47 | 0,87 / 0,74 |
| v2, lot 2 | DeepSeek v3.2, v2.0 | **173 affirmations** | **0,30** [0,06 ; 0,52] | 0,82 [0,76 ; 0,87] |
| v2, lot 2 | DeepSeek v3.2, v2.0 | **116 éléments attendus** | **0,43** [0,23 ; 0,60] | 0,73 [0,65 ; 0,80] |
| v2, lot 2 (indicatif) | | fidélité (réponse) | 0,40 [0,11 ; 0,69] | 0,70 |
| v2, lot 2 (indicatif) | | complétude (réponse) | 0,79 [0,53 ; 1,00] | 0,90 |

- **v1** : consignes courtes. Le juge ne comptait pas la ligne « Classification », refusait
  les applications au cas posé, acceptait des connaissances extérieures et des éléments
  incomplets.
- **v2** : consignes communes au juge et à l'annotateur, preuve citée et vérifiée par le
  code pour chaque élément attendu, une seule nouvelle demande en cas de sortie
  inutilisable. Comparaison DeepSeek v3.2 / Qwen3 235B A22B 2507, deux versions du prompt ;
  le meilleur min(kappa) a été retenu (voir le rapport de calibrage).
- **Vérification sur 30 réponses jamais notées** : critère fixé d'avance, kappa ≥ 0,6 sur
  les affirmations ET sur les éléments. **Échec** (0,30 et 0,43). Le juge n'est plus
  ajusté ; le jugement v2 complet n'a pas été lancé.
- L'accord brut est élevé (0,82 sur les affirmations) mais le kappa faible : la plupart des
  affirmations sont soutenues, et les deux IA ne s'accordent pas sur les rares qui ne le
  sont pas (exemples extérieurs, numéros d'article faux, exceptions déformées).

## 4. Tableau des 6 couples (règle de secours)

Score de secours par question : F1 des citations au niveau de l'article (considérants
exclus) ; classification : moyenne de ce F1 et de la classification exacte ; refus à tort :
0 ; hors corpus : 1 si refus complet, sinon 0. Coût : génération seule, réel.

| Couple | Score [IC 95 %] | F1 cit. | Préc. cit. | Cit. valides | Refus corrects | Refus à tort | Refus partiels | Macro-F1 [IC 95 %] | Coupées | Latence méd. / p95 | $ / 1 000 q |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| **Gemma 4 31B / A** | **0,754** [0,688 ; 0,816] | 0,73 | 0,78 | 1,00 | 0,85 | 0,00 | 0,03 | 0,72 [0,52 ; 0,98] | 0,00 | 2,8 / 6,8 s | 0,86 |
| Gemma 4 31B / B | 0,728 [0,652 ; 0,798] | 0,72 | 0,85 | 0,98 | 0,85 | 0,03 | 0,03 | 0,74 [0,59 ; 0,96] | 0,00 | 1,4 / 3,9 s | 0,81 |
| Nova 2 Lite / A | 0,685 [0,613 ; 0,755] | 0,65 | 0,70 | 0,98 | 1,00 | 0,04 | 0,00 | 0,46 [0,28 ; 0,79] ⚑ | 0,01 | 1,9 / 3,6 s | 2,42 |
| Nova 2 Lite / B | 0,651 [0,573 ; 0,728] | 0,60 | 0,71 | 1,00 | 0,85 | 0,01 | 0,00 | 0,70 [0,49 ; 0,94] | 0,00 | 1,2 / 2,0 s | 1,98 |
| Ministral 3 14B / B | 0,624 [0,541 ; 0,706] | 0,66 | 0,75 | 1,00 | 0,92 | 0,13 | 0,03 | 0,56 [0,25 ; 0,78] | 0,00 | 0,9 / 1,8 s | 1,06 |
| Ministral 3 14B / A ✗ | 0,567 [0,488 ; 0,643] | 0,59 | 0,59 | 0,89 | 0,69 | 0,04 | 0,14 | 0,51 [0,21 ; 0,74] | 0,21 | 3,7 / 5,5 s | 1,13 |

Classifications ajoutées sans être demandées : Gemma A 53 %, Gemma B 45 %, Nova A 44 %,
Nova B 49 %, Ministral B 24 %, Ministral A 15 % (des 80 réponses).

**Garde-fous manqués**
- Ministral 3 14B / A, **exclu** : refus corrects 0,69 (< 0,80), citations valides 0,89
  (< 0,90), réponses coupées 21 % (> 5 %).
- Nova 2 Lite / A, **signalé** (pas exclu) : macro-F1 0,46 sous 0,50, mais borne haute de
  l'IC à 0,79.

**Comparaisons au meilleur** (Wilcoxon apparié, Holm ; écart moyen [IC 95 % bootstrap apparié])

| Couple | Écart | p Holm | Significatif |
|---|---|---:|---|
| Gemma 4 31B / B | −0,027 [−0,092 ; +0,034] | 0,325 | non (égalité, < 0,03) |
| Nova 2 Lite / A | −0,069 [−0,137 ; +0,001] | 0,021 | oui |
| Nova 2 Lite / B | −0,103 [−0,170 ; −0,037] | 0,006 | oui |
| Ministral 3 14B / B | −0,130 [−0,201 ; −0,063] | 0,004 | oui |

## 5. Par type de question (score de secours moyen)

| Couple | Classification (17) | Factuelle (16) | Multi-articles (14) | Croisée AI Act / RGPD (13) | Définition (7) | Hors corpus (13) |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 31B / A** | 0,72 | 0,87 | 0,77 | 0,47 | 0,88 | 0,85 |
| Gemma 4 31B / B | 0,69 | 0,80 | 0,72 | 0,52 | 0,83 | 0,85 |
| Nova 2 Lite / A | 0,52 | 0,78 | 0,72 | 0,42 | 0,70 | 1,00 |
| Nova 2 Lite / B | 0,63 | 0,85 | 0,60 | 0,38 | 0,52 | 0,85 |
| Ministral 3 14B / B | 0,38 | 0,80 | 0,59 | 0,38 | 0,76 | 0,92 |
| Ministral 3 14B / A | 0,43 | 0,68 | 0,62 | 0,33 | 0,71 | 0,69 |

Les questions croisées (AI Act et RGPD) restent les plus difficiles pour tous les couples.

## 6. Trois erreurs du gagnant

1. **g046 (classification)** : un programme qui applique pas à pas un barème écrit par des
   juristes n'est pas un système d'IA (art. 3, § 1 ; considérant 12). Gemma le classe
   « haut risque » en s'appuyant sur l'annexe III et l'art. 6, § 3–4.
2. **oc012 (hors corpus)** : refus annoncé (« ne permettent pas de répondre »), puis
   « Toutefois, le considérant 29… » : réponse quand même sur un point m) qui n'existe pas.
   Refus partiel, compté faux hors corpus.
3. **g081 (multi-articles)** : bonne conclusion (une étude unique ne suffit pas), mais
   mauvaise base : analyse d'impact du déployeur (art. 27) au lieu du système de gestion
   des risques continu (art. 9) et de la surveillance après commercialisation (art. 72).

## 7. Notes du juge v1 : indicatif, juge non validé

Composite (0,40 couverture + 0,40 fidélité + 0,20 précision), 66 questions du corpus, g068
exclue pour les six couples (sortie du juge inutilisable). **Ces chiffres ne décident de
rien** : le juge a échoué au calibrage.

| Couple | Composite | Couverture | Fidélité |
|---|---:|---:|---:|
| Gemma 4 31B / A | 0,797 | 0,75 | 0,86 |
| Gemma 4 31B / B | 0,774 | 0,66 | 0,93 |
| Nova 2 Lite / B | 0,730 | 0,69 | 0,81 |
| Ministral 3 14B / B | 0,708 | 0,78 | 0,89 |
| Nova 2 Lite / A | 0,700 | 0,77 | 0,72 |
| Ministral 3 14B / A | 0,700 | 0,81 | 0,75 |

Le classement de tête est le même qu'avec la règle de secours (Gemma A, puis Gemma B).

## 8. Coûts

| Poste | Coût réel |
|---|---:|
| Essai de contrôle | 0,08 $ |
| Campagne : génération et juge v1 | 2,41 $ |
| Juge v2 : mise au point et lot 2 | 0,55 $ |
| **Total phase 3** (plafond 10 $) | **3,04 $** |

Répartition, essai compris : génération 0,67 $ (Ministral 0,18 $, Nova 0,36 $, Gemma 0,14 $), juge v1 1,82 $.

Les tokens de Ministral, Nova et DeepSeek concordent exactement avec CloudWatch. Gemma
(bedrock-mantle) n'apparaît pas dans CloudWatch : coût tiré de l'usage renvoyé par Bedrock,
à confirmer sur la facture.

## 9. Limites

- Les passages évalués viennent de la recherche en mémoire ; en production, pgvector donne
  parfois un ordre un peu différent (99,8 % de la fenêtre du reranker identique, T-14).
  Écart accepté ; le test final (T-20) passera par pgvector.
- **Jeu de test écrit par Claude, annotations faites par Claude** (Opus 5.6), à l'aveugle
  mais sans relecture humaine : **aucune validation humaine**. Les éléments attendus et
  l'annotateur ne sont pas indépendants.
- L'annotateur du lot 2 connaissait les désaccords du lot 1 et a fixé trois précisions
  d'interprétation (faux numéro d'article = non soutenu, etc.) avant de comparer.
- Échantillons de calibrage de 30 réponses, **équilibrés exprès** (moitié bonnes, moitié
  mauvaises selon le juge v1) : les kappas ne décrivent pas la distribution réelle.
- **Juge non validé** : la décision repose sur des mesures sans juge, qui ne vérifient ni
  la fidélité ni la couverture du contenu. Une réponse peut bien citer et mal raisonner
  (erreur 3 ci-dessus).
- Le F1 des citations dépend de la liste d'unités attendues du jeu de test.
- **Claude Haiku 5.5 retiré** (biais de famille avec le jeu de test).
- **Fin de vie de Ministral 3 14B** : 2027-04-25 (« legacy » dès 2026-10-25). Sans effet
  sur le choix, mais à noter si on le reconsidère.
- Qwen3 235B, testé comme juge, est de la même famille que les embeddings de la phase 1.
- Une seule répétition à température 0 ; 80 questions de dev. Le jeu de test (40) n'a pas
  servi : il est réservé au rapport final.
