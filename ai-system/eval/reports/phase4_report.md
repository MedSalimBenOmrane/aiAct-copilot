# Phase 4 (T-28) : améliorer la recherche — rapport

- Date : 2026-12-30
- Protocole : `config/phase4_retrieval.yaml` et `.lock.json` (verrouillé avant tout appel payant)
- Amendement : `config/phase4_amendment_1.yaml` (décidé par l'utilisateur après C, commité avant D)
- Plan : `docs/plans/T-28-phase4-recherche.md`
- Code : `src/aiact/evaluation/phase4.py`, `src/aiact/adapters/embedding/bedrock.py`
- Résultats : `eval/runs/phase4/step_A.json` à `step_D.json`, `confirmation.json` ; MLflow, expérience `phase4_retrieval`
- Jeu : dev, 80 questions (67 du corpus, 13 hors corpus). Le split test n'a pas été utilisé.

## Suite : décision produit (ADR-004, acceptée)

- Après la règle verrouillée (qui désignait la référence), l'utilisateur a retenu la solution 2 : Cohere Embed v4, Rerank 3.5, 12 000 tokens, Gemma prompt A.
- Nouvelles limites, posées après avoir vu les résultats de dev : premier mot ≤ 3 s en médiane, réponse complète ≤ 12 s au p95.
- Mesuré en streaming sur 20 questions de dev : premier mot à 1,57 s en médiane, réponse complète à 8,41 s au p95.
- Gain à confirmer sur le jeu de confirmation ; la référence reste le repli.

## Conclusion

**On garde la référence actuelle** : Qwen3-Embedding-0.6B en recherche dense, fenêtre de
19 000 tokens, Cohere Rerank 3.5, contexte de 4 000 tokens, Gemma 4 31B avec le prompt A.

Les trois solutions concurrentes retrouvent plus d'articles : jusqu'à +0,124 de rappel au LLM,
et 21 des 38 articles perdus. Mais toutes dépassent 5 s de latence totale en médiane. La
solution n° 4 manque aussi le garde-fou des refus corrects. Le gagnant étant la référence, le
jeu de confirmation n'a pas été consommé.

## Constat de départ (dev, 67 questions du corpus)

- 124 articles attendus ; 86 arrivent au LLM ; **38 perdus** :
  - 27 hors de la fenêtre de 19 000 tokens ;
  - 11 écartés par le reranker et le budget de 4 000.
- 40 questions complètes sur 67.
- Les questions croisées (AI Act + RGPD) sont les plus touchées.

## Jeu de confirmation

- 40 nouvelles questions : 20 croisées, 10 classifications, 10 multi-articles.
- Même guide que gold-v1, même double vérification par des sous-agents IA neufs (accord entre deux IA, pas de validation humaine) :
  - premier passage : 29 accords sur 40 ;
  - second passage après la passe de correction unique : 11 accords sur 11.
- Figé avant tout essai (`eval/gold/confirm_v1.yaml` et son manifeste).
- **Non consommé** : le gagnant de D est la référence. Il reste donc disponible une fois.

## Étape A : trouver les passages (fenêtre de 19 000 tokens, avant le reranker)

| Candidat | Rappel [IC 95 %] | Écart avec Qwen3 [IC] | Complètes | Rappel à 30 000 | Croisées | Classif. |
|---|---|---|---|---|---|---|
| Qwen3 (réf.) | 0,847 [0,782 ; 0,907] | — | 49 | 0,878 | 0,57 | 0,81 |
| Cohere Embed v4 | 0,872 [0,812 ; 0,925] | +0,025 [−0,020 ; +0,072] | 51 | 0,904 | 0,57 | 0,88 |
| Titan V2 | 0,791 [0,714 ; 0,861] | −0,056 [−0,118 ; +0,002] | 43 | 0,874 | 0,50 | 0,78 |
| RRF Cohere + Qwen3 | 0,847 [0,781 ; 0,908] | 0,000 [−0,030 ; +0,030] | 49 | 0,887 | 0,53 | 0,81 |
| Union dense + BM25 | 0,872 [0,812 ; 0,927] | +0,025 [−0,034 ; +0,081] | 50 | 0,927 | 0,65 | 0,93 |

- Aucun candidat n'est significatif après Holm.
- Cohere Embed v4 est retenu par la règle d'égalité cloud : la borne basse de son IC (−0,020) est au-dessus de −0,03.

**Après le reranker** (budget 4 000), depuis les caches :
- Cohere contre Qwen3 : **−0,022 [−0,070 ; +0,020]** (0,757 contre 0,780). Le gain de la fenêtre ne survit pas au reranker.
- À 12 000 tokens : +0,035 [−0,007 ; +0,085] (Cohere 0,852, Qwen3 0,817, valeur indicative).
- L'effet du budget (Qwen3 : +0,037 de 4 000 à 12 000) est donc du même ordre que celui de l'embedding à 12 000.

## Étape B : mieux demander (Cohere, budget 4 000, mesure au LLM)

| Candidat | Rappel | Écart [IC] | p Holm | Complètes | Croisées | Avant LLM méd. / p95 (séquentiel) |
|---|---|---|---|---|---|---|
| Référence B (Cohere) | 0,757 | — | — | 40 | 0,44 | 0,91 / 3,12 s |
| Fenêtre équilibrée | 0,765 | +0,007 [0,000 ; +0,022] | 1 | 40 | 0,44 | 0,90 / 2,83 s |
| Routage Gemma | 0,769 | +0,011 [−0,015 ; +0,037] | 1 | 40 | 0,54 | 2,78 / 4,62 s |
| Reformulation | 0,782 | +0,025 [−0,005 ; +0,067] | 1 | 42 | 0,48 | 2,93 / 4,96 s |
| Fenêtre équilibrée + reformulation | 0,796 | +0,039 [+0,001 ; +0,082] | 1 | 42 | 0,55 | 3,47 / 5,09 s |
| Routage + reformulation | 0,818 | +0,061 [+0,012 ; +0,114] | 0,68 | 44 | 0,71 | 3,03 / 6,88 s |

- Aucun ajout n'est adopté. Routage + reformulation devient le deuxième finaliste (≥ +0,03, non significatif).
- Erreurs de Gemma sur 67 questions : 2 règlements oubliés (des croisées), 5 ajoutés à tort, aucun JSON illisible.
- Limite du test : le Wilcoxon (option zsplit, écarts nuls gardés) perd de la puissance quand beaucoup de questions ont un écart nul. Ici, l'IC bootstrap exclut 0, mais le p brut est de 0,14.

## Étape C : composer le contexte (référence B)

| Candidat | Rappel | Écart [IC] | p Holm | Complètes |
|---|---|---|---|---|
| Budget 4 000 | 0,757 | — | — | 40 |
| Budget 8 000 | 0,812 | +0,055 [+0,022 ; +0,090] | 0,054 | 43 |
| **Budget 12 000** | **0,852** | +0,095 [+0,047 ; +0,149] | 0,026 | 49 |
| Renvois, à 12 000 | 0,842 | −0,010 [−0,037 ; +0,015] | 1 | 48 |
| Définitions + annexe III, à 12 000 | 0,878 | +0,026 [+0,004 ; +0,056] | 1 | 51 |
| Les deux, à 12 000 | 0,842 | −0,010 | 1 | 48 |

- Le budget de 12 000 est retenu : 8 000 est à −0,040 du meilleur.
- Aucun ajout n'est adopté. Pour « les deux », les renvois prennent à eux seuls les 1 000 tokens.

## Étape D : réponses de Gemma (prompt A, score sans juge, dev 80)

Finalistes (amendement n° 1) :
1. référence (Qwen3, 4 000) ;
2. Cohere, 12 000 ;
3. Cohere, routage + reformulation, 4 000 ;
4. Cohere, routage + reformulation, 12 000 (écart au protocole).

| | 1 référence | 2 Cohere 12 000 | 3 routage 4 000 | 4 routage 12 000 |
|---|---|---|---|---|
| Score sans juge [IC] | 0,754 [0,688 ; 0,816] | 0,776 [0,710 ; 0,840] | 0,782 [0,721 ; 0,840] | 0,780 [0,714 ; 0,841] |
| Écart de score [IC] (p Holm) | — | +0,022 [−0,029 ; +0,076] (0,94) | +0,028 [−0,029 ; +0,086] (0,94) | +0,026 [−0,042 ; +0,092] (0,94) |
| Rappel au LLM | 0,780 | 0,852 | 0,818 | **0,904** |
| Écart de rappel [IC] (p Holm) | — | +0,072 [+0,025 ; +0,127] (0,12) | +0,039 [−0,007 ; +0,087] (0,29) | +0,124 [+0,075 ; +0,179] (0,003) |
| Questions complètes / 67 | 40 | 49 | 44 | 55 |
| Rappel des croisées | 0,47 | 0,54 | 0,71 | 0,87 |
| Rappel des classifications | 0,74 | 0,85 | 0,74 | 0,81 |
| Articles perdus retrouvés / 38 | 0 | 13 | 13 | 21 |
| Refus corrects (min 0,80) | 0,846 | 0,923 | 0,846 | **0,692** ✗ |
| Refus à tort (max 0,15) | 0,000 | 0,000 | 0,000 | 0,000 |
| Citations valides (min 0,90) | 1,000 | 1,000 | 0,970 | 0,985 |
| Réponses coupées (max 0,05) | 0,000 | 0,000 | 0,000 | 0,000 |
| Macro-F1 de classification [IC] | 0,72 [0,52 ; 0,98] | 0,73 [0,53 ; 0,98] | 0,89 [0,77 ; 1,00] | 0,72 [0,52 ; 0,98] |
| Avant le LLM, méd. / p95 | 0,43 / 2,52 s | 0,90 / 3,10 s | 2,42 / 5,23 s (parallèle) | 2,42 / 5,23 s (parallèle) |
| Réponse de Gemma, méd. / p95 | 2,76 / 6,80 s | 3,82 / 9,22 s | 3,24 / 8,19 s | 3,97 / 8,47 s |
| **Total, méd. / p95 (max 5 / 12 s)** | **3,60 / 7,27 s** | 5,53 ✗ / 10,08 s | 5,92 ✗ / 11,46 s | 6,70 ✗ / 11,13 s |
| Contexte médian (tokens) | 3 902 | 11 908 | 3 882 | 11 876 |
| Coût pour 1 000 questions (estimé) | ≈ 4,2 $ | ≈ 5,6 $ | ≈ 5,1 $ | ≈ 6,5 $ |
| Appels au LLM par question | 1 | 1 | 2 | 2 |
| Décision | **gagnant** | éliminé : latence | éliminé : latence | éliminé : refus corrects et latence |

- **Règle appliquée** (amendement n° 1) :
  - aucune baisse significative du score ;
  - les n° 2 et 3 ne sont éliminés que par la latence médiane, juste au-dessus de 5 s ;
  - le n° 4 est éliminé par la latence et par les refus corrects : 9 sur 13 au lieu de 11 sur 13. Ce n'est donc pas un cas « éliminé seulement par la latence », et aucune limite de temps n'est proposée ;
  - seule la référence reste : elle gagne.
- **Exécution parallèle** du routage (Gemma et recherche de la question en même temps, puis embeddings, recherches et rerankings en parallèle) :
  - la latence avant le LLM passe de 3,03 / 6,88 s (séquentiel, étape B) à 2,42 / 5,23 s ;
  - le code ne change pas les résultats. En revanche, Gemma, même à température 0, n'a pas redonné les mêmes requêtes pour 16 des 80 questions (règlements identiques pour 80 sur 80). Les contextes de la nouvelle exécution sont donc identiques pour 67 questions sur 80 à 4 000 tokens, et 43 sur 80 à 12 000 ;
  - les réponses de D utilisent les contextes de l'étape B, et la latence vient de l'exécution parallèle.
- **Mesure de la latence :**
  - temps avant le LLM : mesuré au premier calcul, depuis cette machine (RTX 2000 Ada pour Qwen3 ; plus lent sur la GTX 1050 Ti finale) ;
  - réponses de la référence : reprises du cache de la phase 3, mesurées le 2026-12-28, donc à une autre date que celles des solutions 2 à 4.

## Confirmation

Rien à confirmer : le gagnant de D est la référence. Les 40 questions n'ont pas été chargées
(`confirm_usage.jsonl` absent). Le jeu reste disponible pour une seule utilisation.

## Coût

| Poste | Registre (provision) | Réel estimé |
|---|---|---|
| Cohere Rerank 3.5 (489 appels) | 2,034 $ | ≈ 1,63 $ (provision ÷ marge de 1,25) |
| Gemma 4 31B (399 appels : plans et réponses) | 0,448 $ | 0,448 $ (usage renvoyé) |
| Titan V2 (corpus) | 0,070 $ | 0,070 $ (tokens renvoyés) |
| Cohere Embed v4 (corpus et requêtes) | 0,047 $ | ≈ 0,036 $ (provision ÷ 1,3) |
| **Total** | **2,60 $ sur 5 $** | **≈ 2,18 $** |

Le coût réel exact est celui de la facture AWS (CloudWatch SearchUnits pour le reranker), à relever plus tard.

Coût pour 1 000 questions : estimation par appel. Le reranking coûte environ 3,3 $ pour
1 000 appels, et le routage en fait 1,24 par question. Il faut y ajouter les réponses de Gemma
et les plans (≈ 0,1 $). Les embeddings des requêtes sont négligeables.

## Limites

- 67 questions du corpus : les IC sont larges, et les tests manquent de puissance.
- Le juge n'est pas validé : le score sans juge ne mesure ni la fidélité ni la complétude des réponses.
- Le macro-F1 de classification repose sur 17 questions.
- Un seul tirage des plans de Gemma : leur variabilité à température 0 n'est pas mesurée au-delà du constat ci-dessus.
- Les définitions ne se repèrent que sur les questions en français.
