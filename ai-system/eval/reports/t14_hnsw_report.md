# T-14 : index HNSW ou recherche exacte (pgvector)

- Ticket : T-14 (fermé)
- Date : 2026-12-29
- Commande : `uv run python -m aiact.evaluation.ann_check` (aucun appel payant)
- Résultats bruts : `eval/runs/t14/hnsw_vs_exact.json` (non versionné)

## Ce qui a été mesuré

- Index de production (ADR-002) : paragraph_header, 384 tokens, Qwen3-Embedding-0.6B,
  recherche dense. **1 753 passages**, vecteurs de dimension 1 024, lus dans le cache local.
  L'index a été chargé dans pgvector à cette occasion (la table était vide).
- 80 questions de dev, vecteurs de requête lus dans le cache.
- Recherche exacte de pgvector (parcours complet) face à un index HNSW (pgvector 0.8.0,
  m = 16, ef_construction = 64 par défaut), pour `hnsw.ef_search` = 40, 100, 200 et 400.
- Rappel des mêmes passages que la recherche exacte : aux 10 et 20 premiers, et sur la
  **fenêtre envoyée au reranker** (19 000 tokens, 200 passages au plus ; 96,5 passages en
  médiane). C'est la fenêtre qui compte : Cohere réordonne ensuite ces passages.
- Latence par requête, mesurée depuis Python sur la base locale (Docker).

## Résultats

| Recherche | Passages renvoyés | Mêmes passages @10 | @20 | Fenêtre du reranker (moyenne / min) | Fenêtre identique | Latence méd. / p95 |
|---|---:|---:|---:|---|---:|---|
| **Exacte** | 200 | 1 | 1 | 1 / 1 | 80 / 80 | **5,4 / 8,7 ms** |
| HNSW, ef_search 40 | 40 | 0,990 | 0,991 | 0,413 / 0,31 | 0 / 80 | 1,3 / 2,6 ms |
| HNSW, ef_search 100 | 100 | 0,998 | 0,998 | 0,970 / 0,78 | 36 / 80 | 1,6 / 2,6 ms |
| HNSW, ef_search 200 | 200 | 1 | 0,999 | 0,999 / 0,98 | 73 / 80 | 2,3 / 4,0 ms |
| HNSW, ef_search 400 | 200 | 1 | 0,999 | 1,000 / 0,99 | 77 / 80 | 3,0 / 4,8 ms |

Index HNSW : construit en 0,44 s, 14 Mo.

**Piège rencontré.** Sur une table aussi petite, PostgreSQL n'utilise pas l'index HNSW :
il préfère un parcours de la clé primaire puis un tri, ce qui revient à la recherche exacte
(une première mesure, faussement parfaite, l'a montré : ef_search = 40 renvoyait encore 200
passages). Il faut couper `enable_seqscan`, `enable_bitmapscan` et `enable_sort` ; le script
vérifie désormais le plan et refuse de mesurer sinon.

## Recommandation

**Garder la recherche exacte.**
- Le gain de HNSW est de 3 ms par question, négligeable face au reranker et au LLM
  (plusieurs secondes).
- Avec la valeur par défaut (ef_search = 40), HNSW ne renvoie que 40 passages : la fenêtre
  du reranker serait amputée de près de 60 %. Il faudrait ef_search ≥ 200 et forcer le
  planificateur, pour un résultat encore légèrement différent (7 questions sur 80).
- À reconsidérer seulement si le corpus grossit beaucoup (au-delà de quelques centaines de
  milliers de passages).

## Écart découvert : pgvector exact face à la recherche en mémoire

La recherche exacte de pgvector et la recherche en mémoire des phases 1 à 2c (numpy, qui a
produit les passages figés de la phase 3) ne donnent pas exactement le même ordre :

| Comparaison sur les 80 questions | Résultat |
|---|---:|
| Même ordre des 20 premiers | 39 |
| Mêmes 20 premiers (ordre libre) | 76 |
| Part de la fenêtre du reranker retrouvée | 99,8 % |

Cause probable : des quasi-égalités de score, départagées différemment par les deux calculs
en float32. L'effet est faible, puisque Cohere réordonne la fenêtre, mais le docstring de
`PgVectorStore` (« exactement les mêmes résultats ») n'est vrai que sur le petit jeu du test.
Piste, à décider : récupérer un peu plus de passages dans pgvector, puis refaire le tri en
Python avec le même calcul qu'en évaluation.
