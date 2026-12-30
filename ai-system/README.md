# ai-system

Service IA d'AI Act Copilot : RAG sur l'AI Act (32024R1689) et le RGPD (32016R0679), version française officielle, avec une évaluation en trois phases (indexation et recherche, puis reranker, puis génération).

## Architecture hexagonale

- `src/aiact/domain/` : cœur pur, sans dépendance externe. Il contient les modèles, les identifiants d'unités juridiques (`legal.py`), les ports, le pipeline, la sélection sous budget, le garde-fou et l'abstention bilingue.
- `src/aiact/domain/ports.py` : cinq ports, un par famille de candidats comparés (Chunker, Embedder, Retriever, Reranker, LLM). Le reste n'a qu'une implémentation et n'est donc pas abstrait.
- `src/aiact/adapters/` : implémentations concrètes, dont le stockage pgvector, le comptage de tokens et le reranker « sans reranker ».
- `config/default.yaml` : paramètres communs. Les candidats seront dans `config/phase{1,2,3}_*.yaml`.

## Démarrage

```bash
cd ai-system
uv sync
docker compose up -d --wait          # PostgreSQL 17 + pgvector 0.8
uv run pytest                        # tests unitaires et d'intégration
uv run pytest -m "not integration"   # sans base de données
uv run ruff check . && uv run ruff format --check .
```

## API (`src/aiact/api/`, T-21)

- `app.py` (routes), `sse.py` (flux, ping, durée maximale, annulation), `quota.py` (plafonds et
  quotas), `usage.py` (registre de coût de la question), `services.py` (modes `simulated` / `aws`),
  `schemas.py`, `problems.py` (RFC 9457), `corpus.py`, `contract.py` (contrat OpenAPI).
- L'agent est construit depuis les protocoles figés de T-18 (`adapters/agent/setup.py`), partagés
  avec l'évaluation. En mode aws : pgvector (pool), Cohere, Gemma en Priority, repli Nova.

```bash
uv run uvicorn aiact.api.app:create_app --factory --port 8000   # mode simulé (défaut)
AIACT_MODE=aws AIACT_SERVICE_KEY=… AIACT_USER_SALT=… uv run alembic upgrade head   # puis uvicorn
docker build -f docker/Dockerfile -t aiact-api .                 # image sans PyTorch
uv run python -m aiact.api.contract --check                      # contrat à jour
uv run python -m aiact.evaluation.t21_check --g2                 # à chaque changement de corpus
```

Groupes de dépendances : `local-models` (torch, sentence-transformers) et `ingest` (lxml, BM25)
sont installés par `uv sync`, mais pas dans l'image (`--no-default-groups`).

## Corpus (`src/aiact/ingestion/`, `data/`)

Sources et comptes attendus dans `config/corpus.yaml` ; détails et avis EUR-Lex dans
`data/README.md`.

```bash
uv run python -m aiact.ingestion.download   # une fois ; idempotent, prévient si une source change
uv run python -m aiact.ingestion.build      # data/processed/units.jsonl + corpus_manifest.json
uv run python -m aiact.ingestion.report     # data/reports/corpus_v1_report.md (tirage + unités modifiées)
```

Identifiants : `AIA:art5(1)`, `AIA:art4a` (4 bis), `AIA:art6(1a)` (1 bis), `AIA:annIII(1)`,
`AIA:annVIII(A.1)` (numérotation reprise par section), `RGPD:rec26`. Le build échoue si les
comptes diffèrent de la table des matières.

## Jeu de test gold-v1 (`eval/gold/`)

Figé le 2026-12-24 dans `eval/gold/gold_v1.yaml` (tag `gold-v1`) : 120 questions,
80 dev / 40 test, stratifiées par type et langue puis par régime testé ou raison du
refus, graine 2026. Empreintes SHA-256 dans `gold_v1.manifest.json` (vérifiées par
les tests), bilan dans `gold_v1_report.md`. Règles d'annotation dans
`ANNOTATION_GUIDE.md` ; les brouillons (lots 1 à 5, hors corpus) sont dans
l'historique git.

Questions générées et contre-vérifiées par IA de la même famille (Claude), sans
validation humaine complète. Taux d'accord brut : 66/100 (66 %) sur les questions du
corpus, 20/20 sur les questions hors corpus.

Le split **test** ne sert qu'une fois, pour le rapport final : `select_split` (et
`PhaseRunner`) le refusent sans `allow_test=True` ; chaque utilisation est écrite
dans `eval/gold/test_usage.jsonl` et une seconde utilisation est refusée.

```bash
uv run python -m aiact.evaluation.gold --status      # bilan, séparation dev/test, contrôles
uv run python -m aiact.evaluation.gold eval/gold/gold_v1.yaml   # validation et empreinte
```

## Phase 1 : préparation (ticket T-12)

Protocole proposé, non verrouillé : `config/phase1_indexation.yaml` (28 configurations).

```bash
uv run python -m aiact.evaluation.model_probe        # VRAM fp16, longueur max, troncatures, durée
uv run python -m aiact.evaluation.phase1 --budget-check   # rappel à 2000/4000/6000 tokens (dev)
uv run python -m aiact.evaluation.phase1 --dry-run        # 28 configs sur le mini jeu factice
```

## Cadre d'évaluation (`src/aiact/evaluation/`)

| Module | Rôle |
|---|---|
| `gold.py` | Jeu de test : format YAML, statuts draft/validated/rejected, validation (`uv run python -m aiact.evaluation.gold <fichier>`), bilan `--status`, contrôle de recopie, empreinte, split dev/test figé et stratifié |
| `review.py` | Relecture interactive des brouillons, décision écrite dans le fichier (statut, notes, date) |
| `metrics.py` | Métriques par question aux niveaux article (primaire) et paragraphe : recall@k, recall à budget de tokens, MRR, nDCG ; contexte ; refus ; vérification des citations |
| `stats.py` | Bootstrap (IC 95 %), bootstrap apparié, Wilcoxon apparié, Holm ; chaque candidat comparé au meilleur |
| `protocol.py` | Fichier de phase : poids du composite, garde-fous, règle de décision, candidats ; verrou `protocol.lock.json` |
| `decision.py` | Règle de gel : meilleur composite éligible, le moins cher si l'écart n'est pas significatif, finalistes |
| `runner.py` | Lanceur de phase : point de contrôle, empreintes, décision, phase close après `decision.json` |
| `retrieval_eval.py` | Évaluateur de la phase 1 (recherche seule, résultats en cache) |
| `judge.py` | Juge LLM (fidélité, exactitude), kappa de Cohen, alerte « même famille » |
| `tracking.py` | MLflow local (SQLite + artefacts sur disque) |

Caches portables dans `.cache/` (`aiact.cache` : JSON et `.npy` float32, clés sans chemin absolu) ; réglages matériels dans `hardware:` de `config/default.yaml`.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # interface MLflow brute
```

## Présentation du projet (Streamlit)

Six pages en français, lisibles en deux minutes : accueil, architecture, comparaison des
composants (IC à 95 %), évaluation, explorateur des questions de mise au point, limites et
coûts. **Lecture seule** : l'application ne lit que `dashboard/data/` (petits fichiers JSON
versionnés) ; aucun appel à AWS, aucun modèle, aucune clé, aucune base, pas de MLflow.

```bash
cd ai-system
uv run python -m aiact.evaluation.dashboard_export   # régénère dashboard/data/ (local, caches)
uv run streamlit run dashboard/app.py                 # http://localhost:8501
```

Aucun chiffre n'est recopié à la main : tout vient du script d'export, et
`tests/dashboard/` vérifie que les chiffres affichés sont ceux des rapports et que rien des
40 questions de test n'est exporté.

### Mise en ligne sur Streamlit Community Cloud (préparée, non publiée)

1. Sur share.streamlit.io, « Create app » depuis ce dépôt GitHub, branche `main`.
2. Fichier principal : `ai-system/dashboard/app.py` ; Python 3.12.
3. Dépendances : `ai-system/dashboard/requirements.txt` (cherché d'abord à côté du fichier
   principal, avant le `pyproject.toml` de la racine : seul Streamlit, Altair et pandas sont
   installés, sans le paquet du service IA).
4. Thème : `.streamlit/config.toml` à la racine du dépôt (Community Cloud lance l'application
   depuis la racine) ; copie identique dans `ai-system/dashboard/.streamlit/` pour le
   lancement local.
5. Aucun secret à déclarer.
