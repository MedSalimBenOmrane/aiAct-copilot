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
