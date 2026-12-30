# AI Act Copilot

Un assistant qui répond aux questions sur le règlement européen sur l'IA (AI Act, règlement (UE) 2024/1689)
et le RGPD (règlement (UE) 2016/679), à partir des textes français publiés sur EUR-Lex, en citant les articles.
Chaque brique du pipeline RAG (découpage, embeddings, recherche, reranker, LLM, prompt) a été choisie par des
essais mesurés et suivis dans MLflow. Les règles de décision étaient écrites avant les essais, et les écarts au protocole sont documentés.
L'étude d'évaluation, l'agent (ADR-005) et l'API du service IA (T-21) sont terminés. Le site web est à venir.
Projet de Mohamed Salim Ben Omrane ([LinkedIn](https://www.linkedin.com/in/salim-ben-omrane-15a015287/)).

**Démo en ligne** : _lien à venir_

![Accueil de la présentation](docs/img/accueil.jpg)

## Résultats clés

Mesures sur les 80 questions de mise au point. Les 40 questions de test n'ont jamais servi à choisir.

| | |
|---|---|
| Configurations comparées | 45 (3 phases, une étape du pipeline à la fois) |
| Pipeline actuel (ADR-005) | Agent LangGraph : analyse de la question par Gemma, route simple ou par règlement → Cohere Embed v4, recherche dense (pgvector), fenêtre de 19 000 tokens → Cohere Rerank 3.5 → contexte de 12 000 tokens → Gemma 4 31B (Priority), prompt A, contrôles de la réponse |
| Pipeline des trois premières phases | Qwen3-Embedding-0.6B → recherche dense exacte (pgvector) → Cohere Rerank 3.5 → Gemma 4 31B, prompt A (chiffres des lignes suivantes) |
| Articles attendus retrouvés | 78 % |
| Citations, refus et classification justes | 0,754 sur 1 [IC 95 % : 0,688 ; 0,816] |
| Coût | 4,78 $ pour 1 000 questions, environ 3,5 s par question |
| Agent, confirmation sur 60 questions jamais vues | rappel 0,900 contre 0,648 pour le pipeline des trois phases ; 20 refus corrects sur 20 ; 9,9 s au p95 ; 12,55 $ pour 1 000 questions |
| Limite principale | Le juge IA n'a pas été validé (kappa 0,30 et 0,43, pour un seuil de 0,6). Le choix final repose sur une règle de secours, sans juge. |

Le détail est dans les ADR (`docs/adr/`) et les rapports d'évaluation (`ai-system/eval/reports/`).

## Lancer la présentation

```bash
cd ai-system
uv sync
uv run streamlit run dashboard/app.py
```

La présentation se lit hors ligne : elle n'appelle ni AWS, ni modèle, ni base de données. Les données
viennent de `dashboard/data/` et sont régénérées par `uv run python -m aiact.evaluation.dashboard_export`.

Tests : `cd ai-system && uv run ruff check . && uv run pytest`.

## Lancer l'API du service IA (mode simulé, sans AWS)

```bash
cd ai-system
uv run uvicorn aiact.api.app:create_app --factory --port 8000
```

Flux SSE sur `POST /v1/questions` (clé `X-Service-Key: simulated-dev-key` en mode simulé). Contrat :
`contracts/ai-system.openapi.json` ; image de production : `ai-system/docker/Dockerfile` (sans PyTorch).
Rapport : `docs/T-21-rapport-api.md`.

## Organisation du dépôt

| Dossier | Rôle |
|---|---|
| `ai-system/` | Service IA autonome (RAG, évaluation), exposé en FastAPI |
| `web/` | Backend et frontend de l'application |
| `infra/` | Infrastructure (Terraform) |
| `contracts/` | Contrat OpenAPI du service IA |
| `docs/` | Cahier des charges et décisions d'architecture (ADR) |
