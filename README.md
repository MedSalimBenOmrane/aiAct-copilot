# AI Act Copilot

Un assistant qui répond aux questions sur le règlement européen sur l'IA (AI Act, règlement (UE) 2024/1689)
et le RGPD (règlement (UE) 2016/679), à partir des textes français publiés sur EUR-Lex, en citant les articles.
Chaque brique du pipeline RAG (découpage, embeddings, recherche, reranker, LLM, prompt) a été choisie par des
essais mesurés et suivis dans MLflow. Les règles de décision étaient écrites avant les essais, et les écarts au protocole sont documentés.
L'étude d'évaluation est terminée. L'agent, l'API et le site web sont à venir.
Projet de Mohamed Salim Ben Omrane ([LinkedIn](https://www.linkedin.com/in/salim-ben-omrane-15a015287/)).

**Démo en ligne** : _lien à venir_

![Accueil de la présentation](docs/img/accueil.jpg)

## Résultats clés

Mesures sur les 80 questions de mise au point. Les 40 questions de test n'ont jamais servi à choisir.

| | |
|---|---|
| Configurations comparées | 45 (3 phases, une étape du pipeline à la fois) |
| Pipeline retenu | Qwen3-Embedding-0.6B → recherche dense exacte (pgvector) → Cohere Rerank 3.5 → Gemma 4 31B, prompt A |
| Articles attendus retrouvés | 78 % |
| Citations, refus et classification justes | 0,754 sur 1 [IC 95 % : 0,688 ; 0,816] |
| Coût | 4,78 $ pour 1 000 questions, environ 3,5 s par question |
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

## Organisation du dépôt

| Dossier | Rôle |
|---|---|
| `ai-system/` | Service IA autonome (RAG, évaluation), exposé en FastAPI |
| `web/` | Backend et frontend de l'application |
| `infra/` | Infrastructure (Terraform) |
| `contracts/` | Contrat OpenAPI du service IA |
| `docs/` | Cahier des charges et décisions d'architecture (ADR) |
