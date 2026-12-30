# Règles du projet AI Act Copilot

Monorepo : RAG et agent sur l'AI Act (32024R1689) et le RGPD (32016R0679), version française officielle.

| Dossier | Rôle |
| --- | --- |
| `ai-system/` | Service IA autonome (RAG, évaluation), exposé en FastAPI. Code dans `src/aiact/`, évaluation dans `eval/`, configuration dans `config/` |
| `web/` | Backend et frontend de l'application |
| `infra/` | Infrastructure Terraform |
| `contracts/` | Contrat OpenAPI du service IA (source de vérité entre `ai-system/` et `web/`) |
| `docs/` | Cahier des charges et ADR (`docs/adr/`) |

## Méthode
- Superpowers pour tout développement : brainstorming, plan, TDD, revue.
- /grill-me avant toute décision d'architecture.
- Travail étape par étape : à la fin de chaque étape, résumer, montrer les tests qui passent et attendre l'accord.
- Répondre en français.

## Évaluation (ai-system)
- Pipeline actuel (ADR-005, T-18 clos) : agent LangGraph au-dessus de la solution 2 de l'ADR-004 (Cohere Embed v4, fenêtre de 19 000 tokens, Cohere Rerank 3.5, 12 000 tokens, Gemma 4 31B en Priority, prompt A).
- Aucun choix d'IA (découpage, embeddings, recherche, reranker, LLM, prompt) sans essai enregistré dans MLflow (backend SQLite local, artefacts sur disque) ; un seul facteur changé à la fois.
- Quatre phases, chacune faite une seule fois et jamais refaite :
  1. découpage × embeddings × méthode de recherche, recherche seule (ni reranker, ni sélecteur, ni LLM) ; le meilleur trio est figé et indexé dans pgvector ;
  2. rerankers sur le trio figé, « sans reranker » compris ;
  3. LLM et prompts sur les passages mis en cache ;
  4. amélioration de la recherche (T-28) : chaque composant ajouté (embedding, fusion, requêtes, composition du contexte) est comparé à la référence actuelle, sans refaire les phases 1 à 3.
- Les candidats sont fournis par l'utilisateur au début de chaque phase : n'en inventer aucun. Un fichier YAML par phase.
- Poids du score composite et garde-fous écrits dans le YAML de la phase AVANT les essais, jamais modifiés ensuite.
- Statistiques : bootstrap apparié (IC 95 %), Wilcoxon par question, correction de Holm ; chaque candidat comparé au meilleur. Si l'écart avec un candidat moins cher ou plus rapide n'est pas significatif, garder le moins cher.
- Jeu de test figé : dev 80 / test 40. Le test ne sert qu'une fois, à la fin, pour le rapport.
- Juge LLM unique pour toute la campagne, calibré sur 30 réponses annotées à la main (kappa de Cohen ≥ 0,6).
- Mettre en cache tout ce qui coûte cher (vecteurs, résultats de recherche, réponses des LLM). Embeddings en local (GPU) ou dans le cloud via Amazon Bedrock avec traitement dans l'UE ; LLM uniquement dans le cloud.
- Ne pas coder le routeur ni la classification des systèmes d'IA avant qu'on le demande.

## Stack
- Python 3.12 avec uv ; ruff ; pytest.
- Backend : FastAPI, Pydantic v2, SQLAlchemy 2 async, PostgreSQL + pgvector. Architecture hexagonale (ports et adaptateurs).
- Un port (`typing.Protocol`) seulement là où l'implémentation changera vraiment.
- Frontend : Angular (standalone, signals) + Angular Material. Jamais React ni Tailwind.
- Infrastructure : Terraform uniquement (pas de CDK, pas de CloudFormation, pas de FastAPI Cloud).
- Préférer les solutions open source et auto-hébergeables ; chaque service AWS a un équivalent sur site.

## Machine cible
- Développement actuel : RTX 2000 Ada 8 Go. Machine finale : GTX 1050 Ti **4 Go de VRAM** et **8 Go de RAM**.
- Ne retenir que des modèles locaux (embeddings, rerankers) qui tiennent en 4 Go de VRAM.
- Appareil, taille des lots et précision (fp16/fp32) réglables dans la configuration (`hardware:` de `ai-system/config/default.yaml`), jamais en dur.
- Caches portables : chemins relatifs à `ai-system/`, formats indépendants de la machine (JSON, `.npy` float32 little-endian), clés de cache sans chemin absolu ni nom de machine. Les vecteurs calculés ici doivent être réutilisables tels quels sur la machine finale.

## Skills par phase du projet
Phases du projet (à ne pas confondre avec les 3 phases d'évaluation de `ai-system`) :
- Au début de chaque phase, proposer d'installer les skills prévues et attendre l'accord.
- Phase 1 (cœur IA) : langfuse, quand on branche le suivi des traces.
- Phase 2 (application) : réactiver security-guidance (`claude plugin enable security-guidance@claude-plugins-official --scope project`) ; angular-developer + angular-new-app ; frontend-design ; playwright-cli.
- Phase 3 (cloud) : terraform (HashiCorp) ; Trail of Bits (agentic-actions-auditor, analyse statique, fix-review).
- À la fin d'une phase, proposer de désactiver ce qui ne sert plus.
- Avant toute installation : checklist de sécurité du plugin ai-agent-software-engineer (section 10). Une commande qui commence par `/` se donne à l'utilisateur, on ne l'invente pas.

## Git
- Commit à la fin de chaque étape validée, et pendant une étape dès qu'un morceau cohérent fonctionne avec ses tests verts.
- Jamais de commit si ruff ou pytest échouent.
- Messages au format Conventional Commits (feat, fix, test, chore, docs, refactor) avec la portée : ai-system, web, infra, docs. Exemple : `feat(ai-system): add paired bootstrap`.
- Tag annoté à la fin de chaque phase du projet : `v0.1.0-phase1-ai`, `v0.2.0-phase2-app`, `v0.3.0-phase3-cloud`.
- Push vers origin après chaque étape validée. Jamais de push forcé (`--force`) sans accord explicite.
- Un ticket n'est clos que si la CI GitHub est verte (jobs `test` et `image`) sur le dernier commit poussé. Vérifier l'état réel via `https://api.github.com/repos/MedSalimBenOmrane/aiAct-copilot/actions/runs`, ne jamais le supposer.

## Qualité
- Tests avant le code. Aucune PR sans tests verts (`cd ai-system && uv run ruff check . && uv run pytest`).
- Lancer `uv run ruff check --no-cache .` avant de conclure : le cache local peut masquer une erreur que la CI verra (T-21 : tri des imports après le renommage d'un dossier).
- Aucune donnée personnelle dans les logs. Secrets uniquement via le gestionnaire de secrets ; jamais de `.env` commité.
- `_reference/` est en lecture seule et ignoré par git ; ne jamais le modifier.
