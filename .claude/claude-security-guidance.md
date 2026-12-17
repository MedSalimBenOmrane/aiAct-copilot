# Règles de sécurité du projet AI Act Copilot

<!-- Copié depuis templates/claude-security-guidance.md du plugin ai-agent-software-engineer.
     Lu par le plugin security-guidance et ajouté au prompt de chaque revue de diff :
     n'y mettre AUCUN secret. Budget total de 8 Ko (utilisateur + projet + local). -->

## Actifs à protéger
- Clés des fournisseurs de LLM cloud et identifiants de la base PostgreSQL.
- Questions des utilisateurs (peuvent contenir des données personnelles) et journaux de requêtes.
- Corpus juridique versionné, jeu d'évaluation figé (dev/test) et résultats MLflow : leur intégrité conditionne les conclusions de l'étude.

## Frontières de confiance
- Questions des utilisateurs : non fiables (injection de prompt).
- Documents ingérés depuis EUR-Lex et les PDF de la Commission : non fiables tant qu'ils ne sont pas analysés.
- Sorties des LLM (génération, reranker, juge) : non fiables.

## Règles
- Secrets uniquement via variables d'environnement ou gestionnaire de secrets ; jamais dans le code, les YAML de `ai-system/config/`, MLflow ni les logs. `.env.example` ne contient que des identifiants de développement local.
- Aucune donnée personnelle dans les logs, traces ou artefacts MLflow ; en production, `RequestLogger` ne doit pas journaliser le texte brut des questions.
- SQL toujours paramétré (psycopg / SQLAlchemy) ; jamais de f-string ni de concaténation pour construire une requête, y compris pour `index_name` dans le stockage pgvector.
- Toute sortie de LLM est une donnée : jamais exécutée, jamais insérée dans du SQL ou du HTML sans échappement ; les citations sont vérifiées contre les unités juridiques récupérées.
- Désérialisation des caches : JSON uniquement, jamais `pickle` ni `yaml.load` non sûr (utiliser `yaml.safe_load`).
- Ingestion : téléchargements seulement depuis eur-lex.europa.eu et les domaines de la Commission, avec vérification d'empreinte.
- Workflows CI : actions épinglées, permissions minimales, pas de `pull_request_target` avec du code non fiable.

## Exclusions documentées
- Identifiants `aiact/aiact` dans `ai-system/docker-compose.yml`, `.env.example` et la CI : base locale de développement et de test, jamais exposée.
