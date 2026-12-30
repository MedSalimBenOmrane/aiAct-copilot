# T-21 — API du service IA (plan, 2026-12-30)

**Statut : validé le 2026-12-30 (section 13 : réponses et corrections de l'utilisateur, qui priment), puis exécuté le même jour. Critère G2 : section 14. Rapport : `docs/T-21-rapport-api.md`.**

- Base : l'agent de l'ADR-005 (T-18 clos), au-dessus de la solution 2 de l'ADR-004 :
  - Cohere Embed v4, recherche dense, fenêtre de 19 000 tokens ;
  - Cohere Rerank 3.5 ;
  - contexte de 12 000 tokens ;
  - Gemma 4 31B en Priority, prompt A.
- Le comportement mesuré de l'agent ne change pas. Seuls changent la façon de l'appeler (concurrence, événements) et l'erreur de budget (voir 4).
- Méthode : TDD, un commit par étape verte, ruff et pytest verts avant chaque commit. Arrêt à la fin de chaque étape pour accord.

## 1. Routes FastAPI et contrat

| Route | Rôle |
|---|---|
| `POST /v1/questions` | Pose une question ; réponse en flux SSE (`text/event-stream`) |
| `GET /v1/articles/{act}/{number}` | Texte d'un article (`act` = `AIA` ou `RGPD`, `number` = `5`, `annIII`…) avec ses paragraphes ; 404 au format RFC 9457 s'il n'existe pas (même résolution que `resolve_cited`) |
| `GET /health/live` | Le processus répond ; aucun appel externe |
| `GET /health/ready` | Prêt à servir : configuration chargée, passages en mémoire, PostgreSQL joignable, index Cohere présent, budget du jour non épuisé ; aucun appel payant |

- Corps de `POST /v1/questions` : `question` (1 à 2 000 caractères), `user_ref` (identifiant pseudonyme fourni par le backend web, jamais un e-mail), `request_id` **obligatoire** (UUID). Le même `request_id` renvoyé une 2e fois ne relance jamais une génération payante : `409`.
- Chaque question est indépendante en V1 (l'agent n'a pas été mesuré sur une conversation) ; « questions de suivi » est noté dans le BACKLOG.
- Validation : Pydantic v2. Les schémas des événements SSE sont déclarés dans les composants OpenAPI.
- Contrat : `contracts/ai-system.openapi.json`, généré depuis FastAPI (`app.openapi()`), versionné.
- CI : un job régénère le contrat et échoue s'il diffère du fichier commité. Un test de contrat vérifie que chaque événement émis par le mode simulé respecte son schéma.

## 2. Événements du flux SSE

Chaque événement a un `id` croissant et un `event` typé. Ce sont les données du JSON qui changent selon le type :

| `event` | Données |
|---|---|
| `notice` | Avis du code avant la réponse (« L'article 120 n'existe pas dans l'AI Act. ») |
| `text` | Morceau de texte affichable (sortie du `StreamFilter` : retenue de la 1re phrase et des 11 derniers mots) |
| `replaced` | La réponse affichée est remplacée après vérification ; le client efface ce qu'il a affiché, puis les événements `text` suivants donnent la réponse corrigée |
| `sources` | Les passages réellement cités : numéro `[n]`, règlement, article (unité juridique), titre, identifiant du passage et **extrait du passage** (la preuve affichée à côté de la réponse ; jamais dans les traces) ; envoyé après la vérification |
| `refusal` | Refus complet (hors sujet, passages insuffisants, refus partiel transformé) avec son motif codé, sans texte libre |
| `error` | Erreur pendant le flux, objet RFC 9457 |
| `done` | Fin : `route`, `attempts`, `model`, `service_tier`, replis, durées, **version du corpus** (date des textes utilisés) ; jamais de texte |

- L'agent reçoit un émetteur d'événements à la place du rappel `display(text)` actuel. Le texte émis est exactement celui du comportement mesuré (test de non-régression : la concaténation des `text` est égale au `display` actuel sur les fakes de T-18).
- Un commentaire SSE `: ping` part toutes les 15 s, pour que les proxys ne coupent pas le flux pendant l'analyse.
- Client : la route est en POST, donc pas d'`EventSource` (GET seulement). Le site lit le flux avec `fetch` et un lecteur de flux, **sans reconnexion automatique** : elle ferait payer la question deux fois. Après une coupure, le site affiche une erreur ; la même question renvoyée avec le même `request_id` donne `409`.
- Durée maximale de **60 s** par question, puis événement `error` (`timeout`). Le maximum observé sur dev est de 36,5 s, donc les résultats mesurés ne changent pas.

## 3. Concurrence

- Problème : `Agent.run` garde `_t0`, `_first`, `_shown` et `_times` dans l'objet, et `display` est fixé à la construction. Deux appels simultanés mélangeraient leurs réponses.
- Correction : un contexte par appel (`RunContext` : horloge de départ, émetteur, texte affiché, temps du flux, drapeau d'annulation), passé dans l'état du graphe. L'objet `Agent` ne garde plus que ce qui est partagé et immuable (passages, graphe compilé, réglages).
- Exécution : l'agent est synchrone ; chaque requête le lance dans un thread (`anyio.to_thread`) et pousse ses événements dans une file `asyncio` lue par la réponse SSE. Le nombre de générations en cours est borné (sémaphore réglable dans `default.yaml`).
- Tests :
  - deux appels simultanés sur des fakes qui s'entrelacent (barrières de threads), avec deux textes différents : chaque flux ne contient que sa réponse, dans l'ordre, et les mesures sont séparées ;
  - le même test à travers l'API, avec deux clients SSE simultanés en mode simulé ;
  - un essai réel : 2 questions en parallèle (voir 10).

## 4. Erreur de budget

- Problème (`docs/BACKLOG.md`) : `_rerank`, `_generate` et l'analyse (`Background`) attrapent toutes les exceptions, donc aussi `BudgetExceededError`. Elle devient un repli silencieux (ordre dense, Nova, analyse en erreur).
- Correction : ces trois points relancent `BudgetExceededError` (et l'annulation, voir 5) avant le `except Exception`. Les replis restent pour les pannes techniques.
- Côté API : arrêt de la question, événement `error` (`budget-exhausted`), pas de réponse dégradée.
- Le comportement mesuré ne change pas :
  - les tests actuels de l'agent restent verts sans modification ;
  - test : une panne technique donne toujours le même repli qu'avant ;
  - test : une erreur de budget remonte depuis chacun des trois points, sans appel à Nova ni à l'ordre dense.

## 5. Protection des crédits AWS

- **Réservation de la question entière** : avant de commencer, on réserve de façon atomique le pire cas de la question ENTIÈRE (analyse, 3 rerankings, réponse, 2e tentative, repli Nova). Une question n'est donc jamais coupée au milieu et payée pour rien. À la fin, on règle au coût réel et on libère le reste. Une réservation laissée par un plantage expire (délai réglable, plus long que la durée maximale de 60 s).
- **Plafond par jour** : 2 $ (jour UTC). Si le plafond est atteint, plus de nouvelles questions jusqu'au lendemain (`429`, `Retry-After`).
- **Plafond total** : 20 $, qui ne se remet jamais à zéro tout seul (seule une action manuelle le relève), pour que tout reste dans les crédits AWS. Atteint : `503` `budget-exhausted`.
- **Limite par utilisateur** (`user_ref`) : 10 questions par jour et une seule question en cours à la fois. Une 2e question pendant la 1re donne `429`. Au total, 4 générations en parallèle.
- **Fermeture de la page** : la déconnexion du client SSE lève le drapeau d'annulation. Le rappel de streaming de Gemma lève une exception d'annulation, la connexion à bedrock-mantle se ferme et la génération s'arrête. Les tokens déjà produits sont facturés et comptés.
  - Test : un fake qui compte les morceaux s'arrête après la déconnexion, et rien n'est enregistré comme réponse.
- Valeurs réglables dans `default.yaml` (section `api:`), jamais en dur.

## 6. Accès : seul le backend web appelle ce service

| Option | Pour | Contre |
|---|---|---|
| Réseau privé seul (réseau Docker interne, sous-réseau privé et security group sur AWS) | Simple, aucun secret à gérer | Pas de défense si le réseau est mal réglé |
| Réseau privé + clé de service dans un en-tête (gestionnaire de secrets, comparaison à temps constant, rotation) | Deux protections, facile à tester, a un équivalent sur site | Secret à faire tourner |
| mTLS entre le backend web et le service | Identité forte des deux côtés | Gestion d'une autorité de certificats, plus lourd en local |
| JWT de service signé (OIDC) ou SigV4 derrière une passerelle | Standard, porte des droits | Dépend d'un fournisseur d'identité ou d'AWS |

- Recommandation : réseau privé + clé de service. mTLS reste possible plus tard sans changer l'API.
- Le service ne vérifie jamais l'utilisateur final : c'est le backend web qui le fait et qui transmet `user_ref`.

## 7. Mode simulé sans AWS

- `AIACT_MODE=simulated`, choisi dans la configuration. Au démarrage, en mode `aws`, toute classe simulée est refusée, et l'inverse aussi.
- Adaptateurs simulés, déterministes, derrière les mêmes signatures que `AgentDeps` :
  - embedding par hachage ;
  - recherche dense sur un petit corpus de test (quelques articles réels de l'AI Act et du RGPD, déjà publics) ;
  - reranking lexical ;
  - Gemma simulé qui diffuse en morceaux une réponse citant les passages, avec des scénarios déclenchés par mots-clés : refus, réponse remplacée, article inexistant, panne de Gemma, erreur de budget.
- Usage : développement du site, tests d'intégration et CI, sans identifiants AWS ni dépense.
- Test : en mode simulé, aucune connexion réseau n'est ouverte (socket bloqué pendant le test).

## 8. Erreurs et traces

- Erreurs au format RFC 9457 (`application/problem+json`) : `type` (URI stable), `title`, `status`, `detail` sans donnée personnelle, `instance` (identifiant de la requête).
- Types prévus :
  - `invalid-question` (422) ;
  - `rate-limited` (429) ;
  - `budget-exhausted` (429 ou 503) ;
  - `upstream-unavailable` (503) ;
  - `article-not-found` (404) ;
  - `unauthorized` (401) ;
  - `internal` (500).
- Pendant un flux, la même structure part dans l'événement `error`.
- Traces : JSON structuré (module `observability/logging.py`) avec identifiant de requête, route de l'agent, durées des nœuds, envoi à Gemma, premier morceau, débit, tokens, coût, niveau de service, replis et codes d'erreur.
- Aucun texte de question ni de réponse, aucun `user_ref` en clair (empreinte salée seulement).
- Test : une question contenant un texte témoin, et le texte de sa réponse simulée, n'apparaissent dans aucun log ni aucune trace, même en cas d'erreur ou de validation refusée.

## 9. Image Docker de production

- Le chemin de l'agent n'utilise ni PyTorch ni sentence-transformers : embedding et reranking sont dans le cloud, la recherche est dans pgvector, les tokens sont comptés par tiktoken.
- `torch`, `sentence-transformers` et les outils d'ingestion et d'évaluation passent dans des groupes facultatifs (`local-models`, `eval`). L'image n'installe que les dépendances de production (`uv sync --frozen --no-dev --no-default-groups`).
- Image multi-étapes `python:3.12-slim` :
  - utilisateur non root ;
  - aucun identifiant dans l'image (rôle IAM ou variables injectées par le gestionnaire de secrets) ;
  - `HEALTHCHECK` sur `/health/live` ;
  - uvicorn avec un seul worker par conteneur (la concurrence vient des threads, voir 3).
- Tests :
  - l'image construite ne contient pas `torch` ;
  - un test de fumée en mode simulé dans le conteneur ;
  - la taille de l'image est publiée.
- Recherche en production : index pgvector `paragraph_header__cohere-embed-v4`, déjà chargé (ADR-004), en recherche exacte. **Avant de brancher pgvector sur l'agent**, on vérifie sur les 80 questions de dev, avec les vecteurs en cache, que l'ordre des passages est identique à celui de la matrice mesurée. À la moindre différence : arrêt, et on la montre à l'utilisateur.

## 10. Fichiers, tests, coût, security-guidance

Fichiers prévus :
- **Nouveaux, sous `ai-system/src/aiact/api/` :**
  - `app.py` : application, routes ;
  - `sse.py` : événements, file, ping ;
  - `schemas.py` : Pydantic ;
  - `problems.py` : RFC 9457 ;
  - `auth.py` : clé de service ;
  - `quota.py` : plafond du jour, limites par utilisateur ;
  - `deps.py` : construction des adaptateurs selon le mode.
- **Nouveau, sous `ai-system/src/aiact/adapters/` :** `simulated/` (adaptateurs du mode simulé).
- **Nouveaux, ailleurs :**
  - `ai-system/docker/Dockerfile` ;
  - `contracts/ai-system.openapi.json` ;
  - migration SQL de `usage_daily` (dans `docker/initdb` ou un outil de migration, voir questions).
- **Modifiés :**
  - `adapters/agent/langgraph_graph.py` (contexte par appel, émetteur d'événements, erreur de budget et annulation) ;
  - `adapters/agent/parallel.py` ;
  - `adapters/llm/mantle.py` (annulation pendant le flux) ;
  - `config/default.yaml` (sections `api:` et `mode:`) ;
  - `pyproject.toml` (groupes) ;
  - `.github/workflows/ci.yml` (contrat, image) ;
  - `docs/BACKLOG.md` (point T-21 clos) ;
  - `README.md` et `ai-system/README.md`.

Tests (pytest, `httpx.AsyncClient`, mode simulé) :
- routes, validation, RFC 9457 ;
- ordre et schéma des événements SSE ;
- concurrence (deux flux) ;
- erreur de budget, annulation à la déconnexion ;
- plafond du jour et limites par utilisateur (PostgreSQL de test) ;
- clé de service ;
- absence de texte dans les traces ;
- contrat OpenAPI à jour ;
- non-régression de l'agent (tests de T-18 inchangés) ;
- image sans PyTorch.

Coût des essais réels, sur un registre à part (`eval/runs/t21/`, plafond proposé : 1 $) :
- environ 10 questions de dev à travers l'API, en Priority (environ 0,012 $ chacune) ;
- 2 questions simultanées ;
- 1 déconnexion en cours de flux.

Total attendu : environ 0,20 $. Certificat AWS vérifié (émetteur Amazon) avant tout appel payant.

security-guidance :
- T-21 expose une API : c'est le début de la phase 2 du projet dans `CLAUDE.md`.
- Proposition : réactiver security-guidance au début de T-21, après la checklist de la section 10 du plugin ai-agent-software-engineer, avec ton accord : `claude plugin enable security-guidance@claude-plugins-official --scope project`.
- Les autres skills de la phase 2 (angular-developer, angular-new-app, frontend-design, playwright-cli) ne servent qu'au site, plus tard.

## 11. Étapes

1. security-guidance (avec accord), mode simulé et ses adaptateurs.
2. Agent : contexte par appel, émetteur d'événements, erreur de budget et annulation ; tests de non-régression et de concurrence.
3. API : routes, SSE, RFC 9457, clé de service, traces sans texte.
4. Plafond du jour et limites par utilisateur.
5. Contrat OpenAPI et CI.
6. Image Docker sans PyTorch.
7. Essais réels (environ 0,20 $), rapport court, mise à jour des README.

## 13. Décisions de l'utilisateur (2026-12-30)

Réponses aux questions de la section 12 :
- 1, 2, 3, 5, 6, 7, 8, 9 : recommandation retenue.
- 4 : 2 $ par jour, 10 questions par jour et par utilisateur, 1 question en cours par utilisateur, 4 générations en parallèle, plus un plafond **total de 20 $** qui ne se remet jamais à zéro tout seul.
- 10 : ni l'un ni l'autre. `v0.1.0-phase1-ai` reste réservé à la fin de T-20 (rapport sur les 40 questions de test). `v0.1.0-agent` est posé sur le commit de clôture de T-18.
- security-guidance : réactivé après la checklist.

Corrections (intégrées plus haut) :
- a : réserver le pire cas de la question entière avant de commencer ; une réservation laissée par un plantage expire.
- b : lecture du flux par `fetch`, sans reconnexion automatique.
- c : `request_id` obligatoire ; un doublon donne `409` sans relancer de génération payante.
- d : 60 s au plus par question, puis `error`.
- e : l'extrait du passage cité dans `sources`, jamais dans les traces.
- f : la version du corpus dans `done`.
- g : vérification de l'ordre des passages pgvector sur les 80 questions de dev, avant le branchement.
- h : questions indépendantes en V1 ; « questions de suivi » noté dans le BACKLOG.

Déroulement : étapes 1 à 7 enchaînées (TDD, un commit et un push par étape verte), essais réels jusqu'à 1 $ sur un registre à part. Arrêt seulement si :
- un test de T-18 casse ou le comportement de l'agent change ;
- la vérification g échoue ;
- le budget risque d'être dépassé ;
- une dépendance à ajouter ne passe pas la checklist.

## 14. Vérification G2 (critère du 2026-12-30)

Écrit par l'utilisateur le 2026-12-30, **après** avoir vu les 2 inversions de la vérification g
(g004 et g055 : passages voisins à scores égaux, rangs 141 et 223, hors fenêtre). Le critère g
(ordre des 400 passages) était trop strict ; ce qui compte, ce sont les passages envoyés au
reranker.

1. Route simple : la fenêtre envoyée au reranker est identique (mêmes passages, même ordre) pour
   les 80 questions de dev.
2. Route par règlement : pour chaque question passée par cette route dans la mesure Priority,
   avec les mêmes requêtes d'analyse (`dev_priority_answers.json`) et la même fusion RRF, les deux
   fenêtres par règlement sont identiques.

Décision fixée à l'avance :
- tout est identique : pgvector est branché ;
- même ensemble mais ordre différent : accepté seulement si les scores sont à égalité (écart
  inférieur à 1e-6), et les cas sont notés ;
- un passage entre dans une fenêtre ou en sort : solution de secours (vecteurs chargés depuis
  pgvector, classement en mémoire avec `dense_rank`).

Résultat : 118 fenêtres sur 118 identiques. pgvector est branché (classement dans pgvector,
conformément à T-14). Commande : `uv run python -m aiact.evaluation.t21_check --g2`.

## 12. Questions (recommandation, puis alternative)

1. **Concurrence.** Recommandé : un contexte par appel dans l'agent existant (un seul graphe compilé, partagé). Alternative : construire un nouvel `Agent` à chaque requête (aucun changement interne, mais le graphe est recompilé à chaque fois et l'état reste fragile).
2. **Accès.** Recommandé : réseau privé + clé de service dans un en-tête. Alternative : mTLS dès maintenant.
3. **Compteurs de budget et de quotas.** Recommandé : PostgreSQL (déjà dans la stack, atomique, a un équivalent sur site). Alternative : Redis (plus rapide, mais un service de plus).
4. **Valeurs par défaut.** Recommandé : plafond de 5 $ par jour, 30 questions par jour et par utilisateur, 1 question en cours par utilisateur, 4 générations en parallèle au total. Alternative : des valeurs plus basses pour la démo publique (2 $ par jour, 10 questions par utilisateur).
5. **Fermeture de la page.** Recommandé : arrêter la génération tout de suite (économie de tokens). Alternative : finir la réponse et la garder en cache pour une reconnexion (plus cher, plus complexe).
6. **Transport du flux.** Recommandé : SSE (sens unique, simple derrière un proxy, reconnexion native). Alternative : WebSocket.
7. **Niveau de service en production.** Recommandé : Priority, comme mesuré (ADR-005), réglable. Alternative : Standard par défaut et Priority aux heures chargées (moins cher, mais p95 attendu au-dessus de 12 s).
8. **Repli Nova 2 Lite (eu-north-1).** Recommandé : le garder, comme mesuré, et compter chaque repli dans les traces. Alternative : le retirer et renvoyer `upstream-unavailable` (une seule région, réponse plus prévisible).
9. **Migrations SQL.** Recommandé : Alembic (SQLAlchemy 2 async est déjà prévu dans la stack). Alternative : scripts SQL versionnés dans `docker/initdb`.
10. **Fin de la phase 1 du projet.** Recommandé : poser le tag `v0.1.0-phase1-ai` sur le commit de clôture de T-18, avant T-21, puisque l'API ouvre la phase 2. Alternative : poser le tag après T-21, en considérant l'API comme la fin du cœur IA.
