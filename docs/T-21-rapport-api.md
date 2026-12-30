# T-21 — API du service IA : rapport

**Statut : terminé le 2026-12-30.** Plan : `docs/plans/T-21-api.md` (section 13 : décisions de
l'utilisateur). L'agent mesuré (ADR-005) n'a pas changé : les tests de T-18 passent sans
modification. Ce qui a changé : la façon de l'appeler (contexte par appel, événements, annulation)
et l'erreur de budget, qui ne déclenche plus jamais de repli silencieux.

## Routes

| Route | Rôle |
|---|---|
| `POST /v1/questions` | Question → flux SSE : `notice`, `text`, `replaced`, `refusal`, `sources` (extrait du passage cité), `error` (RFC 9457), `done` (route, modèle, niveau de service, version du corpus) ; `: ping` toutes les 15 s |
| `GET /v1/articles/{act}/{number}` | Texte d'un article ou d'une annexe et ses subdivisions (404 RFC 9457) |
| `GET /health/live` | Le processus répond |
| `GET /health/ready` | Corpus chargé, base et index joignables, plafonds du jour et total non atteints |

- Accès : réseau privé et clé de service (`X-Service-Key`, comparaison à temps constant). Le
  backend web transmet un `user_ref` pseudonyme, que le service ne garde qu'en empreinte salée.
- Contrat : `contracts/ai-system.openapi.json`, vérifié en CI. Exemple complet de flux :
  `contracts/examples/question-stream-simulated.txt`.

## Protection des crédits AWS

| Règle | Valeur (`config/default.yaml`, section `api:`) |
|---|---|
| Réservation avant de commencer | Pire cas de la question entière : analyse, 2 réponses Gemma, 2 replis Nova, 3 rerankings, 4 embeddings. Il est calculé avec la question elle-même : 0,063 $ pour une question courte, 0,085 $ pour 2 000 caractères. La question est ensuite réglée au coût réel |
| Plafond du jour (UTC) | 2 $ (429 jusqu'à minuit) |
| Plafond total | 20 $, jamais remis à zéro automatiquement (503) |
| Par utilisateur | 10 questions par jour, 1 en cours (429) |
| Générations en parallèle | 4 (429) |
| `request_id` en double | 409, aucune génération |
| Durée maximale | 60 s, puis événement `error` (`timeout`) |
| Réservation orpheline (plantage) | Expire après 300 s ; elle reste comptée au pire cas |

Les compteurs sont dans PostgreSQL (table `api_usage`, migration Alembic `0001`, verrou
consultatif par réservation) et en mémoire en mode simulé. Les deux implémentations passent les
mêmes tests, plus un test de 20 réservations simultanées.

## Vérification de la recherche pgvector (g, puis G2)

- **G1 (critère initial : ordre des 400 passages identique)** : 78 questions sur 80. Les 2
  différences (g004, g055) étaient des inversions de passages voisins à scores égaux (écart d'au
  plus 6·10⁻⁸), aux rangs 141 et 223, hors de la fenêtre du reranker.
- **G2 (critère réécrit le 2026-12-30 par l'utilisateur, APRÈS avoir vu ces 2 inversions)** : ce
  qui compte, ce sont les passages envoyés au reranker. Les fenêtres de la route simple (80
  questions) et les fenêtres par règlement de la route croisée (19 questions de la mesure
  Priority, avec les mêmes requêtes d'analyse et la même fusion RRF) sont **identiques dans
  118 cas sur 118**. pgvector est donc branché sur l'agent.
- Commande à relancer à chaque changement de corpus :
  `uv run python -m aiact.evaluation.t21_check --g2`. Une version courte, sur des vecteurs
  simulés, tourne en CI.
- Les recherches simultanées passent par un pool de connexions (`psycopg-pool`), testé avec
  12 fils pour 4 connexions.

## Essais réels (registre `eval/runs/t21/`, plafond 1 $)

Certificats AWS vérifiés (émetteur Amazon) avant tout appel. Vrai serveur uvicorn, mode aws,
Gemma en Priority, 13 questions de dev, aucune du split test.

| Mesure | Résultat |
|---|---|
| 10 questions à la suite | Premier texte : médiane 2,2 s, max 4,3 s. Réponse complète : médiane 4,6 s, max 7,9 s |
| Coût réel | 0,0105 $ en moyenne par question répondue ; réservation moyenne 0,063 $ |
| Sources | Présentes sur chaque réponse ; refus hors corpus correct (oc004) |
| 2 utilisateurs simultanés | g012 et g013 : 2,4 s et 3,1 s, 3,1 s en tout (vrai parallélisme), réponses séparées |
| Déconnexion | Page fermée à 2,2 s, au premier texte : génération arrêtée, statut `cancelled`, 0,0127 $ comptés |
| Total | **0,126 $** (registre : 0,0011 $ → 0,1276 $) |

Routes : 11 questions sur 13 ont la même route que dans la mesure Priority de T-18. g001 est
passée en route croisée ; cette question changeait déjà de route entre les mesures Standard et
Priority de T-18 (4 routes sur 80 différaient, avec le même code). Pour g022, l'analyse a dépassé
3 s (3,09 s), d'où la route simple : c'est la règle mesurée (5 analyses coupées sur 80 en T-18).
Ces écarts viennent de la variabilité de l'analyse, pas d'un changement de l'agent.

Une question coupée est comptée de façon prudente : l'entrée est estimée avec la marge de 1,5 des
adaptateurs, et la sortie correspond aux morceaux reçus.

## Image Docker

`ai-system/docker/Dockerfile` : multi-étapes `python:3.12-slim`, utilisateur non root (uid
10001), `HEALTHCHECK` sur `/health/live`, un worker uvicorn, aucun identifiant dans l'image.
torch, sentence-transformers et les outils d'ingestion sont passés dans des groupes facultatifs
(`local-models`, `ingest`). **Taille : 121 Mo compressés (512 Mo décompressés), sans PyTorch.**
La CI construit l'image, vérifie l'absence de torch et lance un test de fumée en mode simulé.

## Lancer l'API en mode simulé

```bash
cd ai-system
uv run uvicorn aiact.api.app:create_app --factory --port 8000      # mode simulé par défaut
curl -N -X POST localhost:8000/v1/questions -H "Content-Type: application/json" \
  -H "X-Service-Key: simulated-dev-key" \
  -d '{"question":"Quelles pratiques d IA sont interdites ?","user_ref":"demo","request_id":"demo-0001-abcd"}'
```

Avec Docker : `docker run -e AIACT_MODE=simulated -p 8000:8000 aiact-api`. Le mode simulé
n'ouvre aucune connexion réseau (testé avec les sockets bloqués) et refuse toute classe du mode
aws, et inversement. Des scénarios se déclenchent par mot-clé : `[[remplace]]`, `[[refus]]`,
`[[panne]]`, `[[budget]]`, `[[lent]]`.

## Dépendances ajoutées (checklist)

fastapi, uvicorn, sqlalchemy[asyncio] (avec greenlet), alembic, psycopg-pool ; httpx pour les
tests ; image `ghcr.io/astral-sh/uv:0.10.11` pour la construction. Ce sont des paquets officiels
et maintenus, sans script d'installation : aucun n'a été refusé par la checklist.

## Limites

- Le plafond de 4 générations vaut par conteneur ; les plafonds en dollars et les quotas par
  utilisateur sont globaux (PostgreSQL).
- Sous Windows, psycopg asynchrone exige la boucle Selector. Cela ne concerne que les tests et
  les essais locaux ; la production tourne sous Linux.
- En V1, chaque question est indépendante (les questions de suivi sont notées dans le BACKLOG).
