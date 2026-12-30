# contracts

Contrat entre le service IA (`ai-system/`) et le backend web (`web/`).

- `ai-system.openapi.json` : contrat OpenAPI, généré depuis FastAPI
  (`cd ai-system && uv run python -m aiact.api.contract`). La CI échoue s'il n'est pas à jour.
- `examples/question-stream-simulated.txt` : flux SSE complet de `POST /v1/questions` en mode
  simulé (avis « article inexistant », texte, sources avec extraits, fin avec version du corpus).

`done.classification` : valeur de la ligne « Classification : X » de la réponse affichée si X est
l'une des valeurs autorisées (`interdit`, `haut risque`, `transparence`, `risque minimal`,
`pas un système d'IA`, `pas un modèle d'IA à usage général`), sinon `null` (ligne absente, non
demandée ou formulation libre). Le site n'affiche un badge que si la valeur n'est pas `null` ;
le texte de la réponse reste affiché tel quel. En mode simulé, `[[classe]]` dans la question
donne `haut risque` et `[[classe-libre]]` une formulation libre (`null`).

Lecture du flux côté backend : `fetch` (POST) et lecture du corps en flux, **sans reconnexion
automatique** (une reconnexion ferait payer la question deux fois). `request_id` est obligatoire :
renvoyé une seconde fois, il donne `409` et ne relance jamais de génération.
