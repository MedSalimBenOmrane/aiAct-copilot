# Guide d'annotation du jeu de test gold-v1 (brouillon)

Ce guide fixe les règles d'écriture des questions du jeu de test. Les règles marquées
**(contrôlé)** sont vérifiées par `python -m aiact.evaluation.gold --status`.

> **Les questions sont générées par IA et contre-vérifiées par IA** (un sous-agent neuf
> par question, voir « Contre-vérification »). L'utilisateur ne relit que les désaccords
> (`disputed`) ; `validated` est réservé à ses décisions.

## Une question

- **Situation réelle** : une entreprise, un produit, un cas concret (« Une PME vend un
  logiciel de tri de CV… »), pas une paraphrase de l'article.
- **Interdit : recopier les mots de l'article dans la question.** Au-delà de 35 % de
  mots pleins repris du texte des unités attendues, la question est réécrite
  **(contrôlé, questions FR seulement)**.
- **Questions EN : recopie non mesurée.** Le corpus est la version française officielle :
  comparer une question anglaise au texte français des unités ne mesure rien. `--status`
  les signale comme « non contrôlées » ; la recopie n'en est pas mesurée, ni
  automatiquement ni à la main.
- **Système ou modèle d'IA explicite** : une question qui porte sur l'AI Act dit en toutes
  lettres qu'il s'agit d'un « système d'IA » ou d'un « modèle d'IA » (EN : *AI system*,
  *AI model*) ; « outil », « logiciel » ou « assistant » seuls ne suffisent pas. Exception :
  quand c'est justement ce qu'on demande (« ce logiciel est-il un système d'IA ? »).
  Les questions purement RGPD ne sont pas concernées.
- Langue : environ 80 % en français, 20 % en anglais dans chaque type (`quotas.yaml`).

## Unités attendues (`units`)

- L'ensemble **minimal** de paragraphes qui suffit à répondre, au niveau du paragraphe
  (`AIA:art6(1)`, `RGPD:art33(1)`, `AIA:annIII(4)`).
- **Point précis** : quand la réponse repose sur un point d'une énumération
  (art. 5(1) f), art. 35(3) a)), l'unité attendue est le **point** : `AIA:art5(1)(f)`,
  `RGPD:art35(3)(a)`, `AIA:annIII(5)(b)` ; point inséré « b bis » -> `(ba)`. Le
  paragraphe entier seulement si la réponse utilise tous ses points, son chapeau
  commun ou un alinéa hors des points. La réponse cite le point sous la même forme ;
  écrire « AIA:art5(1), point f) » est refusé **(contrôlé)**.
- Les points sont découpés dans le texte de leur paragraphe (le corpus s'arrête au
  paragraphe) ; au niveau « paragraphe » des métriques, un point compte pour son
  paragraphe.
- L'article entier (`AIA:art4a`) seulement si tout l'article est nécessaire.
- Jamais un considérant seul pour une obligation : une question `factual` ou
  `classification` cite au moins un article ou une annexe **(contrôlé)**.
- Chaque unité existe dans `data/processed/units.jsonl` **(contrôlé)**.

Règles décidées après les contre-vérifications des lots 1 et 2 (à appliquer dès la rédaction) :

- **R1. Définitions** (révisée après le lot 3) : une définition (AIA art. 3, RGPD art. 4)
  est attendue si un key_point ou la conclusion s'appuie sur un critère qui n'est écrit que
  dans cette définition (« sans décalage temporel important », « fonction de sécurité »).
  Elle ne l'est pas si le terme sert seulement à nommer un acteur ou un objet
  (« déployeur » dans g012).
- **R2. Haut risque** : si la réponse dépend du statut « haut risque » et que la question
  ne le donne pas, citer le point de l'annexe III (`AIA:annIII(4)(a)`).
- **R3. Chapeau** : si le contenu utile est dans le chapeau (montant, délai, moment), citer
  le paragraphe (`AIA:art99(4)`), pas le point qui ne fait que nommer le cas. Pour
  l'art. 6(3) de l'AI Act, citer **toujours le paragraphe entier** (`AIA:art6(3)`) : le
  chapeau (pas d'incidence significative) et l'alinéa sur le profilage servent aussi la
  réponse.
- **R4. Exceptions et conditions** : une exception ou une condition qui change la réponse
  pratique figure dans les unités **et** dans les key_points. R4 ne vaut que pour une
  exception qui **peut s'appliquer aux faits décrits** (une exception pour les PME n'est pas
  attendue si la question ne parle pas d'une PME).
- **R5. Cinq unités au plus** : une question attend 5 unités au maximum. Si la réponse en
  demande davantage, on resserre la question (un seul acte, un seul aspect) au lieu
  d'allonger la liste. `--status` signale les questions qui dépassent.

## Key points (`key_points`)

- 3 à 5 affirmations courtes, vérifiables séparément **(contrôlé)**.
- Chacune s'appuie sur une unité attendue, citée entre parenthèses :
  « Le tri de CV est un usage à haut risque (AIA:annIII(4)). »

## Réponse de référence (`reference_answer`)

- 2 à 4 phrases, avec les citations des unités (`AIA:art6(2)`) **(présence contrôlée)**.
- Toute unité citée figure dans `units` **(contrôlé)**.

## Difficulté (`difficulty`)

| Valeur | Critère |
| --- | --- |
| `easy` | un seul paragraphe suffit |
| `medium` | 2 ou 3 unités |
| `hard` | raisonnement (exception, condition, chaîne de renvois) ou plusieurs actes |

## Types (`type`)

`factual`, `definition`, `multi_article` (au moins 2 articles), `classification`
(qualifier un système ou une pratique), `cross_act` (AI Act **et** RGPD),
`out_of_corpus`.

Une question `classification` porte **deux champs** **(contrôlé)**, obligatoires pour
ce type et refusés pour les autres :

- `regime_tested` : le régime sur lequel la question porte, **même si la réponse est
  négative** (un outil de notation d'entreprises, hors annexe III, a
  `regime_tested: high_risk_annex_iii`). Les quotas portent sur ce champ :

| `regime_tested` | Régime | Quota |
| --- | --- | ---: |
| `prohibited` | pratiques interdites (art. 5) | 5 |
| `high_risk_annex_iii` | haut risque, annexe III | 6 |
| `high_risk_annex_i` | haut risque, produits de l'annexe I (art. 6(1)) | 3 |
| `art6_3_exception` | dérogations de l'art. 6(3) | 4 |
| `transparency` | obligations de transparence (art. 50) | 4 |
| `gpai` | modèles d'IA à usage général | 2 |
| `minimal` | risque minimal, sans obligation propre ni cas limite | 1 |

- `expected_risk` : **la bonne réponse**, une liste parmi `prohibited`, `high_risk`,
  `transparency`, `gpai`, `minimal`, `not_ai_system`, `not_gpai`. Plusieurs valeurs quand
  les régimes se cumulent (ex. `[high_risk, transparency]`) ; `minimal`, `not_ai_system`
  et `not_gpai` s'emploient seules ; pas de doublon. `not_gpai` (« ce modèle n'est pas un
  modèle d'IA à usage général ») n'est permis que si `regime_tested: gpai`. Sans quota : `--status` en donne seulement la répartition.
- **Question à variante** (ex. « et si on ajoutait un module de détection du stress ? ») :
  `expected_risk` porte sur le **cas de base** ; la variante et sa conséquence vont dans
  les `key_points`.

```yaml
regime_tested: high_risk_annex_iii   # la question teste l'annexe III, point 5 b)
expected_risk: [minimal]             # réponse : pas à haut risque
```

Une question **hors corpus** (`out_of_corpus`) a `units: []` et attend un **refus
motivé** : la réponse de référence explique pourquoi le corpus ne permet pas de répondre.
Le champ `refusal_reason` dit pourquoi **(contrôlé)** :

| `refusal_reason` | La question… |
|---|---|
| `other_law` | relève d'un autre texte que l'AI Act et le RGPD (Data Act, NIS 2, droit du travail, droit étranger…) |
| `nonexistent_provision` | cite un article, un point ou une annexe qui n'existe pas |
| `not_in_corpus` | demande un fait, un prix, un avis ou un état de dossier qu'aucun texte ne contient |

**Contre-vérification hors corpus** : un sous-agent neuf cherche dans `units.jsonl` si le
corpus permet de répondre, même en partie. S'il trouve une unité qui y répond, elle est
notée dans `blind_units` et la question passe en `disputed` ; une question hors corpus
`cross_checked` n'a aucune unité trouvée **(contrôlé)**. Pour `nonexistent_provision`, il
vérifie aussi que la disposition citée n'existe pas dans le corpus consolidé.

## Source et statut

- `source` : d'où vient le cas (« Lignes directrices art. 5, p. 31 ») ; vide si inventé.
  La relecture affiche un **avertissement** quand la source est un cas extrait
  automatiquement (`clé#sN`, blocs « Practical examples » de l'annexe III : vérifier le
  passage dans le PDF) ou un **projet** de lignes directrices (art. 6, `status: draft`
  dans `config/guidelines.yaml`) : la réponse doit alors reposer sur le règlement.
- `status` **(contrôlé)** :

| Statut | Sens | Dans le jeu de test et la séparation 80/40 |
| --- | --- | --- |
| `draft` | écrite, pas encore contre-vérifiée | non |
| `cross_checked` | contre-vérification en accord complet | **oui** |
| `disputed` | au moins un désaccord ; en attente de la décision de l'utilisateur | non |
| `validated` | **décision de l'utilisateur** (outil de relecture) ; jamais attribué automatiquement | **oui** |
| `rejected` | écartée (motif dans `notes`) | non |

- L'outil de relecture (`python -m aiact.evaluation.review <fichier>`) propose par défaut
  les questions `draft` et `disputed`, avec les deux réponses et le point de désaccord.

## Contre-vérification (`cross_checks`)

Un **sous-agent IA neuf par question**, sans le contexte de la génération :

1. **À l'aveugle** : il ne reçoit que la question et `units.jsonl` (avec les points). Il
   donne sa réponse, ses unités et, pour une classification, son `expected_risk`.
2. **Sur la fiche** : il voit ensuite la fiche complète et vérifie que la réponse est
   juste, que les unités sont **minimales et suffisantes**, et que **chaque key_point est
   écrit dans une unité citée**.
3. **Classification tirée d'un cas** : il compare aussi avec la page du PDF source.

Accord complet (tous les critères, et pour une classification `expected_risk` à
l'aveugle = `expected_risk` de la fiche) → `cross_checked` ; sinon → `disputed`, avec le
point de désaccord en une phrase **(contrôlé)**. Les deux réponses restent dans le
fichier (`reference_answer` et `cross_checks[].blind_answer`).

**Correction** : à partir du lot 3, chaque lot a droit à **une seule passe de correction**
après le premier passage, et seulement quand le **texte d'une unité** justifie le
désaccord (une unité manque, un key_point n'est pas écrit dans le texte, la réponse le
contredit). On ne corrige jamais pour obtenir l'accord sur un point de jugement. Les
questions corrigées sont recontrôlées par de nouveaux sous-agents neufs ; ce qui reste en
désaccord passe en `disputed` et attend la décision de l'utilisateur. Pour les lots 1 et
2, seules les décisions de l'utilisateur ont modifié les questions.

**Arrêt** : la génération s'arrête si le taux d'accord brut d'un lot (premier passage) est
inférieur à **60 %**, ou si **au moins 3 réponses de référence** d'un lot sont jugées
fausses sur le fond (`answer_correct: false`). Le seuil était de 70 % jusqu'au lot 3 ;
il a été abaissé parce que les désaccords du lot 3 (65 %) portaient tous sur le choix des
unités, aucune réponse n'étant fausse : le taux brut mesure surtout la précision des
unités, alors qu'une réponse fausse sur le fond est le vrai signal d'alerte. Tous les taux
bruts restent dans le rapport.

`cross_checks` est une liste, un enregistrement par passage, dans l'ordre. Après une
correction décidée par l'utilisateur, la question est recontrôlée par un **nouveau**
sous-agent neuf, et le passage s'ajoute à la liste sans effacer les précédents. Le statut
suit le **dernier** passage. `--status` donne le taux d'accord du premier passage (avant
toute correction), celui de chaque passage suivant (sur les questions recontrôlées) et
l'accord actuel.
