# Backlog

Points notés pendant le travail, à traiter dans le ticket indiqué.

## T-21

- **Une erreur de budget ne doit jamais déclencher un repli silencieux.** Dans
  `ai-system/src/aiact/adapters/agent/langgraph_graph.py`, `_rerank`, `_generate` et
  l'analyse attrapent toutes les exceptions, donc aussi `BudgetExceededError` : quand le
  plafond est atteint, l'agent passe à l'ordre dense, à Nova ou à une analyse en erreur, et
  la réponse dégradée paraît valable. L'erreur de budget doit remonter (arrêt propre), et les
  replis ne doivent couvrir que les pannes techniques. Noté le 2026-12-30 pendant la
  confirmation de T-18 ; l'agent mesuré n'a pas été modifié (le runner de confirmation
  s'arrête avant chaque question s'il reste moins de 0,10 $ sous le plafond).

## Après la V1

- **Questions de suivi.** En V1, chaque question est indépendante : l'agent n'a pas été mesuré sur une
  conversation (contexte des questions précédentes). Une conversation demandera son propre protocole
  et ses propres mesures avant d'être activée. Noté le 2026-12-30 (T-21, correction h).
