# Backlog

Points notés pendant le travail, à traiter dans le ticket indiqué.

## T-21 (clos)

- ~~**Une erreur de budget ne doit jamais déclencher un repli silencieux.**~~ Corrigé le
  2026-12-30 (commit c8e59ca) : `BudgetExceededError` et l'annulation remontent depuis le
  reranking, la réponse et l'analyse ; les replis ne couvrent plus que les pannes techniques
  (tests `tests/adapters/agent/test_agent_t21.py`).

## Après la V1

- **Questions de suivi.** En V1, chaque question est indépendante : l'agent n'a pas été mesuré sur une
  conversation (contexte des questions précédentes). Une conversation demandera son propre protocole
  et ses propres mesures avant d'être activée. Noté le 2026-12-30 (T-21, correction h).
