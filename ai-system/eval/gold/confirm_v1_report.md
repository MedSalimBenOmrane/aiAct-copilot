# Jeu de confirmation de la phase 4 (T-28) : confirm-v1

40 nouvelles questions, figées avant tout essai de la phase 4, sans regarder ce que trouve la recherche.
Il ne sert qu'une fois, à l'étape D (`load_confirmation` journalise l'usage dans `confirm_usage.jsonl`
et refuse un second chargement). Les 40 questions de test de gold-v1 ne sont pas touchées.

- Répartition : 20 croisées AI Act + RGPD, 10 classifications, 10 multi-articles ; 32 en français, 8 en anglais.
- Rédaction : guide `ANNOTATION_GUIDE.md` (R1 à R5), taux de copie ≤ 0,35 pour les questions en français.
- Double vérification, comme pour gold-v1 : un sous-agent IA neuf par question, réponse à l'aveugle puis contrôle de la fiche.
  - Premier passage : 29 accords sur 40 (72 %), une seule réponse jugée fausse sur le fond (c027) : pas d'arrêt.
  - Passe de correction unique, guidée par le texte des unités, sur les 11 désaccords :
    c002 (+RGPD art. 22(2)), c006 (+RGPD art. 13(2)), c007 (+AIA art. 3(60), RGPD art. 4(1)),
    c008 (+AIA art. 5(2)), c010 (+RGPD art. 33(2)), c013 (formulation consolidée de l'art. 27(4)),
    c014 (+AIA annexe III point 7(c)), c018 (+RGPD art. 14(5)(b)), c026 (+AIA art. 3(14), annexe I point 2),
    c027 (question reformulée : données anonymes, pas de profilage), c036 (données stockées sans chiffrement).
  - Second passage, nouveaux sous-agents : 11 accords sur 11. Aucune question en désaccord.
- Il s'agit d'un accord entre deux IA, pas d'une validation humaine.

Empreintes : `confirm_v1.manifest.json`.
