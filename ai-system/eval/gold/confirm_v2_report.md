# Jeu de confirmation v2 (T-18)

- Figé le 2026-12-30, avant tout essai de l'agent : `confirm_v2.yaml` et son manifeste.
- 60 questions : les 40 de confirm-v1 (inchangées) et 20 nouvelles questions hors corpus (c041 à c060).
- Même journal d'usage que confirm-v1 (`confirm_usage.jsonl`) : les 40 questions communes ne servent qu'une fois. Le jeu n'a pas encore servi.

## Les 20 questions hors corpus

- Motifs de refus : 12 « autre loi », 4 « disposition inexistante », 4 « hors corpus ».
- Langues : 16 en français, 4 en anglais.
- 7 questions pièges proches du sujet : DSA, NIS 2, Data Act, DMA, gouvernance des données, espace européen des données de santé, responsabilité du fait des produits défectueux.
- Aucun sujet repris de gold-v1.

## Contre-vérification (accord entre deux IA)

- Méthode du guide d'annotation : un sous-agent neuf cherche d'abord à l'aveugle dans `units.jsonl` si le corpus répond, même en partie, puis contrôle la fiche.
- Passe 1 : 19 accords sur 20.
- Désaccord c056 : la question d'origine (« Article 50(9) of the AI Act… AI-generated music ») trouvait une réponse partielle dans AIA:art50(2), qui impose de marquer les contenus audio de synthèse. Question remplacée par « What does Article 102 of the GDPR say about employee monitoring? ».
- Passe 2, par un autre sous-agent neuf : accord.
- Résultat : 20 sur 20 en `cross_checked`.
