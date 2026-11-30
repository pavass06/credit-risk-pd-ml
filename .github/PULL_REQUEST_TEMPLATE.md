## Quoi

<!-- Une phrase : ce que change cette PR. -->

## Modèle / dataset concerné

- Modèle :
- Dataset(s) :

## Résultats (si applicable)

<!-- Coller la ligne de `pdbench benchmark` ou le résumé imprimé par `pdbench run`. -->

| dataset | modèle | AUC [IC] | Brier | ECE | rappel @ seuil |
|---|---|---|---|---|---|

## Cadre d'application

<!-- Consigne d'équipe : sur quel type de données la méthode marche, et où elle marche moins. -->

## Vérifications

- [ ] `pytest -m "not slow"` passe en local
- [ ] Aucune donnée, aucun PDF ni document EY ajouté
- [ ] Les métriques viennent de `pdbench.metrics` (pas recodées)
- [ ] Notebook(s) sans sorties (nbstripout)
