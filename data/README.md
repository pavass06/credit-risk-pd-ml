# Données

Les données **ne sont pas dans le repo** (il est public, et plusieurs licences interdisent de
les redistribuer). Mais personne n'a besoin d'aller les chercher à la main : **chaque base se
télécharge toute seule depuis sa source officielle au premier usage**, puis reste en cache dans
`data/raw/<nom>/`.

```bash
pdbench datasets                     # quelles bases, d'où elles viennent, déjà là ou pas
pdbench run -d taiwan -m logit_l2    # télécharge Taiwan si besoin, puis lance le modèle
pdbench download -d all              # ou tout récupérer d'avance
```

Sans compte Kaggle, `download -d all` récupère toutes les bases sauf Home Credit, puis s'arrête
en erreur (code 2, « User is not authenticated ») : c'est normal, voir plus bas.

Changer de base, c'est changer `-d` :

```bash
pdbench run -d german -m logit_l2 lgbm
pdbench run -d german taiwan hmeq -m logit_l2 lgbm   # plusieurs bases à la suite
pdbench run -d all -m logit_l2                       # toutes les bases
```

## Les bases et leur source

| Nom (`-d`) | Segment | Taille | Daté ? | Source | Compte nécessaire |
|---|---|---|---|---|---|
| `synthetic` | B2C | 6 000 | oui | générée par le code | non |
| `german` | B2C | 1 000 | non | [UCI 144](https://archive.ics.uci.edu/dataset/144) | non |
| `taiwan` | B2B | 6 819 | non | [UCI 572](https://archive.ics.uci.edu/dataset/572) (CC BY 4.0) | non |
| `hmeq` | B2C | 5 960 | non | [Kaggle ajay1735/hmeq-data](https://www.kaggle.com/datasets/ajay1735/hmeq-data) | en général non (voir plus bas) |
| `sba` | B2B | ~899 000 | oui | [Kaggle SBA](https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied) | en général non |
| `lending_club` (base de travail) | B2C | ~1,8 M prêts terminés | oui | [Kaggle Lending Club 2007-2020](https://www.kaggle.com/datasets/ethon0426/lending-club-20072020q1) | en général non |
| `home_credit` | B2C | 307 000 | non | [Kaggle, compétition Home Credit](https://www.kaggle.com/competitions/home-credit-default-risk) | **oui**, et accepter le règlement une fois |

## Si Kaggle demande un compte

Les jeux publics se téléchargent en général sans compte. Si Kaggle refuse (et toujours pour
Home Credit) :

1. Créer un compte gratuit sur kaggle.com, puis un jeton dans *Settings › API*.
2. Le donner à `pdbench`, **sans jamais le mettre dans le code ni dans le repo** :
   ```bash
   export KAGGLE_API_TOKEN="..."        # ou ~/.kaggle/kaggle.json
   ```
   Sur Colab : icône clé (Secrets) › ajouter `KAGGLE_API_TOKEN`, puis
   `import os; from google.colab import userdata; os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")`.
3. Pour Home Credit : ouvrir [la page du règlement](https://www.kaggle.com/competitions/home-credit-default-risk/rules) et cliquer *I Understand and Accept*.

## TabPFN : chacun sa clé Prior Labs

Le code de TabPFN est libre, mais le téléchargement des poids du modèle demande d'accepter sa
licence (gratuite pour la recherche et l'évaluation interne, donc notre cas). **Chacun crée sa
propre clé**, on ne partage pas celle d'un autre :

1. Se connecter sur [ux.priorlabs.ai](https://ux.priorlabs.ai).
2. Onglet *Licenses* : accepter la licence. Onglet *API Keys* : copier sa clé.
3. Sur un ordinateur, le premier lancement ouvre aussi une fenêtre de navigateur qui fait tout ça.
   Sur Colab ou un serveur : `export TABPFN_TOKEN="..."` (ou les Secrets de Colab, comme ci-dessus).

Une clé qui a été collée dans un notebook ou un fichier partagé doit être révoquée et recréée.

## Options

- Dossier des données : `PDBENCH_DATA=/chemin/vers/dossier` (par défaut `data/raw/`).
  On peut toujours y mettre les fichiers à la main, ou pointer vers le dossier `3_DataSets`
  du Drive sur Colab : s'ils sont présents, rien n'est téléchargé.
- Désactiver le téléchargement automatique : `PDBENCH_AUTO_DOWNLOAD=0`.
- Re-télécharger une base : `pdbench download -d sba --force`.
