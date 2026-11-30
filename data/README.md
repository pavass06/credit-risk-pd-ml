# Données

Le dépôt est public : **aucune donnée n'est versionnée**. Chacun télécharge les
fichiers bruts et les range ainsi :

```
data/raw/
├── german/german.data                         # téléchargé automatiquement
├── lending_club/Loan_status_2007-2020Q3.gzip
├── home_credit/application_train.csv
├── sba/SBAnational.csv
├── taiwan/data.csv
└── hmeq/hmeq.csv
```

Sur Colab, on peut lire directement le dossier du Drive partagé :

```python
from google.colab import drive; drive.mount("/content/drive")
import os; os.environ["PDBENCH_DATA"] = "/content/drive/MyDrive/<chemin>/3_DataSets"
```

(le dossier pointé doit contenir les sous-dossiers `german/`, `lending_club/`, etc.)

| Nom | Segment | Taille | Date ? | Source |
|---|---|---|---|---|
| `lending_club` (dataset de travail) | B2C | ~1,8 M prêts terminés | oui (`issue_d`) | Kaggle `ethon0426/lending-club-20072020q1` |
| `home_credit` | B2C | 307 k | non | Kaggle, compétition `home-credit-default-risk` |
| `german` | B2C | 1 000 | non | UCI Statlog German Credit |
| `hmeq` | B2C | 5 960 | non | Kaggle `ajay1735/hmeq-data` |
| `sba` | B2B | ~899 k | oui (`ApprovalDate`) | Kaggle `mirbektoktogaraev/should-this-loan-be-approved-or-denied` |
| `taiwan` | B2B | 6 819 | non | Kaggle `fedesoriano/company-bankruptcy-prediction` |
| `synthetic` | B2C | 6 000 | oui | généré par le code (tests, démo) |

Avec l'API Kaggle (`pip install kaggle`, jeton dans `~/.kaggle/kaggle.json`, **jamais
commité**) :

```bash
kaggle datasets download -d ethon0426/lending-club-20072020q1 -p data/raw/lending_club --unzip
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw/home_credit
kaggle datasets download -d mirbektoktogaraev/should-this-loan-be-approved-or-denied -p data/raw/sba --unzip
kaggle datasets download -d fedesoriano/company-bankruptcy-prediction -p data/raw/taiwan --unzip
kaggle datasets download -d ajay1735/hmeq-data -p data/raw/hmeq --unzip
```

Les licences de ces jeux de données s'appliquent : on ne les redistribue pas,
on donne seulement le moyen de les récupérer.

Vérifier ce qui est présent : `pdbench datasets`.
