# NBA Predictor

Prédiction des matchs de la soirée : probabilité de victoire, score, spread, total.

## Structure du dossier
```
NBA/
├── app.py               # interface Streamlit
├── collect_nba.py       # collecte des données (nba_api)
├── requirements.txt
├── archive/             # zip Basketball-Reference dézippé (Team Summaries.csv, ...)
├── data/                # créé par collect_nba.py
├── nbapred/
│   ├── config.py        # chemins, constantes, équipes
│   ├── data.py          # chargement des journaux de matchs, prior SRS
│   ├── collect.py       # nba_api : journaux, programme de la soirée
│   ├── state.py         # Elo + impact des absences (passe séquentielle)
│   ├── features.py      # variables pré-match
│   ├── models.py        # logistique / Ridge, backtest, calibration
│   └── engine.py        # relie le tout pour prédire une soirée
└── dev/make_fake_data.py  # (optionnel) données SIMULÉES pour tester sans internet
└── tests/test_core.py      # tests de validation, H2H et séparation des rosters
```

## Lancer
```
cd Desktop/NBA
pip install -r requirements.txt
python collect_nba.py          # 1re fois : 3-4 min (ensuite seule la saison en cours est rafraîchie)
streamlit run app.py
```
Le bouton « Mettre à jour les données » de l'app fait la même chose que `collect_nba.py`.

## Vérifier le projet
Depuis le dossier `NBA/` :
```
python -m unittest discover -s tests -v
```

La collecte vérifie désormais les colonnes, dates, identifiants et doublons avant
d'enregistrer les journaux. Le backtest affiche aussi un indice synthétique de
fiabilité et les confrontations directes récentes sont utilisées avec un poids limité.
