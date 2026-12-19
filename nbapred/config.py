"""Configuration centrale : chemins, constantes du modèle, métadonnées des équipes."""
from datetime import date
from pathlib import Path

# --------------------------------------------------------------------------- chemins
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"        # journaux de matchs (créés par collect_nba.py)
ARCHIVE_DIR = ROOT / "archive"  # zip Kaggle/Basketball-Reference dézippé

# --------------------------------------------------------------------------- équipes (abréviations nba_api)
TEAMS = {
    "ATL": ("Atlanta Hawks", "Est"), "BOS": ("Boston Celtics", "Est"),
    "BKN": ("Brooklyn Nets", "Est"), "CHA": ("Charlotte Hornets", "Est"),
    "CHI": ("Chicago Bulls", "Est"), "CLE": ("Cleveland Cavaliers", "Est"),
    "DAL": ("Dallas Mavericks", "Ouest"), "DEN": ("Denver Nuggets", "Ouest"),
    "DET": ("Detroit Pistons", "Est"), "GSW": ("Golden State Warriors", "Ouest"),
    "HOU": ("Houston Rockets", "Ouest"), "IND": ("Indiana Pacers", "Est"),
    "LAC": ("LA Clippers", "Ouest"), "LAL": ("Los Angeles Lakers", "Ouest"),
    "MEM": ("Memphis Grizzlies", "Ouest"), "MIA": ("Miami Heat", "Est"),
    "MIL": ("Milwaukee Bucks", "Est"), "MIN": ("Minnesota Timberwolves", "Ouest"),
    "NOP": ("New Orleans Pelicans", "Ouest"), "NYK": ("New York Knicks", "Est"),
    "OKC": ("Oklahoma City Thunder", "Ouest"), "ORL": ("Orlando Magic", "Est"),
    "PHI": ("Philadelphia 76ers", "Est"), "PHX": ("Phoenix Suns", "Ouest"),
    "POR": ("Portland Trail Blazers", "Ouest"), "SAC": ("Sacramento Kings", "Ouest"),
    "SAS": ("San Antonio Spurs", "Ouest"), "TOR": ("Toronto Raptors", "Est"),
    "UTA": ("Utah Jazz", "Ouest"), "WAS": ("Washington Wizards", "Est"),
}
# abréviations Basketball-Reference (zip) -> nba_api
BREF_TO_NBA = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX"}

# --------------------------------------------------------------------------- saisons
FIRST_SEASON = 2021   # année de début de la 1re saison collectée (2021 = 2021-22)
BURN_IN = 1           # nb de saisons servant uniquement à "chauffer" Elo/priors (pas d'entraînement)


def season_label(start_year: int) -> str:
    """2026 -> '2026-27'."""
    return f"{start_year}-{str(start_year + 1)[2:]}"


def season_for_date(d: date) -> str:
    """Saison NBA contenant la date d (la saison démarre en octobre)."""
    return season_label(d.year if d.month >= 8 else d.year - 1)


def current_season_start() -> int:
    d = date.today()
    return d.year if d.month >= 8 else d.year - 1


# --------------------------------------------------------------------------- Elo
ELO_INIT = 1500.0
ELO_MEAN = 1505.0
ELO_K = 20.0
ELO_HFA = 100.0        # avantage du terrain en points Elo (~3 points de marge)
ELO_CARRY = 0.75       # part de l'Elo conservée d'une saison à l'autre

# --------------------------------------------------------------------------- forme / priors
ROLL = 10              # fenêtre de forme récente (matchs)
PRIOR_GAMES = 12       # poids (en matchs) du prior "saison précédente" en début de saison
PRIOR_SHRINK = 0.25    # part de régression vers la moyenne ligue pour le prior
LG_PRIOR_GAMES = 300   # idem pour la moyenne de points de la ligue

# --------------------------------------------------------------------------- joueurs / absences
ROT_SIZE = 9           # taille de la rotation suivie par équipe
ROT_WINDOW = 10        # derniers matchs d'équipe pour définir la rotation
PLAYER_WINDOW = 25     # dernières apparitions pour estimer le niveau d'un joueur
PRIOR_GSPM = 0.22      # Game Score par minute moyen (prior de rétrécissement)
REPL_GSPM = 0.15       # niveau "remplaçant" (Game Score par minute)
K_MIN = 300.0          # minutes de prior pour le rétrécissement

# --------------------------------------------------------------------------- modèle
HALFLIFE = 2.0         # demi-vie (en saisons) des poids d'entraînement
