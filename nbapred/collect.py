"""Collecte via nba_api : journaux de matchs (équipes/joueurs) et programme d'une soirée."""
import time
from datetime import date
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, season_label
from .data import DataValidationError, validate_download


class CollectError(Exception):
    pass


def _retry(fn, tries: int = 4, log=print, base_wait: float = 4.0):
    """Relance les appels NBA avec un backoff progressif avant d'abandonner."""
    last_error = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # blocage, timeout, réseau...
            last_error = e
            wait = min(45.0, base_wait * (2 ** i))
            log(f"   ! {type(e).__name__}: {str(e)[:80]} -> nouvel essai dans {wait}s")
            time.sleep(wait)
    raise CollectError(f"Échec répété après {tries} essais ({type(last_error).__name__}) : "
                       "vérifie ta connexion ou réessaie plus tard.") from last_error


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    """Écrit un CSV sans laisser un fichier partiellement écrasé si le processus s'arrête."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _deduplicate(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    keys = ["GAME_ID", "TEAM_ABBREVIATION"]
    if kind == "P":
        keys.append("PLAYER_ID")
    return df.drop_duplicates(keys, keep="last").reset_index(drop=True)


def fetch_game_log(season: str, kind: str, season_type: str = "Regular Season", log=print) -> pd.DataFrame:
    """kind = 'T' (équipes) ou 'P' (joueurs). Ajoute IS_HOME (via MATCHUP) et SEASON."""
    from nba_api.stats.endpoints import LeagueGameLog
    df = _retry(lambda: LeagueGameLog(season=season, season_type_all_star=season_type,
                                      player_or_team_abbreviation=kind, timeout=60).get_data_frames()[0], log=log)
    validate_download(df, kind)
    df["GAME_DATE"] = pd.to_datetime(df.GAME_DATE)
    df["IS_HOME"] = df.MATCHUP.str.contains("vs.").astype(int)  # 'BOS vs. NYK' = domicile, 'BOS @ NYK' = extérieur
    df["SEASON"] = season
    return df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def update_logs(from_season: int, current: int, data_dir: Path = DATA_DIR, pause: float = 2.5,
                season_type: str = "Regular Season", log=print) -> None:
    """Télécharge les saisons manquantes ; la saison en cours est toujours rafraîchie."""
    data_dir.mkdir(exist_ok=True)
    for kind, name in [("T", "team_games"), ("P", "player_games")]:
        frames = []
        for y in range(from_season, current + 1):
            f = data_dir / f"{name}_{season_label(y)}.csv"
            if f.exists() and y < current:
                df = pd.read_csv(f, dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"])
                report = validate_download(df, kind)
                if report["doublons"]:
                    log(f"   ! {report['doublons']} doublon(s) détecté(s) dans le cache")
                    df = _deduplicate(df, kind)
                    _atomic_to_csv(df, f)
                log(f"{name} {season_label(y)}: cache ({len(df)} lignes)")
            else:
                log(f"{name} {season_label(y)}: téléchargement...")
                df = fetch_game_log(season_label(y), kind, season_type, log)
                report = validate_download(df, kind)
                _atomic_to_csv(df, f)
                if report["doublons"]:
                    log(f"   ! {report['doublons']} doublon(s) détecté(s) dans le journal")
                    df = _deduplicate(df, kind)
                    _atomic_to_csv(df, f)
                log(f"   {len(df)} lignes")
                time.sleep(pause)
            if len(df):
                frames.append(df)
        full = pd.concat(frames, ignore_index=True)
        report = validate_download(full, kind)
        if report["doublons"]:
            log(f"   ! {report['doublons']} doublon(s) détecté(s) dans {name}.csv")
            full = _deduplicate(full, kind)
        _atomic_to_csv(full, data_dir / f"{name}.csv")
        log(f"-> {name}.csv : {len(full)} lignes, du {full.GAME_DATE.min():%d/%m/%Y} au {full.GAME_DATE.max():%d/%m/%Y}")


def fetch_schedule(day: date) -> pd.DataFrame:
    """Matchs d'une date : [game_id, home, away, status]. Lève CollectError si aucune source ne répond."""
    from nba_api.stats.static import teams
    id2ab = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
    errors = []

    try:  # source 1 : scoreboard stats (n'importe quelle date)
        from nba_api.stats.endpoints import ScoreboardV2
        gh = ScoreboardV2(game_date=day.strftime("%Y-%m-%d"), timeout=30).get_data_frames()[0]
        if len(gh) == 0:
            return pd.DataFrame(columns=["game_id", "home", "away", "status"])
        return pd.DataFrame({
            "game_id": gh.GAME_ID.astype(str),
            "home": gh.HOME_TEAM_ID.map(id2ab),
            "away": gh.VISITOR_TEAM_ID.map(id2ab),
            "status": gh.GAME_STATUS_TEXT.str.strip(),
        }).dropna(subset=["home", "away"]).reset_index(drop=True)
    except Exception as e:
        errors.append(f"scoreboard stats: {type(e).__name__}")

    try:  # source 2 : scoreboard live (programme du jour seulement)
        from nba_api.live.nba.endpoints import scoreboard
        games = scoreboard.ScoreBoard(timeout=30).games.get_dict()
        return pd.DataFrame([{
            "game_id": g["gameId"], "home": g["homeTeam"]["teamTricode"],
            "away": g["awayTeam"]["teamTricode"], "status": g["gameStatusText"].strip(),
        } for g in games], columns=["game_id", "home", "away", "status"])
    except Exception as e:
        errors.append(f"scoreboard live: {type(e).__name__}")

    raise CollectError("Programme introuvable (" + ", ".join(errors) + "). Utilise l'ajout manuel de matchs.")
