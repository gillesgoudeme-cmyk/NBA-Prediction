"""Chargement et préparation des données (journaux de matchs, priors du zip)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARCHIVE_DIR, BREF_TO_NBA, DATA_DIR, season_label


class DataMissing(Exception):
    """Fichiers de données absents : lancer collect_nba.py."""


class DataValidationError(ValueError):
    """Journal téléchargé incomplet ou incohérent."""


def validate_download(df: pd.DataFrame, kind: str) -> dict:
    """Valide un journal nba_api avant de l'enregistrer sur disque."""
    required = {
        "T": {"GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP", "PTS"},
        "P": {"GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "PLAYER_ID", "PLAYER_NAME", "MIN"},
    }[kind]
    missing = sorted(required - set(df.columns))
    if missing:
        raise DataValidationError(f"Journal {kind} incomplet : colonnes manquantes {missing}")
    if df.empty:
        raise DataValidationError(f"Journal {kind} vide")

    dates = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    bad_dates = int(dates.isna().sum())
    bad_ids = int(df["GAME_ID"].isna().sum())
    if bad_dates or bad_ids:
        raise DataValidationError(f"Journal {kind} invalide : {bad_dates} dates et {bad_ids} GAME_ID invalides")

    duplicate_subset = ["GAME_ID", "TEAM_ABBREVIATION"]
    if kind == "P":
        duplicate_subset.append("PLAYER_ID")
    duplicates = int(df.duplicated(duplicate_subset).sum())
    unknown_teams = int(df["TEAM_ABBREVIATION"].isna().sum())
    return {"lignes": len(df), "doublons": duplicates, "equipes_vides": unknown_teams,
            "date_min": dates.min().date(), "date_max": dates.max().date()}


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataMissing(f"{path.name} introuvable dans {path.parent}. Lance d'abord : python collect_nba.py")
    return pd.read_csv(path, dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"])


def load_team_games(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Une ligne par équipe et par match, enrichie de l'adversaire et des ratings (par 100 possessions)."""
    tg = _read(data_dir / "team_games.csv").rename(columns={"TEAM_ABBREVIATION": "TEAM"})
    cols = ["GAME_ID", "TEAM", "PTS", "FGA", "OREB", "TOV", "FTA"]
    opp = tg[cols].rename(columns={c: f"O_{c}" for c in cols if c != "GAME_ID"})
    tg = tg.merge(opp, on="GAME_ID")
    tg = tg[tg.TEAM != tg.O_TEAM].copy()  # écarte aussi les matchs incomplets (une seule ligne)

    poss_t = tg.FGA - tg.OREB + tg.TOV + 0.44 * tg.FTA
    poss_o = tg.O_FGA - tg.O_OREB + tg.O_TOV + 0.44 * tg.O_FTA
    tg["poss"] = (poss_t + poss_o) / 2
    tg["OPP"], tg["OPP_PTS"] = tg.O_TEAM, tg.O_PTS
    tg["pace"] = tg.poss * 48 / (tg.MIN / 5)           # possessions par 48 min (neutralise les prolongations)
    tg["ortg"] = tg.PTS / tg.poss * 100
    tg["drtg"] = tg.OPP_PTS / tg.poss * 100
    tg["win"] = (tg.PTS > tg.OPP_PTS).astype(float)
    keep = ["GAME_ID", "GAME_DATE", "SEASON", "TEAM", "OPP", "IS_HOME", "PTS", "OPP_PTS",
            "poss", "pace", "ortg", "drtg", "win"]
    return tg[keep].sort_values(["GAME_DATE", "GAME_ID", "IS_HOME"]).reset_index(drop=True)


def load_player_games(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Lignes joueur-match avec le Game Score de Hollinger."""
    pg = _read(data_dir / "player_games.csv").rename(columns={"TEAM_ABBREVIATION": "TEAM"})
    pg = pg[pg.MIN.fillna(0) > 0].copy()
    pg["GS"] = (pg.PTS + 0.4 * pg.FGM - 0.7 * pg.FGA - 0.4 * (pg.FTA - pg.FTM) + 0.7 * pg.OREB
                + 0.3 * pg.DREB + pg.STL + 0.7 * pg.AST + 0.7 * pg.BLK - 0.4 * pg.PF - pg.TOV)
    return pg[["GAME_ID", "GAME_DATE", "TEAM", "PLAYER_ID", "PLAYER_NAME", "MIN", "GS"]].reset_index(drop=True)


def load_prior_srs(archive_dir: Path = ARCHIVE_DIR) -> pd.DataFrame | None:
    """SRS de la saison précédente par équipe (zip Basketball-Reference), pour le démarrage à froid.

    Retourne [TEAM, SEASON, prior_srs] où SEASON est la saison qui SUIT celle du SRS, ou None si le zip est absent.
    """
    path = next(iter(archive_dir.rglob("Team Summaries.csv")), None) if archive_dir.exists() else None
    if path is None:
        return None
    ts = pd.read_csv(path)
    ts = ts[(ts.lg == "NBA") & ts.abbreviation.notna() & (ts.season >= 2015)].copy()
    ts["TEAM"] = ts.abbreviation.replace(BREF_TO_NBA)
    ts["SEASON"] = ts.season.map(season_label)  # saison B-Ref 2026 (=2025-26) -> prior de '2026-27'
    return ts[["TEAM", "SEASON", "srs"]].rename(columns={"srs": "prior_srs"})


def data_status(tg: pd.DataFrame) -> dict:
    return {
        "dernier_match": tg.GAME_DATE.max().date(),
        "matchs": int(tg.GAME_ID.nunique()),
        "saisons": sorted(tg.SEASON.unique()),
    }


def data_signature(data_dir: Path = DATA_DIR, archive_dir: Path = ARCHIVE_DIR) -> tuple:
    """Signature (dates de modification) pour invalider les caches Streamlit."""
    files = [data_dir / "team_games.csv", data_dir / "player_games.csv"]
    sig = [f.stat().st_mtime if f.exists() else 0 for f in files]
    srs = next(iter(archive_dir.rglob("Team Summaries.csv")), None) if archive_dir.exists() else None
    sig.append(srs.stat().st_mtime if srs else 0)
    return tuple(sig)
