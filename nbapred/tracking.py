"""Historique automatique des prédictions et rapprochement avec les résultats."""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np

from .config import DATA_DIR

PREDICTION_COLUMNS = [
    "GAME_ID", "GAME_DATE", "HOME", "AWAY", "p_home", "raw_p_home", "favori", "pred_home_win",
    "pred_margin", "pred_total", "lineup_edge", "confiance", "actual_home_win", "actual_margin",
    "actual_total", "home_starters", "away_starters", "settled_at", "saved_at",
]


def _path(data_dir: Path) -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True)
    return data_dir / "predictions.csv"


def load_predictions(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = _path(data_dir)
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=PREDICTION_COLUMNS)


def history_summary(data_dir: Path = DATA_DIR) -> dict | None:
    """Statistiques des prédictions dont le score final est connu."""
    d = load_predictions(data_dir)
    if d.empty or d.actual_home_win.isna().all():
        return None
    d = d[d.actual_home_win.notna()].copy()
    if "raw_p_home" not in d:
        d["raw_p_home"] = d.p_home
    d["correct"] = (d.pred_home_win == d.actual_home_win).astype(int)
    d["raw_correct"] = ((d.raw_p_home >= .5) == (d.actual_home_win == 1)).astype(int)
    d["abs_prob_error"] = (d.p_home - d.actual_home_win).abs()
    d["abs_margin_error"] = (d.pred_margin - d.actual_margin).abs()
    return {
        "matchs": len(d), "precision": float(d.correct.mean()),
        "precision_brute": float(d.raw_correct.mean()),
        "erreur_probabilite": float(d.abs_prob_error.mean()),
        "erreur_marge": float(d.abs_margin_error.mean()),
        "forte_precision": float(d.loc[d.confiance == "Forte", "correct"].mean()) if (d.confiance == "Forte").any() else None,
    }


def calibrate_probability(p_home: float, data_dir: Path = DATA_DIR, minimum: int = 40) -> float:
    """Corrige doucement une probabilité à partir des résultats historiques.

    Calibration par tranches, activée seulement après un historique suffisant.
    La valeur reste toujours entre 5 % et 95 % pour éviter les certitudes artificielles.
    """
    d = load_predictions(data_dir)
    if d.empty:
        return float(p_home)
    d = d[d.actual_home_win.notna()].copy()
    if len(d) < minimum:
        return float(p_home)
    edges = [0.0, .55, .65, .75, .85, 1.0]
    d["bin"] = pd.cut(d.p_home, bins=edges, include_lowest=True)
    rates = d.groupby("bin", observed=False).actual_home_win.mean()
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    known = [(c, float(rates.iloc[i])) for i, c in enumerate(centers) if pd.notna(rates.iloc[i])]
    if len(known) < 2:
        return float(p_home)
    x, y = zip(*known)
    return float(np.clip(np.interp(p_home, x, y), .05, .95))


def save_predictions(day: date, games: list[dict], results: pd.DataFrame,
                     data_dir: Path = DATA_DIR, lineups: dict[str, list[str]] | None = None) -> int:
    """Enregistre sans doublonner les prédictions d'une soirée."""
    path = _path(data_dir)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=PREDICTION_COLUMNS)
    rows = []
    for i, game in enumerate(games):
        r = results.iloc[i]
        p_home = float(r.p_home)
        rows.append({
            "GAME_ID": str(game.get("game_id", f"UP{i}")), "GAME_DATE": day.isoformat(),
            "HOME": game["home"], "AWAY": game["away"], "p_home": p_home,
            "raw_p_home": float(getattr(r, "raw_p_home", p_home)),
            "favori": game["home"] if p_home >= .5 else game["away"],
            "pred_home_win": int(p_home >= .5), "pred_margin": float(r.margin),
            "pred_total": float(r.total), "lineup_edge": float(getattr(r, "lineup_edge", 0.0)), "confiance": r.confiance,
            "actual_home_win": None, "actual_margin": None, "actual_total": None,
            "home_starters": " | ".join((lineups or {}).get(game["home"], [])),
            "away_starters": " | ".join((lineups or {}).get(game["away"], [])),
            "settled_at": None, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    new = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    combined = pd.concat([old, new], ignore_index=True).drop_duplicates("GAME_ID", keep="last")
    combined.to_csv(path, index=False)
    return len(new)


def settle_predictions(team_games: pd.DataFrame, data_dir: Path = DATA_DIR) -> int:
    """Ajoute les scores finaux aux prédictions déjà enregistrées."""
    path = _path(data_dir)
    if not path.exists():
        return 0
    pred = pd.read_csv(path, dtype={"GAME_ID": str})
    if pred.empty:
        return 0
    # Une colonne entièrement vide est lue comme float par pandas ; elle doit
    # rester textuelle quand on y écrit l'horodatage de règlement.
    pred["settled_at"] = pred["settled_at"].astype("object")
    scores = team_games[["GAME_ID", "TEAM", "PTS", "OPP_PTS"]].copy()
    scores["GAME_ID"] = scores.GAME_ID.astype(str)
    scores = scores.rename(columns={"TEAM": "HOME", "PTS": "HOME_PTS", "OPP_PTS": "AWAY_PTS"})
    scores = scores.merge(pred[["GAME_ID", "HOME"]], on=["GAME_ID", "HOME"]).drop_duplicates("GAME_ID")
    if scores.empty:
        return 0
    lookup = scores.set_index("GAME_ID")
    changed = 0
    for i, row in pred.iterrows():
        if row.GAME_ID not in lookup.index or pd.notna(row.actual_home_win):
            continue
        s = lookup.loc[row.GAME_ID]
        home_pts, away_pts = float(s.HOME_PTS), float(s.AWAY_PTS)
        pred.loc[i, "actual_home_win"] = int(home_pts > away_pts)
        pred.loc[i, "actual_margin"] = home_pts - away_pts
        pred.loc[i, "actual_total"] = home_pts + away_pts
        pred.loc[i, "settled_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        changed += 1
    if changed:
        pred.to_csv(path, index=False)
    return changed
