"""Construction du jeu de données "un match par ligne" (toutes les variables sont calculées AVANT le match)."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from . import config as C
from .state import EngineState, sequential_pass

# variables utilisées par les modèles
PAIR_FEATURES = ["elo_diff", "net_bl_diff", "net10_diff", "wpct10_diff", "rest_diff",
                 "h_b2b", "a_b2b", "h_abs", "a_abs", "srs_diff", "h2h_margin", "h2h_win"]
TOTAL_FEATURES = ["exp_total", "pace_bl", "pace10", "lg_ppg2", "b2b_sum", "abs_sum", "h2h_total"]
ALL_FEATURES = sorted(set(PAIR_FEATURES + TOTAL_FEATURES))
TEAM_COLS = ["ortg_bl", "drtg_bl", "pace_bl", "net_bl", "ortg10", "drtg10", "pace10", "net10",
             "win10", "rest", "b2b", "prior_srs", "n_prior"]


def _h2h_features(g: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Ajoute les confrontations directes disponibles avant chaque match.

    Les valeurs sont calculées dans l'ordre chronologique : le match courant
    n'est ajouté à l'historique qu'après avoir produit ses variables.
    """
    history = defaultdict(lambda: deque(maxlen=window))
    margins, wins, totals, counts = [], [], [], []
    for row in g.itertuples(index=False):
        key = tuple(sorted((row.HOME, row.AWAY)))
        prior = history[key]
        # Réoriente chaque match passé du point de vue du domicile courant.
        current = [(row.HOME, margin, total, win) if home == row.HOME
                   else (row.HOME, -margin, total, 1 - win)
                   for home, margin, total, win in prior]
        margins.append(float(np.mean([item[1] for item in current])) if current else 0.0)
        wins.append(float(np.mean([item[3] for item in current])) if current else 0.5)
        totals.append(float(np.mean([item[2] for item in current])) if current else 0.0)
        counts.append(len(current))

        if pd.notna(row.home_pts) and pd.notna(row.away_pts):
            history[key].append((row.HOME, float(row.home_pts - row.away_pts),
                                 float(row.home_pts + row.away_pts),
                                 float(row.home_pts > row.away_pts)))

    out = g.copy()
    out["h2h_margin"] = margins
    out["h2h_win"] = wins
    out["h2h_total"] = totals
    out["h2h_n"] = counts
    return out


def _append_upcoming(tg: pd.DataFrame, upcoming: pd.DataFrame | None) -> pd.DataFrame:
    """Ajoute deux lignes (domicile / extérieur) sans statistiques par match à venir."""
    if upcoming is None or upcoming.empty:
        return tg
    rows = []
    for u in upcoming.itertuples(index=False):
        for team, opp, home in ((u.HOME, u.AWAY, 1), (u.AWAY, u.HOME, 0)):
            rows.append({"GAME_ID": u.GAME_ID, "GAME_DATE": pd.Timestamp(u.GAME_DATE), "SEASON": u.SEASON,
                         "TEAM": team, "OPP": opp, "IS_HOME": home})
    return pd.concat([tg, pd.DataFrame(rows)], ignore_index=True)


def _team_rolling(tg: pd.DataFrame, prior_srs: pd.DataFrame | None) -> pd.DataFrame:
    """Forme de chaque équipe avant chaque match : saison en cours mélangée au prior, 10 derniers matchs, repos."""
    tg = tg.sort_values(["GAME_DATE", "GAME_ID", "IS_HOME"]).reset_index(drop=True)
    tg["win"] = np.where(tg.PTS.notna(), tg.win, np.nan)
    seasons = sorted(tg.SEASON.unique())
    prev = dict(zip(seasons[1:], seasons[:-1]))

    by_ts = tg.groupby(["TEAM", "SEASON"], sort=False)
    by_t = tg.groupby("TEAM", sort=False)
    n_prior = by_ts.cumcount().to_numpy()                        # matchs déjà joués cette saison
    season_mean = tg.groupby(["TEAM", "SEASON"])[["ortg", "drtg", "pace"]].mean()
    key = pd.MultiIndex.from_arrays([tg.TEAM, tg.SEASON.map(prev)])
    w = n_prior / (n_prior + C.PRIOR_GAMES)

    for c in ("ortg", "drtg", "pace"):
        lg = tg[c].mean()
        prior = season_mean[c].reindex(key).to_numpy()
        prior = np.where(np.isnan(prior), lg, (1 - C.PRIOR_SHRINK) * prior + C.PRIOR_SHRINK * lg)
        sea = by_ts[c].transform(lambda s: s.shift(1).expanding().mean()).to_numpy()
        tg[f"{c}_bl"] = w * np.nan_to_num(sea) + (1 - w) * prior
        tg[f"{c}10"] = by_t[c].transform(lambda s: s.shift(1).rolling(C.ROLL, min_periods=3).mean())
        tg[f"{c}10"] = tg[f"{c}10"].fillna(tg[f"{c}_bl"])
    tg["win10"] = by_t["win"].transform(lambda s: s.shift(1).rolling(C.ROLL, min_periods=3).mean()).fillna(0.5)
    tg["net_bl"] = tg.ortg_bl - tg.drtg_bl
    tg["net10"] = tg.ortg10 - tg.drtg10

    days = by_t.GAME_DATE.diff().dt.days
    tg["rest"] = days.fillna(7).clip(1, 7)
    tg["b2b"] = (days == 1).astype(int)
    tg["n_prior"] = n_prior

    if prior_srs is not None:
        tg = tg.merge(prior_srs, on=["TEAM", "SEASON"], how="left")
    else:
        tg["prior_srs"] = np.nan
    tg["prior_srs"] = tg.prior_srs.fillna(0.0)
    return tg


def _games_frame(tg: pd.DataFrame) -> pd.DataFrame:
    """Un match par ligne : variables de l'équipe à domicile (h_) et à l'extérieur (a_)."""
    home = tg[tg.IS_HOME == 1].set_index("GAME_ID")
    away = tg[tg.IS_HOME == 0].set_index("GAME_ID")
    common = home.index.intersection(away.index)
    home, away = home.loc[common], away.loc[common]
    g = pd.DataFrame({"GAME_DATE": home.GAME_DATE, "SEASON": home.SEASON, "HOME": home.TEAM, "AWAY": away.TEAM,
                      "home_pts": home.PTS, "away_pts": away.PTS})
    for c in TEAM_COLS:
        g[f"h_{c}"] = home[c]
        g[f"a_{c}"] = away[c]
    g = g.reset_index().sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    g = _h2h_features(g)

    # moyenne de points par équipe dans la ligue : saison en cours mélangée à la saison précédente
    tot = (g.home_pts + g.away_pts) / 2
    n = g.groupby("SEASON").cumcount().to_numpy()
    sea = tot.groupby(g.SEASON).transform(lambda s: s.shift(1).expanding().mean()).to_numpy()
    seasons = sorted(g.SEASON.unique())
    smean = tot.groupby(g.SEASON).mean()
    prior = g.SEASON.map(dict(zip(seasons[1:], seasons[:-1]))).map(smean).fillna(tot.mean()).to_numpy()
    w = n / (n + C.LG_PRIOR_GAMES)
    g["lg_ppg"] = w * np.nan_to_num(sea) + (1 - w) * prior
    return g


def build_dataset(tg: pd.DataFrame, pg: pd.DataFrame, upcoming: pd.DataFrame | None = None,
                  absent: dict | None = None, prior_srs: pd.DataFrame | None = None):
    """Retourne (matchups, state). `upcoming` : GAME_ID, GAME_DATE, SEASON, HOME, AWAY (matchs à prédire)."""
    tg = _append_upcoming(tg, upcoming)
    tg = _team_rolling(tg, prior_srs)
    g = _games_frame(tg)

    elo_abs, state = sequential_pass(g[["GAME_ID", "GAME_DATE", "SEASON", "HOME", "AWAY", "home_pts", "away_pts"]],
                                     pg, absent)
    m = g.merge(elo_abs, on="GAME_ID")

    m["elo_diff"] = m.h_elo - m.a_elo
    m["net_bl_diff"] = m.h_net_bl - m.a_net_bl
    m["net10_diff"] = m.h_net10 - m.a_net10
    m["wpct10_diff"] = m.h_win10 - m.a_win10
    m["rest_diff"] = m.h_rest - m.a_rest
    m["srs_diff"] = m.h_prior_srs - m.a_prior_srs
    m["pace_bl"] = (m.h_pace_bl + m.a_pace_bl) / 2
    m["pace10"] = (m.h_pace10 + m.a_pace10) / 2
    m["exp_total"] = ((m.h_ortg_bl + m.a_drtg_bl) / 2 + (m.a_ortg_bl + m.h_drtg_bl) / 2) * m.pace_bl / 100
    m["lg_ppg2"] = m.lg_ppg * 2
    m["b2b_sum"] = m.h_b2b + m.a_b2b
    m["abs_sum"] = m.h_abs + m.a_abs

    m["UPCOMING"] = m.home_pts.isna()
    m["home_win"] = np.where(m.UPCOMING, np.nan, (m.home_pts > m.away_pts).astype(float))
    m["margin"] = m.home_pts - m.away_pts
    m["total"] = m.home_pts + m.away_pts
    seasons = sorted(m.SEASON.unique())
    m["season_idx"] = m.SEASON.map({s: i for i, s in enumerate(seasons)})
    m[ALL_FEATURES] = m[ALL_FEATURES].fillna(0.0)
    return m, state


def team_table(tg: pd.DataFrame, state: EngineState) -> pd.DataFrame:
    """Tableau de bord des équipes pour la saison la plus récente."""
    season = tg.SEASON.max()
    cur = tg[tg.SEASON == season]
    rows = []
    for team, d in cur.groupby("TEAM"):
        d = d.sort_values("GAME_DATE")
        last = d.tail(C.ROLL)
        rows.append({"Équipe": team, "V": int(d.win.sum()), "D": int(len(d) - d.win.sum()),
                     "Elo": round(state.elo.get(team, C.ELO_INIT)),
                     "ORtg": d.ortg.mean(), "DRtg": d.drtg.mean(), "Net": d.ortg.mean() - d.drtg.mean(),
                     "Pace": d.pace.mean(), "Net (10 derniers)": last.ortg.mean() - last.drtg.mean()})
    out = pd.DataFrame(rows).sort_values("Elo", ascending=False).reset_index(drop=True)
    out.index += 1
    return out.round(1)
