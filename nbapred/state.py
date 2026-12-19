"""Passe séquentielle sur les matchs : Elo et impact des absences (état "avant match").

Tout est calculé AVANT le match avec uniquement le passé, donc sans fuite d'information.
Pour un match à venir, les absents sont fournis par l'utilisateur ; pour un match passé,
ce sont les joueurs de la rotation qui n'apparaissent pas dans la feuille de match.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd

from . import config as C


@dataclass
class EngineState:
    elo: dict = field(default_factory=dict)          # équipe -> Elo après le dernier match
    rotation: dict = field(default_factory=dict)     # équipe -> DataFrame (rotation actuelle)


def _elo_expected(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def _elo_update(h: float, a: float, hp: float, ap: float) -> tuple[float, float]:
    """Mise à jour Elo avec multiplicateur de marge (méthode type FiveThirtyEight)."""
    diff = h + C.ELO_HFA - a
    mov = hp - ap
    home_won = 1.0 if mov > 0 else 0.0
    winner_diff = diff if mov > 0 else -diff
    mult = ((abs(mov) + 3) ** 0.8) / (7.5 + 0.006 * winner_diff)
    delta = C.ELO_K * mult * (home_won - _elo_expected(diff))
    return h + delta, a - delta


def sequential_pass(games: pd.DataFrame, players: pd.DataFrame, absent: dict | None = None):
    """games : GAME_ID, GAME_DATE, SEASON, HOME, AWAY, home_pts, away_pts (NaN = match à venir), trié par date.
    players : GAME_ID, TEAM, PLAYER_ID, PLAYER_NAME, MIN, GS.
    absent  : {(GAME_ID, TEAM): {player_id, ...}} pour les matchs à venir.
    Retourne (DataFrame [GAME_ID, h_elo, a_elo, h_abs, a_abs], EngineState).
    """
    absent = absent or {}
    names = dict(zip(players.PLAYER_ID, players.PLAYER_NAME))
    roster = {k: (g.PLAYER_ID.to_numpy(), g.MIN.to_numpy(float), g.GS.to_numpy(float))
              for k, g in players.groupby(["GAME_ID", "TEAM"], sort=False)}

    elo = defaultdict(lambda: C.ELO_INIT)
    hist = defaultdict(lambda: deque(maxlen=C.PLAYER_WINDOW))   # joueur -> [(min, gs)]
    recent = defaultdict(lambda: deque(maxlen=C.ROT_WINDOW))    # équipe -> [{joueur: min}]

    def rotation_rows(team: str) -> list[dict]:
        games_ = recent[team]
        n = len(games_)
        if n == 0:
            return []
        tot, app = Counter(), Counter()
        for d in games_:
            for pid, m in d.items():
                tot[pid] += m
                app[pid] += 1
        top = [p for p in sorted(tot, key=tot.get, reverse=True) if app[p] >= 2][: C.ROT_SIZE]
        rows = []
        for pid in top:
            h = hist[pid]
            smin, sgs = sum(m for m, _ in h), sum(g for _, g in h)
            gspm = (sgs + C.PRIOR_GSPM * C.K_MIN) / (smin + C.K_MIN)    # niveau rétréci vers la moyenne
            mpg = tot[pid] / app[pid]                                   # minutes quand il joue
            rows.append({"player_id": pid, "joueur": names.get(pid, str(pid)), "min": mpg,
                         "gs_par_min": gspm, "vor": max(0.0, mpg * (gspm - C.REPL_GSPM))})
        return rows

    def abs_impact(team: str, gid: str, upcoming: bool) -> float:
        rows = rotation_rows(team)
        if not rows:
            return 0.0
        if upcoming:
            gone = absent.get((gid, team), set())
        else:
            if (gid, team) not in roster:      # feuille de match manquante : on ne suppose rien
                return 0.0
            played = set(roster[(gid, team)][0])
            gone = {r["player_id"] for r in rows} - played
        return float(sum(r["vor"] for r in rows if r["player_id"] in gone))

    out, last_season = [], None
    for g in games.itertuples(index=False):
        if g.SEASON != last_season:
            if last_season is not None:   # retour partiel vers la moyenne à chaque nouvelle saison
                for t in list(elo):
                    elo[t] = C.ELO_CARRY * elo[t] + (1 - C.ELO_CARRY) * C.ELO_MEAN
                # La rotation appartient à la saison en cours. Cela évite
                # de conserver un joueur transféré dans l'ancienne équipe.
                recent.clear()
            last_season = g.SEASON
        upcoming = pd.isna(g.home_pts)
        he, ae = elo[g.HOME], elo[g.AWAY]
        out.append((g.GAME_ID, he, ae, abs_impact(g.HOME, g.GAME_ID, upcoming), abs_impact(g.AWAY, g.GAME_ID, upcoming)))
        if upcoming:
            continue
        elo[g.HOME], elo[g.AWAY] = _elo_update(he, ae, g.home_pts, g.away_pts)
        for team in (g.HOME, g.AWAY):
            if (g.GAME_ID, team) in roster:
                pids, mins, gss = roster[(g.GAME_ID, team)]
                recent[team].append(dict(zip(pids, mins)))
                for pid, m, s in zip(pids, mins, gss):
                    hist[pid].append((m, s))

    state = EngineState(
        elo=dict(elo),
        rotation={t: pd.DataFrame(rotation_rows(t)) for t in list(recent)},
    )
    return pd.DataFrame(out, columns=["GAME_ID", "h_elo", "a_elo", "h_abs", "a_abs"]), state
