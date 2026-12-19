#!/usr/bin/env python3
"""Génère des journaux de matchs SIMULÉS (même format que nba_api) pour tester l'app sans internet.

  python dev/make_fake_data.py            # écrit data/team_games.csv et data/player_games.csv

Attention : ce sont de fausses données. Supprime-les avant de lancer la vraie collecte.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nbapred.config import DATA_DIR, TEAMS, season_label  # noqa: E402

rng = np.random.default_rng(42)
ABBR = list(TEAMS)
BASE_MIN = np.array([34, 33, 31, 29, 27, 22, 20, 16, 14, 10, 6, 4], float)
CURRENT, TODAY = 2026, date(2026, 10, 23)


def schedule(year: int):
    """1230 matchs : chaque paire dans les deux sens + 24 tours aléatoires, répartis sur ~170 jours."""
    games = [(h, a) for h in ABBR for a in ABBR if h != a]
    for _ in range(24):
        order = rng.permutation(ABBR)
        games += [(order[i], order[i + 1]) if rng.random() < .5 else (order[i + 1], order[i]) for i in range(0, 30, 2)]
    rng.shuffle(games)
    start, days, out, k = date(year, 10, 22), 172, [], 0
    remaining = list(games)
    for d in range(days + 60):
        if not remaining:
            break
        used, todays, keep = set(), 0, []
        cap = int(rng.integers(4, 13))
        for h, a in remaining:
            if todays < cap and h not in used and a not in used:
                out.append((start + timedelta(d), h, a))
                used |= {h, a}
                todays += 1
            else:
                keep.append((h, a))
        remaining = keep
    return out


def simulate():
    teams_rows, players_rows = [], []
    strength = {t: rng.normal(0, 4) for t in ABBR}
    pace = {t: rng.normal(99, 2) for t in ABBR}
    roster = {}
    pid = 1000
    for t in ABBR:
        skills = np.r_[rng.uniform(0.6, 2.2, 3), rng.uniform(0.2, 1.2, 3), rng.uniform(-0.2, 0.6, 6)]
        roster[t] = [(pid + i, f"Joueur {t}{i + 1}", skills[i]) for i in range(12)]
        pid += 12
    for year in range(2021, CURRENT + 1):
        lg = 111 + 1.2 * (year - 2021)
        for t in ABBR:
            strength[t] = 0.6 * strength[t] + rng.normal(0, 3)
        for n, (d, h, a) in enumerate(schedule(year), start=1):
            if d > TODAY:
                continue
            gid = f"002{year % 100:02d}{n:05d}"
            avail = {}
            pen = {}
            for t in (h, a):
                av = [rng.random() > (0.12 if i < 3 else 0.06) for i in range(12)]
                avail[t] = av
                pen[t] = sum(roster[t][i][2] * BASE_MIN[i] / 32 for i in range(12) if not av[i]) * 1.6
            mg = (strength[h] - pen[h]) - (strength[a] - pen[a]) + 2.8 + rng.normal(0, 11.5)
            tot = 2 * lg * ((pace[h] + pace[a]) / 198) + rng.normal(0, 15)
            hp, ap = int(round((tot + mg) / 2)), int(round((tot - mg) / 2))
            if hp == ap:
                hp += 1 if mg >= 0 else 0
                ap += 1 if mg < 0 else 0
            for t, o, pts, opp, home in ((h, a, hp, ap, 1), (a, h, ap, hp, 0)):
                ftm_target = int(rng.poisson(17)); fta = max(ftm_target + 3, int(rng.poisson(22)))
                ftm = ftm_target
                f3a = int(rng.poisson(35)); f3m = int(round(f3a * rng.normal(0.36, 0.04)))
                rest = pts - ftm - f3m
                if rest % 2:
                    ftm -= 1; rest += 1
                fgm = rest // 2
                fga = int(round(fgm / rng.normal(0.47, 0.03)))
                oreb, dreb = int(rng.poisson(10)), int(rng.poisson(34))
                teams_rows.append({
                    "SEASON_ID": f"2{year}", "TEAM_ID": ABBR.index(t) + 1, "TEAM_ABBREVIATION": t, "TEAM_NAME": TEAMS[t][0],
                    "GAME_ID": gid, "GAME_DATE": d.isoformat(),
                    "MATCHUP": f"{t} vs. {o}" if home else f"{t} @ {o}", "WL": "W" if pts > opp else "L",
                    "MIN": 240, "PTS": pts, "FGM": fgm, "FGA": fga, "FG3M": f3m, "FG3A": f3a, "FTM": ftm, "FTA": fta,
                    "OREB": oreb, "DREB": dreb, "REB": oreb + dreb, "AST": int(rng.poisson(25)), "STL": int(rng.poisson(7.5)),
                    "BLK": int(rng.poisson(5)), "TOV": int(rng.poisson(13.5)), "PF": int(rng.poisson(19)),
                    "PLUS_MINUS": pts - opp, "IS_HOME": home, "SEASON": season_label(year)})
                av = avail[t]
                mins = np.where(av, BASE_MIN, 0.0)
                mins = mins / mins.sum() * 240
                for i, (p_id, name, k) in enumerate(roster[t]):
                    m = mins[i]
                    if m < 1:
                        continue
                    ppts = rng.poisson(m * (0.25 + 0.12 * k)); fgm_p = int(round(ppts * 0.35)); ftm_p = int(round(ppts * 0.15))
                    players_rows.append({
                        "PLAYER_ID": p_id, "PLAYER_NAME": name, "TEAM_ABBREVIATION": t, "GAME_ID": gid, "GAME_DATE": d.isoformat(),
                        "MIN": round(float(m), 1), "PTS": int(ppts), "FGM": fgm_p, "FGA": int(round(fgm_p / 0.46)),
                        "FTM": ftm_p, "FTA": int(round(ftm_p / 0.78)), "OREB": int(rng.poisson(m * 0.03 * (1 + .3 * k))),
                        "DREB": int(rng.poisson(m * 0.1 * (1 + .4 * k))), "AST": int(rng.poisson(m * (0.08 + 0.04 * k))),
                        "STL": int(rng.poisson(m * 0.03)), "BLK": int(rng.poisson(m * 0.02)), "TOV": int(rng.poisson(m * 0.06)),
                        "PF": int(rng.poisson(m * 0.07)), "PLUS_MINUS": int(rng.normal((pts - opp) * m / 48, 4))})
    return pd.DataFrame(teams_rows), pd.DataFrame(players_rows)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    tg, pg = simulate()
    tg.to_csv(DATA_DIR / "team_games.csv", index=False)
    pg.to_csv(DATA_DIR / "player_games.csv", index=False)
    print(f"{len(tg)} lignes équipes, {len(pg)} lignes joueurs -> {DATA_DIR} (DONNÉES SIMULÉES)")
