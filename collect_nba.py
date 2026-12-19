#!/usr/bin/env python3
"""Collecte des journaux de matchs NBA (nba_api) -> dossier data/.

  python collect_nba.py                      # 2021-22 -> saison en cours
  python collect_nba.py --from_season 2018   # remonter plus loin (année de début)
  python collect_nba.py --today              # affiche les matchs du soir

Lance-le depuis ton ordinateur (les IP de serveurs cloud sont souvent bloquées par la NBA).
"""
import argparse
from datetime import date

from nbapred.collect import CollectError, fetch_schedule, update_logs
from nbapred.config import DATA_DIR, FIRST_SEASON, current_season_start

ap = argparse.ArgumentParser()
ap.add_argument("--from_season", type=int, default=FIRST_SEASON, help="année de début de la 1re saison")
ap.add_argument("--current", type=int, default=current_season_start(), help="année de début de la saison en cours")
ap.add_argument("--season_type", default="Regular Season")
ap.add_argument("--pause", type=float, default=2.5, help="secondes entre deux appels")
ap.add_argument("--today", action="store_true", help="liste les matchs du jour")
args = ap.parse_args()

if args.today:
    try:
        print(fetch_schedule(date.today()).to_string(index=False))
    except CollectError as e:
        print(e)
else:
    update_logs(args.from_season, args.current, DATA_DIR, args.pause, args.season_type)
