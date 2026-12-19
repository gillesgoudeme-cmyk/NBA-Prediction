"""Récupération des titulaires confirmés depuis le flux live NBA."""
from __future__ import annotations

import json
from urllib.request import Request, urlopen


class LineupError(Exception):
    pass


def _get_json(url: str) -> dict:
    req = Request(url, headers={"User-Agent": "NBA-Predictor/1.0"})
    with urlopen(req, timeout=6) as response:
        return json.loads(response.read().decode("utf-8"))


def _starters(team: dict) -> list[str]:
    players = team.get("players", [])
    return [p.get("profile", {}).get("displayName", p.get("name", ""))
            for p in players if p.get("starter") in (True, 1, "1", "true")]


def fetch_announced_lineups(games: list[dict]) -> dict[str, list[str]]:
    """Retourne {équipe: titulaires} pour les matchs dont le flux les connaît."""
    result = {}
    for game in games:
        game_id = str(game.get("game_id", ""))
        if not game_id or game_id.startswith("m"):
            continue
        url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
        try:
            payload = _get_json(url).get("game", {})
            for key in ("homeTeam", "awayTeam"):
                team = payload.get(key, {})
                starters = _starters(team)
                if len(starters) >= 5:
                    result[team.get("teamTricode", "")] = starters[:5]
        except Exception:
            continue
    return {k: v for k, v in result.items() if k}
