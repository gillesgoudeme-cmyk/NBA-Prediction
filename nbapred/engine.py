"""Moteur : relie données, variables et modèles pour prédire les matchs d'une soirée."""
from datetime import date

import numpy as np
import pandas as pd

from . import config as C
from . import models
from .features import ALL_FEATURES, build_dataset, team_table
from .state import EngineState


class Engine:
    def __init__(self, tg: pd.DataFrame, pg: pd.DataFrame, prior_srs: pd.DataFrame | None = None):
        self.tg, self.pg, self.prior_srs = tg, pg, prior_srs
        self._cache: dict = {}

    # ------------------------------------------------------------------ jeu de données
    def _history(self, as_of: date | None):
        """Historique strictement avant `as_of` (None = toutes les données)."""
        if as_of is None:
            return self.tg, self.pg
        cut = pd.Timestamp(as_of)
        return self.tg[self.tg.GAME_DATE < cut], self.pg[self.pg.GAME_DATE < cut]

    def dataset(self, as_of: date | None = None, upcoming: pd.DataFrame | None = None, absent: dict | None = None):
        key = (as_of, None if upcoming is None else upcoming.to_csv(),
               None if not absent else tuple(sorted((k, tuple(sorted(v))) for k, v in absent.items())))
        if key not in self._cache:
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
            tg, pg = self._history(as_of)
            self._cache[key] = build_dataset(tg, pg, upcoming, absent, self.prior_srs)
        return self._cache[key]

    def state(self, as_of: date | None = None) -> EngineState:
        return self.dataset(as_of)[1]

    def rotation(self, team: str, as_of: date | None = None) -> pd.DataFrame:
        rot = self.state(as_of).rotation.get(team)
        return rot if rot is not None else pd.DataFrame(columns=["player_id", "joueur", "min", "gs_par_min", "vor"])

    def teams_table(self, as_of: date | None = None) -> pd.DataFrame:
        tg, _ = self._history(as_of)
        return team_table(tg, self.state(as_of))

    # ------------------------------------------------------------------ prédiction
    def _lineup_edge(self, team: str, starters: list[str], as_of: date) -> float:
        """Différence de force entre titulaires annoncés et cinq joueurs attendus."""
        rot = self.rotation(team, as_of).sort_values("vor", ascending=False)
        if len(rot) < 5 or len(starters) < 5:
            return 0.0
        expected = rot.head(5)
        names = {" ".join(str(x).lower().split()) for x in starters}
        actual = rot[rot.joueur.map(lambda x: " ".join(str(x).lower().split()).strip().lower().replace("  ", " ")).isin(names)]
        if len(actual) < 5:
            return 0.0
        return float(actual.vor.sum() - expected.vor.sum())

    def predict(self, as_of: date, games: list[dict], absent: dict | None = None,
                lineups: dict[str, list[str]] | None = None) -> pd.DataFrame:
        """games : [{'home': 'BOS', 'away': 'NYK', 'game_id': optionnel}]
        absent : {('home'|'away', index_du_match): [player_id, ...]} -> converti en absences par équipe."""
        season = C.season_for_date(as_of)
        up = pd.DataFrame([{"GAME_ID": f"UP{i}", "GAME_DATE": pd.Timestamp(as_of), "SEASON": season,
                            "HOME": g["home"], "AWAY": g["away"]} for i, g in enumerate(games)])
        absent_map = {}
        for (side, i), pids in (absent or {}).items():
            team = games[i]["home" if side == "home" else "away"]
            absent_map[(f"UP{i}", team)] = set(pids)

        m, _ = self.dataset(as_of, up, absent_map)
        train = m[(~m.UPCOMING) & (m.season_idx >= C.BURN_IN)]
        if len(train) < 1500:
            raise ValueError(f"Historique insuffisant ({len(train)} matchs) : collecte plus de saisons (--from_season).")
        bundle = models.fit(train)
        rows = m[m.UPCOMING].copy()
        rows["order"] = rows.GAME_ID.str[2:].astype(int)
        rows = rows.sort_values("order")
        pred = models.predict(bundle, rows)

        # Ajustement léger et plafonné : les titulaires confirmés ne remplacent
        # pas le modèle, ils corrigent seulement un écart entre le cinq attendu
        # et le cinq annoncé. Il est nul si la source est incomplète.
        lineup_edges = []
        for i, game in enumerate(games):
            h = self._lineup_edge(game["home"], (lineups or {}).get(game["home"], []), as_of)
            a = self._lineup_edge(game["away"], (lineups or {}).get(game["away"], []), as_of)
            lineup_edges.append(h - a)
        pred["raw_p_home"] = pred.p_home.copy()
        pred["lineup_edge"] = lineup_edges
        pred["p_home"] = np.clip(pred.p_home + np.array(lineup_edges) * 0.008, 0.05, 0.95)

        out = rows[["GAME_ID", "HOME", "AWAY", "elo_diff", "net_bl_diff", "net10_diff", "rest_diff",
                    "h_b2b", "a_b2b", "h_abs", "a_abs", "h_n_prior", "a_n_prior",
                    "h2h_n", "h2h_margin", "h2h_win"]].join(pred)
        out["sigma_margin"], out["sigma_total"] = bundle.sigma_margin, bundle.sigma_total
        out["confiance"] = np.select([np.abs(out.p_home - 0.5) >= 0.2, np.abs(out.p_home - 0.5) >= 0.1],
                                     ["Forte", "Moyenne"], "Faible")
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------ évaluation
    def backtest(self):
        m, _ = self.dataset(None)
        return models.backtest(m)
