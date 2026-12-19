import unittest

import pandas as pd

from nbapred.data import DataValidationError, validate_download
from nbapred.features import _h2h_features
from nbapred.state import sequential_pass
from nbapred.injuries import _status_near_name
from nbapred.models import error_diagnostics
from nbapred.lineups import _starters


class DataValidationTests(unittest.TestCase):
    def test_team_log_requires_expected_columns(self):
        with self.assertRaises(DataValidationError):
            validate_download(pd.DataFrame({"GAME_ID": ["1"]}), "T")

    def test_player_log_reports_duplicate_rows(self):
        df = pd.DataFrame({
            "GAME_ID": ["1", "1"], "GAME_DATE": ["2026-10-01", "2026-10-01"],
            "TEAM_ABBREVIATION": ["LAL", "LAL"], "PLAYER_ID": [1, 1],
            "PLAYER_NAME": ["Player", "Player"], "MIN": [10, 10],
        })
        report = validate_download(df, "P")
        self.assertEqual(report["doublons"], 1)


class HeadToHeadTests(unittest.TestCase):
    def test_h2h_is_strictly_prior_and_reoriented(self):
        games = pd.DataFrame({
            "GAME_ID": ["1", "2", "3"],
            "GAME_DATE": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]),
            "HOME": ["BOS", "BOS", "NYK"], "AWAY": ["NYK", "NYK", "BOS"],
            "home_pts": [110, 100, None], "away_pts": [100, 105, None],
        })
        out = _h2h_features(games)
        self.assertEqual(out.loc[0, "h2h_n"], 0)
        self.assertEqual(out.loc[1, "h2h_n"], 1)
        self.assertAlmostEqual(out.loc[1, "h2h_margin"], 10.0)
        self.assertEqual(out.loc[2, "h2h_n"], 2)
        self.assertAlmostEqual(out.loc[2, "h2h_margin"], -2.5)


class RotationTests(unittest.TestCase):
    def test_roster_does_not_carry_player_into_new_season(self):
        games = pd.DataFrame({
            "GAME_ID": ["old", "new1", "new2", "up"],
            "GAME_DATE": pd.to_datetime(["2025-04-01", "2026-10-01", "2026-10-03", "2026-10-05"]),
            "SEASON": ["2024-25", "2025-26", "2025-26", "2025-26"],
            "HOME": ["LAL", "LAL", "LAL", "LAL"],
            "AWAY": ["BOS", "BOS", "BOS", "BOS"],
            "home_pts": [110, 105, 108, None], "away_pts": [100, 99, 101, None],
        })
        players = pd.DataFrame({
            "GAME_ID": ["old", "old", "new1", "new1", "new2", "new2"],
            "TEAM": ["LAL", "BOS", "LAL", "BOS", "LAL", "BOS"],
            "PLAYER_ID": [23, 2, 99, 2, 99, 2],
            "PLAYER_NAME": ["Old Player", "Opponent", "New Player", "Opponent", "New Player", "Opponent"],
            "MIN": [35, 30, 30, 30, 30, 30],
            "GS": [20, 10, 20, 10, 20, 10],
        })
        state = sequential_pass(games, players)[1]
        rotation = state.rotation.get("LAL", pd.DataFrame())
        self.assertNotIn(23, set(rotation.get("player_id", [])))


class InjuryReportTests(unittest.TestCase):
    def test_status_parser_handles_pdf_column_spacing(self):
        text = "Boston Celtics\nJayson Tatum\nFever\nQuestionable\n"
        self.assertEqual(_status_near_name(text, "Jayson Tatum"), "Questionable")

    def test_status_parser_does_not_match_unrelated_player(self):
        self.assertIsNone(_status_near_name("Jayson Tatum Out", "Jaylen Brown"))


class DiagnosticTests(unittest.TestCase):
    def test_error_diagnostics_reports_context_buckets(self):
        oos = pd.DataFrame({
            "p_home": [0.51, 0.80, 0.52], "home_win": [1, 0, 0],
            "margin": [1, 8, -1], "margin_true": [2, -4, 3],
            "h_b2b": [0, 1, 0], "a_b2b": [0, 0, 0],
        })
        out = error_diagnostics(oos)
        self.assertIn("Matchs serrés (< 60%)", set(out.situation))
        self.assertEqual(int(out.loc[out.situation == "Tous les matchs", "matchs"].iloc[0]), 3)


class LineupTests(unittest.TestCase):
    def test_extracts_only_confirmed_starters(self):
        team = {"players": [
            {"starter": True, "profile": {"displayName": "A"}},
            {"starter": False, "profile": {"displayName": "B"}},
        ]}
        self.assertEqual(_starters(team), ["A"])


if __name__ == "__main__":
    unittest.main()
