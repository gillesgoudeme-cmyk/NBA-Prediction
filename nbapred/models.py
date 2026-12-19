"""Modèles : probabilité de victoire (logistique), marge et total (Ridge), backtest walk-forward."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import PAIR_FEATURES, TOTAL_FEATURES


@dataclass
class Bundle:
    win: Pipeline
    margin: Pipeline
    total: Pipeline
    sigma_margin: float   # erreur typique (écart-type) sur la marge, en points
    sigma_total: float    # erreur typique sur le total, en points


def _fit(model: Pipeline, X, y, w) -> Pipeline:
    return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})


def _weights(season_idx: pd.Series) -> np.ndarray:
    return 0.5 ** ((season_idx.max() - season_idx) / C.HALFLIFE)


def _fit_models(train: pd.DataFrame):
    w = _weights(train.season_idx).to_numpy()
    win = _fit(make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
               train[PAIR_FEATURES], train.home_win, w)
    margin = _fit(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))),
                  train[PAIR_FEATURES], train.margin, w)
    total = _fit(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))),
                 train[TOTAL_FEATURES], train.total, w)
    return win, margin, total


def fit(train: pd.DataFrame) -> Bundle:
    """Entraîne les 3 modèles ; l'erreur typique est mesurée hors échantillon sur la dernière saison."""
    counts = train.groupby("season_idx").size()
    full = counts[counts >= 150].index                      # saisons assez fournies pour mesurer l'erreur
    last = full.max() if len(full) else None
    hold = train[train.season_idx == last] if last is not None else train.iloc[:0]
    past = train[train.season_idx < last] if last is not None else train.iloc[:0]
    if len(past) > 800 and len(hold) > 150:
        _, m_, t_ = _fit_models(past)
        sm = float(np.std(hold.margin - m_.predict(hold[PAIR_FEATURES])))
        st = float(np.std(hold.total - t_.predict(hold[TOTAL_FEATURES])))
    else:
        sm, st = 12.5, 17.5   # valeurs typiques NBA si l'historique est trop court
    win, margin, total = _fit_models(train)
    return Bundle(win, margin, total, sm, st)


def predict(b: Bundle, rows: pd.DataFrame) -> pd.DataFrame:
    """Probabilité (mélange logistique + marge), marge, total et scores prédits."""
    p_log = b.win.predict_proba(rows[PAIR_FEATURES])[:, 1]
    marge = b.margin.predict(rows[PAIR_FEATURES])
    total = b.total.predict(rows[TOTAL_FEATURES])
    p_marg = ndtr(marge / b.sigma_margin)
    return pd.DataFrame({
        "p_log": p_log, "p_marg": p_marg, "p_home": (p_log + p_marg) / 2,
        "margin": marge, "total": total,
        "home_pts": (total + marge) / 2, "away_pts": (total - marge) / 2,
    }, index=rows.index)


# --------------------------------------------------------------------------- backtest
def _metrics(y, p) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"précision": float(((p > 0.5) == (y == 1)).mean()),
            "log-loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p))}


def backtest(m: pd.DataFrame, min_train: int = 1000):
    """Walk-forward par saison : entraîne sur le passé, teste sur la saison suivante.

    Retourne (tableau de métriques, prédictions hors échantillon)."""
    done = m[(~m.UPCOMING) & (m.season_idx >= C.BURN_IN)]
    seasons = sorted(done.season_idx.unique())
    parts = []
    for s in seasons:
        train, test = done[done.season_idx < s], done[done.season_idx == s]
        if len(train) < min_train or len(test) < 30:
            continue
        win, margin, total = _fit_models(train)
        res = predict(Bundle(win, margin, total, 12.5, 17.5), test)
        sigma = float(np.std(train.margin - margin.predict(train[PAIR_FEATURES])))
        res["p_marg"] = ndtr(res.margin / sigma)
        res["p_home"] = (res.p_log + res.p_marg) / 2
        res["p_elo"] = LogisticRegression().fit(train[["elo_diff"]], train.home_win).predict_proba(test[["elo_diff"]])[:, 1]
        res["p_base"] = train.home_win.mean()
        parts.append(pd.concat([test[["GAME_ID", "GAME_DATE", "SEASON", "HOME", "AWAY", "home_win", "margin", "total",
                                      "h_b2b", "a_b2b"]]
                                .rename(columns={"margin": "margin_true", "total": "total_true"}), res], axis=1))
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    oos = pd.concat(parts)

    variants = {"Domicile toujours": "p_base", "Elo seul": "p_elo", "Logistique": "p_log",
                "Marge → proba": "p_marg", "Mélange (retenu)": "p_home"}
    rows = []
    for season, d in oos.groupby("SEASON"):
        for label, col in variants.items():
            rows.append({"saison": season, "modèle": label, "matchs": len(d), **_metrics(d.home_win, d[col]),
                         "MAE marge": float((d.margin - d.margin_true).abs().mean()),
                         "MAE total": float((d.total - d.total_true).abs().mean())})
    for label, col in variants.items():
        rows.append({"saison": "TOUTES", "modèle": label, "matchs": len(oos), **_metrics(oos.home_win, oos[col]),
                     "MAE marge": float((oos.margin - oos.margin_true).abs().mean()),
                     "MAE total": float((oos.total - oos.total_true).abs().mean())})
    return pd.DataFrame(rows), oos


def calibration(oos: pd.DataFrame, col: str = "p_home", bins: int = 8) -> pd.DataFrame:
    """Probabilité prédite vs fréquence réelle de victoire à domicile, par tranche."""
    d = oos.copy()
    d["tranche"] = pd.qcut(d[col], bins, duplicates="drop")
    out = d.groupby("tranche", observed=True).agg(prédit=(col, "mean"), réel=("home_win", "mean"), matchs=(col, "size"))
    return out.reset_index(drop=True).round(3)


def reliability_summary(bt: pd.DataFrame, oos: pd.DataFrame) -> dict | None:
    """Résumé lisible de la fiabilité hors échantillon du modèle retenu."""
    if bt.empty or oos.empty:
        return None
    rows = bt[(bt.saison == "TOUTES") & (bt["modèle"] == "Mélange (retenu)")]
    if rows.empty:
        return None
    row = rows.iloc[0]
    cal = calibration(oos)
    cal_gap = float((cal["prédit"] - cal["réel"]).abs().mean()) if not cal.empty else 0.10
    accuracy_score = np.clip((float(row["précision"]) - 0.50) / 0.20, 0, 1)
    brier_score = np.clip((0.25 - float(row["brier"])) / 0.10, 0, 1)
    calibration_score = np.clip(1 - cal_gap / 0.10, 0, 1)
    score = round(100 * (0.45 * accuracy_score + 0.35 * brier_score + 0.20 * calibration_score))
    return {
        "score": score,
        "precision": float(row["précision"]),
        "brier": float(row["brier"]),
        "log_loss": float(row["log-loss"]),
        "mae_marge": float(row["MAE marge"]),
        "mae_total": float(row["MAE total"]),
        "ecart_calibration": cal_gap,
        "matchs": int(row["matchs"]),
    }


def error_diagnostics(oos: pd.DataFrame, col: str = "p_home") -> pd.DataFrame:
    """Découpe les erreurs OOS par niveau de confiance et contexte de match."""
    if oos.empty:
        return pd.DataFrame()
    d = oos.copy()
    d["bon"] = ((d[col] >= 0.5) == (d.home_win == 1)).astype(int)
    d["proba_favori"] = np.maximum(d[col], 1 - d[col])
    d["match_serre"] = d[col].sub(0.5).abs() < 0.10
    d["b2b"] = (d.get("h_b2b", 0) + d.get("a_b2b", 0)) > 0
    groups = [
        ("Tous les matchs", np.ones(len(d), dtype=bool)),
        ("Matchs serrés (< 60%)", d.match_serre.to_numpy()),
        ("Favori >= 60%", (d.proba_favori >= 0.60).to_numpy()),
        ("Favori >= 70%", (d.proba_favori >= 0.70).to_numpy()),
        ("Au moins un back-to-back", d.b2b.to_numpy()),
        ("Marge prévue <= 3 pts", (d.margin.abs() <= 3).to_numpy()),
    ]
    rows = []
    for label, mask in groups:
        part = d.loc[mask]
        if part.empty:
            continue
        rows.append({
            "situation": label,
            "matchs": len(part),
            "précision": part.bon.mean(),
            "proba_favori_moy.": part.proba_favori.mean(),
            "erreur marge": (part.margin - part.margin_true).abs().mean(),
        })
    return pd.DataFrame(rows).round(3)
