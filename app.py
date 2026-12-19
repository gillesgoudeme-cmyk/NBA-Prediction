"""Interface Streamlit : choisis les matchs de la soirée -> victoire, score, spread, total.

Lancer :  streamlit run app.py
"""
from datetime import date, datetime, timedelta
import re
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nbapred import config as C
from nbapred import data
from nbapred.collect import CollectError, fetch_schedule, update_logs
from nbapred.engine import Engine
from nbapred.injuries import InjuryReportError, fetch_injury_report
from nbapred.lineups import fetch_announced_lineups
from nbapred.models import calibration, error_diagnostics, reliability_summary
from nbapred.tracking import calibrate_probability, history_summary, save_predictions, settle_predictions

st.set_page_config(page_title="NBA Predictor", page_icon="🏀", layout="wide")
TEAMS = C.TEAMS
ABBRS = sorted(TEAMS)

# Identifiants officiels utilisés par le CDN NBA pour afficher les logos.
TEAM_IDS = {
    "ATL": 1610612737, "BOS": 1610612738, "BKN": 1610612751, "CHA": 1610612766,
    "CHI": 1610612741, "CLE": 1610612739, "DAL": 1610612742, "DEN": 1610612743,
    "DET": 1610612765, "GSW": 1610612744, "HOU": 1610612745, "IND": 1610612754,
    "LAC": 1610612746, "LAL": 1610612747, "MEM": 1610612763, "MIA": 1610612748,
    "MIL": 1610612749, "MIN": 1610612750, "NOP": 1610612740, "NYK": 1610612752,
    "OKC": 1610612760, "ORL": 1610612753, "PHI": 1610612755, "PHX": 1610612756,
    "POR": 1610612757, "SAC": 1610612758, "SAS": 1610612759, "TOR": 1610612761,
    "UTA": 1610612762, "WAS": 1610612764,
}
ENGINE_CACHE_VERSION = "h2h-reliability-v3"


def team_logo(abbr: str) -> str:
    return f"https://cdn.nba.com/logos/nba/{TEAM_IDS[abbr]}/primary/L/logo.svg"


def engine_signature() -> tuple:
    """Inclut la version de logique pour invalider les anciens moteurs cachés."""
    return (ENGINE_CACHE_VERSION, data.data_signature())


def format_game_time(status: str, game_day: date) -> str:
    """Ajoute l'heure de Porto-Novo à une heure de match affichée en ET."""
    text = str(status).strip()
    match = re.search(r"(\d{1,2}):(\d{2})\s*([AP]M)(?:\s*ET)?", text, flags=re.IGNORECASE)
    if not match:
        return text

    hour, minute = int(match.group(1)), int(match.group(2))
    meridiem = match.group(3).upper()
    if meridiem == "PM" and hour != 12:
        hour += 12
    elif meridiem == "AM" and hour == 12:
        hour = 0

    eastern = datetime(game_day.year, game_day.month, game_day.day, hour, minute,
                       tzinfo=ZoneInfo("America/New_York"))
    benin = eastern.astimezone(ZoneInfo("Africa/Porto-Novo"))
    benin_hour = benin.hour % 12 or 12
    benin_meridiem = "am" if benin.hour < 12 else "pm"
    return f"{text} ({benin_hour}:{benin.minute:02d} {benin_meridiem} au Bénin)"


st.markdown("""
<style>
:root { --nba-blue: #2f8ee5; --nba-bg: #0d1016; --nba-card: #121720; --nba-border: #2d3542; }
html, body, [class*="css"], button, input, textarea, select { font-family: 'Maiandra GD', sans-serif !important; }
[data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] h1, [data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3, [data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] h5, [data-testid="stAppViewContainer"] h6,
[data-testid="stAppViewContainer"] button, [data-testid="stAppViewContainer"] input,
[data-testid="stAppViewContainer"] textarea, [data-testid="stAppViewContainer"] select,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {
  font-family: 'Maiandra GD', sans-serif !important;
}
h1, h2, h3, h4, h5, h6, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-family: 'Maiandra GD', sans-serif !important; letter-spacing: -.025em; }
[data-testid="stAppViewContainer"] { background: var(--nba-bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #10141b; }
[data-testid="stSidebar"] > div:first-child { padding: 1.2rem 1.35rem 2rem; }
[data-testid="stSidebar"] .sidebar-brand { display: flex; align-items: center; gap: 12px; padding: 18px 8px 30px; color: #f8f9fc; font-size: 1.7rem; font-weight: 700; letter-spacing: -.035em; }
[data-testid="stSidebar"] .sidebar-brand-ball { display: grid; place-items: center; width: 42px; height: 42px; border-radius: 50%; font-size: 1.7rem; background: linear-gradient(145deg, #ff8b47, #ed3e5b); box-shadow: 0 7px 18px rgba(237,62,91,.25); }
[data-testid="stSidebar"] [data-testid="stDateInput"] label { color: #f4f5f8; font-size: 1.05rem; font-weight: 600; margin-bottom: 9px; }
[data-testid="stSidebar"] [data-testid="stDateInput"] > div { background: #0d1118; border: 1px solid #202936; border-radius: 15px; padding: 3px; box-shadow: inset 0 1px 0 rgba(255,255,255,.02); }
[data-testid="stSidebar"] [data-testid="stDateInput"] input { color: #f8f9fc; font-size: 1.05rem; padding: 11px 13px; }
[data-testid="stSidebar"] [data-testid="stDateInput"] input:focus { border-color: #438fd3; box-shadow: 0 0 0 1px #438fd3; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #a8afba; font-size: .95rem; line-height: 1.55; margin-top: 24px; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] strong { color: #f2f4f7; }
[data-testid="stSidebar"] .stButton { margin-top: 27px; }
[data-testid="stSidebar"] .stButton > button { width: 100%; min-height: 50px; border: 1px solid #4b5260; border-radius: 15px; background: linear-gradient(145deg, #30333e, #242732); color: #fff; font-size: 1rem; font-weight: 600; box-shadow: 0 8px 20px rgba(0,0,0,.16); transition: transform .18s ease, border-color .18s ease, background .18s ease; }
[data-testid="stSidebar"] .stButton > button:hover { border-color: #6c86a5; background: linear-gradient(145deg, #393d49, #2a2d39); transform: translateY(-1px); }
[data-testid="stSidebar"] .stButton > button:active { transform: translateY(0); }
[data-testid="stSidebar"] [data-testid="stExpander"] { border-color: #28313e; border-radius: 14px; }
[data-testid="stMetricValue"] { font-family: 'Maiandra GD', sans-serif !important; }
[data-baseweb="tab-list"] { gap: 8px; padding: 0 8px; border-bottom: 1px solid #29313d; }
[data-baseweb="tab"] { height: 62px; padding: 0 18px; border-radius: 13px 13px 0 0; color: #b4bdc9; font-family: 'Maiandra GD', sans-serif !important; font-size: 1.05rem; font-weight: 700; transition: color .18s ease, background .18s ease; }
[data-baseweb="tab"]:hover { color: #f4f6fa; background: rgba(255,255,255,.035); }
[data-baseweb="tab"][aria-selected="true"] { color: #ff5862; background: rgba(255,88,98,.055); }
[data-baseweb="tab-highlight"] { height: 3px; border-radius: 999px 999px 0 0; background: #ff5862; }
[data-baseweb="tab-border"] { background: #29313d; }
[data-testid="stTabs"] > div:nth-child(2) { padding-top: 26px; }
.schedule-row { display: flex; align-items: center; min-height: 72px; margin: 7px 0; padding: 10px 16px; border: 1px solid #252d39; border-radius: 16px; background: linear-gradient(110deg, rgba(255,255,255,.035), rgba(255,255,255,.015)); }
.schedule-row:hover { border-color: #4a6380; background: rgba(55,116,177,.09); }
.schedule-logo { width: 38px; height: 38px; object-fit: contain; margin: 0 9px; }
.schedule-team { color: #f6f7fa; font-size: 1rem; font-weight: 700; min-width: 43px; }
.schedule-away { text-align: right; }
.schedule-vs { color: #788496; font-size: .9rem; padding: 0 8px; }
.schedule-time { margin-left: auto; color: #9ca7b6; font-size: .83rem; padding-left: 15px; white-space: nowrap; }
[data-testid="stHorizontalBlock"]:has(.schedule-row) { align-items: center; gap: 0.35rem; }
[data-testid="stHorizontalBlock"]:has(.schedule-row) [data-testid="stCheckbox"] { padding-top: 5px; }
.absence-expander { display: flex; align-items: center; justify-content: center; gap: 14px; padding: 8px 0 18px; border-bottom: 1px solid #29313d; margin-bottom: 18px; }
.absence-team { display: flex; align-items: center; gap: 9px; color: #f4f6fa; font-size: 1rem; font-weight: 700; }
.absence-team.home { flex-direction: row-reverse; }
.absence-logo { width: 42px; height: 42px; object-fit: contain; }
.absence-at { color: #7f8b9b; font-size: .9rem; font-weight: 700; }
[data-testid="stExpander"] { border-color: #2b3441; border-radius: 16px; background: linear-gradient(110deg, rgba(255,255,255,.025), rgba(255,255,255,.01)); overflow: hidden; }
[data-testid="stExpander"] summary { min-height: 62px; padding: 0 20px; color: #f4f6fa; font-family: 'Maiandra GD', sans-serif !important; font-size: 1.05rem; font-weight: 700; }
[data-testid="stExpander"] summary:hover { color: #78b8f0; }
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p { font-family: 'Maiandra GD', sans-serif; }
@media (max-width: 640px) {
  .schedule-row { padding: 9px 8px; }
  .schedule-logo { width: 31px; height: 31px; margin: 0 5px; }
  .schedule-team { font-size: .87rem; min-width: 35px; }
  .schedule-time { font-size: .72rem; padding-left: 7px; }
  .absence-logo { width: 34px; height: 34px; }
  .absence-team { font-size: .9rem; }
  [data-baseweb="tab"] { height: 54px; padding: 0 9px; font-size: .88rem; }
  [data-baseweb="tab-list"] { gap: 2px; padding: 0; }
}
.nba-card { background: linear-gradient(145deg, #151a23 0%, #10141b 100%); border: 1px solid var(--nba-border); border-radius: 22px; padding: 26px 28px 22px; margin: 0 0 18px; box-shadow: 0 12px 35px rgba(0,0,0,.18); }
.nba-card-title { color: #f7f9fc; font-family: 'Maiandra GD', sans-serif; font-size: clamp(1.35rem, 2vw, 2rem); font-weight: 800; letter-spacing: -.035em; margin-bottom: 22px; }
.nba-matchup { display: grid; grid-template-columns: minmax(0, 1fr) minmax(260px, 320px) minmax(0, 1fr); align-items: center; gap: 20px; }
.nba-team { display: flex; align-items: center; gap: 14px; min-width: 0; }
.nba-team.away { justify-content: flex-start; }
.nba-team.home { justify-content: flex-end; text-align: right; }
.nba-logo { width: 58px; height: 58px; object-fit: contain; filter: drop-shadow(0 4px 10px rgba(0,0,0,.3)); }
.nba-team-abbr { color: #fff; font-size: 1.35rem; font-weight: 800; line-height: 1; }
.nba-team-name { color: #8d98a8; font-size: .78rem; margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.nba-score { color: #fff; font-size: clamp(2.25rem, 5vw, 3.5rem); font-weight: 800; letter-spacing: -.07em; line-height: 1; text-align: center; white-space: nowrap; }
.nba-score-separator { color: #687386; font-size: 1.8rem; padding: 0 6px; }
.nba-prob-label { display: flex; justify-content: space-between; color: #c8d0dc; font-size: .83rem; font-weight: 700; margin: 26px 0 8px; }
.nba-prob-track { display: flex; justify-content: flex-end; height: 10px; border-radius: 999px; background: #292f3b; overflow: hidden; }
.nba-prob-fill { height: 100%; border-radius: inherit; background: linear-gradient(90deg, #2786dd, #55b5ff); }
.nba-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 22px; }
.nba-stat { background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.07); border-radius: 13px; padding: 12px 14px; }
.nba-stat-label { color: #8994a5; font-size: .68rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; }
.nba-stat-value { color: #f7f9fc; font-size: 1.1rem; font-weight: 800; margin-top: 4px; }
.nba-confidence { color: #aab4c2; font-size: .82rem; margin-top: 16px; }
@media (max-width: 640px) {
  .nba-card { padding: 20px 16px 18px; border-radius: 17px; }
  .nba-matchup { grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr); gap: 8px; }
  .nba-logo { width: 42px; height: 42px; }
  .nba-team { gap: 8px; }
  .nba-team-name { display: none; }
  .nba-team-abbr { font-size: 1.05rem; }
  .nba-score { font-size: 2.2rem; }
  .nba-score-separator { font-size: 1.2rem; padding: 0 2px; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================================== cache
@st.cache_resource(show_spinner="Chargement des données…")
def get_engine(signature: tuple) -> Engine:
    return Engine(data.load_team_games(), data.load_player_games(), data.load_prior_srs())


@st.cache_data(ttl=300, show_spinner=False)
def get_schedule(day: date) -> pd.DataFrame:
    return fetch_schedule(day)


@st.cache_data(show_spinner="Backtest en cours (quelques secondes)…")
def run_backtest(signature: tuple):
    return get_engine(signature).backtest()


def refresh_data() -> bool:
    """Télécharge les journaux de matchs depuis nba_api, puis vide les caches."""
    ok = False
    with st.status("Téléchargement des données NBA…", expanded=True) as status:
        try:
            update_logs(C.FIRST_SEASON, C.current_season_start(), log=st.write)
            status.update(label="Données à jour ✅", state="complete")
            ok = True
        except Exception as e:  # réseau, blocage NBA...
            status.update(label="Échec du téléchargement", state="error")
            st.error(f"{type(e).__name__}: {e}")
    if ok:
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    return ok


# =========================================================================== barre latérale
st.sidebar.markdown("""
<div class="sidebar-brand">
  <span class="sidebar-brand-ball">🏀</span>
  <span>NBA Predictor</span>
</div>
""", unsafe_allow_html=True)
et_today = datetime.now(ZoneInfo("America/New_York")).date()   # la "soirée NBA" suit l'heure de la côte Est
day = st.sidebar.date_input("Sélectionner la date", value=et_today, format="DD/MM/YYYY")

try:
    engine = get_engine(engine_signature())
    status = data.data_status(engine.tg)
    settle_predictions(engine.tg)
except data.DataMissing as e:
    st.sidebar.error("Aucune donnée.")
    st.title("Données manquantes")
    st.info(f"{e}\n\nTu peux aussi les télécharger ici (3-4 minutes la première fois).")
    if st.button("📥 Télécharger les données maintenant"):
        refresh_data()
    st.stop()

st.sidebar.caption(f"Dernier match enregistré : **{status['dernier_match']:%d/%m/%Y}**")
if day > status["dernier_match"] + timedelta(days=2):
    st.sidebar.warning("Les données ont du retard : repos, forme et Elo seront faussés. Mets-les à jour.")
if st.sidebar.button("🔄 Mettre à jour les données"):
    refresh_data()
if engine.prior_srs is None:
    st.sidebar.caption("ℹ️ Dossier `archive/` introuvable : le prior de saison précédente est ignoré.")

tab_games, tab_teams, tab_perf, tab_help = st.tabs(["🎯 Soirée", "📊 Équipes", "🧪 Performance", "ℹ️ Aide"])


# =========================================================================== onglet Soirée
def render_result(r) -> None:
    home_name, away_name = TEAMS[r.HOME][0], TEAMS[r.AWAY][0]
    fav, p_fav = (r.HOME, r.p_home) if r.p_home >= 0.5 else (r.AWAY, 1 - r.p_home)
    st.markdown(f"""
    <section class="nba-card">
      <div class="nba-card-title">{away_name} <span style="color:#748096">@</span> {home_name}</div>
      <div class="nba-matchup">
        <div class="nba-team away">
          <img class="nba-logo" src="{team_logo(r.AWAY)}" alt="Logo {r.AWAY}">
          <div><div class="nba-team-abbr">{r.AWAY}</div><div class="nba-team-name">{away_name}</div></div>
        </div>
        <div>
          <div class="nba-score"><span>{r.away_pts:.0f}</span><span class="nba-score-separator">–</span><span>{r.home_pts:.0f}</span></div>
        </div>
        <div class="nba-team home">
          <div><div class="nba-team-abbr">{r.HOME}</div><div class="nba-team-name">{home_name}</div></div>
          <img class="nba-logo" src="{team_logo(r.HOME)}" alt="Logo {r.HOME}">
        </div>
      </div>
      <div class="nba-prob-label"><span>{r.AWAY} {(1-r.p_home):.0%}</span><span>{r.HOME} {r.p_home:.0%}</span></div>
      <div class="nba-prob-track"><div class="nba-prob-fill" style="width:{r.p_home:.2%}"></div></div>
      <div class="nba-stats">
        <div class="nba-stat"><div class="nba-stat-label">Favori</div><div class="nba-stat-value">{fav} · {p_fav:.0%}</div></div>
        <div class="nba-stat"><div class="nba-stat-label">Spread</div><div class="nba-stat-value">{r.HOME} {-r.margin:+.1f}</div></div>
        <div class="nba-stat"><div class="nba-stat-label">Total</div><div class="nba-stat-value">{r.total:.1f} pts</div></div>
      </div>
      <div class="nba-confidence">Confiance <strong>{r.confiance}</strong> · erreur typique ±{r.sigma_margin:.0f} pts sur la marge, ±{r.sigma_total:.0f} pts sur le total.</div>
    </section>
    """, unsafe_allow_html=True)
    if min(r.h_n_prior, r.a_n_prior) < 10:
        st.caption("⚠️ Début de saison : le modèle s'appuie surtout sur la saison passée.")
    with st.expander("Facteurs"):
        st.dataframe(pd.DataFrame({
            "Facteur": ["Elo (domicile − extérieur)", "Net rating mélangé (diff.)", "Net rating 10 derniers (diff.)",
                        "Repos en jours (diff.)", "Back-to-back (domicile / extérieur)",
                        "Impact des absents (domicile / extérieur)", "Confrontations directes récentes"],
            "Valeur": [f"{r.elo_diff:+.0f}", f"{r.net_bl_diff:+.1f}", f"{r.net10_diff:+.1f}", f"{r.rest_diff:+.0f}",
                       f"{'oui' if r.h_b2b else 'non'} / {'oui' if r.a_b2b else 'non'}",
                       f"{r.h_abs:.1f} / {r.a_abs:.1f}",
                       f"{r.h2h_n:.0f} matchs · marge domicile {r.h2h_margin:+.1f}"],
        }), hide_index=True, width="stretch")


with tab_games:
    st.header(f"Soirée du {day:%d/%m/%Y}")

    # 1) programme : nba_api, plus ajout manuel
    try:
        sched = get_schedule(day)
        sched_err = None
    except CollectError as e:
        sched, sched_err = pd.DataFrame(columns=["game_id", "home", "away", "status"]), str(e)
    if sched_err:
        st.warning(sched_err)
    elif sched.empty:
        st.info("Aucun match au programme à cette date. Tu peux en ajouter à la main ci-dessous.")

    manual = st.session_state.setdefault("manual", [])
    with st.expander("➕ Ajouter un match à la main", expanded=sched.empty):
        c1, c2, c3 = st.columns([2, 2, 1])
        away_pick = c1.selectbox("Extérieur", ABBRS, format_func=lambda a: f"{a} · {TEAMS[a][0]}", key="m_away")
        home_pick = c2.selectbox("Domicile", ABBRS, index=1, format_func=lambda a: f"{a} · {TEAMS[a][0]}", key="m_home")
        c3.write("")
        if c3.button("Ajouter") and away_pick != home_pick:
            manual.append({"game_id": f"m{len(manual)}", "home": home_pick, "away": away_pick, "status": "manuel"})
        if manual and st.button("Vider les matchs manuels"):
            manual.clear()
            st.rerun()

    games = pd.concat([sched, pd.DataFrame(manual, columns=sched.columns)], ignore_index=True) if manual else sched
    if not games.empty:
        games = games.drop_duplicates(subset=["game_id"], keep="first").reset_index(drop=True)

    # 2) choix des matchs + absents
    selected = []
    if not games.empty:
        st.subheader("Choisis les matchs")
        for game_index, g in enumerate(games.itertuples()):
            row_left, row_match = st.columns([0.08, 0.92])
            with row_left:
                checked = st.checkbox(
                    f"Sélectionner {g.away} contre {g.home}",
                    value=True,
                    key=f"sel_{day}_{g.game_id}_{game_index}",
                    label_visibility="collapsed",
                )
            with row_match:
                st.markdown(f"""
                <div class="schedule-row">
                  <div class="schedule-team schedule-away">{g.away}</div>
                  <img class="schedule-logo" src="{team_logo(g.away)}" alt="Logo {g.away}">
                  <div class="schedule-vs">@</div>
                  <img class="schedule-logo" src="{team_logo(g.home)}" alt="Logo {g.home}">
                  <div class="schedule-team">{g.home}</div>
                  <div class="schedule-time">{format_game_time(g.status, day)}</div>
                </div>
                """, unsafe_allow_html=True)
            if checked:
                selected.append({"game_id": g.game_id, "home": g.home, "away": g.away})

    absent_input = {}
    if selected:
        announced_lineups = fetch_announced_lineups(selected)
        if announced_lineups:
            st.subheader("Titulaires annoncés")
            for game in selected:
                for team in (game["away"], game["home"]):
                    starters = announced_lineups.get(team)
                    if starters:
                        st.caption(f"{team} : {' · '.join(starters)}")
        else:
            st.caption("Titulaires non encore publiés par le flux NBA ; les rotations restent celles du modèle.")

        injury_df = pd.DataFrame()
        injury_error = None
        try:
            teams_in_games = {g[side] for g in selected for side in ("home", "away")}
            injury_players = engine.pg[engine.pg.TEAM.isin(teams_in_games)]
            injury_df = fetch_injury_report(day, injury_players)
        except InjuryReportError as e:
            injury_error = str(e)
        except Exception as e:
            injury_error = f"Collecte des blessures indisponible ({type(e).__name__})."

        if injury_error:
            st.warning(f"⚠️ {injury_error} Les absences restent modifiables manuellement.")
        elif injury_df.empty:
            st.info("Aucun joueur de la rotation n'apparaît dans le dernier rapport officiel.")
        else:
            out_count = int((injury_df.STATUS.str.lower() == "out").sum())
            uncertain = injury_df[injury_df.STATUS.str.lower() != "out"]
            st.success(f"Rapport officiel chargé : {out_count} absence(s) certaine(s).")
            if not uncertain.empty:
                labels = ", ".join(f"{r.PLAYER_NAME} ({r.STATUS})" for r in uncertain.itertuples())
                st.caption(f"À confirmer manuellement : {labels}")

        st.subheader("Joueurs absents (optionnel)")
        st.caption("Les joueurs marqués Out sont présélectionnés ; tu peux toujours corriger la liste avant de prédire.")
        for i, g in enumerate(selected):
            with st.expander(f"{g['away']} @ {g['home']}"):
                st.markdown(f"""
                <div class="absence-expander">
                  <div class="absence-team">
                    <img class="absence-logo" src="{team_logo(g['away'])}" alt="Logo {g['away']}">
                    <span>{g['away']}</span>
                  </div>
                  <span class="absence-at">@</span>
                  <div class="absence-team home">
                    <img class="absence-logo" src="{team_logo(g['home'])}" alt="Logo {g['home']}">
                    <span>{g['home']}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)
                cols = st.columns(2)
                for col, side in zip(cols, ("away", "home")):
                    team = g[side]
                    rot = engine.rotation(team, day)
                    opts = {int(r.player_id): f"{r.joueur} ({r['min']:.0f} min)" for _, r in rot.iterrows()}
                    automatic = set(injury_df.loc[(injury_df.TEAM == team) & (injury_df.STATUS.str.lower() == "out"), "PLAYER_ID"].astype(int)) if not injury_df.empty else set()
                    defaults = [pid for pid in opts if pid in automatic]
                    picked = col.multiselect(f"{team} — absents", list(opts), default=defaults, format_func=opts.get,
                                             key=f"abs_{day}_{g['game_id']}_{side}")
                    if picked:
                        absent_input[(side, i)] = picked

        if st.button("🔮 Prédire", type="primary"):
            with st.spinner("Calcul des prédictions…"):
                try:
                    res = engine.predict(day, selected, absent_input, announced_lineups)
                    res["p_home"] = [calibrate_probability(float(p)) for p in res.p_home]
                    res["confiance"] = pd.cut(res.p_home, bins=[-1, .6, .7, 2], labels=["Faible", "Moyenne", "Forte"]).astype(str)
                    save_predictions(day, selected, res, lineups=announced_lineups)
                    st.session_state["results"] = (day, res)
                    st.success("Prédictions enregistrées automatiquement.")
                except ValueError as e:
                    st.error(str(e))

    # 3) résultats
    saved = st.session_state.get("results")
    if saved and saved[0] == day:
        res = saved[1]
        st.divider()
        st.header("Prédictions")
        for r in res.itertuples():
            render_result(r)
        summary = pd.DataFrame({
            "Match": res.AWAY + " @ " + res.HOME,
            "Favori": [h if p >= .5 else a for h, a, p in zip(res.HOME, res.AWAY, res.p_home)],
            "Proba domicile": res.p_home.round(3),
            "Score extérieur": res.away_pts.round(0), "Score domicile": res.home_pts.round(0),
            "Spread (domicile)": (-res.margin).round(1), "Total": res.total.round(1), "Confiance": res.confiance,
        })
        st.subheader("Résumé")
        st.dataframe(summary, hide_index=True, width="stretch")
        st.download_button("⬇️ Télécharger en CSV", summary.to_csv(index=False).encode("utf-8"),
                           file_name=f"predictions_{day}.csv", mime="text/csv")


# =========================================================================== onglet Équipes
with tab_teams:
    st.header("Forme des équipes")
    conf = st.radio("Conférence", ["Toutes", "Est", "Ouest"], horizontal=True)
    table = engine.teams_table(day).copy()
    table.insert(1, "Conf.", table["Équipe"].map(lambda t: TEAMS[t][1]))
    if conf != "Toutes":
        table = table[table["Conf."] == conf]
    st.dataframe(table, width="stretch")
    st.caption("Elo : force globale (mise à jour après chaque match). Net = ORtg − DRtg par 100 possessions.")


# =========================================================================== onglet Performance
with tab_perf:
    st.header("Le modèle est-il bon ?")
    st.write("Backtest walk-forward : pour chaque saison, le modèle est entraîné **uniquement sur les saisons précédentes** "
             "puis testé sur la saison suivante.")
    if st.button("▶️ Lancer le backtest"):
        st.session_state["bt"] = run_backtest(engine_signature())
    # Valeurs vides pour que les tableaux optionnels ne fassent jamais planter
    # l'onglet avant le premier lancement du backtest.
    bt = pd.DataFrame(columns=["saison", "modèle"])
    oos = pd.DataFrame(columns=["p_home", "home_win"])
    if "bt" in st.session_state:
        bt, oos = st.session_state["bt"]
        if bt.empty:
            st.warning("Pas assez de saisons pour un backtest : collecte plus d'historique.")
        else:
            reliability = reliability_summary(bt, oos)
            if reliability:
                st.subheader("Indice de fiabilité hors échantillon")
                st.caption(f"Score synthétique basé sur la précision, le Brier score et la calibration · "
                           f"{reliability['matchs']:,} matchs testés.".replace(",", " "))
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Fiabilité", f"{reliability['score']}/100")
                r2.metric("Précision", f"{reliability['precision']:.1%}")
                r3.metric("Erreur marge", f"±{reliability['mae_marge']:.1f} pts")
                r4.metric("Erreur total", f"±{reliability['mae_total']:.1f} pts")
            overall = bt[bt.saison == "TOUTES"].drop(columns="saison").set_index("modèle")
            st.subheader("Toutes saisons de test confondues")
            st.dataframe(overall.round(3), width="stretch")
            st.subheader("Où le modèle se trompe")
            st.dataframe(error_diagnostics(oos), hide_index=True, width="stretch")
    tracked = history_summary()
    if tracked:
        st.subheader("Suivi réel des prédictions")
        a, b, c, d = st.columns(4)
        a.metric("Matchs réglés", tracked["matchs"])
        b.metric("Précision réelle", f"{tracked['precision']:.1%}")
        c.metric("Erreur moyenne de probabilité", f"{tracked['erreur_probabilite']:.1%}")
        d.metric("Erreur moyenne de marge", f"{tracked['erreur_marge']:.1f} pts")
        st.caption(f"Comparaison avant ajustements : {tracked['precision_brute']:.1%} → {tracked['precision']:.1%}")
        if tracked["forte_precision"] is not None:
            st.caption(f"Précision des prédictions à confiance forte : {tracked['forte_precision']:.1%}")
            st.caption("précision : % de matchs bien prédits · log-loss/brier : plus bas = mieux · "
                       "MAE : erreur moyenne en points (marge et total).")
            st.subheader("Par saison (modèle retenu)")
            st.dataframe(bt[(bt.saison != "TOUTES") & (bt["modèle"] == "Mélange (retenu)")].drop(columns="modèle")
                         .round(3), hide_index=True, width="stretch")
            st.subheader("Calibration")
            if not oos.empty:
                st.line_chart(calibration(oos).set_index("prédit")[["réel"]])
            st.caption("Si le modèle est bien calibré, la courbe suit la diagonale (70 % prédit ≈ 70 % de victoires).")


# =========================================================================== onglet Aide
with tab_help:
    st.header("Comment ça marche")
    st.markdown("""
**Données** : journaux de matchs par équipe et par joueur (`nba_api`) + SRS de la saison précédente (dossier `archive/`).

**Variables avant chaque match** : Elo, ratings offensif/défensif (saison mélangée au prior de l'an dernier, et 10 derniers matchs),
rythme, repos, back-to-back, domicile, impact des absents et cinq confrontations directes récentes maximum.

**Modèles** : régression logistique (victoire), Ridge (marge et total). Le score de chaque équipe se déduit de la marge et du total.
La probabilité affichée est la moyenne de la logistique et de la marge convertie en probabilité.

**Absents** : l'impact d'un joueur = ses minutes × (son niveau − niveau remplaçant), niveau estimé par le Game Score par minute.
Les blessures ne sont pas importées automatiquement : tu les coches à la main.

**Limites** : ~63-67 % de matchs bien prédits est un plafond réaliste. Pas de déplacements, d'altitude ni de compositions de départ.
Début de saison : peu de matchs joués, donc prédictions plus incertaines. Les confrontations directes ont un poids limité
car les effectifs et les entraîneurs changent.
""")
