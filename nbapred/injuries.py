"""Collecte des rapports de blessures officiels de la NBA."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from html import unescape
from io import BytesIO
from pathlib import Path
import re
from urllib.request import Request, urlopen

import pandas as pd

from .config import DATA_DIR, season_for_date


class InjuryReportError(Exception):
    pass


STATUS_RE = re.compile(r"\b(Out|Questionable|Doubtful|Probable|Available|GTD)\b", re.I)
DATE_RE = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}\s*:", re.I)


def _get(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "NBA-Predictor/1.0"})
    with urlopen(req, timeout=10) as response:
        return response.read()


def _report_links(day: date) -> list[str]:
    page = f"https://official.nba.com/nba-injury-report-{season_for_date(day)}-season/"
    html = _get(page).decode("utf-8", errors="replace")
    # Windows does not support %-d, so compare both possible spellings.
    markers = [day.strftime("%B %d:").replace(" 0", " "), day.strftime("%B %d:")]
    start = next((html.lower().find(m.lower()) for m in markers if html.lower().find(m.lower()) >= 0), -1)
    if start < 0:
        raise InjuryReportError(f"Aucun rapport officiel pour le {day:%d/%m/%Y}.")
    tail = html[start:]
    next_date = DATE_RE.search(tail[len(markers[0]):])
    block = tail if not next_date else tail[:len(markers[0]) + next_date.start()]
    links = re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', block, re.I)
    return [unescape(x) for x in links]


def _pdf_text(blob: bytes) -> str:
    try:
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(blob)).pages)
    except ImportError as exc:
        raise InjuryReportError("Le paquet pypdf est requis pour lire le rapport NBA.") from exc


def _status_near_name(text: str, name: str) -> str | None:
    # Les PDF officiels changent parfois l'espacement des colonnes. Chercher le
    # nom puis le statut dans une fenêtre locale est plus robuste qu'un split fixe.
    pattern = re.compile(re.escape(name), re.I)
    match = pattern.search(text)
    if not match:
        return None
    window = text[match.start():match.start() + 260]
    status = STATUS_RE.search(window)
    return status.group(1).title() if status else None


def fetch_injury_report(day: date, players: pd.DataFrame, data_dir: Path = DATA_DIR,
                        cache_minutes: int = 15) -> pd.DataFrame:
    """Retourne les statuts des joueurs de la rotation pour une date donnée."""
    columns = ["TEAM", "PLAYER_ID", "PLAYER_NAME", "STATUS", "REPORT_URL", "UPDATED_AT"]
    data_dir.mkdir(exist_ok=True)
    cache = data_dir / f"injuries_{day.isoformat()}.csv"
    if cache.exists() and datetime.now(timezone.utc) - datetime.fromtimestamp(cache.stat().st_mtime, timezone.utc) < timedelta(minutes=cache_minutes):
        return pd.read_csv(cache, dtype={"PLAYER_ID": "Int64"})

    urls = _report_links(day)
    if not urls:
        raise InjuryReportError("Le rapport officiel est vide ou indisponible.")
    text, used_url = "", urls[-1]
    # Le dernier lien est le rapport le plus récent ; limiter les tentatives
    # évite de bloquer l'interface si le CDN NBA répond lentement.
    for url in reversed(urls[-3:]):
        if url.startswith("/"):
            url = "https://official.nba.com" + url
        try:
            text = _pdf_text(_get(url))
            if text.strip():
                used_url = url
                break
        except Exception:
            continue
    if not text.strip():
        raise InjuryReportError("Impossible de lire le dernier rapport officiel.")

    rows = []
    for row in players[["TEAM", "PLAYER_ID", "PLAYER_NAME"]].drop_duplicates().itertuples(index=False):
        status = _status_near_name(text, str(row.PLAYER_NAME))
        if status:
            rows.append({"TEAM": row.TEAM, "PLAYER_ID": int(row.PLAYER_ID), "PLAYER_NAME": row.PLAYER_NAME,
                         "STATUS": status, "REPORT_URL": used_url,
                         "UPDATED_AT": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    out = pd.DataFrame(rows, columns=columns)
    out.to_csv(cache, index=False)
    return out
