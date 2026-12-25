r"""
Automated Italian SuperLega (IT_M) 2026-27 Live Results Sync & Club Logo Downloader
(100% Pure Python Stdlib, Zero Paid APIs, Zero CAPTCHA Bypass).

Fetches all 2026-27 SuperLega Credem Banca fixtures and results from `legavolley.it/calendario/`,
validates strict Bo5 volleyball physics (ignoring in-progress matches and flagging 25:0 walkovers),
fetches exact per-set scores (`25:20`) and arena/venue metadata from `legavolley.it/match/{id}`
with polite rate limiting (0.15s), and writes deduplicated JSONL records (preserving both played
and scheduled fixtures) to `data_live/live_results_it_m_2026_27.jsonl`.

Optionally downloads official SuperLega club logos from `legavolley.it/classifica/` -> `/team/{tid}`
into `app/static/logos/{club_id}.png` (`--download-logos`) and syncs with a private Hugging Face
Dataset via `LivePersistenceSync` (`--dataset-repo`).

NEVER mutates `data_clean/` or `outputs/stage2/`.

Usage:
  # Safe preview (no writes, no upload):
  .\.venv\Scripts\python.exe deploy\sync_superlega_live.py --season 2026-27 --dry-run

  # Sync 2026-27 results + fetch up to 120 boxscores + download club logos:
  .\.venv\Scripts\python.exe deploy\sync_superlega_live.py --season 2026-27 --download-logos --max-boxscores 120

  # Sync and push to private HF Dataset:
  .\.venv\Scripts\python.exe deploy\sync_superlega_live.py --season 2026-27 `
      --dataset-repo Stopiszon/plusliga-live-data --token hf_...
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_LIVE_DIR = PROJECT_ROOT / "data_live"
DEFAULT_LOGOS_DIR = PROJECT_ROOT / "app" / "static" / "logos"

LEGAVOLLEY_BASE_URL = "https://www.legavolley.it"
CALENDARIO_URL = f"{LEGAVOLLEY_BASE_URL}/calendario/"
CLASSIFICA_URL = f"{LEGAVOLLEY_BASE_URL}/classifica/"
MATCH_PAGE_URL = f"{LEGAVOLLEY_BASE_URL}/match/{{match_num}}"
TEAM_PAGE_URL = f"{LEGAVOLLEY_BASE_URL}/team/{{team_id}}"

DEFAULT_RATE_LIMIT_S = 0.15
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# ---------------------------------------------------------------------------
# Canonical IT_M Club Mapping (SuperLega + Promoted / A2 Clubs)
# ---------------------------------------------------------------------------
IT_M_CLUB_ALIASES: Dict[str, str] = {
    # Sir Safety Perugia
    "sir susa vim perugia": "it_m_sir_safety_perugia",
    "sir susa scai perugia": "it_m_sir_safety_perugia",
    "sir safety susa perugia": "it_m_sir_safety_perugia",
    "sir safety conad perugia": "it_m_sir_safety_perugia",
    "sir safety umbria volley": "it_m_sir_safety_perugia",
    "sir safety perugia": "it_m_sir_safety_perugia",
    "sir susa perugia": "it_m_sir_safety_perugia",
    "sir susa": "it_m_sir_safety_perugia",
    "sir safety": "it_m_sir_safety_perugia",
    "perugia": "it_m_sir_safety_perugia",
    # Itas Trentino
    "itas trentino": "it_m_itas_trentino",
    "trentino volley": "it_m_itas_trentino",
    "trentino itas": "it_m_itas_trentino",
    "trentino": "it_m_itas_trentino",
    "trento": "it_m_itas_trentino",
    # Cucine Lube Civitanova
    "cucine lube civitanova": "it_m_cucine_lube_civitanova",
    "lube civitanova": "it_m_cucine_lube_civitanova",
    "lube volley": "it_m_cucine_lube_civitanova",
    "civitanova": "it_m_cucine_lube_civitanova",
    "lube": "it_m_cucine_lube_civitanova",
    # Gas Sales Bluenergy Piacenza
    "gas sales bluenergy piacenza": "it_m_gas_sales_bluenergy_piacenza",
    "gas sales piacenza": "it_m_gas_sales_bluenergy_piacenza",
    "bluenergy piacenza": "it_m_gas_sales_bluenergy_piacenza",
    "gas sales": "it_m_gas_sales_bluenergy_piacenza",
    "piacenza": "it_m_gas_sales_bluenergy_piacenza",
    # Powervolley Milano (Allianz Milano)
    "allianz milano": "it_m_powervolley_milano",
    "powervolley milano": "it_m_powervolley_milano",
    "power volley milano": "it_m_powervolley_milano",
    "revivre milano": "it_m_powervolley_milano",
    "powervolley": "it_m_powervolley_milano",
    "milano": "it_m_powervolley_milano",
    # Verona Volley (Rana Verona)
    "rana verona": "it_m_verona_volley",
    "verona volley": "it_m_verona_volley",
    "bluvolley verona": "it_m_verona_volley",
    "withu verona": "it_m_verona_volley",
    "verona": "it_m_verona_volley",
    # Modena Volley (Valsa Group Modena)
    "valsa group modena": "it_m_modena_volley",
    "modena volley": "it_m_modena_volley",
    "leo shoes modena": "it_m_modena_volley",
    "leo shoes perkinelmer modena": "it_m_modena_volley",
    "azimut modena": "it_m_modena_volley",
    "valsa group": "it_m_modena_volley",
    "modena": "it_m_modena_volley",
    # Vero Volley Monza (Mint Vero Volley Monza)
    "mint vero volley monza": "it_m_vero_volley_monza",
    "vero volley monza": "it_m_vero_volley_monza",
    "mint monza": "it_m_vero_volley_monza",
    "vero volley": "it_m_vero_volley_monza",
    "monza": "it_m_vero_volley_monza",
    # Pallavolo Padova (Sonepar Padova)
    "sonepar padova": "it_m_pallavolo_padova",
    "pallavolo padova": "it_m_pallavolo_padova",
    "kioene padova": "it_m_pallavolo_padova",
    "sonepar": "it_m_pallavolo_padova",
    "padova": "it_m_pallavolo_padova",
    # Top Volley Latina / Cisterna Volley
    "cisterna volley": "it_m_top_volley_latina_cisterna_volley",
    "top volley cisterna": "it_m_top_volley_latina_cisterna_volley",
    "top volley latina": "it_m_top_volley_latina_cisterna_volley",
    "top volley": "it_m_top_volley_latina_cisterna_volley",
    "cisterna": "it_m_top_volley_latina_cisterna_volley",
    "latina": "it_m_top_volley_latina_cisterna_volley",
    # Cuneo Volley
    "acqua sant anna cuneo": "it_m_cuneo_volley",
    "acqua santanna cuneo": "it_m_cuneo_volley",
    "ma acqua s bernardo cuneo": "it_m_cuneo_volley",
    "puliservice acqua s bernardo cuneo": "it_m_cuneo_volley",
    "acqua s bernardo cuneo": "it_m_cuneo_volley",
    "acqua san bernardo cuneo": "it_m_cuneo_volley",
    "cuneo volley": "it_m_cuneo_volley",
    "piemonte volley": "it_m_cuneo_volley",
    "cuneo": "it_m_cuneo_volley",
    # Tinet Prata di Pordenone (2026-27 SuperLega promoted club)
    "tinet prata di pordenone": "it_m_tinet_prata_di_pordenone",
    "volley prata": "it_m_tinet_prata_di_pordenone",
    "tinet prata": "it_m_tinet_prata_di_pordenone",
    "prata di pordenone": "it_m_tinet_prata_di_pordenone",
    "pordenone": "it_m_tinet_prata_di_pordenone",
    "prata": "it_m_tinet_prata_di_pordenone",
    # M&G Grottazzolina (Yuasa Battery Grottazzolina)
    "yuasa battery grottazzolina": "it_m_m_g_grottazzolina",
    "m g grottazzolina": "it_m_m_g_grottazzolina",
    "mg grottazzolina": "it_m_m_g_grottazzolina",
    "yuasa battery": "it_m_m_g_grottazzolina",
    "grottazzolina": "it_m_m_g_grottazzolina",
    # Promoted / A2 Clubs
    "gioiella prisma taranto": "it_m_prisma_taranto_volley",
    "prisma taranto volley": "it_m_prisma_taranto_volley",
    "prisma taranto": "it_m_prisma_taranto_volley",
    "gioiella taranto": "it_m_prisma_taranto_volley",
    "taranto": "it_m_prisma_taranto_volley",
    "kemas lamipel santa croce": "it_m_volley_lupi_santa_croce",
    "volley lupi santa croce": "it_m_volley_lupi_santa_croce",
    "lupi santa croce": "it_m_volley_lupi_santa_croce",
    "santa croce": "it_m_volley_lupi_santa_croce",
    "consar rcm ravenna": "it_m_porto_robur_costa_ravenna",
    "consar ravenna": "it_m_porto_robur_costa_ravenna",
    "porto robur costa ravenna": "it_m_porto_robur_costa_ravenna",
    "porto robur costa": "it_m_porto_robur_costa_ravenna",
    "ravenna": "it_m_porto_robur_costa_ravenna",
    "gruppo consoli sferc brescia": "it_m_atlantide_pallavolo_brescia",
    "consoli sferc brescia": "it_m_atlantide_pallavolo_brescia",
    "atlantide pallavolo brescia": "it_m_atlantide_pallavolo_brescia",
    "atlantide brescia": "it_m_atlantide_pallavolo_brescia",
    "brescia": "it_m_atlantide_pallavolo_brescia",
    "emma villas aubay siena": "it_m_emma_villas_siena",
    "emma villas siena": "it_m_emma_villas_siena",
    "emma villas": "it_m_emma_villas_siena",
    "siena": "it_m_emma_villas_siena",
}

_IT_MONTHS: Dict[str, str] = {
    "gen": "01", "feb": "02", "mar": "03", "apr": "04",
    "mag": "05", "giu": "06", "lug": "07", "ago": "08",
    "set": "09", "ott": "10", "nov": "11", "dic": "12",
}

_SET_PAIR_RE = re.compile(r"^\s*(\d{1,2})\s*[:\-]\s*(\d{1,2})\s*$")
_DATE_DMY_RE = re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})\b")
_DATE_YMD_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_IT_TXT_RE = re.compile(
    r"\b(\d{1,2})\s+([a-zA-ZÀ-ÿ]{3,12})(?:\s+(\d{4}))?\b"
)
_TIME_HM_RE = re.compile(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\b")
_MATCH_LINK_RE = re.compile(r"/match/(\d+)\b", re.I)


# ---------------------------------------------------------------------------
# Normalization & Canonical Club Resolution
# ---------------------------------------------------------------------------
def norm_ascii(text: str) -> str:
    """Normalize text to lowercase ASCII with punctuation collapsed to spaces."""
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z0-9]+", " ", s).lower().strip()
    return re.sub(r"\s+", " ", s)


def _sorted_alias_items() -> List[Tuple[str, str]]:
    return sorted(IT_M_CLUB_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True)


_SORTED_ALIASES: List[Tuple[str, str]] = _sorted_alias_items()


def resolve_it_m_club(team_name: str) -> str:
    """
    Resolve a SuperLega / A2 team name to a canonical `it_m_*` club_id.
    Uses exact alias match, then longest word-boundary alias match, and finally
    a deterministic `it_m_<slug>` fallback so no promoted club ever crashes.
    """
    raw = str(team_name or "").strip()
    if raw.startswith("it_m_") and re.fullmatch(r"it_m_[a-z0-9_]+", raw):
        return raw

    norm = norm_ascii(raw)
    if not norm:
        return "it_m_unknown"

    if norm in IT_M_CLUB_ALIASES:
        return IT_M_CLUB_ALIASES[norm]

    # Longest word-boundary match so multi-word aliases win over single-word ones
    for alias, club_id in _SORTED_ALIASES:
        if re.search(rf"(?:^|\s){re.escape(alias)}(?:$|\s)", norm):
            return club_id

    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    return f"it_m_{slug}" if slug else "it_m_unknown"


# ---------------------------------------------------------------------------
# Pure-Stdlib Bo5 Validation & Walkover Detection
# ---------------------------------------------------------------------------
def is_walkover_sets(set_scores: Sequence[str]) -> bool:
    """Detect technical walkover (three 25:0 or 0:25 sets)."""
    if len(set_scores) != 3:
        return False
    return all(str(s).strip() in ("25:0", "0:25") for s in set_scores)


def validate_bo5_sets(
    home_sets: int,
    away_sets: int,
    set_scores: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Validate strict Bo5 volleyball set outcome and optional per-set small scores.
    Returns normalized list of `HH:AA` strings (or `[]` if `set_scores` is empty).
    Raises `ValueError` on any physical impossibility.
    """
    hs = int(home_sets)
    as_ = int(away_sets)
    if max(hs, as_) != 3 or min(hs, as_) not in (0, 1, 2):
        raise ValueError(
            f"Invalid Bo5 set score {hs}:{as_}. Must be one of 3:0, 3:1, 3:2, 2:3, 1:3, 0:3."
        )
    if not set_scores:
        return []

    tot_sets = hs + as_
    if len(set_scores) != tot_sets:
        raise ValueError(
            f"Expected {tot_sets} set scores for {hs}:{as_}, got {len(set_scores)}: {list(set_scores)}"
        )

    normalized: List[str] = []
    h_wins = 0
    a_wins = 0
    for idx, raw_s in enumerate(set_scores, start=1):
        m = _SET_PAIR_RE.match(str(raw_s))
        if not m:
            raise ValueError(f"Malformed set #{idx} score {raw_s!r}; expected '25:20'.")
        hp, ap = int(m.group(1)), int(m.group(2))
        target = 15 if idx == 5 else 25
        hi, lo = max(hp, ap), min(hp, ap)
        diff = hi - lo
        if hi < target:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) winning score {hi} < {target}.")
        if hi == target and diff < 2:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) requires >= 2-point winning margin.")
        if hi > target and diff != 2:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) deuce set must finish with exact 2-point margin.")
        if hi > 60:
            raise ValueError(f"Set #{idx} ({hp}:{ap}) implausibly high score.")
        if hp > ap:
            h_wins += 1
        else:
            a_wins += 1
        normalized.append(f"{hp}:{ap}")

    if h_wins != hs or a_wins != as_:
        raise ValueError(
            f"Set scores imply {h_wins}:{a_wins}, which contradicts declared {hs}:{as_}."
        )
    return normalized


# ---------------------------------------------------------------------------
# HTTP Fetching (Pure Stdlib)
# ---------------------------------------------------------------------------
def fetch_bytes(url: str, timeout: int = 20) -> Tuple[bytes, str]:
    """Fetch raw bytes and Content-Type header via urllib.request."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/*,*/*;q=0.8",
            "Accept-Language": "it-IT,it;q=0.9,en;q=0.7",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        return resp.read(), ctype


def fetch_html(url: str, timeout: int = 20) -> str:
    """Fetch HTML text via urllib.request."""
    raw, ctype = fetch_bytes(url, timeout=timeout)
    encoding = "utf-8"
    m_cs = re.search(r"charset=([A-Za-z0-9_\-]+)", ctype)
    if m_cs:
        encoding = m_cs.group(1)
    try:
        return raw.decode(encoding, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Date / Time Parsing
# ---------------------------------------------------------------------------
def parse_it_date_time(
    text: str,
    season: str = "2026-27",
) -> Tuple[Optional[str], str]:
    """
    Parse Italian date (`DD/MM/YYYY`, `DD.MM.YYYY`, `YYYY-MM-DD`, or `18 ott 2026`)
    and kickoff time (`HH:MM` or `HH.MM`) from text.
    Returns `(iso_date_or_None, time_HH_MM_or_empty)`.
    """
    s = unescape(str(text or "")).strip()
    iso_date: Optional[str] = None

    m_dmy = _DATE_DMY_RE.search(s)
    if m_dmy:
        day, mon, year = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if 1 <= mon <= 12 and 1 <= day <= 31:
            iso_date = f"{year:04d}-{mon:02d}-{day:02d}"
    else:
        m_ymd = _DATE_YMD_RE.search(s)
        if m_ymd:
            iso_date = f"{m_ymd.group(1)}-{m_ymd.group(2)}-{m_ymd.group(3)}"
        else:
            m_txt = _DATE_IT_TXT_RE.search(s.lower())
            if m_txt:
                mon_code = _IT_MONTHS.get(m_txt.group(2)[:3])
                if mon_code:
                    day = int(m_txt.group(1))
                    y_start = int(season[:4])
                    year = (
                        int(m_txt.group(3))
                        if m_txt.group(3)
                        else (y_start if int(mon_code) >= 8 else y_start + 1)
                    )
                    if 1 <= day <= 31:
                        iso_date = f"{year:04d}-{mon_code}-{day:02d}"

    # Remove matched date substring and parenthesized set partials before searching for kickoff time
    s_for_time = _DATE_DMY_RE.sub(" ", s)
    s_for_time = _DATE_YMD_RE.sub(" ", s_for_time)
    s_for_time = re.sub(r"\([^)]*\d{1,2}\s*[-:]\s*\d{1,2}[^)]*\)", " ", s_for_time)
    time_str = ""
    m_tm = _TIME_HM_RE.search(s_for_time)
    if m_tm:
        hh, mm = int(m_tm.group(1)), int(m_tm.group(2))
        if 8 <= hh <= 23:
            time_str = f"{hh:02d}:{mm:02d}"

    return iso_date, time_str


def season_date_bounds(season: str) -> Tuple[str, str]:
    """Return inclusive `(min_date, max_date)` bounds for a season like `2026-27`."""
    m = re.match(r"^(\d{4})-(\d{2})$", str(season).strip())
    if not m:
        return "2000-01-01", "2099-12-31"
    y0 = int(m.group(1))
    return f"{y0:04d}-08-01", f"{y0 + 1:04d}-07-31"


# ---------------------------------------------------------------------------
# HTML Parsers (Pure Stdlib html.parser)
# ---------------------------------------------------------------------------
class _RowCellParser(HTMLParser):
    """Extract `<tr>` rows with cell texts, cell classes, and hrefs inside each row."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[Dict[str, Any]] = []
        self._in_tr = False
        self._in_cell = False
        self._cur_cells: List[Tuple[str, str]] = []  # (class_attr, text)
        self._cur_hrefs: List[str] = []
        self._cur_cell_cls = ""
        self._cur_cell_buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag == "tr":
            self._in_tr = True
            self._cur_cells = []
            self._cur_hrefs = []
        elif self._in_tr and tag in ("td", "th"):
            self._in_cell = True
            self._cur_cell_cls = attr_map.get("class", "")
            self._cur_cell_buf = []
        elif self._in_tr and tag == "a":
            href = attr_map.get("href", "").strip()
            if href:
                self._cur_hrefs.append(href)
        elif self._in_cell and tag == "br":
            self._cur_cell_buf.append(" ")

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._in_cell:
            self._in_cell = False
            txt = " ".join("".join(self._cur_cell_buf).split())
            self._cur_cells.append((self._cur_cell_cls, unescape(txt)))
        elif tag == "tr" and self._in_tr:
            self._in_tr = False
            if self._cur_cells or self._cur_hrefs:
                self.rows.append({"cells": self._cur_cells, "hrefs": self._cur_hrefs})


class _LinkAndImageParser(HTMLParser):
    """Extract `<a>` links (href, text) and `<img>` tags (src, alt, class, id) cleanly."""

    def __init__(self) -> None:
        super().__init__()
        self.links: List[Tuple[str, str]] = []
        self.images: List[Dict[str, str]] = []
        self.options: List[Tuple[str, str]] = []
        self._in_a = False
        self._a_href = ""
        self._a_buf: List[str] = []
        self._in_opt = False
        self._opt_val = ""
        self._opt_buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        amap = {k.lower(): (v or "") for k, v in attrs}
        if tag == "a":
            self._in_a = True
            self._a_href = amap.get("href", "").strip()
            self._a_buf = []
        elif tag == "img":
            self.images.append(
                {
                    "src": amap.get("src", "").strip() or amap.get("data-src", "").strip(),
                    "alt": unescape(amap.get("alt", "").strip()),
                    "class": amap.get("class", "").strip(),
                    "id": amap.get("id", "").strip(),
                }
            )
        elif tag == "option":
            self._in_opt = True
            self._opt_val = amap.get("value", "").strip()
            self._opt_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_a:
            self._a_buf.append(data)
        if self._in_opt:
            self._opt_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_a:
            self._in_a = False
            txt = " ".join("".join(self._a_buf).split())
            if self._a_href:
                self.links.append((self._a_href, unescape(txt)))
        elif tag == "option" and self._in_opt:
            self._in_opt = False
            txt = " ".join("".join(self._opt_buf).split())
            self.options.append((self._opt_val, unescape(txt)))


def _strip_tags(fragment: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", fragment, flags=re.S | re.I)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return " ".join(unescape(txt).split())


def _is_valid_single_set_pair(a: int, b: int, set_index: int) -> bool:
    """Check whether (a, b) is a physically valid volleyball set score for 1-based `set_index`."""
    hi, lo = max(a, b), min(a, b)
    diff = hi - lo
    if hi > 60:
        return False
    target = 15 if set_index == 5 else 25
    if hi == target and diff >= 2:
        return True
    if hi > target and diff == 2:
        return True
    return False


def _extract_inline_set_scores(text: str) -> List[str]:
    """Extract volleyball partial set scores like `25-20, 23-25, 25-18` -> `['25:20', ...]`."""
    cleaned = _DATE_DMY_RE.sub(" ", str(text or ""))
    cleaned = _DATE_YMD_RE.sub(" ", cleaned)
    pairs = re.findall(r"\b(\d{1,2})\s*[-:]\s*(\d{1,2})\b", cleaned)
    sets: List[str] = []
    for a_s, b_s in pairs:
        a, b = int(a_s), int(b_s)
        if _is_valid_single_set_pair(a, b, set_index=len(sets) + 1):
            sets.append(f"{a}:{b}")
            if len(sets) == 5:
                break
    return sets


def _extract_bo5_score(text: str) -> Tuple[Optional[int], Optional[int]]:
    """Extract a finished Bo5 set score (`3-0`, `3-1`, `3-2`, `2-3`, `1-3`, `0-3`) from text."""
    for m in re.finditer(r"(?<!\d)([0-3])\s*[-:]\s*([0-3])(?!\d)", text):
        hs, as_ = int(m.group(1)), int(m.group(2))
        if max(hs, as_) == 3 and min(hs, as_) in (0, 1, 2):
            return hs, as_
    return None, None


def _clean_team_candidate(raw: str) -> str:
    s = unescape(str(raw or "")).strip()
    s = re.sub(r"\s+", " ", s)
    # Strip trailing/leading pure punctuation
    s = s.strip(" -–—|:•·")
    return s


def _looks_like_team_name(s: str) -> bool:
    if not s or len(s) < 3:
        return False
    low = norm_ascii(s)
    if not low or re.fullmatch(r"[\d\s]+", low):
        return False
    # Reject UI/header labels
    skip_tokens = {
        "dettaglio", "referto", "tabellino", "statistiche", "live", "match",
        "giornata", "andata", "ritorno", "data", "ora", "risultato", "parziali",
        "superlega", "credem banca", "play off", "playoff", "finale", "semifinale",
        "quarti", "classifica", "calendario", "vs", "arbitri", "diretta", "dazn",
        "rai sport", "vbtv", "volleyballworld",
    }
    if low in skip_tokens:
        return False
    # Reject pure date/time/score strings
    if _DATE_DMY_RE.fullmatch(s) or _TIME_HM_RE.fullmatch(s):
        return False
    if re.fullmatch(r"\d{1,2}\s*[-:]\s*\d{1,2}", s):
        return False
    return any(ch.isalpha() for ch in s)


# ---------------------------------------------------------------------------
# Calendar Scraping (`legavolley.it/calendario/`)
# ---------------------------------------------------------------------------
def discover_superlega_campionato_ids(html: str, season: str = "2026-27") -> List[str]:
    """
    Inspect `/calendario/` HTML for `IdCampionato` options/links matching SuperLega
    for the requested season (e.g. `2026-27` / `2026/2027` / `2026/27`).
    """
    parser = _LinkAndImageParser()
    parser.feed(html)

    y0 = season[:4]
    y1_short = season[-2:]
    y1_full = f"{int(y0) + 1}" if y0.isdigit() else ""
    season_tokens = [t for t in (season, f"{y0}/{y1_full}", f"{y0}/{y1_short}", f"{y0}-{y1_full}") if t]

    found: List[str] = []
    seen: set[str] = set()

    # Check <option value="..."> labels
    for val, label in parser.options:
        m_id = re.search(r"(?:IdCampionato=)?(\d{2,6})", val, re.I)
        if not m_id:
            continue
        cid = m_id.group(1)
        low_lbl = norm_ascii(label)
        is_superlega = "superlega" in low_lbl or "serie a1" in low_lbl
        has_season = any(st.lower() in label.lower() for st in season_tokens)
        if is_superlega and (has_season or not re.search(r"20\d{2}", label)):
            if cid not in seen:
                seen.add(cid)
                found.append(cid)

    # Check <a href="...IdCampionato=..."> links
    for href, label in parser.links:
        m_id = re.search(r"IdCampionato=(\d{2,6})", href, re.I)
        if not m_id:
            continue
        cid = m_id.group(1)
        low_lbl = norm_ascii(label)
        if ("superlega" in low_lbl or "play off" in low_lbl or "regular season" in low_lbl) and cid not in seen:
            seen.add(cid)
            found.append(cid)

    return found


def _build_record(
    *,
    legavolley_id: str,
    season: str,
    date_iso: Optional[str],
    time_str: str,
    home_team: str,
    away_team: str,
    home_sets: Optional[int],
    away_sets: Optional[int],
    set_scores: List[str],
    venue: str = "",
) -> Dict[str, Any]:
    """Build a canonical JSONL record matching the exact schema."""
    match_id = f"IT_M_{season}_{legavolley_id}"
    source_url = MATCH_PAGE_URL.format(match_num=legavolley_id)
    home_cid = resolve_it_m_club(home_team)
    away_cid = resolve_it_m_club(away_team)

    status = "scheduled"
    valid_sets: List[str] = []
    hs_out: Optional[int] = None
    as_out: Optional[int] = None

    if home_sets is not None and away_sets is not None:
        if max(home_sets, away_sets) == 3 and min(home_sets, away_sets) in (0, 1, 2):
            hs_out = int(home_sets)
            as_out = int(away_sets)
            if set_scores and is_walkover_sets(set_scores):
                status = "walkover"
                valid_sets = list(set_scores)
            else:
                status = "played"
                if set_scores:
                    try:
                        valid_sets = validate_bo5_sets(hs_out, as_out, set_scores)
                    except ValueError:
                        valid_sets = []

    rec: Dict[str, Any] = {
        "match_id": match_id,
        "date": date_iso or "",
        "time": time_str or "",
        "season": season,
        "home_club_id": home_cid,
        "away_club_id": away_cid,
        "home_team": home_team,
        "away_team": away_team,
        "status": status,
        "home_sets": hs_out,
        "away_sets": as_out,
        "set_scores": valid_sets,
        "venue": venue or "",
        "source_url": source_url,
        "source": "legavolley.it/auto_sync",
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if status == "played" and hs_out is not None and as_out is not None:
        rec["winner"] = "home" if hs_out > as_out else "away"
    return rec


def parse_calendario_html(
    html: str,
    season: str = "2026-27",
    filter_by_season_dates: bool = True,
) -> List[Dict[str, Any]]:
    r"""
    Parse all SuperLega matches from `legavolley.it/calendario/` HTML.
    Uses a two-tier strategy:
      1) Structured `<tr>` table row parsing (`_RowCellParser`).
      2) Block/card fallback around every `/match/(\d+)` anchor for responsive `<div>` layouts.
    Deduplicates by `match_id` and preserves both played and scheduled fixtures.
    """
    min_dt, max_dt = season_date_bounds(season)
    records_by_id: Dict[str, Dict[str, Any]] = {}

    # --- Strategy 1: Table rows (`<tr>`) ---
    row_parser = _RowCellParser()
    row_parser.feed(html)

    current_round_date = ""
    current_round_time = ""
    for row in row_parser.rows:
        hrefs = row["hrefs"]
        cells = row["cells"]
        full_row_txt = " | ".join(txt for _, txt in cells if txt)
        if not hrefs and len(cells) <= 2 and re.search(r"giornata", full_row_txt, re.I):
            rd, rt = parse_it_date_time(full_row_txt, season=season)
            if rd:
                current_round_date = rd
                current_round_time = rt or ""
            continue
        match_num = None
        for h in hrefs:
            m_lnk = _MATCH_LINK_RE.search(h)
            if m_lnk:
                match_num = m_lnk.group(1)
                break
        if not match_num:
            # Upcoming Ritorno rows have class="DettaglioCal" teams and match # in cells[0], no /match/{id} link yet
            has_dettaglio = sum(1 for cls, _ in cells if "dettagliocal" in cls.lower()) >= 2
            if not has_dettaglio or len(cells) < 5:
                continue
            seq_txt = re.sub(r"\D+", "", cells[0][1])
            match_num = f"G{seq_txt}" if seq_txt else None
        if not match_num:
            continue
        full_text = " | ".join(txt for _, txt in cells if txt)
        date_iso, time_str = parse_it_date_time(full_text, season=season)
        if not date_iso and current_round_date:
            date_iso = current_round_date
            if not time_str:
                time_str = current_round_time
        if filter_by_season_dates and date_iso and not (min_dt <= date_iso <= max_dt):
            continue

        # Identify home & away teams
        home_team = ""
        away_team = ""

        # Prefer cells explicitly tagged with LegaVolley DettaglioCal or squadra/team/home/away CSS classes
        team_cells = [
            _clean_team_candidate(txt)
            for cls, txt in cells
            if re.search(r"dettagliocal|squadra|team|casa|ospite|home|away|club", cls, re.I)
            and _looks_like_team_name(txt)
        ]
        if len(team_cells) >= 2:
            home_team, away_team = team_cells[0], team_cells[1]
        elif len(cells) >= 5 and _looks_like_team_name(cells[2][1]) and _looks_like_team_name(cells[4][1]):
            home_team = _clean_team_candidate(cells[2][1])
            away_team = _clean_team_candidate(cells[4][1])
        else:
            # Check for a single cell containing "Home Team - Away Team"
            for _, txt in cells:
                if " - " in txt or " – " in txt:
                    parts = [
                        _clean_team_candidate(p)
                        for p in re.split(r"\s+[-–]\s+", txt, maxsplit=1)
                    ]
                    if len(parts) == 2 and _looks_like_team_name(parts[0]) and _looks_like_team_name(parts[1]):
                        home_team, away_team = parts[0], parts[1]
                        break
            if not (home_team and away_team):
                cands = [_clean_team_candidate(txt) for _, txt in cells if _looks_like_team_name(txt)]
                if len(cands) >= 2:
                    home_team, away_team = cands[0], cands[1]

        if not (home_team and away_team):
            continue

        # Extract venue from cell[6] (Impianto column in legavolley.it calendario)
        venue_inline = ""
        if len(cells) >= 7:
            v_cand = cells[6][1].strip()
            if v_cand and len(v_cand) >= 3 and not re.fullmatch(r"[\d\s\-:/]+", v_cand):
                venue_inline = v_cand[:120]

        # Extract score (prefer DettaglioRisCal / score-tagged cell, else scan row text)
        hs: Optional[int] = None
        as_: Optional[int] = None
        for cls, txt in cells:
            if re.search(r"dettaglioriscal|risult|score|set|punti", cls, re.I):
                hs, as_ = _extract_bo5_score(txt)
                if hs is not None:
                    break
        if hs is None and len(cells) >= 4:
            hs, as_ = _extract_bo5_score(cells[3][1])
        if hs is None:
            hs, as_ = _extract_bo5_score(full_text)

        set_scores = _extract_inline_set_scores(full_text)
        rec = _build_record(
            legavolley_id=match_num,
            season=season,
            date_iso=date_iso,
            time_str=time_str,
            home_team=home_team,
            away_team=away_team,
            home_sets=hs,
            away_sets=as_,
            set_scores=set_scores,
            venue=venue_inline,
        )
        records_by_id[rec["match_id"]] = rec

    # --- Strategy 2: Responsive `<div>` / card block fallback ---
    # Splits on common LegaVolley match containers if any `/match/{id}` wasn't captured above
    block_pattern = re.compile(
        r'(?=<(?:div|li|article|section)[^>]+class="[^"]*(?:match|gara|calendario|riga|row)[^"]*")',
        re.I,
    )
    for block in block_pattern.split(html):
        m_lnk = _MATCH_LINK_RE.search(block)
        if not m_lnk:
            continue
        match_num = m_lnk.group(1)
        mid = f"IT_M_{season}_{match_num}"
        if mid in records_by_id:
            continue
        # Avoid huge outer wrapper blocks that contain multiple matches
        if len(set(_MATCH_LINK_RE.findall(block))) > 1:
            continue

        plain = _strip_tags(block)
        date_iso, time_str = parse_it_date_time(plain, season=season)
        if filter_by_season_dates and date_iso and not (min_dt <= date_iso <= max_dt):
            continue

        # Look for team names in tagged spans/divs/anchors inside the block
        team_hits = re.findall(
            r'<(?:div|span|a|p|strong)[^>]+class="[^"]*(?:squadra|team|casa|ospite|home|away)[^"]*"[^>]*>(.*?)</(?:div|span|a|p|strong)>',
            block,
            flags=re.S | re.I,
        )
        cleaned_hits = [_clean_team_candidate(_strip_tags(t)) for t in team_hits]
        cleaned_hits = [t for t in cleaned_hits if _looks_like_team_name(t)]

        home_team = ""
        away_team = ""
        if len(cleaned_hits) >= 2:
            home_team, away_team = cleaned_hits[0], cleaned_hits[1]
        else:
            # Try "Team A - Team B" inside anchor text or block
            m_vs = re.search(r"([A-ZÀ-Ý][A-Za-zÀ-ÿ0-9.&'\s]{2,45})\s+[-–]\s+([A-ZÀ-Ý][A-Za-zÀ-ÿ0-9.&'\s]{2,45})", plain)
            if m_vs:
                t1, t2 = _clean_team_candidate(m_vs.group(1)), _clean_team_candidate(m_vs.group(2))
                if _looks_like_team_name(t1) and _looks_like_team_name(t2):
                    home_team, away_team = t1, t2

        if not (home_team and away_team):
            continue

        hs, as_ = _extract_bo5_score(plain)
        set_scores = _extract_inline_set_scores(plain)
        rec = _build_record(
            legavolley_id=match_num,
            season=season,
            date_iso=date_iso,
            time_str=time_str,
            home_team=home_team,
            away_team=away_team,
            home_sets=hs,
            away_sets=as_,
            set_scores=set_scores,
        )
        records_by_id[rec["match_id"]] = rec

    return sorted(
        records_by_id.values(),
        key=lambda r: (r.get("date") or "9999-99-99", r.get("time") or "", r["match_id"]),
    )


# ---------------------------------------------------------------------------
# Individual Match Page Parsing (`legavolley.it/match/{id}`)
# ---------------------------------------------------------------------------
def parse_match_page_html(
    html: str,
    home_sets: Optional[int] = None,
    away_sets: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Parse exact partial set scores (`25-20` -> `25:20`) and venue/arena name
    from `https://www.legavolley.it/match/{id}` HTML.
    """
    set_scores: List[str] = []
    plain_html = _strip_tags(html)

    # 0. LegaVolley official match summary table: <td class='DarkCol nowrap'>20-25</td>
    dark_cells = re.findall(r"<td[^>]+class=['\"][^'\"]*DarkCol[^'\"]*['\"][^>]*>\s*(\d{1,2}\s*[-:]\s*\d{1,2})\s*</td>", html, flags=re.I)
    if dark_cells:
        cand = _extract_inline_set_scores(" ".join(dark_cells))
        if len(cand) >= 3:
            set_scores = cand[:5]

    # 1. Look for explicit partial-set containers (e.g. "Parziali: 25-20, 23-25, 25-18, 25-21")
    if not set_scores:
        for text_src in (plain_html, html):
            m_parz = re.search(
                r"(?:parziali|set)\s*[:\-]?\s*\(?((?:\d{1,2}\s*[-:]\s*\d{1,2}[\s,;/-]*){3,5})\)?",
                text_src,
                flags=re.I,
            )
            if m_parz:
                cand = _extract_inline_set_scores(m_parz.group(1))
                if len(cand) >= 3:
                    set_scores = cand
                    break

    # 2. Look for parenthesized sequence of 3-5 set scores anywhere in the page text
    if not set_scores:
        for m_paren in re.finditer(r"\(([^()]{10,80})\)", plain_html):
            cand = _extract_inline_set_scores(m_paren.group(1))
            if len(cand) >= 3:
                set_scores = cand
                break

    # 3. Fallback: scan table rows for per-set points
    if not set_scores:
        rp = _RowCellParser()
        rp.feed(html)
        for row in rp.rows:
            row_txt = " ".join(txt for _, txt in row["cells"])
            cand = _extract_inline_set_scores(row_txt)
            if len(cand) >= 3:
                set_scores = cand
                break

    # Validate against declared home_sets / away_sets if provided
    if set_scores and home_sets is not None and away_sets is not None:
        if not is_walkover_sets(set_scores):
            try:
                set_scores = validate_bo5_sets(home_sets, away_sets, set_scores)
            except ValueError:
                set_scores = []

    # Parse venue / palazzetto
    venue = ""
    venue_patterns = (
        r'(?:class|id)="[^"]*(?:impianto|palazzetto|palasport|venue|arena)[^"]*"[^>]*>(.*?)</(?:div|span|td|p|a|dd)>',
        r"(?:Impianto|Palazzetto|Palasport|Sede|Arena)\s*[:\-]\s*</?(?:strong|b|span|td|th)[^>]*>\s*([^<\n\r]{3,120})",
        r"(?:Impianto|Palazzetto|Palasport|Sede)\s*[:\-]\s*([^<\n\r]{3,120})",
    )
    for pat in venue_patterns:
        m_v = re.search(pat, html, flags=re.S | re.I)
        if m_v:
            cand_v = _strip_tags(m_v.group(1)).strip(" :-–|")
            if cand_v and len(cand_v) >= 3 and not re.fullmatch(r"[\d\s\-:/]+", cand_v):
                venue = cand_v[:120]
                break

    return {
        "set_scores": set_scores,
        "venue": venue,
    }


def fetch_match_boxscore(
    legavolley_id: str,
    home_sets: Optional[int] = None,
    away_sets: Optional[int] = None,
    timeout: int = 15,
) -> Dict[str, Any]:
    """Fetch and parse `/match/{legavolley_id}` for exact set scores and venue."""
    url = MATCH_PAGE_URL.format(match_num=legavolley_id)
    try:
        html = fetch_html(url, timeout=timeout)
        return parse_match_page_html(html, home_sets=home_sets, away_sets=away_sets)
    except Exception:
        return {"set_scores": [], "venue": ""}


# ---------------------------------------------------------------------------
# Logo Downloader (`legavolley.it/classifica/` -> `/team/{tid}`)
# ---------------------------------------------------------------------------
def parse_classifica_team_links(html: str) -> List[Tuple[str, str]]:
    r"""
    Extract unique `(team_id, team_label)` pairs from `legavolley.it/classifica/` HTML
    by scanning `/team/(\d+)` links.
    """
    parser = _LinkAndImageParser()
    parser.feed(html)

    teams: Dict[str, str] = {}
    for href, text in parser.links:
        m = re.search(r"/team/(\d+)\b", href, re.I)
        if not m:
            continue
        tid = m.group(1)
        clean_txt = _clean_team_candidate(text)
        if tid not in teams or (clean_txt and not teams[tid]):
            teams[tid] = clean_txt

    # Regex fallback in case links appear in JS/onclick attributes
    for tid in re.findall(r"/team/(\d+)\b", html, re.I):
        if tid not in teams:
            teams[tid] = ""

    return sorted(teams.items(), key=lambda x: int(x[0]))


def parse_team_page_for_logo(html: str, fallback_name: str = "") -> Dict[str, str]:
    """
    Extract club display name, canonical `club_id`, and official logo URL
    (prioritizing `GetLogo.aspx`, falling back to inline team logo `<img>`) from `/team/{tid}`.
    """
    parser = _LinkAndImageParser()
    parser.feed(html)

    # 1. Identify club name
    m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", html, flags=re.S | re.I)
    m_title = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.S | re.I)
    m_og = re.search(r'<meta[^>]+property="og:title"[^>]+content="([^"]+)"', html, flags=re.I)

    candidates = [
        fallback_name,
        _strip_tags(m_h1.group(1)) if m_h1 else "",
        unescape(m_og.group(1)).strip() if m_og else "",
        re.split(r"\s*[|\-–]\s*", _strip_tags(m_title.group(1)))[0] if m_title else "",
    ]
    club_name = next((c for c in candidates if _looks_like_team_name(c)), fallback_name)
    club_id = resolve_it_m_club(club_name)

    # 2. Identify official logo URL
    logo_url = ""

    # Priority A: explicit GetLogo.aspx image/src anywhere in HTML
    m_getlogo = re.search(
        r"""(?:src|href)=["']([^"']*GetLogo\.aspx[^"']*)["']""",
        html,
        flags=re.I,
    )
    if m_getlogo:
        logo_url = urllib.parse.urljoin(LEGAVOLLEY_BASE_URL, unescape(m_getlogo.group(1)))

    # Priority B: <img> tags with GetLogo or logo/squadra/team/stemma attributes
    if not logo_url:
        for img in parser.images:
            src = img["src"]
            if not src:
                continue
            combined = f"{src} {img['class']} {img['id']} {img['alt']}".lower()
            if "getlogo" in combined:
                logo_url = urllib.parse.urljoin(LEGAVOLLEY_BASE_URL, unescape(src))
                break

    if not logo_url:
        club_norm = norm_ascii(club_name)
        for img in parser.images:
            src = img["src"]
            if not src:
                continue
            src_low = src.lower()
            if any(bad in src_low for bad in ("sponsor", "banner", "credem", "legavolley_logo", "icon", "social", "facebook", "instagram")):
                continue
            combined = f"{src} {img['class']} {img['id']} {img['alt']}".lower()
            if (
                any(kw in combined for kw in ("logo", "stemma", "squadra", "team"))
                or (club_norm and club_norm in norm_ascii(img["alt"]))
            ):
                if re.search(r"\.(?:png|jpe?g|webp)(?:\?|$)", src_low) or "aspx" in src_low:
                    logo_url = urllib.parse.urljoin(LEGAVOLLEY_BASE_URL, unescape(src))
                    break

    return {
        "club_name": club_name,
        "club_id": club_id,
        "logo_url": logo_url,
    }


def _is_valid_image_bytes(data: bytes) -> bool:
    """Verify downloaded payload is an actual image (PNG/JPEG/GIF/WEBP), not an HTML error page."""
    if not data or len(data) < 100:
        return False
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if data.startswith(b"\xff\xd8\xff"):
        return True
    if data.startswith((b"GIF87a", b"GIF89a")):
        return True
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return True
    return False


def download_superlega_logos(
    logos_dir: Path = DEFAULT_LOGOS_DIR,
    rate_limit_s: float = DEFAULT_RATE_LIMIT_S,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Fetch `legavolley.it/classifica/`, follow each `/team/{tid}` link, and download
    each SuperLega club's official logo into `app/static/logos/{club_id}.png`.
    """
    summary: Dict[str, Any] = {"teams_found": 0, "downloaded": 0, "skipped": 0, "errors": []}
    classifica_html = fetch_html(CLASSIFICA_URL, timeout=20)
    team_links = parse_classifica_team_links(classifica_html)
    summary["teams_found"] = len(team_links)
    print(f"[LOGOS] Found {len(team_links)} team links on {CLASSIFICA_URL}")

    if not dry_run:
        logos_dir.mkdir(parents=True, exist_ok=True)

    for idx, (tid, label) in enumerate(team_links):
        if idx > 0 and rate_limit_s > 0:
            time.sleep(rate_limit_s)
        team_url = TEAM_PAGE_URL.format(team_id=tid)
        try:
            thtml = fetch_html(team_url, timeout=15)
            info = parse_team_page_for_logo(thtml, fallback_name=label)
            club_id = info["club_id"]
            logo_url = info["logo_url"]
            if not logo_url:
                summary["skipped"] += 1
                print(f"  - [SKIP] /team/{tid} ({info['club_name']} -> {club_id}): no logo URL found")
                continue

            out_path = logos_dir / f"{club_id}.png"
            if dry_run:
                print(f"  + [DRY-RUN] {club_id} <- {logo_url} -> {out_path}")
                summary["downloaded"] += 1
                continue

            if rate_limit_s > 0:
                time.sleep(rate_limit_s)
            img_bytes, _ = fetch_bytes(logo_url, timeout=15)
            if not _is_valid_image_bytes(img_bytes):
                summary["skipped"] += 1
                print(f"  - [SKIP] {club_id}: invalid image payload from {logo_url}")
                continue

            out_path.write_bytes(img_bytes)
            summary["downloaded"] += 1
            print(f"  + [OK] {club_id} ({len(img_bytes):,} bytes) -> {out_path.name}")
        except Exception as exc:
            summary["errors"].append(f"/team/{tid}: {exc}")
            print(f"  ! [ERR] /team/{tid}: {exc}")

    return summary


# ---------------------------------------------------------------------------
# JSONL Persistence Helpers (Deduplicated, Atomic Write)
# ---------------------------------------------------------------------------
def default_live_results_path(season: str = "2026-27") -> Path:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(season).strip()).strip("_").lower()
    return DATA_LIVE_DIR / f"live_results_it_m_{slug}.jsonl"


def read_existing_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    """Read existing JSONL records keyed by `match_id`."""
    if not path.exists():
        return {}
    by_id: Dict[str, Dict[str, Any]] = {}
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        mid = str(rec.get("match_id", "")).strip()
        if mid:
            by_id[mid] = rec
    return by_id


def merge_match_records(
    existing: Dict[str, Dict[str, Any]],
    scraped: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Merge scraped records into existing records by `match_id`:
    - Preserves all played + scheduled fixtures.
    - Preserves already-fetched `set_scores` and `venue` when a newer calendar scrape omits them.
    - Never downgrades a `played`/`walkover` match back to `scheduled`.
    """
    merged: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in existing.items()}

    # P0 Dec-26 Ghost-Duplicate Guard: map synthetic `_G\d+$` scheduled fixtures by
    # `(season, home_club_id, away_club_id)` so when real numeric `/match/{id}` IDs arrive,
    # the synthetic placeholder is seamlessly replaced instead of leaving duplicate rows!
    synth_by_pair: Dict[Tuple[str, str, str], List[str]] = {}
    for k, v in merged.items():
        if re.search(r"_G\d+$", str(k)):
            pair = (str(v.get("season") or ""), str(v.get("home_club_id") or ""), str(v.get("away_club_id") or ""))
            synth_by_pair.setdefault(pair, []).append(k)

    for rec in scraped:
        mid = rec["match_id"]
        is_real_id = not bool(re.search(r"_G\d+$", str(mid)))
        inherited_prev: Optional[Dict[str, Any]] = None
        if is_real_id:
            pair = (str(rec.get("season") or ""), str(rec.get("home_club_id") or ""), str(rec.get("away_club_id") or ""))
            for sk in list(synth_by_pair.get(pair) or []):
                if sk in merged:
                    old_synth = merged.pop(sk)
                    if inherited_prev is None:
                        inherited_prev = old_synth
            synth_by_pair.pop(pair, None)

        prev = merged.get(mid) or inherited_prev
        if not prev:
            merged[mid] = dict(rec)
            continue

        updated = dict(prev)
        updated["match_id"] = mid
        # Keep played/walkover status if previously recorded and new scrape lacks score
        prev_done = prev.get("status") in ("played", "walkover")
        new_done = rec.get("status") in ("played", "walkover")

        for field in (
            "date", "time", "season", "home_club_id", "away_club_id",
            "home_team", "away_team", "source_url", "source", "recorded_at_utc",
        ):
            if rec.get(field):
                updated[field] = rec[field]

        if new_done or not prev_done:
            updated["status"] = rec.get("status", updated.get("status", "scheduled"))
            updated["home_sets"] = rec.get("home_sets")
            updated["away_sets"] = rec.get("away_sets")
            if rec.get("winner"):
                updated["winner"] = rec["winner"]

        if rec.get("set_scores"):
            updated["set_scores"] = rec["set_scores"]
        else:
            updated.setdefault("set_scores", prev.get("set_scores") or [])

        if rec.get("venue"):
            updated["venue"] = rec["venue"]
        else:
            updated.setdefault("venue", prev.get("venue") or "")

        merged[mid] = updated

    return sorted(
        merged.values(),
        key=lambda r: (r.get("date") or "9999-99-99", r.get("time") or "", r["match_id"]),
    )


def write_jsonl_atomic(records: Sequence[Dict[str, Any]], path: Path) -> int:
    """Atomically write deduplicated JSONL records via a `.jsonl.tmp` staging file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)
    return len(records)


# ---------------------------------------------------------------------------
# End-to-End Sync Orchestrator
# ---------------------------------------------------------------------------
def sync_superlega(
    *,
    season: str = "2026-27",
    live_path: Optional[Path] = None,
    max_boxscores: int = 120,
    rate_limit_s: float = DEFAULT_RATE_LIMIT_S,
    id_campionato: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Fetch SuperLega calendar, enrich missing set_scores & venue via `/match/{id}`,
    and merge/write deduplicated JSONL records.
    """
    target_path = live_path or default_live_results_path(season)
    existing = read_existing_jsonl(target_path)

    # 1. Fetch primary calendar page (Andata + Ritorno phases for SuperLega Regular Season)
    season_year = int(season.split("-")[0])
    all_scraped: Dict[str, Dict[str, Any]] = {}
    first_url = (
        f"{CALENDARIO_URL}?Anno={season_year}&IdCampionato={urllib.parse.quote(str(id_campionato))}&IdFase=1"
        if id_campionato
        else CALENDARIO_URL
    )
    first_html = fetch_html(first_url, timeout=20)
    for rec in parse_calendario_html(first_html, season=season):
        all_scraped[rec["match_id"]] = rec

    # Auto-detect active Regular Season IdCampionato (e.g., 999) and fetch Ritorno (IdFase=2)
    m_reg = re.search(r"/calendario/\?[iI]dCampionato=(\d+)[^>]*>[^<]*Regular\s+Season", first_html, flags=re.I)
    reg_cid = str(id_campionato) if id_campionato else (m_reg.group(1) if m_reg else "999")
    for fase in (1, 2):
        phase_url = f"{CALENDARIO_URL}?Anno={season_year}&IdCampionato={reg_cid}&IdFase={fase}"
        if rate_limit_s > 0:
            time.sleep(rate_limit_s)
        try:
            ph_html = fetch_html(phase_url, timeout=20)
            for rec in parse_calendario_html(ph_html, season=season):
                rec["phase"] = "Regular Season"
                all_scraped[rec["match_id"]] = rec
        except Exception as exc:
            print(f"[WARN] Could not fetch {phase_url}: {exc}")

    # Also check Play-Off Scudetto phase if scheduled
    m_po = re.search(r"/calendario/\?[iI]dCampionato=(\d+)[^>]*>[^<]*Play\s*Off\s+Scudetto", first_html, flags=re.I)
    if m_po and not id_campionato:
        po_url = f"{CALENDARIO_URL}?Anno={season_year}&IdCampionato={m_po.group(1)}"
        try:
            po_html = fetch_html(po_url, timeout=20)
            for rec in parse_calendario_html(po_html, season=season):
                rec["phase"] = "Play-Off"
                rec["is_playoff"] = True
                all_scraped.setdefault(rec["match_id"], rec)
        except Exception as exc:
            print(f"[WARN] Could not fetch {po_url}: {exc}")

    merged = merge_match_records(existing, list(all_scraped.values()))

    # 2. Enrich finished matches missing `set_scores` (polite rate limit 0.15s)
    boxscores_fetched = 0
    boxscores_enriched = 0
    for rec in merged:
        if boxscores_fetched >= max(0, int(max_boxscores)):
            break
        if rec.get("status") != "played":
            continue
        if rec.get("set_scores"):
            continue
        m_num = re.search(r"_(\d+)$", str(rec["match_id"]))
        if not m_num:
            continue
        if boxscores_fetched > 0 and rate_limit_s > 0:
            time.sleep(rate_limit_s)
        boxscores_fetched += 1
        det = fetch_match_boxscore(
            m_num.group(1),
            home_sets=rec.get("home_sets"),
            away_sets=rec.get("away_sets"),
        )
        if det.get("set_scores"):
            if is_walkover_sets(det["set_scores"]):
                rec["status"] = "walkover"
                rec["set_scores"] = det["set_scores"]
                rec.pop("winner", None)
            else:
                rec["set_scores"] = det["set_scores"]
            boxscores_enriched += 1
        if det.get("venue") and not rec.get("venue"):
            rec["venue"] = det["venue"]

    n_played = sum(1 for r in merged if r.get("status") == "played")
    n_sched = sum(1 for r in merged if r.get("status") == "scheduled")
    n_wo = sum(1 for r in merged if r.get("status") == "walkover")
    n_with_sets = sum(1 for r in merged if r.get("set_scores"))

    if not dry_run:
        write_jsonl_atomic(merged, target_path)

    return {
        "live_path": target_path,
        "scraped_count": len(all_scraped),
        "total_records": len(merged),
        "played": n_played,
        "scheduled": n_sched,
        "walkovers": n_wo,
        "with_set_scores": n_with_sets,
        "boxscores_fetched": boxscores_fetched,
        "boxscores_enriched": boxscores_enriched,
        "records": merged,
    }


def _build_persistence(dataset_repo: str, token: str) -> Any:
    """Initialize `LivePersistenceSync` if available and configured."""
    try:
        from app.persistence import LivePersistenceSync

        return LivePersistenceSync(
            storage_backend="hf_dataset" if (dataset_repo and token) else "local",
            hf_dataset_repo=dataset_repo or None,
            hf_token=token or None,
            enable_backups=True,
        )
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-sync Italian SuperLega (IT_M) live results & official club logos (pure stdlib)."
    )
    parser.add_argument("--season", default="2026-27", help="Target season (default: 2026-27)")
    parser.add_argument("--live-file", default="", help="Override output JSONL path")
    parser.add_argument(
        "--download-logos",
        action="store_true",
        help="Download official SuperLega club logos from legavolley.it into app/static/logos/{club_id}.png",
    )
    parser.add_argument("--logos-dir", default=str(DEFAULT_LOGOS_DIR), help="Directory for club logos")
    parser.add_argument(
        "--max-boxscores",
        type=int,
        default=120,
        help="Maximum number of /match/{id} pages to fetch for missing set_scores (default: 120)",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=DEFAULT_RATE_LIMIT_S,
        help="Polite delay in seconds between HTTP requests (default: 0.15)",
    )
    parser.add_argument(
        "--id-campionato",
        default="",
        help="Optional explicit LegaVolley IdCampionato query parameter",
    )
    parser.add_argument(
        "--dataset-repo",
        default=os.environ.get("HF_DATASET_REPO", ""),
        help="Optional private HF Dataset repo for data_live/ persistence",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face Write Token (or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview scraped matches and logos without writing files or pushing to HF Dataset",
    )
    args = parser.parse_args()

    live_path = Path(args.live_file) if args.live_file else default_live_results_path(args.season)
    token = (args.token or "").strip().strip('"').strip("'")
    dataset_repo = (args.dataset_repo or "").strip()

    persistence = _build_persistence(dataset_repo, token)
    if persistence is not None and persistence.is_hf_active and not args.dry_run:
        pull_info = persistence.pull_on_startup([live_path])
        print(f"[SYNC-PULL] HF Dataset pull: {pull_info}")

    if args.download_logos:
        logo_res = download_superlega_logos(
            logos_dir=Path(args.logos_dir),
            rate_limit_s=args.rate_limit,
            dry_run=args.dry_run,
        )
        print(
            f"[LOGOS] teams={logo_res['teams_found']} downloaded={logo_res['downloaded']} "
            f"skipped={logo_res['skipped']} errors={len(logo_res['errors'])}"
        )

    if persistence is not None and not args.dry_run and live_path.exists():
        persistence.backup_file(live_path)

    print(f"[FETCH] Syncing Italian SuperLega ({args.season}) from {CALENDARIO_URL} ...")
    res = sync_superlega(
        season=args.season,
        live_path=live_path,
        max_boxscores=args.max_boxscores,
        rate_limit_s=args.rate_limit,
        id_campionato=args.id_campionato or None,
        dry_run=args.dry_run,
    )
    print(
        f"[SUPERLEGA] scraped={res['scraped_count']} | total={res['total_records']} | "
        f"played={res['played']} (with_sets={res['with_set_scores']}) | "
        f"scheduled={res['scheduled']} | walkovers={res['walkovers']} | "
        f"boxscores_fetched={res['boxscores_fetched']} (enriched={res['boxscores_enriched']})"
    )

    if args.dry_run:
        for r in res["records"][:10]:
            score_txt = f"{r['home_sets']}:{r['away_sets']}" if r["status"] == "played" else r["status"]
            print(
                f"  - {r['match_id']} | {r['date']} {r['time']} | "
                f"{r['home_club_id']} vs {r['away_club_id']} | {score_txt} | sets={r['set_scores']}"
            )
        print("[DRY-RUN] Finished without writing files or pushing to HF Dataset.")
        return

    print(f"[WRITE] Saved {res['total_records']} deduplicated records -> {live_path}")

    if persistence is not None and persistence.is_hf_active and live_path.exists():
        ok = persistence.push_file(
            live_path,
            f"Sync SuperLega {args.season} live results ({res['played']} played, {res['scheduled']} scheduled)",
        )
        print(f"[SYNC-PUSH] HF Dataset ({dataset_repo}): {'OK' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
