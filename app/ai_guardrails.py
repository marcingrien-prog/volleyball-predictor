"""
Deterministic Quant Calibration, Anti-Hallucination & 1C Coherence Guardrails for AI Match Analysis.

Principles enforced in Python (LLM NEVER outputs probabilities or arbitrary deltas):
  1. Temporal & Pre-Match Lock Gate: blocks stale-season (2023-24/2024-25/2025-26) articles,
     enforces per-category TTL, and locks A/B eligibility strictly before kickoff - 15 min.
  2. Evidence & Entity Binding Gate: requires real verified URLs from the closed source registry,
     blocks tipster/forum banlist domains, zeros rumors/low-confidence/conflicting claims,
     verifies club/player binding (preventing cross-club lookup mistakes), and zeros
     double-counted Glicko-2 categories + chronic injuries (missed >= 3 matches).
  3. Deterministic Quant Mapper: maps verified factors onto calibrated logit deltas using
     PMS 2025-26 lookup / role presets, two-tier shrinkage (lambda_hard=0.85, lambda_soft=0.55),
     subadditive diminishing returns (0.80^k), Tail Guard (>= 0.88 / <= 0.12), hard caps, and delta_rd.
  4. Narrative Number Guard & 1C Coherence Assert: catches contradictory probabilities/set scores
     in LLM prose and verifies 100% 1C mathematical consistency.
"""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse


class _EuropeWarsawFallbackTZ(tzinfo):
    """Exact EU CET/CEST DST fallback (UTC+1 / UTC+2) when tzdata is absent on Windows."""

    @staticmethod
    def _last_sunday(year: int, month: int) -> int:
        # Month is 3 (March, 31 days) or 10 (October, 31 days)
        last_day = datetime(year, month, 31)
        return 31 - ((last_day.weekday() + 1) % 7)

    def dst(self, dt: Optional[datetime]) -> timedelta:
        if dt is None:
            return timedelta(0)
        y = dt.year
        start = datetime(y, 3, self._last_sunday(y, 3), 2, 0)
        end = datetime(y, 10, self._last_sunday(y, 10), 3, 0)
        naive = dt.replace(tzinfo=None)
        if start <= naive < end:
            return timedelta(hours=1)
        return timedelta(0)

    def utcoffset(self, dt: Optional[datetime]) -> timedelta:
        return timedelta(hours=1) + self.dst(dt)

    def tzname(self, dt: Optional[datetime]) -> str:
        return "CEST" if self.dst(dt) else "CET"


try:
    from zoneinfo import ZoneInfo

    WARSAW_TZ: tzinfo = ZoneInfo("Europe/Warsaw")
except Exception:  # pragma: no cover - Windows fallback when tzdata is absent
    WARSAW_TZ = _EuropeWarsawFallbackTZ()

from app.runtime_paths import ensure_portable_project_root
from app.schemas import AiExtractedFactor, AiSourceItem

ensure_portable_project_root()
from src.stage2.coldstart_shock import (
    SHOCK_PRESETS_LOGIT,
    _load_prior_season_player_shock_index,
    _normalize_player_query,
)
from src.stage2.live_store import PL_M_2026_27_ALIASES
from src.stage2.it_live_store import IT_M_2026_27_ALIASES

PRE_MATCH_LOCK_MINUTES = 15
SEASON_START_UTC = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)

MAX_AGE_DAYS_BY_CATEGORY: Dict[str, int] = {
    "injury_absence": 10,
    "returning_player": 10,
    "rotation_tanking": 5,
    "european_cup_fatigue": 5,
    "venue_hca_change": 14,
    "midseason_transfer": 14,
    "coach_change": 14,
    "org_crisis": 14,
    "other_non_model": 10,
}

DOUBLE_COUNT_CATEGORIES = frozenset(
    {"recent_form", "standings", "h2h", "home_advantage", "morale_rumor"}
)

HARD_CATEGORIES = frozenset({"injury_absence", "venue_hca_change"})

LAMBDA_HARD = 0.85
LAMBDA_SOFT = 0.55
MAX_ABS_SOFT_TEAM = 0.25
MAX_ABS_AI_TEAM = 0.55
HARD_MAX_ABS_DELTA_STANDARD = 0.35
HARD_MAX_ABS_DELTA_LEADER_TIER1 = 0.45
MAX_DELTA_RD = 22.0

TIER1_DOMAINS = (
    "plusliga.pl",
    "tauronliga.pl",
    "pzps.pl",
    "cev.eu",
    "siatka.org",
    "polsatsport.pl",
    "sport.tvp.pl",
    "przegladsportowy.onet.pl",
    "sportowefakty.wp.pl",
    "eurosport.tvn24.pl",
    "luklublin.pl",
    "aluroncmc.pl",
    "projektwarszawa.waw.pl",
    "assecoresovia.pl",
    "zaksa.pl",
    "skra.pl",
    "treflgdansk.pl",
    "slepskmalow.pl",
    "indykpolazs.pl",
    "barkom.pl",
    "ksnorwidczestochowa.pl",
    "gkskatowice.eu",
    "chkschelm.pl",
    "cuprumstilon.pl",
    # Italian SuperLega Tier-1 verified sources (0 PLN)
    "legavolley.it",
    "volleyball.it",
    "ivolleymagazine.it",
    "volleynews.it",
    "oasport.it",
    "gazzetta.it",
    "corrieredellosport.it",
    "sirsafetyperugia.it",
    "trentinovolley.it",
    "lubevolley.it",
    "gassalespiacenza.it",
    "powervolleymilano.it",
    "veronavolley.it",
    "modenavolley.it",
    "verovolley.com",
    "pallavolopadova.com",
    "cisternavolley.it",
    "cuneovolley.it",
    "tinetprata.it",
)

BANNED_DOMAIN_SUBSTRINGS = (
    "sts.pl",
    "efortuna",
    "fortuna.pl",
    "superbet",
    "betclic",
    "forbet",
    "lvbet",
    "etoto",
    "flashscore",
    "sofascore",
    "betexplorer",
    "oddsportal",
    "zagranie.com",
    "typy",
    "reddit.com",
    "wykop.pl",
    "facebook.com/groups",
    "mecze24.pl",
    "meczyki.pl",
    "gol24.pl",
    "transfery.info",
    "igol.pl",
    "90minut.pl",
    "weszlo.com",
    "ebilet.pl",
    "eventim.pl",
    "biletyna.pl",
)

OLD_SEASON_RE = re.compile(
    r"(?:2022[-/]23|2023[-/]24|2024[-/]25|2025[-/]26|/2023/|/2024/|/2025/)", re.I
)
CURRENT_SEASON_RE = re.compile(r"(?:2026[-/]27|/2026/|12\.2026|2026-12|2027-0[1-5])", re.I)

ROLE_PRESET_LOGIT_PL_M: Dict[str, float] = {
    **{k: float(v) for k, v in SHOCK_PRESETS_LOGIT["M"].items()},
    "mb": -0.125,
}


def norm_ascii(text: str) -> str:
    s = str(text or "").replace("ł", "l").replace("Ł", "L")
    return (
        unicodedata.normalize("NFKD", s)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
        .strip()
    )


def normalize_url(url: str) -> str:
    s = str(url or "").strip()
    if not s:
        return ""
    parsed = urlparse(s)
    netloc = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/")
    return f"{parsed.scheme.lower() or 'https'}://{netloc}{path}"


def extract_domain(url: str) -> str:
    try:
        return urlparse(str(url or "")).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


def classify_source_tier(url: str, domain_override: Optional[str] = None) -> str:
    dom = (domain_override or extract_domain(url)).lower().removeprefix("www.")
    full = f"{dom}/{str(url or '').lower()}"
    if not dom:
        return "banned"
    if any(bad in full for bad in BANNED_DOMAIN_SUBSTRINGS):
        return "banned"
    if any(dom == t or dom.endswith("." + t) for t in TIER1_DOMAINS):
        return "tier1"
    return "tier2"


def parse_iso_utc(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    s = str(ts).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
        if m:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), 12, 0, tzinfo=timezone.utc)
        return None


def compute_kickoff_utc(match_date: str, match_time: Optional[str]) -> Tuple[datetime, List[str]]:
    """Compute exact kickoff timestamp in UTC (Europe/Warsaw local -> UTC) with conservative 12:00 fallback."""
    warnings: List[str] = []
    parts = [int(x) for x in str(match_date).strip().split("-")]
    t_str = str(match_time or "").strip()
    if t_str.lower() == "nan":
        t_str = ""
    m_time = re.match(r"^(\d{1,2}):(\d{2})", t_str)
    if m_time:
        hh, mm = int(m_time.group(1)), int(m_time.group(2))
    else:
        hh, mm = 12, 0
        warnings.append("MISSING_KICKOFF_TIME_CONSERVATIVE_LOCK")
    local_dt = datetime(parts[0], parts[1], parts[2], hh, mm, tzinfo=WARSAW_TZ)
    return local_dt.astimezone(timezone.utc), warnings


def build_club_aliases(club_id: str, team_name: str) -> List[str]:
    aliases = set()
    cid_clean = club_id.replace("pl_m_", "").replace("it_m_", "").replace("_", " ")
    stop_toks = (
        "energa", "aluron", "bogdanka", "neonet", "podziemia", "kredowe",
        "malow", "giek", "asseco", "indykpol", "volley", "pallavolo",
        "bluenergy", "safety", "group", "valsa", "acqua", "bernardo", "mint",
    )
    for raw in (team_name, cid_clean):
        na = norm_ascii(raw)
        if na:
            aliases.add(na)
            for tok in re.split(r"[\s\-]+", na):
                if len(tok) >= 4 and tok not in stop_toks:
                    aliases.add(tok)
    for alias, cid in PL_M_2026_27_ALIASES.items():
        if cid == club_id:
            aliases.add(alias)
    for alias, cid in IT_M_2026_27_ALIASES.items():
        if cid == club_id:
            aliases.add(alias)
    # Prevent Jastrzebski Wegiel articles from binding to Barkom Kazany Lwow
    if club_id == "pl_m_barkom_kazany_lwow":
        aliases.discard("jastrzebie")
    return sorted(aliases)


def freshness_decay(missed_recent_matches: int) -> float:
    """Anti-double-counting decay for chronic injuries already absorbed by Glicko-2."""
    m = max(0, int(missed_recent_matches))
    if m >= 3:
        return 0.0
    return round(max(0.0, 1.0 - 0.30 * m), 4)


def _rank_to_live_shock_logit(rec: Dict[str, Any]) -> float:
    """Calibrated VORP Bayesian fallback shock from live 2026-27 player rankings."""
    pos = norm_ascii(str(rec.get("position_pl") or ""))
    mvp_r = rec.get("mvp_rank")
    sc = rec.get("score_rank")
    sets_p = float(rec.get("sets") or 0.0)
    if "libero" in pos:
        # Unified Libero VORP tier: elite receiving libero (-0.085) vs regular/backup (-0.055)
        rec_r = rec.get("rec_rank")
        if (isinstance(rec_r, int) and rec_r <= 12) or (isinstance(mvp_r, int) and mvp_r <= 40):
            return -0.085
        return -0.055
    if "rozgrywajacy" in pos or "palleggiatore" in pos:
        # VORP starter-vs-backup setter scaling (dominant starter vs regular vs backup)
        if isinstance(mvp_r, int) and mvp_r <= 25:
            return -0.260
        if sets_p >= 30.0 or (isinstance(mvp_r, int) and mvp_r <= 75):
            return -0.200
        return -0.095
    best_r = min([x for x in (sc, mvp_r) if isinstance(x, int) and x > 0], default=999)
    if best_r <= 10:
        return -0.30
    if best_r <= 25:
        return -0.24
    if best_r <= 50:
        return -0.18
    if best_r <= 90:
        return -0.14
    if "srodkowy" in pos or "centrale" in pos:
        return -0.125
    return -0.11


def _lookup_live_2026_27_player(q: str) -> Optional[Dict[str, Any]]:
    try:
        from app.external_data_store import (
            DEFAULT_IT_LIVE_PMS_PATH,
            DEFAULT_LIVE_PMS_PATH,
            read_live_pms_latest,
        )

        live_map: Dict[str, Any] = {}
        live_map.update(read_live_pms_latest(DEFAULT_LIVE_PMS_PATH))
        live_map.update(read_live_pms_latest(DEFAULT_IT_LIVE_PMS_PATH))
    except Exception:
        return None
    if not live_map:
        return None
    q_tokens = set(q.split())
    matches: List[Dict[str, Any]] = []
    for rec in live_map.values():
        pn = _normalize_player_query(rec.get("player_name") or rec.get("player_norm") or "")
        if not pn:
            continue
        if q == pn or q_tokens.issubset(set(pn.split())) or (len(q) >= 5 and q in pn):
            matches.append(rec)
    if len(matches) == 1:
        r = matches[0]
        return {
            "player_name": _normalize_player_query(r.get("player_name") or ""),
            "shock_logit": _rank_to_live_shock_logit(r),
            "season": "2026-27",
            "source": "live_2026_27_pms",
            "club_id": r.get("club_id", ""),
        }
    return None


def _lookup_player_shock(player_name: Optional[str]) -> Optional[Dict[str, Any]]:
    if not player_name or not str(player_name).strip():
        return None
    q = _normalize_player_query(player_name)
    if not q:
        return None

    prior_hit: Optional[Dict[str, Any]] = None
    idx = _load_prior_season_player_shock_index("M", "2025-26")
    if q in idx:
        prior_hit = idx[q]
    else:
        tk = " ".join(sorted(q.split()))
        if tk in idx:
            prior_hit = idx[tk]
        else:
            q_tokens = set(q.split())
            uniq: Dict[str, Dict[str, Any]] = {}
            for k, v in idx.items():
                if q in k or q_tokens.issubset(set(str(v.get("token_key", k)).split())):
                    vtk = str(v.get("token_key", v["player_name"]))
                    if vtk not in uniq or str(v.get("season", "")) >= str(uniq[vtk].get("season", "")):
                        uniq[vtk] = v
            if len(uniq) == 1:
                prior_hit = next(iter(uniq.values()))

    live_hit = _lookup_live_2026_27_player(q)
    if prior_hit is not None and live_hit is not None:
        # Bayesian blend: 70% multi-season empirical PMS shock + 30% live 2026-27 usage rank
        blended = 0.70 * float(prior_hit["shock_logit"]) + 0.30 * float(live_hit["shock_logit"])
        return {**prior_hit, "shock_logit": round(blended, 4)}
    if prior_hit is not None:
        return prior_hit
    if live_hit is not None:
        return live_hit
    return None


def _base_factor_logit_and_rd(
    factor: AiExtractedFactor,
) -> Tuple[float, float, float, Optional[str]]:
    """
    Deterministically map a single verified factor onto:
      (base_logit_for_side, delta_hca_for_home, rd_contrib, resolved_absent_tag)
    Note: base_logit_for_side is negative when hurting `factor.side`, positive when helping `factor.side`.
    """
    cat = factor.category
    sev = factor.severity

    if cat == "injury_absence":
        p_entry = _lookup_player_shock(factor.player_name)
        if p_entry is not None:
            shock = max(float(p_entry["shock_logit"]), -0.45)
            tag = f"player:{p_entry['player_name']}"
            rd_u = 38.0 if factor.confirmation_status == "doubtful" else 16.0
            return shock, 0.0, rd_u, tag
        if factor.role_preset and factor.role_preset in ROLE_PRESET_LOGIT_PL_M:
            shock = float(ROLE_PRESET_LOGIT_PL_M[factor.role_preset])
            tag = factor.role_preset if factor.role_preset in SHOCK_PRESETS_LOGIT["M"] else "starter"
            rd_u = 35.0 if factor.confirmation_status == "doubtful" else 15.0
            return shock, 0.0, rd_u, tag
        return 0.0, 0.0, 0.0, None

    if cat == "returning_player":
        if factor.missed_recent_matches < 2:
            return 0.0, 0.0, 0.0, None
        p_entry = _lookup_player_shock(factor.player_name)
        if p_entry is not None:
            gain = min(0.18, 0.50 * abs(float(p_entry["shock_logit"])))
        elif factor.role_preset and factor.role_preset in ROLE_PRESET_LOGIT_PL_M:
            gain = min(0.16, 0.50 * abs(float(ROLE_PRESET_LOGIT_PL_M[factor.role_preset])))
        else:
            gain = {"low": 0.05, "medium": 0.09, "high": 0.14}[sev]
        return +gain, 0.0, 14.0, None

    if cat == "rotation_tanking":
        if factor.confirmation_status != "confirmed":
            return 0.0, 0.0, 28.0, None
        pen = {"low": -0.14, "medium": -0.22, "high": -0.32}[sev]
        return pen, 0.0, 30.0, None

    if cat == "european_cup_fatigue":
        pen = {"low": -0.04, "medium": -0.08, "high": -0.12}[sev]
        return pen, 0.0, 12.0, None

    if cat == "venue_hca_change":
        if factor.side != "home":
            return 0.0, 0.0, 0.0, None
        pen = {"low": -0.08, "medium": -0.13, "high": -0.185}[sev]
        return pen, pen, 14.0, None

    if cat == "midseason_transfer":
        if factor.missed_recent_matches >= 2:
            return 0.0, 0.0, 0.0, None
        gain = {"low": 0.05, "medium": 0.09, "high": 0.13}[sev]
        return +gain, 0.0, 22.0, None

    if cat == "coach_change":
        val = {"low": 0.03, "medium": 0.05, "high": 0.06}[sev]
        signed = -val if factor.direction_hint == "negative_for_side" else +val
        return signed, 0.0, 26.0, None

    if cat == "org_crisis":
        pen = {"low": -0.06, "medium": -0.10, "high": -0.14}[sev]
        return pen, 0.0, 20.0, None

    return 0.0, 0.0, 0.0, None


def evaluate_factors_with_guardrails(
    *,
    factors: Sequence[AiExtractedFactor],
    sources_by_id: Dict[str, AiSourceItem],
    home_club_id: str,
    home_team: str,
    away_club_id: str,
    away_team: str,
    base_p_home: float,
    match_date: str,
    match_time: str = "",
    now_utc: Optional[datetime] = None,
    ai_lambda: float = 1.0,
    ai_lambda_hard: Optional[float] = None,
    ai_lambda_soft: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run all 3 deterministic validation gates (Temporal/Lock, Evidence/Entity, Quant/Calibration)
    and return safe, capped logit/HCA/RD adjustments plus full rejection audit.
    """
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    kickoff_utc, warnings = compute_kickoff_utc(match_date, match_time)
    lock_deadline = kickoff_utc - timedelta(minutes=PRE_MATCH_LOCK_MINUTES)
    eligible_for_ab = now < lock_deadline

    if not eligible_for_ab:
        warnings.append("PRE_MATCH_LOCK_PASSED_READONLY")

    # Map normalized URL -> AiSourceItem for exact grounding check
    url_to_source: Dict[str, AiSourceItem] = {}
    for src in sources_by_id.values():
        nu = normalize_url(src.url)
        if nu:
            url_to_source[nu] = src

    home_aliases = build_club_aliases(home_club_id, home_team)
    away_aliases = build_club_aliases(away_club_id, away_team)

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    used_source_ids: List[str] = []

    side_hard: Dict[str, List[float]] = {"home": [], "away": []}
    side_soft: Dict[str, List[float]] = {"home": [], "away": []}
    home_absent_tags: List[str] = []
    away_absent_tags: List[str] = []
    rd_contribs: List[float] = []
    delta_hca_home = 0.0
    has_leader_2x_tier1 = False

    for f in factors:
        def _reject(code: str) -> None:
            rejected.append(
                {
                    "category": f.category,
                    "side": f.side,
                    "player_name": f.player_name,
                    "label_pl": f.label_pl or f.category,
                    "reason": code,
                }
            )

        # Gate 2a: Forbidden double-counting categories
        if f.category in DOUBLE_COUNT_CATEGORIES:
            _reject("REJECT_DOUBLE_COUNT_GLICKO2")
            continue
        if f.category == "other_non_model":
            _reject("REJECT_NON_QUANT_CATEGORY")
            continue

        # Gate 2b: Confirmation / contradiction / confidence
        if f.confirmation_status == "rumor":
            _reject("REJECT_RUMOR")
            continue
        if f.contradicting_sources:
            _reject("REJECT_CONFLICTING_SOURCES")
            continue
        if f.confidence < 0.65:
            _reject("REJECT_LOW_CONFIDENCE")
            continue

        # Gate 2c: Closed Source Registry & URL Grounding
        matched_sources: List[AiSourceItem] = []
        for sid in f.source_ids:
            if sid in sources_by_id:
                matched_sources.append(sources_by_id[sid])
        for raw_u in f.evidence_urls:
            nu = normalize_url(raw_u)
            if nu in url_to_source and url_to_source[nu] not in matched_sources:
                matched_sources.append(url_to_source[nu])

        if not matched_sources:
            _reject("REJECT_NO_GROUNDED_URL")
            continue

        valid_sources = [s for s in matched_sources if s.source_tier != "banned"]
        if not valid_sources:
            _reject("REJECT_UNTRUSTED_DOMAIN")
            continue

        tier1_sources = [s for s in valid_sources if s.source_tier == "tier1"]
        if f.confirmation_status == "doubtful":
            if not tier1_sources or f.confidence < 0.75:
                _reject("REJECT_DOUBTFUL_INSUFFICIENT_EVIDENCE")
                continue
            status_mult = 0.35
        else:
            status_mult = 1.0

        source_weight = 1.0 if tier1_sources else 0.50

        # Gate 1: Temporal & Stale-Season Verification
        pub_dt = parse_iso_utc(f.published_at_utc)
        if pub_dt is None:
            for s in valid_sources:
                pub_dt = parse_iso_utc(s.published_at_utc)
                if pub_dt is not None:
                    break
        if pub_dt is None:
            _reject("REJECT_MISSING_DATE")
            continue
        if pub_dt > now + timedelta(minutes=15):
            _reject("REJECT_FUTURE_TIMESTAMP")
            continue
        if pub_dt < SEASON_START_UTC:
            _reject("REJECT_STALE_SEASON")
            continue

        max_age_days = MAX_AGE_DAYS_BY_CATEGORY.get(f.category, 10)
        if (now - pub_dt) > timedelta(days=max_age_days):
            _reject("REJECT_EXPIRED_NEWS")
            continue

        season_blob = " ".join(
            [
                str(f.season_mentioned or ""),
                str(f.evidence_quote or ""),
                *[s.url + " " + s.title for s in valid_sources],
            ]
        )
        if OLD_SEASON_RE.search(season_blob) and not CURRENT_SEASON_RE.search(season_blob):
            _reject("REJECT_OLD_SEASON_PATTERN")
            continue

        # Gate 2d: Entity Binding (club + player) — strictly verified sources ONLY (never LLM-generated text!)
        target_aliases = home_aliases if f.side == "home" else away_aliases
        evidence_corpus = norm_ascii(
            " ".join(f"{s.title} {s.snippet}" for s in valid_sources)
        )
        if not any(al in evidence_corpus for al in target_aliases):
            _reject("REJECT_ENTITY_CLUB_MISMATCH")
            continue

        if f.category in ("injury_absence", "returning_player") and f.player_name:
            p_tokens = [t for t in norm_ascii(f.player_name).split() if len(t) >= 3]
            if p_tokens and not any(t in evidence_corpus for t in p_tokens):
                _reject("REJECT_ENTITY_PLAYER_MISMATCH")
                continue

        # Gate 2e: Novelty Decay for chronic injuries
        nov_weight = 1.0
        if f.category == "injury_absence":
            nov_weight = freshness_decay(f.missed_recent_matches)
            if nov_weight <= 0.0:
                _reject("REJECT_CHRONIC_ABSENCE_IN_GLICKO2")
                continue

        # Gate 3a: Deterministic Quant Mapping
        base_d, d_hca, rd_u, abs_tag = _base_factor_logit_and_rd(f)
        if abs(base_d) < 1e-9 and rd_u <= 0.0:
            _reject("REJECT_UNRESOLVED_OR_ZERO_IMPACT")
            continue

        scaled_d = base_d * status_mult * source_weight * nov_weight
        if abs(scaled_d) < 1e-6 and rd_u <= 0.0:
            _reject("REJECT_ZERO_SCALED_IMPACT")
            continue

        if f.category in HARD_CATEGORIES:
            side_hard[f.side].append(scaled_d)
        else:
            side_soft[f.side].append(scaled_d)

        if f.category == "venue_hca_change":
            delta_hca_home += d_hca * status_mult * source_weight

        if (
            f.category == "injury_absence"
            and f.confirmation_status == "confirmed"
            and abs(base_d) >= 0.35
            and len(tier1_sources) >= 2
        ):
            has_leader_2x_tier1 = True

        if abs_tag and f.category == "injury_absence" and f.confirmation_status == "confirmed":
            if f.side == "home" and abs_tag not in home_absent_tags:
                home_absent_tags.append(abs_tag)
            elif f.side == "away" and abs_tag not in away_absent_tags:
                away_absent_tags.append(abs_tag)

        if rd_u > 0.0:
            rd_contribs.append(rd_u)

        for s in valid_sources:
            if s.id not in used_source_ids:
                used_source_ids.append(s.id)

        accepted.append(
            {
                "side": f.side,
                "category": f.category,
                "player_name": f.player_name,
                "role_preset": f.role_preset,
                "absent_tag": abs_tag,
                "confirmation_status": f.confirmation_status,
                "confidence": round(float(f.confidence), 2),
                "label_pl": f.label_pl or f"{f.category} ({f.player_name or f.role_preset or f.side})",
                "impact_logit_side": round(scaled_d, 4),
                "impact_logit_home": round(scaled_d if f.side == "home" else -scaled_d, 4),
                "source_ids": [s.id for s in valid_sources],
                "published_at_utc": pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    # Gate 3b: Subadditive combination per team + two-tier shrinkage (separate Hard vs Soft lambdas)
    def _combine_subadditive(vals: List[float]) -> float:
        if not vals:
            return 0.0
        ordered = sorted(vals, key=lambda x: abs(x), reverse=True)
        return sum(v * (0.80**i) for i, v in enumerate(ordered))

    eff_lam_global = max(0.0, min(1.0, float(ai_lambda)))
    lam_hard_mult = (
        max(0.0, min(1.0, float(ai_lambda_hard)))
        if ai_lambda_hard is not None
        else eff_lam_global
    )
    lam_soft_mult = (
        max(0.0, min(1.0, float(ai_lambda_soft)))
        if ai_lambda_soft is not None
        else eff_lam_global
    )

    team_hard_raw: Dict[str, float] = {}
    team_soft_raw: Dict[str, float] = {}
    team_deltas_shadow: Dict[str, float] = {}
    team_deltas_eff: Dict[str, float] = {}

    for side in ("home", "away"):
        d_hard = LAMBDA_HARD * _combine_subadditive(side_hard[side])
        d_soft = max(-MAX_ABS_SOFT_TEAM, min(MAX_ABS_SOFT_TEAM, LAMBDA_SOFT * _combine_subadditive(side_soft[side])))
        team_hard_raw[side] = d_hard
        team_soft_raw[side] = d_soft
        team_deltas_shadow[side] = max(-MAX_ABS_AI_TEAM, min(MAX_ABS_AI_TEAM, d_hard + d_soft))
        team_deltas_eff[side] = max(
            -MAX_ABS_AI_TEAM,
            min(MAX_ABS_AI_TEAM, d_hard * lam_hard_mult + d_soft * lam_soft_mult),
        )

    raw_net_delta = team_deltas_shadow["home"] - team_deltas_shadow["away"]
    eff_pre_cap_delta = team_deltas_eff["home"] - team_deltas_eff["away"]
    hard_net_delta = team_hard_raw["home"] - team_hard_raw["away"]
    soft_net_delta = team_soft_raw["home"] - team_soft_raw["away"]

    # Gate 3c: Pre-match Lock & Global Shrinkage & Hard Caps
    hard_cap = HARD_MAX_ABS_DELTA_LEADER_TIER1 if has_leader_2x_tier1 else HARD_MAX_ABS_DELTA_STANDARD
    clipped_shadow_delta = max(-hard_cap, min(hard_cap, raw_net_delta))
    clipped_eff_delta = max(-hard_cap, min(hard_cap, eff_pre_cap_delta))

    # Tail Guard: protect heavy favorites from overconfident Log-Loss blowups
    def _apply_tail_guard(delta: float, p_h: float) -> float:
        if p_h >= 0.88 and delta > 0.0:
            return 0.0
        if p_h <= 0.12 and delta < 0.0:
            return 0.0
        if 0.80 <= p_h < 0.88 and delta > 0.0:
            return delta * ((0.88 - p_h) / 0.08)
        if 0.12 < p_h <= 0.20 and delta < 0.0:
            return delta * ((p_h - 0.12) / 0.08)
        return delta

    tail_guarded_shadow = _apply_tail_guard(clipped_shadow_delta, base_p_home)
    tail_guarded_eff = _apply_tail_guard(clipped_eff_delta, base_p_home)
    shadow_delta_logit = round(tail_guarded_shadow, 4)

    if not eligible_for_ab:
        effective_delta = 0.0
        context_delta_logit = 0.0
    else:
        effective_delta = round(tail_guarded_eff, 4)
        # Properly shrunk + subadditive non-absence context delta (venue HCA + soft factors)
        ctx_home_only = (
            LAMBDA_HARD * delta_hca_home * lam_hard_mult
            + team_soft_raw["home"] * lam_soft_mult
        )
        ctx_away_only = team_soft_raw["away"] * lam_soft_mult
        ctx_net = max(-0.30, min(0.30, ctx_home_only - ctx_away_only))
        context_delta_logit = round(_apply_tail_guard(ctx_net, base_p_home), 4)

    rd_delta = 0.0
    eff_rd_lam = max(lam_hard_mult, lam_soft_mult)
    if rd_contribs and eligible_for_ab and eff_rd_lam > 0.0:
        quad = math.sqrt(sum(u * u for u in rd_contribs))
        rd_delta = round(min(MAX_DELTA_RD, quad * 0.35 * eff_rd_lam), 2)

    return {
        "kickoff_utc": kickoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pre_match_locked_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ") if eligible_for_ab else None,
        "eligible_for_ab": eligible_for_ab,
        "raw_delta_logit": round(raw_net_delta, 4),
        "hard_delta_logit": round(hard_net_delta * lam_hard_mult, 4) if eligible_for_ab else 0.0,
        "soft_delta_logit": round(soft_net_delta * lam_soft_mult, 4) if eligible_for_ab else 0.0,
        "context_delta_logit": context_delta_logit,
        "shadow_delta_logit": shadow_delta_logit,
        "effective_delta_logit": effective_delta,
        "delta_hca_logit": round(delta_hca_home * lam_hard_mult, 4) if eligible_for_ab else 0.0,
        "delta_rd": rd_delta,
        "home_absent_tags": home_absent_tags,
        "away_absent_tags": away_absent_tags,
        "factors_accepted": accepted,
        "factors_rejected": rejected,
        "used_source_ids": used_source_ids,
        "warnings": warnings,
    }


def verify_1c_coherence(snap: Dict[str, Any], tol: float = 1e-4) -> Tuple[bool, Optional[str]]:
    """Verify strict 1C probabilistic coherence invariants on a computed match snapshot."""
    try:
        ph = float(snap["p_home"])
        pa = float(snap["p_away"])
        if not (0.0 < ph < 1.0 and 0.0 < pa < 1.0):
            return False, "p_home/p_away out of (0,1)"
        if abs(ph + pa - 1.0) > tol:
            return False, f"p_home + p_away != 1 ({ph + pa})"

        ex = [float(snap[c]) for c in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")]
        if any(not math.isfinite(x) or x < 0.0 for x in ex):
            return False, "invalid exact score prob"
        if abs(sum(ex) - 1.0) > tol:
            return False, f"sum(exact) != 1 ({sum(ex)})"
        if abs((ex[0] + ex[1] + ex[2]) - ph) > tol:
            return False, f"p_home != p_3_0+p_3_1+p_3_2 ({ex[0]+ex[1]+ex[2]} vs {ph})"

        hm15 = float(snap["p_home_m15"])
        am15 = float(snap["p_away_m15"])
        if abs((ex[0] + ex[1]) - hm15) > tol:
            return False, f"p_home_m15 mismatch ({ex[0]+ex[1]} vs {hm15})"
        if abs((ex[4] + ex[5]) - am15) > tol:
            return False, f"p_away_m15 mismatch ({ex[4]+ex[5]} vs {am15})"

        o175 = float(snap["p_over_175_5"])
        o180 = float(snap["p_over_180_5"])
        o185 = float(snap["p_over_185_5"])
        if not (o175 >= o180 >= o185):
            return False, f"non-monotonic O/U ({o175}, {o180}, {o185})"
        return True, None
    except Exception as exc:
        return False, f"coherence check exception: {exc}"


_PCT_RE = re.compile(r"\b(\d{1,3}(?:[.,]\d+)?)\s*%")
_SCORE_RE = re.compile(r"\b([0-3]:[0-3])\b")


def sanitize_narrative_against_1c(
    text: str,
    raw_1c: Dict[str, Any],
    ai_1c: Dict[str, Any],
    fallback_text: str,
    extra_allowed_pcts: Optional[Sequence[float]] = None,
) -> Tuple[str, bool]:
    """
    Narrative Number Guard: reject/replace LLM prose if it states percentages contradicting
    the 1C / Stage-12 consensus / box-stats numbers by > 1.2 pp, preventing hallucinated probabilities.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return fallback_text, False

    allowed_pcts: List[float] = []
    for snap in (raw_1c, ai_1c):
        if not snap:
            continue
        for k in (
            "p_home",
            "p_away",
            "p_home_m15",
            "p_away_m15",
            "p_3sets",
            "p_4sets",
            "p_5sets",
            "top_exact_prob",
        ):
            v = snap.get(k)
            if v is not None:
                allowed_pcts.append(float(v) * 100.0)
        for ex in snap.get("exact_scores") or []:
            if ex.get("prob") is not None:
                allowed_pcts.append(float(ex["prob"]) * 100.0)

    # Also allow delta percentage points (e.g. "6.3%" shift)
    if raw_1c.get("p_home") is not None and ai_1c.get("p_home") is not None:
        allowed_pcts.append(abs(float(ai_1c["p_home"]) - float(raw_1c["p_home"])) * 100.0)

    # Stage-12 allowlist: Stage-11/12 consensus sub-engine %, risk score %, and live box_stats %
    for x in (extra_allowed_pcts or ()):
        try:
            fx = float(x)
            if math.isfinite(fx):
                allowed_pcts.append(fx)
        except Exception:
            continue

    for m in _PCT_RE.finditer(cleaned):
        val = float(m.group(1).replace(",", "."))
        # Ignore common non-probability percentages like "100%" ("na 100%"), "12%" (tax)
        if val in (100.0, 12.0, 50.0):
            continue
        if allowed_pcts and not any(abs(val - ref) <= 1.2 for ref in allowed_pcts):
            return fallback_text, True

    return cleaned, False
