"""
Model 3: BioLogisticHysteresis — Home Fortress Resonance + Bio-Logistic Fatigue Reservoir
         + Set-to-Set Momentum Hysteresis + Tie-Break Clutch Oscillator.

Invented from first principles of sports physiology, arena acoustics, and set-level
hysteresis dynamics (ZERO Elo/Glicko/Bradley-Terry/ML):

  1. Club-Specific Home Fortress Resonance (F_c):
     - Replaces static league HCA with an adaptive per-club arena resonance initialized
       from arena capacity (`arena_travel_matrix.json`), updated causally from home vs
       away performance residuals, and modulated pre-match by:
         * Neutral venue / cup -> 0.0
         * COVID empty arena   -> 0.25 (retains travel/familiarity, removes crowd boost)
         * Causal rolling crowd-fill ratio (learned strictly from PRIOR home matches)
  2. Bio-Logistic Fatigue Reservoir (E_c(t) >= 0):
     - Continuous physiological exhaustion reservoir with asymmetric exponential recovery:
         E_c(t^-) = E_c(t_prev) * exp(-dt / tau_rec)
       where tau_rec = 4.2 days after a 5-set marathon vs 3.1 days after 3-4 sets.
     - Integrates strictly causal prior events: PlusLiga matches, CEV European Cups
       (`data_live/external_cups_pl_m_2026_27.jsonl`), and Domestic Cups
       (`research/stage9_novel_models/data/domestic_cups_pl_m_2026_27.jsonl`), plus
       real geographic road/flight travel hours via `PlusLigaTravelLogistics` (handling
       all historical venue relocations!).
     - Super-linear match lactic load: 3-set = 0.65, 4-set = 1.00, 5-set = 1.65.
  3. Set-to-Set Hysteresis & Tie-Break Clutch Oscillator:
     - Uses the exact path-dependent Set-State Markov Tree with momentum carryover
       `hysteresis_logit` between consecutive sets.
     - Club-specific Clutch Resilience Index (chi_c) learned causally from prior 5-set
       tie-breaks and deuce sets (e.g. 26:24, 28:26), amplified by fatigue differential
       in Set 5.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    NovelVolleyballModel,
    extract_point_share,
    extract_set_scores_list,
    is_neutral_match,
    logit,
    parse_match_date,
    safe_bool,
    safe_float,
    sigmoid,
    solve_bo5_markov_chain,
)

STAGE9_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CEV_CUPS_PATH = PROJECT_ROOT / "data_live" / "external_cups_pl_m_2026_27.jsonl"
DEFAULT_IT_CEV_CUPS_PATH = PROJECT_ROOT / "data_live" / "external_cups_it_m_2026_27.jsonl"
DEFAULT_DOMESTIC_CUPS_PATH = STAGE9_DATA_DIR / "domestic_cups_pl_m_2026_27.jsonl"
DEFAULT_IT_DOMESTIC_CUPS_PATH = STAGE9_DATA_DIR / "domestic_cups_it_m_2026_27.jsonl"
DEFAULT_DETAILS_26_PATH = STAGE9_DATA_DIR / "plusliga_2026_27_match_details.jsonl"

_IT_FALSE_POSITIVE_CEV_TOKENS = (
    "takovo-gornji-milanovac",
    "swd-powervolleys-dueren",
    "milanovac",
    "powervolleys",
)
_IT_DOMESTIC_CEV_ALIASES: Dict[str, str] = {
    "trentino itas": "it_m_itas_trentino",
    "itas trentino": "it_m_itas_trentino",
    "lube j.p. myne civitanov": "it_m_cucine_lube_civitanova",
    "cucine lube civitanova": "it_m_cucine_lube_civitanova",
    "sir susa vim perugia": "it_m_sir_safety_perugia",
    "gas sales bluenergy piacenza": "it_m_gas_sales_bluenergy_piacenza",
    "allianz milano": "it_m_powervolley_milano",
    "rana verona": "it_m_verona_volley",
}

try:
    from app.stage9_logistics import PlusLigaTravelLogistics
except Exception:  # pragma: no cover
    PlusLigaTravelLogistics = None  # type: ignore


@dataclass
class _CupEvent:
    event_date: date
    club_id: str
    total_sets: int
    travel_hours: float
    tz_shift_h: float
    is_international: bool


@dataclass
class _ClubBioState:
    # Structural thermodynamic potential core
    core: float = 0.0
    # Club-specific Home Fortress Resonance residual (in sideout logit units)
    fortress_resid: float = 0.0
    # Causal rolling crowd-fill ratio (attendance / capacity) from PRIOR home matches
    crowd_fill_ewma: float = 0.65
    # Bio-Logistic Fatigue Reservoir state
    fatigue: float = 0.0
    last_event_date: Optional[date] = None
    last_was_5set: bool = False
    # Tie-break & deuce Clutch Oscillator
    clutch: float = 0.0
    matches_season: int = 0
    matches_total: int = 0


class BioLogisticHysteresis(NovelVolleyballModel):
    name = "biologistic_hysteresis"

    def __init__(
        self,
        base_sideout_prob: float = 0.655,
        base_home_logit: float = 0.022,
        covid_venue_mult: float = 0.25,
        core_scale_logit: float = 0.165,
        core_lr: float = 0.125,
        fortress_lr: float = 0.012,
        clutch_lr: float = 0.14,
        fatigue_sideout_coeff: float = 0.016,
        fatigue_tiebreak_coeff: float = 0.14,
        road_hour_load: float = 0.065,
        flight_hour_load: float = 0.095,
        tz_shift_load: float = 0.15,
        tau_rec_normal_days: float = 3.1,
        tau_rec_5set_days: float = 4.2,
        hysteresis_logit: float = 0.075,
        season_core_carryover: float = 0.68,
        season_fortress_carryover: float = 0.80,
        base_dispersion: float = 0.24,
        load_external_cups: bool = True,
        league_id: str = "PL_M",
        promoted_core_prior: float = -0.30,
        adaptive_league_hca: bool = True,
    ) -> None:
        super().__init__()
        self.league_id = str(league_id)
        self.promoted_core_prior = float(promoted_core_prior)
        self.adaptive_league_hca = bool(adaptive_league_hca)
        self._seasons_seen: int = 0
        self._league_hca_shift: float = 0.0
        self.theta_0 = logit(base_sideout_prob)
        self.base_home_logit = float(base_home_logit)
        self.covid_venue_mult = float(covid_venue_mult)
        self.core_scale_logit = float(core_scale_logit)
        self.core_lr = float(core_lr)
        self.fortress_lr = float(fortress_lr)
        self.clutch_lr = float(clutch_lr)
        self.fatigue_sideout_coeff = float(fatigue_sideout_coeff)
        self.fatigue_tiebreak_coeff = float(fatigue_tiebreak_coeff)
        self.road_hour_load = float(road_hour_load)
        self.flight_hour_load = float(flight_hour_load)
        self.tz_shift_load = float(tz_shift_load)
        self.tau_rec_normal_days = float(tau_rec_normal_days)
        self.tau_rec_5set_days = float(tau_rec_5set_days)
        self.hysteresis_logit = float(hysteresis_logit)
        self.season_core_carryover = float(season_core_carryover)
        self.season_fortress_carryover = float(season_fortress_carryover)
        self.base_dispersion = float(base_dispersion)

        self.logistics = (
            PlusLigaTravelLogistics(league_id=self.league_id)
            if PlusLigaTravelLogistics is not None
            else None
        )
        self.clubs: Dict[str, _ClubBioState] = {}
        self._cup_events_by_club: Dict[str, List[_CupEvent]] = {}
        self._attendance_26_by_match: Dict[str, int] = {}

        if load_external_cups and self.league_id == "PL_M":
            self._load_cup_schedules()
            self._load_attendance_26()
        elif load_external_cups and self.league_id == "IT_M":
            self._load_it_cup_schedules()

    def _load_cup_schedules(self) -> None:
        # 1. CEV European Cups (strictly played events; filtered causally by date < match_date!)
        if DEFAULT_CEV_CUPS_PATH.exists():
            for ln in DEFAULT_CEV_CUPS_PATH.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if rec.get("status") != "played":
                    continue
                cid = str(rec.get("club_id") or "")
                dt = parse_match_date(rec.get("date"))
                if not cid or dt is None:
                    continue
                tsets = int(safe_float(rec.get("total_sets"), 4.0) or 4)
                is_away = safe_bool(rec.get("is_away"), False)
                trav_h = 0.0
                tz_h = 0.0
                if is_away and self.logistics is not None:
                    tr = self.logistics.cev_away_travel(cid, str(rec.get("opponent") or ""))
                    ow_h = safe_float(tr.get("one_way_hours"), 4.5) or 4.5
                    trav_h = 2.0 * ow_h  # round-trip exhaustion
                    tz_h = abs(safe_float(tr.get("tz_shift_h"), 0.0) or 0.0)
                elif is_away:
                    trav_h = 9.0
                self._cup_events_by_club.setdefault(cid, []).append(
                    _CupEvent(
                        event_date=dt,
                        club_id=cid,
                        total_sets=tsets,
                        travel_hours=trav_h,
                        tz_shift_h=tz_h,
                        is_international=True,
                    )
                )

        # 2. Domestic Cups (Puchar Polski + Superpuchar Polski)
        if DEFAULT_DOMESTIC_CUPS_PATH.exists():
            for ln in DEFAULT_DOMESTIC_CUPS_PATH.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if rec.get("status") != "played":
                    continue
                dt = parse_match_date(rec.get("date"))
                if dt is None:
                    continue
                hs = safe_float(rec.get("home_sets"))
                as_ = safe_float(rec.get("away_sets"))
                tsets = int((hs or 2) + (as_ or 2))
                for k_cid in ("home_club_id", "away_club_id"):
                    cid = rec.get(k_cid)
                    if not cid:
                        continue
                    self._cup_events_by_club.setdefault(str(cid), []).append(
                        _CupEvent(
                            event_date=dt,
                            club_id=str(cid),
                            total_sets=tsets,
                            travel_hours=4.5,  # neutral-site cup travel
                            tz_shift_h=0.0,
                            is_international=False,
                        )
                    )

        for evs in self._cup_events_by_club.values():
            evs.sort(key=lambda e: e.event_date)

    def _load_it_cup_schedules(self) -> None:
        """Load clean IT_M CEV cups + Coppa Italia / Supercoppa Italiana domestic cups."""
        if DEFAULT_IT_CEV_CUPS_PATH.exists():
            for ln in DEFAULT_IT_CEV_CUPS_PATH.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") != "played":
                    continue
                url_low = str(rec.get("source_url") or "").lower()
                if any(tok in url_low for tok in _IT_FALSE_POSITIVE_CEV_TOKENS):
                    continue
                cid = str(rec.get("club_id") or "")
                dt = parse_match_date(rec.get("date"))
                if not cid or dt is None:
                    continue
                tsets = int(safe_float(rec.get("total_sets"), 4.0) or 4)
                is_away = safe_bool(rec.get("is_away"), False)
                is_intl = safe_bool(rec.get("is_international"), True)
                opp_str = str(rec.get("opponent") or "")
                opp_low = opp_str.strip().lower()
                trav_h = 0.0
                tz_h = 0.0
                if is_away and self.logistics is not None:
                    if (not is_intl) and (opp_low in _IT_DOMESTIC_CEV_ALIASES):
                        tr = self.logistics.domestic_travel(cid, _IT_DOMESTIC_CEV_ALIASES[opp_low], season="2026-27")
                        ow_h = safe_float(tr.get("est_travel_hours"), 3.5) or 3.5
                        trav_h = 2.0 * ow_h
                        tz_h = 0.0
                    else:
                        tr = self.logistics.cev_away_travel(cid, opp_str)
                        ow_h = safe_float(tr.get("one_way_hours"), 4.5) or 4.5
                        trav_h = 2.0 * ow_h
                        tz_h = abs(safe_float(tr.get("tz_shift_h"), 0.0) or 0.0)
                elif is_away:
                    trav_h = 9.0 if is_intl else 6.0

                self._cup_events_by_club.setdefault(cid, []).append(
                    _CupEvent(
                        event_date=dt,
                        club_id=cid,
                        total_sets=tsets,
                        travel_hours=trav_h,
                        tz_shift_h=tz_h,
                        is_international=is_intl,
                    )
                )

        # Domestic Italian cups (Coppa Italia & Supercoppa Italiana)
        if DEFAULT_IT_DOMESTIC_CUPS_PATH.exists():
            for ln in DEFAULT_IT_DOMESTIC_CUPS_PATH.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") != "played":
                    continue
                dt = parse_match_date(rec.get("date"))
                if dt is None:
                    continue
                hs = safe_float(rec.get("home_sets"))
                as_ = safe_float(rec.get("away_sets"))
                tsets = int(safe_float(rec.get("total_sets"), (hs or 2) + (as_ or 2)) or 4)
                cids = [rec.get("club_id")] if rec.get("club_id") else [rec.get("home_club_id"), rec.get("away_club_id")]
                for cid in cids:
                    if not cid:
                        continue
                    self._cup_events_by_club.setdefault(str(cid), []).append(
                        _CupEvent(
                            event_date=dt,
                            club_id=str(cid),
                            total_sets=tsets,
                            travel_hours=4.0,
                            tz_shift_h=0.0,
                            is_international=False,
                        )
                    )
        for evs in self._cup_events_by_club.values():
            evs.sort(key=lambda e: e.event_date)

    def _load_attendance_26(self) -> None:
        # Strictly ONLY read inside update(match) after the match is played!
        if not DEFAULT_DETAILS_26_PATH.exists():
            return
        for ln in DEFAULT_DETAILS_26_PATH.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            mid = rec.get("match_id")
            att = safe_float(rec.get("attendance"))
            if mid and att is not None and att > 0:
                self._attendance_26_by_match[str(mid)] = int(round(att))

    def _get_club(self, club_id: str) -> _ClubBioState:
        cid = str(club_id)
        if cid not in self.clubs:
            init_core = self.promoted_core_prior if (self.promoted_core_prior != 0.0 and self._seasons_seen >= 1) else 0.0
            self.clubs[cid] = _ClubBioState(core=init_core)
        return self.clubs[cid]

    def on_new_season(self, new_season: str, season_meta: Optional[Dict[str, Any]] = None) -> None:
        self._seasons_seen += 1
        for st in self.clubs.values():
            st.core *= self.season_core_carryover
            st.fortress_resid *= self.season_fortress_carryover
            st.clutch *= 0.75
            st.fatigue = 0.0
            st.last_event_date = None
            st.last_was_5set = False
            st.matches_season = 0

    @staticmethod
    def _set_lactic_load(total_sets: int) -> float:
        if total_sets <= 3:
            return 0.65
        if total_sets == 4:
            return 1.00
        return 1.65  # Super-linear 5-set marathon exhaustion

    def _project_fatigue_to_date(
        self,
        club_id: str,
        target_date: Optional[date],
    ) -> Tuple[float, Optional[date], bool, int]:
        """
        Read-only projection of club's physiological fatigue reservoir E_c(target_date^-)
        incorporating strictly prior cup events (last_event_date < cup_date < target_date).
        Returns (fatigue_at_kickoff, effective_last_date, effective_last_5set, recent_cups_5d).
        """
        st = self._get_club(club_id)
        if target_date is None:
            return st.fatigue, st.last_event_date, st.last_was_5set, 0

        e = st.fatigue
        cur_dt = st.last_event_date
        was_5s = st.last_was_5set
        recent_cups = 0

        for ev in self._cup_events_by_club.get(club_id, []):
            if ev.event_date >= target_date:
                break
            if (target_date - ev.event_date).days > 45:
                continue
            if cur_dt is not None and ev.event_date <= cur_dt:
                continue
            # Decay to cup date
            if cur_dt is not None:
                dt_days = max(0, (ev.event_date - cur_dt).days)
                tau = self.tau_rec_5set_days if was_5s else self.tau_rec_normal_days
                e *= math.exp(-dt_days / tau)
            # Inject cup match + travel load
            cup_load = self._set_lactic_load(ev.total_sets)
            if ev.is_international:
                cup_load += self.flight_hour_load * ev.travel_hours + self.tz_shift_load * ev.tz_shift_h
            else:
                cup_load += self.road_hour_load * ev.travel_hours
            e = min(e + cup_load, 4.5)
            cur_dt = ev.event_date
            was_5s = ev.total_sets >= 5
            if (target_date - ev.event_date).days <= 5:
                recent_cups += 1

        # Decay from last event to target_date
        if cur_dt is not None:
            dt_days = max(0, (target_date - cur_dt).days)
            tau = self.tau_rec_5set_days if was_5s else self.tau_rec_normal_days
            e *= math.exp(-dt_days / tau)

        return e, cur_dt, was_5s, recent_cups

    def _home_fortress_logit(self, home_club_id: str, match: Dict[str, Any]) -> float:
        if is_neutral_match(match):
            return 0.0
        st = self._get_club(home_club_id)
        venue_name = match.get("venue_name")
        cap = (
            self.logistics.get_club_capacity(home_club_id, venue_name=venue_name)
            if self.logistics is not None
            else 3000
        )
        cap_f = float(cap or 3000)
        # Capacity acoustic resonance (gentle log scale centered at 3000 seats)
        cap_bonus = 0.004 * math.log(max(cap_f, 800.0) / 3000.0)
        # Mild altitude adaptation bonus (e.g. Cuneo 534m / Perugia 400m vs coastal clubs 8m)
        alt_bonus = 0.0
        if self.logistics is not None and match.get("away_club_id"):
            alt_diff = self.logistics.get_club_altitude(home_club_id) - self.logistics.get_club_altitude(
                str(match["away_club_id"])
            )
            if alt_diff > 150.0:
                alt_bonus = min(0.004, 0.0025 * ((alt_diff - 150.0) / 400.0))
        # Causal rolling crowd-fill acoustic modulation
        crowd_mod = 0.006 * (st.crowd_fill_ewma - 0.65)
        raw_fortress = self.base_home_logit + cap_bonus + alt_bonus + crowd_mod + st.fortress_resid
        raw_fortress = max(min(raw_fortress, 0.055), -0.015)

        if safe_bool(match.get("is_covid_empty_arena"), False):
            base_out = raw_fortress * self.covid_venue_mult
            if self.adaptive_league_hca:
                return max(min(base_out + self.covid_venue_mult * self._league_hca_shift, 0.075), -0.015)
            return base_out
        if self.adaptive_league_hca:
            return max(min(raw_fortress + self._league_hca_shift, 0.075), -0.015)
        return raw_fortress

    def _away_travel_load(self, away_id: str, home_id: str, season: Optional[str], neutral: bool) -> float:
        if neutral or self.logistics is None:
            return 0.0
        tr = self.logistics.domestic_travel(away_id, home_id, season=season)
        hrs = safe_float(tr.get("est_travel_hours"), 3.0) or 3.0
        return self.road_hour_load * min(hrs, 12.0)

    def predict(self, match: Dict[str, Any]) -> Dict[str, Any]:
        season = str(match.get("season", ""))
        self.maybe_transition_season(season)
        hid = str(match["home_club_id"])
        aid = str(match["away_club_id"])
        m_date = parse_match_date(match.get("date"))
        neutral = is_neutral_match(match)

        h = self._get_club(hid)
        a = self._get_club(aid)

        # 1. Bio-Logistic Fatigue Reservoir at kickoff (strictly causal, read-only)
        e_h, _, _, h_cups = self._project_fatigue_to_date(hid, m_date)
        e_a, _, _, a_cups = self._project_fatigue_to_date(aid, m_date)
        away_travel = self._away_travel_load(aid, hid, season=season, neutral=neutral)
        e_a_eff = e_a + away_travel

        # Fatigue differential (>0 means Away is more fatigued -> favors Home)
        fat_diff = e_a_eff - e_h

        # 2. Club-specific Home Fortress Resonance
        fortress_logit = self._home_fortress_logit(hid, match)

        # 3. Sideout probabilities from structural core + fatigue + fortress
        core_diff = self.core_scale_logit * (h.core - a.core)
        fat_shift = self.fatigue_sideout_coeff * fat_diff

        p_so_h = min(max(sigmoid(self.theta_0 + fortress_logit + core_diff + fat_shift), 0.42), 0.85)
        p_so_a = min(max(sigmoid(self.theta_0 - fortress_logit - core_diff - fat_shift), 0.42), 0.85)

        # 4. Tie-Break Clutch Oscillator + Set-5 Fatigue Amplification
        tb_clutch_logit = 0.22 * (h.clutch - a.clutch) + self.fatigue_tiebreak_coeff * fat_diff
        tb_clutch_logit = max(min(tb_clutch_logit, 0.75), -0.75)

        min_sg = min(h.matches_season, a.matches_season)
        disp = self.base_dispersion + 0.055 * math.exp(-min_sg / 4.0)

        res = solve_bo5_markov_chain(
            p_so_h,
            p_so_a,
            match_dispersion=disp,
            hysteresis_logit=self.hysteresis_logit,
            tiebreak_clutch_logit=tb_clutch_logit,
        )
        return {
            "p_home": res["p_home"],
            "set_probs": res["set_probs"],
            "diagnostics": {
                "fatigue_home": round(e_h, 3),
                "fatigue_away_with_travel": round(e_a_eff, 3),
                "away_travel_load": round(away_travel, 3),
                "fortress_logit": round(fortress_logit, 4),
                "clutch_diff": round(h.clutch - a.clutch, 3),
                "home_recent_cups_5d": h_cups,
                "away_recent_cups_5d": a_cups,
            },
        }

    def update(self, match: Dict[str, Any]) -> None:
        season = str(match.get("season", ""))
        self.maybe_transition_season(season)
        hid = str(match["home_club_id"])
        aid = str(match["away_club_id"])
        m_date = parse_match_date(match.get("date"))
        neutral = is_neutral_match(match)

        hs = safe_float(match.get("home_sets"))
        as_ = safe_float(match.get("away_sets"))
        if hs is None or as_ is None:
            return
        hs_i, as_i = int(round(hs)), int(round(as_))
        tot_sets = max(hs_i + as_i, 3)

        h = self._get_club(hid)
        a = self._get_club(aid)

        # Compute pre-update state at kickoff
        e_h, _, _, _ = self._project_fatigue_to_date(hid, m_date)
        e_a, _, _, _ = self._project_fatigue_to_date(aid, m_date)
        away_travel = self._away_travel_load(aid, hid, season=season, neutral=neutral)
        fat_diff = (e_a + away_travel) - e_h
        fortress_logit = self._home_fortress_logit(hid, match)

        core_diff = self.core_scale_logit * (h.core - a.core)
        fat_shift = self.fatigue_sideout_coeff * fat_diff
        p_so_h = min(max(sigmoid(self.theta_0 + fortress_logit + core_diff + fat_shift), 0.42), 0.85)
        p_so_a = min(max(sigmoid(self.theta_0 - fortress_logit - core_diff - fat_shift), 0.42), 0.85)
        exp_pt_share = p_so_h / (p_so_h + p_so_a)

        obs_pt_share = extract_point_share(match)
        obs_set_share = hs_i / float(tot_sets)
        set_equiv_pt = 0.5 + 0.16 * (obs_set_share - 0.5)
        obs_bal = (0.65 * obs_pt_share + 0.35 * set_equiv_pt) if obs_pt_share is not None else set_equiv_pt
        bal_err = max(min(obs_bal - exp_pt_share, 0.18), -0.18)

        # 1. Update thermodynamic core potential (tanh-bounded energy transfer)
        h_boost = 1.0 + 0.75 * math.exp(-h.matches_season / 4.0)
        a_boost = 1.0 + 0.75 * math.exp(-a.matches_season / 4.0)
        energy_transfer = 6.2 * bal_err
        h.core = max(min(h.core + self.core_lr * h_boost * energy_transfer, 2.5), -2.5)
        a.core = max(min(a.core - self.core_lr * a_boost * energy_transfer, 2.5), -2.5)

        # 2. Update club-specific Home Fortress Resonance (only on non-neutral, non-covid home games)
        if not neutral and not safe_bool(match.get("is_covid_empty_arena"), False):
            h.fortress_resid = max(
                min(h.fortress_resid + self.fortress_lr * energy_transfer, 0.025),
                -0.025,
            )
            if self.adaptive_league_hca:
                self._league_hca_shift = max(min(self._league_hca_shift + 0.005 * bal_err, 0.030), -0.015)

        # 3. Update causal rolling crowd-fill ratio strictly AFTER match from realized attendance
        if not neutral and not safe_bool(match.get("is_covid_empty_arena"), False):
            att = safe_float(match.get("attendance"))
            if att is None or att <= 0:
                att = safe_float(self._attendance_26_by_match.get(str(match.get("match_id", ""))))
            if att is not None and att > 50 and self.logistics is not None:
                cap = self.logistics.get_club_capacity(hid)
                if cap and cap > 0:
                    fill = min(max(att / float(cap), 0.10), 1.15)
                    h.crowd_fill_ewma = 0.85 * h.crowd_fill_ewma + 0.15 * fill

        # 4. Update Tie-Break & Deuce Clutch Oscillator
        if tot_sets == 5:
            tb_win_h = 1.0 if hs_i > as_i else -1.0
            h.clutch = max(min(h.clutch + self.clutch_lr * (tb_win_h - 0.35 * h.clutch), 1.5), -1.5)
            a.clutch = max(min(a.clutch + self.clutch_lr * (-tb_win_h - 0.35 * a.clutch), 1.5), -1.5)
        else:
            # Check deuce sets (>= 26 pts) for extra clutch signal when set_scores exist
            for hp, ap in extract_set_scores_list(match):
                if max(hp, ap) >= 26 and abs(hp - ap) == 2:
                    deuce_h = 1.0 if hp > ap else -1.0
                    h.clutch = max(min(h.clutch + 0.45 * self.clutch_lr * (deuce_h - 0.35 * h.clutch), 1.5), -1.5)
                    a.clutch = max(min(a.clutch + 0.45 * self.clutch_lr * (-deuce_h - 0.35 * a.clutch), 1.5), -1.5)

        # 5. Commit post-match lactic + travel load into Bio-Logistic Fatigue Reservoir
        match_load = self._set_lactic_load(tot_sets)
        h.fatigue = min(e_h + match_load, 4.5)
        a.fatigue = min(e_a + away_travel + match_load, 4.5)
        if m_date is not None:
            h.last_event_date = m_date
            a.last_event_date = m_date
        h.last_was_5set = tot_sets >= 5
        a.last_was_5set = tot_sets >= 5

        h.matches_season += 1
        h.matches_total += 1
        a.matches_season += 1
        a.matches_total += 1
