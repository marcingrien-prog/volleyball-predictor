"""
Stage 11/12 Original Volleyball Model: GlobalRidgeGraph v2 (0.00 PLN, Zero sklearn).

Upgraded (`GR_v2_slow_ps_prom1`, strictly causal `< 2026-27` fit, zero leakage):
  1. Fixes `np.ndarray` parquet `set_scores` bug via `extract_set_scores_list(match)` (0% -> 100% real winsorization).
  2. Huber IRLS (`delta=5.0`, 3 iters) eliminates garbage-time/blowout leverage distortion.
  3. Adds continuous rally `home_point_share` log-odds graph (`theta_ps`) alongside `theta_win`, `theta_set`, `theta_fast`, `theta_slow`.
  4. Rebalanced multi-timescale half-lives (`hl=200/65/320`, `sd=0.62/0.42/0.72`, `lam=2.5/3.5/2.0`) + gentle promoted-club prior (`-1.0`, linear washout over 15 Tier-1 games).
  5. Exact neutral-court Home<->Away symmetric logistic head (`fit_intercept=False`, zero-mean) using jointly solved league HCA (`hca_win_term` + `venue_mult`).

Walk-forward verified (`GR_v2_slow_ps_prom1`, strictly causal `< 2026-27`):
  - ALL OOS (N=3,599): 73.66% Acc (+0.50pp / +18m vs v1), LL 0.5356 (-0.0028 vs v1)
  - ALL Live (N=150):  78.67% Acc (118/150, +4.67pp vs 1C; PL_M 73.81% LL 0.5189, IT_M 84.85% 56/66!)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.stage9_models.base import (
    EXACT_SCORE_KEYS,
    NovelVolleyballModel,
    extract_point_share,
    extract_set_scores_list,
    is_neutral_match,
    logit,
    parse_match_date,
    safe_bool,
    safe_float,
    sigmoid,
)

# Frozen strictly causal (< 2026-27) pooled Tier-1 symmetric logistic head (fit_intercept=False, zero-mean!)
# Features: (f_win, f_set, f_ps, f_fs, hca_win_term, venue_mult)
_V2_SD: Tuple[float, float, float, float, float, float] = (
    1.9426,
    1.9109,
    0.9934,
    0.8048,
    0.4513,
    0.9435,
)
_V2_W: Tuple[float, float, float, float, float, float] = (
    0.5021,
    0.3193,
    0.5680,
    -0.0459,
    0.0526,
    0.2246,
)

_LN2 = math.log(2.0)


def _season_start_year(season: Any, fallback_year: int) -> int:
    s = str(season or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    return fallback_year


def _extract_winsor_and_set_targets(
    match: Dict[str, Any],
    winsor_cap: float = 7.0,
) -> Optional[Tuple[float, float, float]]:
    """
    Strictly post-match target extraction (ONLY called inside update()!).
    Returns `(y_winsor, y_set, y_ps)`:
      - `y_winsor`: mean per-set point diff clipped to [-winsor_cap, +winsor_cap]
                    (properly handles parquet np.ndarray, lists, dicts, and '25:21' strings!)
      - `y_set`:    ((home_sets - away_sets) / total_sets) * 5.0
      - `y_ps`:     continuous rally point-share log-odds scaled to ~pts/set units
    """
    hs = safe_float(match.get("home_sets"))
    as_ = safe_float(match.get("away_sets"))
    if hs is None or as_ is None:
        return None
    ts = hs + as_
    if ts < 3.0 or ts > 5.0:
        return None
    y_set = ((hs - as_) / ts) * 5.0

    # 1. Per-set winsorized margin via ndarray-safe extract_set_scores_list
    diffs: List[float] = [
        max(-winsor_cap, min(winsor_cap, float(hp - ap)))
        for hp, ap in extract_set_scores_list(match)
    ]
    if len(diffs) >= 3:
        y_winsor = float(sum(diffs) / len(diffs))
    else:
        hp_tot = safe_float(match.get("home_points_est"))
        ap_tot = safe_float(match.get("away_points_est"))
        hps_f = safe_float(match.get("home_point_share"))
        if hp_tot is not None and ap_tot is not None and (hp_tot + ap_tot) > 40.0:
            y_winsor = max(-winsor_cap, min(winsor_cap, (hp_tot - ap_tot) / ts))
        elif hps_f is not None and 0.05 < hps_f < 0.95:
            y_winsor = max(-winsor_cap, min(winsor_cap, (2.0 * hps_f - 1.0) * 45.0))
        else:
            y_winsor = max(-winsor_cap, min(winsor_cap, float(y_set)))

    # 2. Continuous rally point-share log-odds
    hps = extract_point_share(match)
    if hps is not None and 0.05 < hps < 0.95:
        y_ps = max(-0.60, min(0.60, logit(hps, eps=0.02))) * 10.0
    else:
        y_ps = max(-6.0, min(6.0, 0.72 * y_winsor))

    return float(y_winsor), float(y_set), float(y_ps)


class GlobalRidgeGraph(NovelVolleyballModel):
    """
    Daily-cached global time-decayed Huber-IRLS Ridge Graph model (`GR_v2_slow_ps_prom1`).
    Strictly causal (day-batched: predict() reads only matches ingested before cur_date)
    and exact Home<->Away neutral-court symmetric (`p_home == 0.50` for equal teams).
    """

    name = "GlobalRidgeGraph"

    def __init__(
        self,
        window_days: int = 1400,
        hl_win: float = 200.0,
        sd_win: float = 0.62,
        lam_win: float = 2.5,
        hl_fast: float = 65.0,
        sd_fast: float = 0.42,
        lam_fast: float = 3.5,
        hl_slow: float = 320.0,
        sd_slow: float = 0.72,
        lam_slow: float = 2.0,
        winsor_cap: float = 7.0,
        huber_delta: Optional[float] = 5.0,
        irls_iters: int = 3,
        promoted_prior: float = -1.0,
        include_point_share: bool = True,
        tier2_weight: float = 0.65,
    ) -> None:
        super().__init__()
        self.window_days = int(window_days)
        self.hl_win = float(hl_win)
        self.sd_win = float(sd_win)
        self.lam_win = float(lam_win)
        self.hl_fast = float(hl_fast)
        self.sd_fast = float(sd_fast)
        self.lam_fast = float(lam_fast)
        self.hl_slow = float(hl_slow)
        self.sd_slow = float(sd_slow)
        self.lam_slow = float(lam_slow)
        self.winsor_cap = float(winsor_cap)
        self.huber_delta = float(huber_delta) if huber_delta is not None else None
        self.irls_iters = int(irls_iters)
        self.promoted_prior = float(promoted_prior)
        self.include_point_share = bool(include_point_share)
        self.tier2_weight = float(tier2_weight)

        # History tuples: (ord_j, syr_j, hc, ac, vm, tier_j, y_win, y_set, y_ps)
        self._history: List[Tuple[int, int, str, str, float, int, float, float, float]] = []
        self._t1_clubs_by_syr: Dict[int, set] = {}
        self._min_syr_seen: Optional[int] = None
        self._t1_season_games: Dict[Tuple[int, str], int] = {}
        self._cache_key: Optional[Tuple[int, int, int]] = None
        self._cached_bundle: Optional[Dict[str, Any]] = None

    def _is_promoted_or_newcomer(self, cid: str, cur_syr: int) -> bool:
        if self._min_syr_seen is None or cur_syr <= self._min_syr_seen:
            return False
        prev_clubs = self._t1_clubs_by_syr.get(cur_syr - 1)
        if not prev_clubs:
            return False
        return cid not in prev_clubs

    def _club_prior_val(self, cid: str, cur_syr: int, scale: float = 1.0) -> float:
        if self.promoted_prior == 0.0:
            return 0.0
        if not self._is_promoted_or_newcomer(cid, cur_syr):
            return 0.0
        m_played = self._t1_season_games.get((cur_syr, cid), 0)
        if m_played >= 15:
            return 0.0
        return self.promoted_prior * scale * (1.0 - m_played / 15.0)

    def _solve_system(
        self,
        n_c: int,
        clubs: List[str],
        hi_arr: np.ndarray,
        ai_arr: np.ndarray,
        vm_arr: np.ndarray,
        w_base: np.ndarray,
        y_arr: np.ndarray,
        lam: float,
        prior_vec: np.ndarray,
        est_mask: np.ndarray,
    ) -> Tuple[Dict[str, float], float]:
        dim = n_c + 1
        w_cur = w_base.copy()
        n_iters = (1 + self.irls_iters) if (self.huber_delta is not None and self.huber_delta > 0.0) else 1

        theta = np.zeros(dim, dtype=np.float64)
        ata = np.zeros((dim, dim), dtype=np.float64)

        for it in range(n_iters):
            ata.fill(0.0)
            aty = np.zeros(dim, dtype=np.float64)
            ata[np.arange(n_c), np.arange(n_c)] = lam
            ata[n_c, n_c] = 0.5
            aty[:n_c] = lam * prior_vec

            np.add.at(ata, (hi_arr, hi_arr), w_cur)
            np.add.at(ata, (ai_arr, ai_arr), w_cur)
            np.add.at(ata, (hi_arr, ai_arr), -w_cur)
            np.add.at(ata, (ai_arr, hi_arr), -w_cur)

            w_vm = w_cur * vm_arr
            np.add.at(ata, (hi_arr, n_c), w_vm)
            np.add.at(ata, (n_c, hi_arr), w_vm)
            np.add.at(ata, (ai_arr, n_c), -w_vm)
            np.add.at(ata, (n_c, ai_arr), -w_vm)
            ata[n_c, n_c] += float(np.sum(w_vm * vm_arr))

            wy = w_cur * y_arr
            np.add.at(aty, hi_arr, wy)
            np.add.at(aty, ai_arr, -wy)
            aty[n_c] += float(np.sum(w_vm * y_arr))

            try:
                theta = np.linalg.solve(ata, aty)
            except np.linalg.LinAlgError:
                theta = np.linalg.lstsq(ata, aty, rcond=None)[0]

            if it < n_iters - 1 and self.huber_delta is not None:
                pred = theta[hi_arr] - theta[ai_arr] + vm_arr * theta[n_c]
                resid = np.abs(y_arr - pred)
                delta = self.huber_delta
                psi = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-9))
                w_cur = w_base * psi

        vals = theta[:n_c]
        if np.any(est_mask):
            center = float(np.mean(vals[est_mask]))
        else:
            center = float(np.mean(vals)) if n_c > 0 else 0.0
        t_map = {clubs[i]: float(vals[i] - center) for i in range(n_c)}
        return t_map, float(theta[n_c])

    def _get_bundle(self, cur_ord: int, cur_syr: int) -> Dict[str, Any]:
        key = (cur_ord, cur_syr, len(self._history))
        if self._cache_key == key and self._cached_bundle is not None:
            return self._cached_bundle

        min_ord = cur_ord - self.window_days
        active = [e for e in self._history if min_ord <= e[0] < cur_ord]
        if len(active) < 6:
            empty: Dict[str, Any] = {
                "t_win": {},
                "t_set": {},
                "t_fast": {},
                "t_slow": {},
                "t_ps": {},
                "hca_win": 0.0,
            }
            self._cache_key = key
            self._cached_bundle = empty
            return empty

        club_set = set()
        for e in active:
            club_set.add(e[2])
            club_set.add(e[3])
        clubs = sorted(club_set)
        n_c = len(clubs)
        club_idx = {c: i for i, c in enumerate(clubs)}

        ord_arr = np.array([e[0] for e in active], dtype=np.float64)
        syr_arr = np.array([e[1] for e in active], dtype=np.float64)
        hi_arr = np.array([club_idx[e[2]] for e in active], dtype=np.int64)
        ai_arr = np.array([club_idx[e[3]] for e in active], dtype=np.int64)
        vm_arr = np.array([e[4] for e in active], dtype=np.float64)
        tier_arr = np.array([e[5] for e in active], dtype=np.int64)
        y_win = np.array([e[6] for e in active], dtype=np.float64)
        y_set = np.array([e[7] for e in active], dtype=np.float64)
        y_ps = np.array([e[8] for e in active], dtype=np.float64)

        dt = np.maximum(0.0, float(cur_ord) - ord_arr)
        sgap = np.maximum(0.0, float(cur_syr) - syr_arr)
        t_mult = np.where(tier_arr <= 1, 1.0, self.tier2_weight)

        est_mask = np.array([not self._is_promoted_or_newcomer(c, cur_syr) for c in clubs], dtype=bool)
        prior_win = np.array([self._club_prior_val(c, cur_syr, 1.0) for c in clubs], dtype=np.float64)
        prior_set = np.array([self._club_prior_val(c, cur_syr, 5.0 / 7.0) for c in clubs], dtype=np.float64)
        prior_ps = np.array([self._club_prior_val(c, cur_syr, 0.72) for c in clubs], dtype=np.float64)

        def _weights(hl: float, sd: float) -> np.ndarray:
            w = np.exp(-_LN2 * dt / hl) * (sd ** sgap) * t_mult
            return np.where(w >= 1e-6, w, 0.0)

        w_main = _weights(self.hl_win, self.sd_win)
        w_fast = _weights(self.hl_fast, self.sd_fast)
        w_slow = _weights(self.hl_slow, self.sd_slow)

        t_win, hca_win = self._solve_system(
            n_c, clubs, hi_arr, ai_arr, vm_arr, w_main, y_win, self.lam_win, prior_win, est_mask
        )
        t_set, _ = self._solve_system(
            n_c, clubs, hi_arr, ai_arr, vm_arr, w_main, y_set, self.lam_win, prior_set, est_mask
        )
        t_fast, _ = self._solve_system(
            n_c, clubs, hi_arr, ai_arr, vm_arr, w_fast, y_win, self.lam_fast, prior_win, est_mask
        )
        t_slow, _ = self._solve_system(
            n_c, clubs, hi_arr, ai_arr, vm_arr, w_slow, y_win, self.lam_slow, prior_win, est_mask
        )
        if self.include_point_share:
            t_ps, _ = self._solve_system(
                n_c, clubs, hi_arr, ai_arr, vm_arr, w_main, y_ps, self.lam_win, prior_ps, est_mask
            )
        else:
            t_ps = {}

        bundle = {
            "t_win": t_win,
            "t_set": t_set,
            "t_fast": t_fast,
            "t_slow": t_slow,
            "t_ps": t_ps,
            "hca_win": hca_win,
        }
        self._cache_key = key
        self._cached_bundle = bundle
        return bundle

    @staticmethod
    def _build_ridge_note(f_win: float, f_set: float, f_fs: float) -> str:
        parts: List[str] = []
        if f_win >= 1.5:
            parts.append(f"wyraźna przewaga małych pkt gospodarza (+{f_win:.1f}/set)")
        elif f_win <= -1.5:
            parts.append(f"wyraźna przewaga małych pkt gościa ({f_win:.1f}/set)")
        else:
            parts.append(f"zbliżona siła małych pkt w grafie ({f_win:+.1f}/set)")

        luck_gap = f_set - f_win
        if luck_gap >= 1.0:
            parts.append("lekka nadwyżka setowa gospodarza (regresja)")
        elif luck_gap <= -1.0:
            parts.append("lekka nadwyżka setowa gościa (regresja)")
        elif abs(f_fs) >= 0.85:
            side = "gospodarza" if f_fs > 0 else "gościa"
            parts.append(f"gorąca fala {side} (korekta trendu)")
        return " · ".join(parts).capitalize()

    def predict(self, match: Dict[str, Any]) -> Dict[str, Any]:
        hc = str(match["home_club_id"])
        ac = str(match["away_club_id"])
        d_obj = parse_match_date(match.get("date"))
        if d_obj is None:
            cur_ord = self._history[-1][0] + 1 if self._history else 739900
            cur_syr = _season_start_year(match.get("season"), 2026)
        else:
            cur_ord = d_obj.toordinal()
            cur_syr = _season_start_year(match.get("season"), d_obj.year)

        b = self._get_bundle(cur_ord, cur_syr)
        p_hw = self._club_prior_val(hc, cur_syr, 1.0)
        p_aw = self._club_prior_val(ac, cur_syr, 1.0)
        p_hs = self._club_prior_val(hc, cur_syr, 5.0 / 7.0)
        p_as = self._club_prior_val(ac, cur_syr, 5.0 / 7.0)
        p_hp = self._club_prior_val(hc, cur_syr, 0.72)
        p_ap = self._club_prior_val(ac, cur_syr, 0.72)

        f_win = b["t_win"].get(hc, p_hw) - b["t_win"].get(ac, p_aw)
        f_set = b["t_set"].get(hc, p_hs) - b["t_set"].get(ac, p_as)
        f_fs = (b["t_fast"].get(hc, p_hw) - b["t_slow"].get(hc, p_hw)) - (
            b["t_fast"].get(ac, p_aw) - b["t_slow"].get(ac, p_aw)
        )
        f_ps = b["t_ps"].get(hc, p_hp) - b["t_ps"].get(ac, p_ap) if self.include_point_share else 0.0

        if is_neutral_match(match):
            vm = 0.0
        elif safe_bool(match.get("is_covid_empty_arena"), False):
            vm = 0.25
        else:
            vm = 1.0
        hca_win_term = vm * float(b["hca_win"])

        # Exact neutral-court Home<->Away symmetric logistic head (zero intercept, zero mean)
        feats = (f_win, f_set, f_ps, f_fs, hca_win_term, vm)
        z = sum(_V2_W[i] * (feats[i] / _V2_SD[i]) for i in range(6))
        p_home = min(max(sigmoid(z), 1e-5), 1.0 - 1e-5)

        # Lightweight coherent Bo5 split matching p_home exactly (max_ml_err == 0.0)
        p_away = 1.0 - p_home
        dom = abs(2.0 * p_home - 1.0)
        w3 = 0.36 + 0.30 * dom
        w5 = max(0.08, 0.28 - 0.22 * dom)
        w4 = max(0.10, 1.0 - w3 - w5)
        w_tot = w3 + w4 + w5
        w3, w4, w5 = w3 / w_tot, w4 / w_tot, w5 / w_tot
        set_probs = {
            "3:0": p_home * w3,
            "3:1": p_home * w4,
            "3:2": p_home * w5,
            "2:3": p_away * w5,
            "1:3": p_away * w4,
            "0:3": p_away * w3,
        }
        return {
            "p_home": float(p_home),
            "set_probs": {k: float(set_probs[k]) for k in EXACT_SCORE_KEYS},
            "diagnostics": {
                "ridge_winsor_diff": round(float(f_win), 3),
                "ridge_set_diff": round(float(f_set), 3),
                "ridge_ps_diff": round(float(f_ps), 3),
                "ridge_fast_slow_diff": round(float(f_fs), 3),
                "ridge_hca_win": round(float(b["hca_win"]), 3),
                "ridge_note": self._build_ridge_note(f_win, f_set, f_fs),
                "history_size": len(self._history),
            },
        }

    def update(self, match: Dict[str, Any]) -> None:
        d_obj = parse_match_date(match.get("date"))
        if d_obj is None:
            return
        targets = _extract_winsor_and_set_targets(match, winsor_cap=self.winsor_cap)
        if targets is None:
            return
        y_win, y_set, y_ps = targets
        ord_j = d_obj.toordinal()
        syr_j = _season_start_year(match.get("season"), d_obj.year)
        hc = str(match["home_club_id"])
        ac = str(match["away_club_id"])
        tier_j = int(safe_float(match.get("division_tier"), 1.0) or 1)
        if is_neutral_match(match):
            vm = 0.0
        elif safe_bool(match.get("is_covid_empty_arena"), False):
            vm = 0.25
        else:
            vm = 1.0

        self._history.append((ord_j, syr_j, hc, ac, vm, tier_j, y_win, y_set, y_ps))
        if tier_j <= 1:
            if self._min_syr_seen is None or syr_j < self._min_syr_seen:
                self._min_syr_seen = syr_j
            self._t1_clubs_by_syr.setdefault(syr_j, set()).update((hc, ac))
            self._t1_season_games[(syr_j, hc)] = self._t1_season_games.get((syr_j, hc), 0) + 1
            self._t1_season_games[(syr_j, ac)] = self._t1_season_games.get((syr_j, ac), 0) + 1
        self._cache_key = None
