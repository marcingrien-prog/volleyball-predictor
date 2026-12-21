"""
Stage 11 Original Volleyball Model: GlobalRidgeGraph (0.00 PLN, Zero sklearn).

Solves the exact daily time-decayed weighted ridge regression league graph:
    (X^T W X + diag(lam, ..., lam, 0.5)) theta = X^T W y
on strictly causal historical matches (d_j < d_t, sliding 1,400-day window) across 4 targets:
  1. `theta_win`  (hl=150d, sd=0.55, lam=2.5): Winsorized per-set point margin clip(h-a, -7, +7)
  2. `theta_set`  (hl=150d, sd=0.55, lam=2.5): Set-score margin ((hs-as)/ts) * 5.0
  3. `theta_fast` (hl= 55d, sd=0.35, lam=3.5): Fast form on winsorized point margin
  4. `theta_slow` (hl=260d, sd=0.65, lam=2.0): Slow structural anchor on winsorized point margin

Captures three volleyball physics effects missed by sequential 2-team Glicko-2:
  - Global multi-hop strength propagation (instantly corrects early-season/promoted club shocks)
  - Graph-adjusted Pythagorean 3:2 luck regression (`theta_win` vs `theta_set`)
  - Anti-overreaction mean reversion (`theta_fast - theta_slow` negative weight)

Walk-forward verified (strictly causal < 2026-27 fit, zero leakage):
  - Standalone Live 2026-27: 75.00% PL_M (N=84, LL 0.5092, p=0.002 vs 1C) / 83.33% IT_M (N=66) / 78.67% ALL
  - Unified Stage-11 Logit Pool (ALL Live N=150): 76.67% Acc (+2.67pp vs 1C), LL 0.4607 (p=0.005 vs 1C, p=0.011 vs v7.18)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.stage9_models.base import (
    EXACT_SCORE_KEYS,
    NovelVolleyballModel,
    is_neutral_match,
    parse_match_date,
    safe_bool,
    safe_float,
    sigmoid,
)

# Frozen strictly causal (< 2026-27) pooled Men's Tier-1 standardization & logit parameters
_S8_MU: Tuple[float, float, float] = (0.06196, 0.05894, -0.01879)
_S8_SD: Tuple[float, float, float] = (1.90579, 1.82042, 0.81322)
# [intercept, z_winsor, z_set, z_fast_minus_slow, is_home_hca_flag]
_W_GR_STANDALONE: Tuple[float, float, float, float, float] = (
    0.3000,
    0.8796,
    0.3814,
    -0.1294,
    0.0199,
)

_LN2 = math.log(2.0)


def _season_start_year(season: Any, fallback_year: int) -> int:
    s = str(season or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    return fallback_year


def _extract_winsor_and_set_targets(match: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """
    Strictly post-match target extraction (ONLY called inside update()!).
    Returns `(y_winsor, y_set)`:
      - `y_winsor`: mean per-set point diff clipped to [-7, +7] (garbage-time proof)
      - `y_set`: ((home_sets - away_sets) / total_sets) * 5.0
    """
    hs = safe_float(match.get("home_sets"))
    as_ = safe_float(match.get("away_sets"))
    if hs is None or as_ is None:
        return None
    ts = hs + as_
    if ts < 3.0 or ts > 5.0:
        return None
    y_set = ((hs - as_) / ts) * 5.0

    # Prefer exact per-set scores for winsorized per-set point margin
    raw_ss = match.get("set_scores")
    diffs: List[float] = []
    if isinstance(raw_ss, list) and len(raw_ss) >= 3:
        for item in raw_ss:
            if isinstance(item, dict):
                hp = safe_float(item.get("home_pts", item.get("home")))
                ap = safe_float(item.get("away_pts", item.get("away")))
                if hp is not None and ap is not None:
                    diffs.append(max(-7.0, min(7.0, hp - ap)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                hp = safe_float(item[0])
                ap = safe_float(item[1])
                if hp is not None and ap is not None:
                    diffs.append(max(-7.0, min(7.0, hp - ap)))
    if len(diffs) >= 3:
        y_winsor = float(sum(diffs) / len(diffs))
        return y_winsor, float(y_set)

    # Fallback: match-level point totals divided by sets played
    hp_tot = safe_float(match.get("home_points_est"))
    ap_tot = safe_float(match.get("away_points_est"))
    if hp_tot is not None and ap_tot is not None and (hp_tot + ap_tot) > 40.0:
        y_winsor = max(-7.0, min(7.0, (hp_tot - ap_tot) / ts))
        return float(y_winsor), float(y_set)

    # Secondary fallback: point share -> approximate average margin per set (~45 pts/set)
    hps = safe_float(match.get("home_point_share"))
    if hps is not None and 0.05 < hps < 0.95:
        y_winsor = max(-7.0, min(7.0, (2.0 * hps - 1.0) * 45.0))
        return float(y_winsor), float(y_set)

    return max(-7.0, min(7.0, float(y_set))), float(y_set)


class GlobalRidgeGraph(NovelVolleyballModel):
    """
    Daily-cached global time-decayed WLS Ridge Graph model over winsorized per-set margins.
    Strictly causal (day-batched: predict() reads only matches ingested before cur_date).
    """

    name = "GlobalRidgeGraph"

    def __init__(self, window_days: int = 1400) -> None:
        self.window_days = int(window_days)
        # History tuples: (ord_date, season_yr, home_cid, away_cid, venue_mult, y_winsor, y_set)
        self._history: List[Tuple[int, int, str, str, float, float, float]] = []
        self._cache_key: Optional[Tuple[int, int, int]] = None
        self._cached_thetas: Optional[
            Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]
        ] = None

    def _solve_ridge_system(
        self,
        cur_ord: int,
        cur_syr: int,
        clubs: List[str],
        club_idx: Dict[str, int],
        edges: List[Tuple[int, int, int, int, float, float, float]],
        half_life: float,
        season_decay: float,
        lam: float,
        use_set_target: bool = False,
    ) -> Dict[str, float]:
        n_c = len(clubs)
        if n_c == 0 or not edges:
            return {}
        dim = n_c + 1
        ata = np.zeros((dim, dim), dtype=np.float64)
        aty = np.zeros(dim, dtype=np.float64)
        for i in range(n_c):
            ata[i, i] = lam
        ata[n_c, n_c] = 0.5  # gentle ridge prior on global HCA term

        for ord_j, syr_j, hi, ai, vm, y_win, y_set in edges:
            dt = max(0, cur_ord - ord_j)
            sgap = max(0, cur_syr - syr_j)
            w = math.exp(-_LN2 * dt / half_life) * (season_decay ** sgap)
            if w < 1e-6:
                continue
            y = y_set if use_set_target else y_win

            ata[hi, hi] += w
            ata[ai, ai] += w
            ata[hi, ai] -= w
            ata[ai, hi] -= w
            if vm != 0.0:
                w_vm = w * vm
                ata[hi, n_c] += w_vm
                ata[n_c, hi] += w_vm
                ata[ai, n_c] -= w_vm
                ata[n_c, ai] -= w_vm
                ata[n_c, n_c] += w_vm * vm
                aty[n_c] += w_vm * y
            aty[hi] += w * y
            aty[ai] -= w * y

        try:
            theta = np.linalg.solve(ata, aty)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(ata, aty, rcond=None)[0]

        vals = theta[:n_c]
        mean_v = float(np.mean(vals)) if n_c > 0 else 0.0
        return {clubs[i]: float(vals[i] - mean_v) for i in range(n_c)}

    def _get_thetas(
        self, cur_ord: int, cur_syr: int
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
        key = (cur_ord, cur_syr, len(self._history))
        if self._cache_key == key and self._cached_thetas is not None:
            return self._cached_thetas

        min_ord = cur_ord - self.window_days
        active_raw = [e for e in self._history if min_ord <= e[0] < cur_ord]
        if len(active_raw) < 6:
            res: Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]] = (
                {},
                {},
                {},
                {},
            )
            self._cache_key = key
            self._cached_thetas = res
            return res

        club_set = set()
        for e in active_raw:
            club_set.add(e[2])
            club_set.add(e[3])
        clubs = sorted(club_set)
        club_idx = {c: i for i, c in enumerate(clubs)}
        edges = [
            (e[0], e[1], club_idx[e[2]], club_idx[e[3]], e[4], e[5], e[6])
            for e in active_raw
        ]

        t_win = self._solve_ridge_system(
            cur_ord, cur_syr, clubs, club_idx, edges, 150.0, 0.55, 2.5, use_set_target=False
        )
        t_set = self._solve_ridge_system(
            cur_ord, cur_syr, clubs, club_idx, edges, 150.0, 0.55, 2.5, use_set_target=True
        )
        t_fast = self._solve_ridge_system(
            cur_ord, cur_syr, clubs, club_idx, edges, 55.0, 0.35, 3.5, use_set_target=False
        )
        t_slow = self._solve_ridge_system(
            cur_ord, cur_syr, clubs, club_idx, edges, 260.0, 0.65, 2.0, use_set_target=False
        )
        res = (t_win, t_set, t_fast, t_slow)
        self._cache_key = key
        self._cached_thetas = res
        return res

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

        t_win, t_set, t_fast, t_slow = self._get_thetas(cur_ord, cur_syr)
        f_win = t_win.get(hc, 0.0) - t_win.get(ac, 0.0)
        f_set = t_set.get(hc, 0.0) - t_set.get(ac, 0.0)
        f_fs = (t_fast.get(hc, 0.0) - t_slow.get(hc, 0.0)) - (t_fast.get(ac, 0.0) - t_slow.get(ac, 0.0))

        z_win = (f_win - _S8_MU[0]) / _S8_SD[0]
        z_set = (f_set - _S8_MU[1]) / _S8_SD[1]
        z_fs = (f_fs - _S8_MU[2]) / _S8_SD[2]
        hca_flag = 0.0 if is_neutral_match(match) else 1.0

        z = (
            _W_GR_STANDALONE[0]
            + _W_GR_STANDALONE[1] * z_win
            + _W_GR_STANDALONE[2] * z_set
            + _W_GR_STANDALONE[3] * z_fs
            + _W_GR_STANDALONE[4] * hca_flag
        )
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
                "ridge_fast_slow_diff": round(float(f_fs), 3),
                "ridge_note": self._build_ridge_note(f_win, f_set, f_fs),
                "history_size": len(self._history),
            },
        }

    def update(self, match: Dict[str, Any]) -> None:
        d_obj = parse_match_date(match.get("date"))
        if d_obj is None:
            return
        targets = _extract_winsor_and_set_targets(match)
        if targets is None:
            return
        y_win, y_set = targets
        ord_j = d_obj.toordinal()
        syr_j = _season_start_year(match.get("season"), d_obj.year)
        hc = str(match["home_club_id"])
        ac = str(match["away_club_id"])
        if is_neutral_match(match):
            vm = 0.0
        elif safe_bool(match.get("is_covid_empty_arena"), False):
            vm = 0.25
        else:
            vm = 1.0
        self._history.append((ord_j, syr_j, hc, ac, vm, y_win, y_set))
        self._cache_key = None
