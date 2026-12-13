"""
Quantitative Betting Math, Devigging (Multiplicative / Power / Shin), Polish 12% Tax,
Dynamic 3-Modal Total Points Pricing, and RD-Aware Fractional Kelly for 1C Volleyball Markets.

Default tax rate: 12% (`DEFAULT_TAX_RATE = 0.12`, Polish turnover tax: `O_eff = O * (1 - tax_rate)`).
Pass `tax_rate=0.0` explicitly for zero-tax / international markets.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.stage2.metrics import gaussian_mixture_cdf

DEFAULT_TAX_RATE: float = 0.12
DEFAULT_KELLY_FRAC: float = 0.25
DEFAULT_PER_MATCH_CAP: float = 0.030  # 3.0% bankroll correlated exposure cap per match_id
DEFAULT_EV_HOLD_THRESHOLD: float = 0.15  # >15% EV -> HOLD_CHECK_LINEUPS (protects against stale/unpriced star injury)
DEFAULT_EV_ANOMALY_THRESHOLD: float = 0.25  # 25% EV -> CHECK_LINEUPS warning
MIN_EFF_ODDS_FOR_BET: float = 1.25  # Below 1.25 effective odds, tail overconfidence destroys ROI under 12% tax

MARKET_KELLY_MULT: Dict[str, float] = {
    "ml": 1.00,
    "hcp_m15": 0.85,
    "hcp_m25": 0.70,
    "sets_ou_35": 0.80,
    "sets_ou_45": 0.70,
    "sets_3way": 0.55,
    "ou": 0.75,
    "exact": 0.40,
}
MARKET_MIN_EV: Dict[str, float] = {
    "ml": 0.025,
    "hcp_m15": 0.030,
    "hcp_m25": 0.035,
    "sets_ou_35": 0.030,
    "sets_ou_45": 0.035,
    "sets_3way": 0.040,
    "ou": 0.035,
    "exact": 0.050,
}
MARKET_MAX_BET_PCT: Dict[str, float] = {
    "ml": 0.020,
    "hcp_m15": 0.020,
    "hcp_m25": 0.015,
    "sets_ou_35": 0.020,
    "sets_ou_45": 0.015,
    "sets_3way": 0.012,
    "ou": 0.020,
    "exact": 0.010,
}


def min_playable_odds(
    prob: float,
    market: str = "ml",
    tax_rate: float = DEFAULT_TAX_RATE,
) -> float:
    """
    Minimum raw decimal odds required to satisfy BOTH `ev >= MARKET_MIN_EV[market]`
    AND `odds_eff >= MIN_EFF_ODDS_FOR_BET (1.25)` after turnover tax `tax_rate`.
    Rounded UP to 2 decimals so any bookmaker odds >= min_playable_odds is guaranteed playable.
    """
    mkt = str(market).strip().lower()
    if mkt not in MARKET_MIN_EV:
        raise ValueError(f"Unknown market {market!r}. Valid: {sorted(MARKET_MIN_EV.keys())}")
    t = float(tax_rate)
    if not (0.0 <= t < 0.50):
        raise ValueError(f"tax_rate must be in [0.0, 0.5), got {t}")
    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    min_eff = max((1.0 + MARKET_MIN_EV[mkt]) / p, MIN_EFF_ODDS_FOR_BET)
    raw_min = min_eff / (1.0 - t)
    return round(math.ceil(raw_min * 100.0 - 1e-12) / 100.0, 2)


def hold_anomaly_odds(
    prob: float,
    tax_rate: float = DEFAULT_TAX_RATE,
) -> float:
    """Raw odds threshold above which EV > 15% triggers HOLD_CHECK_LINEUPS."""
    t = float(tax_rate)
    if not (0.0 <= t < 0.50):
        raise ValueError(f"tax_rate must be in [0.0, 0.5), got {t}")
    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    return round(((1.0 + DEFAULT_EV_HOLD_THRESHOLD) / p) / (1.0 - t), 2)


def effective_odds(raw_odds: float, tax_rate: float = DEFAULT_TAX_RATE) -> float:
    """Apply turnover tax (`eff_odds = raw_odds * (1 - tax_rate)`)."""
    o = float(raw_odds)
    t = float(tax_rate)
    if o <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got {o}")
    if not (0.0 <= t < 0.50):
        raise ValueError(f"tax_rate must be in [0.0, 0.5), got {t}")
    return o * (1.0 - t)


def devig_multiplicative(odds: Sequence[float]) -> np.ndarray:
    """Proportional overround normalization."""
    o = np.asarray(odds, dtype=np.float64)
    if np.any(o <= 1.0):
        raise ValueError(f"All decimal odds must be > 1.0, got {odds}")
    imp = 1.0 / o
    return imp / float(np.sum(imp))


def devig_power(odds: Sequence[float]) -> np.ndarray:
    """Power method devig: find k > 0 such that sum((1 / O_i)^k) == 1."""
    o = np.asarray(odds, dtype=np.float64)
    if np.any(o <= 1.0):
        raise ValueError(f"All decimal odds must be > 1.0, got {odds}")
    imp = 1.0 / o
    s = float(np.sum(imp))
    if abs(s - 1.0) < 1e-12:
        return imp / s
    # Monotonic decreasing in k for imp_i in (0, 1)
    lo, hi = 0.05, 20.0
    if s < 1.0:
        lo, hi = 1e-4, 1.0
    else:
        lo, hi = 1.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(np.power(imp, mid)))
        if val > 1.0:
            lo = mid
        else:
            hi = mid
        if abs(val - 1.0) < 1e-12:
            break
    q = np.power(imp, 0.5 * (lo + hi))
    return q / float(np.sum(q))


def devig_shin(odds: Sequence[float]) -> np.ndarray:
    """
    Shin (1993) devigging accounting for informed-bettor proportion `z in [0, 1)`.
    Recommended for heavy favorites (O < 1.30) and 6-way exact-score markets.
    """
    o = np.asarray(odds, dtype=np.float64)
    if np.any(o <= 1.0):
        raise ValueError(f"All decimal odds must be > 1.0, got {odds}")
    imp = 1.0 / o
    s = float(np.sum(imp))
    if s <= 1.0 + 1e-12:
        return imp / s

    def shin_probs(z: float) -> np.ndarray:
        disc = np.maximum(z * z + 4.0 * (1.0 - z) * (imp * imp) / s, 0.0)
        return (np.sqrt(disc) - z) / max(2.0 * (1.0 - z), 1e-12)

    lo, hi = 0.0, 0.9999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tot = float(np.sum(shin_probs(mid)))
        if tot > 1.0:
            lo = mid
        else:
            hi = mid
        if abs(tot - 1.0) < 1e-12:
            break
    q = np.clip(shin_probs(0.5 * (lo + hi)), 1e-12, 1.0)
    return q / float(np.sum(q))


def devig_odds(odds: Sequence[float], method: str = "power") -> Tuple[np.ndarray, float]:
    """Return `(fair_market_probs, vig_pct)` using `multiplicative`, `power`, or `shin`."""
    m = str(method).strip().lower()
    o = np.asarray(odds, dtype=np.float64)
    vig_pct = (float(np.sum(1.0 / o)) - 1.0) * 100.0
    if m == "multiplicative":
        return devig_multiplicative(o), vig_pct
    if m == "power":
        return devig_power(o), vig_pct
    if m == "shin":
        return devig_shin(o), vig_pct
    raise ValueError(f"Unknown devig method {method!r}. Use 'multiplicative', 'power', or 'shin'.")


def rd_kelly_multiplier(rd_sum: float, rd_ref: float = 90.0) -> float:
    """Baker & McHale variance-based Kelly shrinkage for high Glicko-2 uncertainty."""
    if not math.isfinite(rd_sum):
        return 0.75
    return float(np.clip((rd_ref / max(float(rd_sum), rd_ref)) ** 2, 0.35, 1.00))


def dynamic_ou_probs(
    tp_w3: float,
    tp_w4: float,
    tp_w5: float,
    tp_mu3: float,
    tp_mu4: float,
    tp_mu5: float,
    tp_sd3: float,
    tp_sd4: float,
    tp_sd5: float,
    line: float,
) -> Tuple[float, float]:
    """Compute exact `(P(Over line), P(Under line))` for any bookmaker line `L`."""
    w = np.array([[tp_w3, tp_w4, tp_w5]], dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    mu = np.array([[tp_mu3, tp_mu4, tp_mu5]], dtype=np.float64)
    sd = np.array([[tp_sd3, tp_sd4, tp_sd5]], dtype=np.float64)
    p_under = float(np.clip(gaussian_mixture_cdf(np.array([float(line)]), w, mu, sd)[0], 1e-6, 1.0 - 1e-6))
    p_over = 1.0 - p_under
    return p_over, p_under


def price_market(
    probs: Sequence[float],
    odds: Sequence[float],
    labels: Sequence[str],
    market: str = "ml",
    rd_sum: float = 102.0,
    model_mode: str = "Core_MatchOnly",
    has_shock: bool = False,
    devig_method: Optional[str] = None,
    tax_rate: float = DEFAULT_TAX_RATE,
    kelly_frac: float = DEFAULT_KELLY_FRAC,
    bankroll: float = 100.0,
    existing_match_exposure_pct: float = 0.0,
    per_match_cap_pct: float = DEFAULT_PER_MATCH_CAP,
) -> Dict[str, Any]:
    """
    Evaluate EV, raw edge, devigged edge, and RD-aware fractional Kelly stakes across
    a complete market (2-way ML / ±1.5 / O/U or 6-way Exact Score).
    """
    mkt = str(market).strip().lower()
    if mkt not in MARKET_KELLY_MULT:
        raise ValueError(f"Unknown market {market!r}. Valid: {sorted(MARKET_KELLY_MULT.keys())}")
    if len(probs) != len(odds) or len(probs) != len(labels):
        raise ValueError("probs, odds, and labels must have equal length.")

    # Auto-select Shin for 6-way exact score or heavy favorites < 1.30 when not explicitly specified
    if devig_method is None:
        devig_method = "shin" if (mkt == "exact" or min(odds) < 1.30) else "power"

    q_mkt, vig_pct = devig_odds(odds, method=devig_method)

    m_rd = rd_kelly_multiplier(rd_sum)
    m_mode = 0.85 if model_mode == "Core_MatchOnly" else 1.00
    m_mkt = MARKET_KELLY_MULT[mkt]
    m_shock = 0.80 if has_shock else 1.00
    min_ev = MARKET_MIN_EV[mkt]
    max_single = MARKET_MAX_BET_PCT[mkt]
    rem_match_cap = max(0.0, float(per_match_cap_pct) - float(existing_match_exposure_pct))

    rows: List[Dict[str, Any]] = []
    for lbl, p_raw, o_raw, q_i in zip(labels, probs, odds, q_mkt):
        p = float(np.clip(p_raw, 1e-6, 1.0 - 1e-6))
        o_eff = effective_odds(float(o_raw), tax_rate=tax_rate)
        fair_o = 1.0 / p
        ev = p * o_eff - 1.0
        edge_raw = p - (1.0 / o_eff)
        edge_vs_mkt = p - float(q_i)

        if ev > 0.0 and o_eff > 1.001:
            f_full = ev / (o_eff - 1.0)
        else:
            f_full = 0.0

        flags: List[str] = []
        if ev > DEFAULT_EV_ANOMALY_THRESHOLD:
            flags.append("WARNING: EV>25% CHECK_LINEUPS")
        if ev > DEFAULT_EV_HOLD_THRESHOLD:
            flags.append("HOLD_CHECK_LINEUPS")
        if existing_match_exposure_pct > 0.0:
            flags.append(f"CORRELATED_MATCH_EXPOSURE({existing_match_exposure_pct*100:.2f}%)")

        if ev > DEFAULT_EV_HOLD_THRESHOLD:
            # Market anomaly guardrail: never blindly stake Kelly on suspicious >15% EV without lineup check
            f_stake = 0.0
            action = "HOLD_CHECK_LINEUPS"
        elif ev >= min_ev and o_eff < MIN_EFF_ODDS_FOR_BET:
            flags.append("MIN_ODDS_GUARD(<1.25)")
            f_stake = 0.0
            action = "PASS"
        elif ev >= min_ev and f_full > 0.0:
            f_adj = float(kelly_frac) * m_rd * m_mode * m_mkt * m_shock * f_full
            f_stake = min(f_adj, max_single, rem_match_cap)
            action = "BET" if f_stake > 1e-5 else "CAP_REACHED"
        else:
            f_stake = 0.0
            action = "PASS"

        rows.append(
            {
                "selection": str(lbl),
                "p_model": round(p, 4),
                "fair_odds": round(fair_o, 3),
                "min_odds": min_playable_odds(p, market=mkt, tax_rate=tax_rate),
                "p_market_devig": round(float(q_i), 4),
                "odds_raw": round(float(o_raw), 3),
                "odds_eff": round(o_eff, 4),
                "ev_pct": round(ev * 100.0, 2),
                "edge_raw_pp": round(edge_raw * 100.0, 2),
                "edge_vs_mkt_pp": round(edge_vs_mkt * 100.0, 2),
                "kelly_full_pct": round(f_full * 100.0, 2),
                "stake_pct": round(f_stake * 100.0, 2),
                "stake_units": round(f_stake * float(bankroll), 2),
                "action": action,
                "flags": flags,
            }
        )

    return {
        "market": mkt,
        "devig_method": devig_method,
        "vig_pct": round(vig_pct, 2),
        "tax_rate": float(tax_rate),
        "kelly_frac": float(kelly_frac),
        "multipliers": {
            "m_rd": round(m_rd, 4),
            "m_mode": round(m_mode, 4),
            "m_market": round(m_mkt, 4),
            "m_shock": round(m_shock, 4),
            "min_ev_pct": round(min_ev * 100.0, 2),
        },
        "selections": rows,
    }
