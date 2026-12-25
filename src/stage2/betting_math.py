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
HIGH_WIN_TAX_THRESHOLD_PLN: float = 2280.0  # Statutory Polish 10% tax on single-coupon wins > 2280 PLN
DEFAULT_AKO_MAX_PCT: float = 0.010  # Hard 1.0% bankroll cap on multi-leg AKO coupons

AKO_PROMO_PRESETS: Dict[str, Dict[str, Any]] = {
    "totalbet_ako_0": {
        "label": "TOTALbet AKO 0% (≥3×1.30)",
        "tax_rate": 0.0,
        "min_legs": 3,
        "min_leg_odds": 1.30,
        "bonus_tiers": {},
    },
    "betclic_ako_0": {
        "label": "Betclic 2.0 AKO 0% (≥2×1.20)",
        "tax_rate": 0.0,
        "min_legs": 2,
        "min_leg_odds": 1.20,
        "bonus_tiers": {},
    },
    "fortuna_ako": {
        "label": "Fortuna AKO Bonus (≥1.35)",
        "tax_rate": 0.12,
        "min_legs": 2,
        "min_leg_odds": 1.35,
        "bonus_tiers": {2: 1.10, 3: 1.10, 4: 1.15, 5: 1.15, 6: 1.20},
    },
    "standard_12": {
        "label": "Standard PL AKO (12%)",
        "tax_rate": 0.12,
        "min_legs": 2,
        "min_leg_odds": 1.01,
        "bonus_tiers": {},
    },
}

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


def ou_line_density(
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
) -> Dict[str, Any]:
    """
    Evaluate 3-modal Gaussian mixture density f(L) at bookmaker line L.
    Low density (<0.0085) = inter-modal valley (stable line governed by set count);
    High density (>0.0185) = steep slope (sensitive to 1-2 pt mean shift -> Kelly caution).
    """
    w_sum = max(float(tp_w3) + float(tp_w4) + float(tp_w5), 1e-12)
    ws = (float(tp_w3) / w_sum, float(tp_w4) / w_sum, float(tp_w5) / w_sum)
    mus = (float(tp_mu3), float(tp_mu4), float(tp_mu5))
    sds = (max(float(tp_sd3), 1.0), max(float(tp_sd4), 1.0), max(float(tp_sd5), 1.0))
    inv_s2p = 1.0 / math.sqrt(2.0 * math.pi)
    pdf = 0.0
    for w_i, mu_i, sd_i in zip(ws, mus, sds):
        z = (float(line) - mu_i) / sd_i
        pdf += w_i * (inv_s2p / sd_i) * math.exp(-0.5 * z * z)
    if pdf < 0.0085:
        zone = "valley"
        kelly_mult = 1.00
    elif pdf > 0.0185:
        zone = "steep_slope"
        kelly_mult = 0.85
    else:
        zone = "normal"
        kelly_mult = 1.00
    return {
        "density": round(pdf, 5),
        "zone": zone,
        "kelly_mult": kelly_mult,
    }


def bayesian_shrink_probs(
    p_model: Sequence[float],
    q_mkt: Sequence[float],
    rd_sum: float = 102.0,
    vig_pct: float = 5.0,
) -> Tuple[np.ndarray, float]:
    """
    Precision-weighted logarithmic opinion pool (generalizes logit blending to K-way markets):
      p_post_i proportional to p_model_i^w_m * q_mkt_i^(1 - w_m)
    Model weight w_m decreases with Glicko-2 uncertainty (rd_sum) and increases on softer markets (vig_pct).
    """
    pm = np.clip(np.asarray(p_model, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    qm = np.clip(np.asarray(q_mkt, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    rd_eff = float(rd_sum) if math.isfinite(rd_sum) else 102.0
    var_model = (max(rd_eff, 60.0) / 100.0) ** 2
    var_mkt = 0.35 + 0.06 * float(np.clip(vig_pct, 0.0, 15.0))
    w_m = float(np.clip(var_mkt / max(var_mkt + var_model, 1e-9), 0.25, 0.65))
    log_p = w_m * np.log(pm) + (1.0 - w_m) * np.log(qm)
    log_p -= float(np.max(log_p))
    raw = np.exp(log_p)
    post = np.clip(raw / float(np.sum(raw)), 1e-6, 1.0 - 1e-6)
    post /= float(np.sum(post))
    return post, w_m


def super_przewaga_probs(
    p_home: float,
    p_away: float,
    p_3_2: float,
    p_2_3: float,
    hysteresis_2_0_share: float = 1.0 / 6.0,
) -> Tuple[float, float]:
    """
    Calibrated 1C Superbet 'Super Przewaga 2:0' win probabilities for Bo5 volleyball.
    Defaults to exact 1C combinatorial share (1/6); pass `hysteresis_2_0_share=0.145`
    for DCO/Vortex set-hysteresis discounting.
    """
    share = float(np.clip(hysteresis_2_0_share, 0.05, 1.0 / 3.0))
    p_sp_h = float(np.clip(float(p_home) + float(p_2_3) * share, 1e-6, 0.9999))
    p_sp_a = float(np.clip(float(p_away) + float(p_3_2) * share, 1e-6, 0.9999))
    return p_sp_h, p_sp_a


def price_market(
    probs: Sequence[float],
    odds: Sequence[Optional[float]],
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
    shrink_mode: str = "raw",
    super_przewaga: bool = False,
    exact_tiebreak_probs: Optional[Tuple[float, float]] = None,
    favorite_trap_risk: bool = False,
    ou_density_info: Optional[Dict[str, Any]] = None,
    has_live_boxscore: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate EV, raw edge, devigged edge, Bayesian-shrunk EV, Super Przewaga 2:0 comparison,
    2280 PLN high-win tax guard, and RD-aware fractional Kelly stakes across a full or
    partial (single-quote) 1C market.
    """
    mkt = str(market).strip().lower()
    if mkt not in MARKET_KELLY_MULT:
        raise ValueError(f"Unknown market {market!r}. Valid: {sorted(MARKET_KELLY_MULT.keys())}")
    if len(probs) != len(odds) or len(probs) != len(labels):
        raise ValueError("probs, odds, and labels must have equal length.")

    valid_mask = [o is not None and math.isfinite(float(o)) and float(o) > 1.0 for o in odds]
    if not any(valid_mask):
        raise ValueError("Podaj co najmniej jeden poprawny kurs dziesiętny (> 1.0).")
    is_full_market = all(valid_mask) and len(odds) >= 2

    if is_full_market:
        clean_odds = [float(o) for o in odds]  # type: ignore[arg-type]
        if devig_method is None:
            devig_method = "shin" if (mkt == "exact" or min(clean_odds) < 1.30) else "power"
        q_arr, vig_pct_f = devig_odds(clean_odds, method=devig_method)
        q_mkt: List[Optional[float]] = [float(x) for x in q_arr]
        vig_pct: Optional[float] = round(vig_pct_f, 2)
    else:
        devig_method = "single_quote"
        q_mkt = [None for _ in odds]
        vig_pct = None

    raw_probs = [float(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in probs]
    shrink_m = str(shrink_mode or "raw").strip().lower()
    model_weight: Optional[float] = None
    if shrink_m == "bayesian" and is_full_market and vig_pct is not None and vig_pct <= 12.0:
        shrunk_arr, w_m = bayesian_shrink_probs(raw_probs, [float(x) for x in q_mkt], rd_sum=rd_sum, vig_pct=vig_pct)
        used_probs = [float(x) for x in shrunk_arr]
        model_weight = round(w_m, 3)
    else:
        used_probs = list(raw_probs)

    sp_active = bool(super_przewaga and mkt == "ml" and len(used_probs) == 2 and exact_tiebreak_probs is not None)
    if sp_active and exact_tiebreak_probs is not None:
        # Scale tiebreak probs consistently when Bayesian shrink shifts ML probability
        scale_h = used_probs[0] / max(raw_probs[0], 1e-6)
        scale_a = used_probs[1] / max(raw_probs[1], 1e-6)
        p32 = float(np.clip(float(exact_tiebreak_probs[0]) * scale_h, 0.0, used_probs[0]))
        p23 = float(np.clip(float(exact_tiebreak_probs[1]) * scale_a, 0.0, used_probs[1]))
        sp_h, sp_a = super_przewaga_probs(used_probs[0], used_probs[1], p32, p23)
        eval_probs = [sp_h, sp_a]
    else:
        eval_probs = list(used_probs)

    m_rd = rd_kelly_multiplier(rd_sum)
    # Prevent silent +17.6% Kelly stake inflation when model_mode is renamed (v9/v10) without live boxscores
    m_mode = 0.85 if (model_mode == "Core_MatchOnly" or not has_live_boxscore) else 1.00
    m_mkt = MARKET_KELLY_MULT[mkt]
    m_shock = 0.80 if has_shock else 1.00
    min_ev = MARKET_MIN_EV[mkt]
    max_single = MARKET_MAX_BET_PCT[mkt]
    rem_match_cap = max(0.0, float(per_match_cap_pct) - float(existing_match_exposure_pct))

    rows: List[Dict[str, Any]] = []
    for idx, (lbl, p_raw, p_base, p_ev, o_opt, q_opt) in enumerate(
        zip(labels, raw_probs, used_probs, eval_probs, odds, q_mkt)
    ):
        if o_opt is None or not math.isfinite(float(o_opt)) or float(o_opt) <= 1.0:
            continue
        o_raw = float(o_opt)
        o_eff = effective_odds(o_raw, tax_rate=tax_rate)
        fair_o = 1.0 / p_ev
        ev = p_ev * o_eff - 1.0
        edge_raw = p_ev - (1.0 / o_eff)
        edge_vs_mkt = (p_ev - float(q_opt)) if q_opt is not None else None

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
        if shrink_m == "bayesian" and model_weight is not None:
            flags.append(f"BAYESIAN_SHRINK(w={model_weight:.2f})")
        if sp_active:
            flags.append("SUPER_PRZEWAGA_2_0")

        if ev > DEFAULT_EV_HOLD_THRESHOLD:
            f_stake = 0.0
            action = "HOLD_CHECK_LINEUPS"
        elif ev >= min_ev and o_eff < MIN_EFF_ODDS_FOR_BET:
            flags.append("MIN_ODDS_GUARD(<1.25)")
            f_stake = 0.0
            action = "PASS"
        elif ev >= min_ev and f_full > 0.0:
            m_trap = 1.0
            if mkt in ("ml", "hcp_m15", "hcp_m25") and p_ev >= 0.76:
                mkt_div_trap = edge_vs_mkt is not None and edge_vs_mkt > 0.05
                if favorite_trap_risk or rd_sum > 110.0 or mkt_div_trap:
                    m_trap = 0.50
                    flags.append("FAVORITE_TRAP_GUARD(sprawdź +2.5/+1.5 seta lub O 3.5s)")
            m_slope = 1.0
            if mkt == "ou" and ou_density_info and ou_density_info.get("zone") == "steep_slope":
                m_slope = float(ou_density_info.get("kelly_mult", 0.85))
                flags.append(f"OU_STEEP_SLOPE(f={ou_density_info.get('density')})")
            f_adj = float(kelly_frac) * m_rd * m_mode * m_mkt * m_shock * m_trap * m_slope * f_full
            f_stake = min(f_adj, max_single * m_trap, rem_match_cap)
            action = "BET" if f_stake > 1e-5 else "CAP_REACHED"
        else:
            f_stake = 0.0
            action = "PASS"

        stake_u = round(f_stake * float(bankroll), 2)
        potential_payout = stake_u * o_eff
        split_coupons = 1
        if potential_payout > HIGH_WIN_TAX_THRESHOLD_PLN:
            split_coupons = int(math.ceil(potential_payout / 2275.0))
            flags.append(f"HIGH_WIN_TAX_10PCT(>2280: rozbij na {split_coupons} kup.)")

        sp_cmp: Optional[Dict[str, float]] = None
        if mkt == "ml" and exact_tiebreak_probs is not None:
            p_sp_side = p_ev if sp_active else (
                super_przewaga_probs(p_base, 1.0 - p_base, exact_tiebreak_probs[0], exact_tiebreak_probs[1])[0]
                if idx == 0
                else super_przewaga_probs(1.0 - p_base, p_base, exact_tiebreak_probs[0], exact_tiebreak_probs[1])[1]
            )
            sp_cmp = {
                "ev_betclic_0_pct": round((p_base * o_raw - 1.0) * 100.0, 2),
                "ev_betclic_6_pct": round((p_base * o_raw * 0.94 - 1.0) * 100.0, 2),
                "ev_superbet_12_sp_pct": round((p_sp_side * o_raw * 0.88 - 1.0) * 100.0, 2),
            }

        rows.append(
            {
                "selection": str(lbl),
                "p_model": round(p_ev, 4),
                "p_model_raw": round(p_raw, 4),
                "fair_odds": round(fair_o, 3),
                "min_odds": min_playable_odds(p_ev, market=mkt, tax_rate=tax_rate),
                "p_market_devig": round(float(q_opt), 4) if q_opt is not None else None,
                "odds_raw": round(o_raw, 3),
                "odds_eff": round(o_eff, 4),
                "ev_pct": round(ev * 100.0, 2),
                "edge_raw_pp": round(edge_raw * 100.0, 2),
                "edge_vs_mkt_pp": round(edge_vs_mkt * 100.0, 2) if edge_vs_mkt is not None else None,
                "kelly_full_pct": round(f_full * 100.0, 2),
                "stake_pct": round(f_stake * 100.0, 2),
                "stake_units": stake_u,
                "split_coupons": split_coupons,
                "sp_comparison": sp_cmp,
                "action": action,
                "flags": flags,
            }
        )

    return {
        "market": mkt,
        "devig_method": devig_method,
        "vig_pct": vig_pct,
        "tax_rate": float(tax_rate),
        "kelly_frac": float(kelly_frac),
        "shrink_mode": shrink_m,
        "model_weight": model_weight,
        "super_przewaga": sp_active,
        "ou_density": ou_density_info,
        "multipliers": {
            "m_rd": round(m_rd, 4),
            "m_mode": round(m_mode, 4),
            "m_market": round(m_mkt, 4),
            "m_shock": round(m_shock, 4),
            "min_ev_pct": round(min_ev * 100.0, 2),
        },
        "selections": rows,
    }


def price_ako(
    legs: Sequence[Dict[str, Any]],
    promo_preset: str = "totalbet_ako_0",
    bankroll: float = 100.0,
    kelly_frac: float = DEFAULT_KELLY_FRAC,
    max_ako_pct: float = DEFAULT_AKO_MAX_PCT,
) -> Dict[str, Any]:
    """
    Evaluate a multi-leg Polish AKO coupon with strict Auditor guardrails:
      1. Zero correlated legs (blocks duplicate `match_id`).
      2. Checks Polish promo qualification (min legs & min leg odds).
      3. Blocks negative-EV legs (`EV_0% < -0.5%`) to prevent calibration-error amplification.
      4. Variance-shrunk RD-Kelly capped at `max_ako_pct` (1.0%) + 2280 PLN split warning.
    """
    if len(legs) < 2:
        raise ValueError("Kupon AKO wymaga co najmniej 2 zdarzeń z różnych meczów.")
    preset_key = str(promo_preset or "totalbet_ako_0").strip().lower()
    preset = AKO_PROMO_PRESETS.get(preset_key, AKO_PROMO_PRESETS["totalbet_ako_0"])

    flags: List[str] = []
    match_ids = [str(l.get("match_id") or "") for l in legs]
    has_dup_match = len(set(match_ids)) < len(match_ids)
    if has_dup_match:
        flags.append("BLOCKED_CORRELATED_LEGS: każdy typ na AKO musi pochodzić z innego meczu")

    min_legs = int(preset["min_legs"])
    min_leg_odds = float(preset["min_leg_odds"])
    qualifies = (len(legs) >= min_legs) and all(float(l["odds_raw"]) >= min_leg_odds for l in legs)
    eff_tax = float(preset["tax_rate"]) if qualifies else DEFAULT_TAX_RATE

    bonus_mult = 1.0
    if qualifies and preset["bonus_tiers"]:
        for req_n, mult in sorted(preset["bonus_tiers"].items()):
            if len(legs) >= int(req_n):
                bonus_mult = float(mult)
    if not qualifies:
        flags.append(
            f"PROMO_UNQUALIFIED: wymaga ≥{min_legs} zdarzeń po kursie ≥{min_leg_odds:.2f} (naliczono podatek 12%)"
        )

    p_ako = 1.0
    o_raw_ako = 1.0
    m_rd_prod = 1.0
    neg_ev_legs = 0
    leg_rows: List[Dict[str, Any]] = []
    for l in legs:
        p_i = float(np.clip(float(l["p_model"]), 1e-6, 1.0 - 1e-6))
        o_i = float(l["odds_raw"])
        if o_i <= 1.0:
            raise ValueError(f"Kurs nogi AKO musi być > 1.0, otrzymano {o_i}")
        rd_i = float(l.get("rd_sum", 102.0))
        ev0_i = p_i * o_i - 1.0
        ev12_i = p_i * (o_i * 0.88) - 1.0
        if ev0_i < -0.005:
            neg_ev_legs += 1
        p_ako *= p_i
        o_raw_ako *= o_i
        m_rd_prod *= rd_kelly_multiplier(rd_i)
        leg_rows.append(
            {
                "match_id": str(l.get("match_id") or ""),
                "label": str(l.get("label") or l.get("selection") or ""),
                "p_model": round(p_i, 4),
                "odds_raw": round(o_i, 3),
                "ev_0_pct": round(ev0_i * 100.0, 2),
                "ev_12_pct": round(ev12_i * 100.0, 2),
                "qualifies_odds": o_i >= min_leg_odds,
            }
        )

    if neg_ev_legs > 0:
        flags.append(f"NEGATIVE_EV_LEG({neg_ev_legs}): nie dokładaj nóg o ujemnym EV_0% do AKO")

    o_eff_ako = o_raw_ako * (1.0 - eff_tax) * bonus_mult
    ev_ako = p_ako * o_eff_ako - 1.0
    ev_ako_12 = p_ako * (o_raw_ako * 0.88) - 1.0
    f_full = (ev_ako / (o_eff_ako - 1.0)) if (ev_ako > 0.0 and o_eff_ako > 1.001) else 0.0
    m_rd_ako = float(m_rd_prod ** (1.0 / math.sqrt(len(legs))))

    if has_dup_match:
        action = "BLOCKED_CORRELATED"
        f_stake = 0.0
    elif neg_ev_legs > 0:
        action = "HOLD_NEGATIVE_EV_LEG"
        f_stake = 0.0
    elif ev_ako > 0.35:
        flags.append("HOLD_CHECK_LINEUPS")
        action = "HOLD_CHECK_LINEUPS"
        f_stake = 0.0
    elif ev_ako >= 0.035 and f_full > 0.0:
        f_adj = float(kelly_frac) * 0.50 * m_rd_ako * f_full
        f_stake = min(f_adj, float(max_ako_pct))
        action = "BET_AKO" if f_stake > 1e-5 else "PASS"
    else:
        action = "PASS"
        f_stake = 0.0

    stake_u = round(f_stake * float(bankroll), 2)
    pot_payout = stake_u * o_eff_ako
    split_coupons = 1
    if pot_payout > HIGH_WIN_TAX_THRESHOLD_PLN:
        split_coupons = int(math.ceil(pot_payout / 2275.0))
        flags.append(f"HIGH_WIN_TAX_10PCT(>2280: rozbij na {split_coupons} kup.)")

    log_growth = 0.0
    if f_stake > 0.0 and (1.0 + f_stake * (o_eff_ako - 1.0)) > 0.0 and (1.0 - f_stake) > 0.0:
        log_growth = p_ako * math.log(1.0 + f_stake * (o_eff_ako - 1.0)) + (1.0 - p_ako) * math.log(1.0 - f_stake)

    avg_single_ev12 = float(np.mean([r["ev_12_pct"] for r in leg_rows]))
    return {
        "promo_preset": preset_key,
        "promo_label": preset["label"],
        "qualifies_promo": qualifies,
        "eff_tax_rate": round(eff_tax, 4),
        "bonus_mult": round(bonus_mult, 3),
        "n_legs": len(legs),
        "p_ako": round(p_ako, 4),
        "fair_odds_ako": round(1.0 / max(p_ako, 1e-6), 2),
        "odds_raw_ako": round(o_raw_ako, 3),
        "odds_eff_ako": round(o_eff_ako, 3),
        "ev_ako_pct": round(ev_ako * 100.0, 2),
        "ev_ako_12_pct": round(ev_ako_12 * 100.0, 2),
        "avg_single_ev12_pct": round(avg_single_ev12, 2),
        "expected_log_growth_bps": round(log_growth * 10000.0, 2),
        "stake_pct": round(f_stake * 100.0, 2),
        "stake_units": stake_u,
        "split_coupons": split_coupons,
        "action": action,
        "flags": flags,
        "legs": leg_rows,
    }
