r"""
Production CLI for PL_M 2026-27 Upcoming Forecasts & Live Pre-Match Star-Absence Shocks.

Stage 3 upgrades:
  - Automatically resolves Stage 3 live (`outputs/stage3/live/`) or Stage 3 base
    forecasts, with clean fallback to Stage 2 artifacts.
  - Supports named-player lookup (`--home-absent "player:Wilfredo Leon"` or `"Wilfredo Leon"`),
    recalibrated role presets (`top1`, `top1_dominant`, `top1_balanced`, `top2`, `setter`,
    `opposite`, `oh`, `starter`, `libero`), and automatic double-counting guard.
  - Passes combined rating RD (`rd_rss`) into `CoherentBo5SetModel` AND recomputes
    `tp_mu3..5` via serialized `ThreeModalTotalPointsModel` after applying any shock.

Examples:
  .venv\Scripts\python.exe -m src.stage2.predict_upcoming --next-n 10
  .venv\Scripts\python.exe -m src.stage2.predict_upcoming --home Zawiercie --away Warszawa --home-absent top1_dominant
  .venv\Scripts\python.exe -m src.stage2.predict_upcoming --home Lublin --home-absent "player:Wilfredo Leon"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.stage2.coldstart_shock import SHOCK_PRESETS_LOGIT, PreMatchShockAdjuster
from src.stage2.data_loader import PROJECT_ROOT
from src.stage2.metrics import gaussian_mixture_cdf, gaussian_mixture_quantile
from src.stage2.set_model import CoherentBo5SetModel
from src.stage2.total_points_model import ThreeModalTotalPointsModel

STAGE2_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage2"
STAGE3_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage3"
STAGE3_LIVE_DIR = STAGE3_OUTPUT_DIR / "live"

# Preserved legacy constants for Stage 2 tests
OUTPUT_DIR = STAGE2_OUTPUT_DIR
UPCOMING_PARQUET = STAGE2_OUTPUT_DIR / "pl_m_2026_27_upcoming_predictions.parquet"
PROD_ARTIFACTS_JSON = STAGE2_OUTPUT_DIR / "production_artifacts.json"


def resolve_forecast_paths(use_live: bool = True, prefer_stage3: bool = True) -> Tuple[Path, Path]:
    """Resolve active upcoming parquet and production_artifacts.json cleanly."""
    if prefer_stage3:
        s3_art = STAGE3_OUTPUT_DIR / "production_artifacts.json"
        if use_live and (STAGE3_LIVE_DIR / "pl_m_2026_27_live_predictions.parquet").exists():
            pq = STAGE3_LIVE_DIR / "pl_m_2026_27_live_predictions.parquet"
            art = s3_art if s3_art.exists() else PROD_ARTIFACTS_JSON
            return pq, art
        if (STAGE3_OUTPUT_DIR / "pl_m_2026_27_upcoming_predictions.parquet").exists():
            pq = STAGE3_OUTPUT_DIR / "pl_m_2026_27_upcoming_predictions.parquet"
            art = s3_art if s3_art.exists() else PROD_ARTIFACTS_JSON
            return pq, art
    return UPCOMING_PARQUET, PROD_ARTIFACTS_JSON


def load_upcoming_and_models(
    use_live: bool = True,
    prefer_stage3: bool = True,
) -> Tuple[pd.DataFrame, CoherentBo5SetModel, Optional[ThreeModalTotalPointsModel]]:
    pq_path, art_path = resolve_forecast_paths(use_live=use_live, prefer_stage3=prefer_stage3)
    df = pd.read_parquet(pq_path)
    art = json.loads(art_path.read_text(encoding="utf-8"))
    sm_cfg = art.get("final_set_models", {}).get("PL_M", {})
    set_model = CoherentBo5SetModel.from_dict(sm_cfg)
    tp_dict = art.get("total_points_model")
    tp_model = ThreeModalTotalPointsModel.from_dict(tp_dict) if isinstance(tp_dict, dict) else None
    return df, set_model, tp_model


def load_upcoming_and_set_model() -> Tuple[pd.DataFrame, CoherentBo5SetModel]:
    """Legacy 2-tuple loader preserved for backward compatibility with Stage 2 QA tests."""
    df, set_model, _ = load_upcoming_and_models(use_live=False, prefer_stage3=False)
    return df, set_model


def apply_shock_to_row(
    row: pd.Series,
    set_model: CoherentBo5SetModel,
    home_absent: Optional[List[str]] = None,
    away_absent: Optional[List[str]] = None,
    gender: str = "M",
    tp_model: Optional[ThreeModalTotalPointsModel] = None,
    allow_top1_opposite_stack: bool = False,
) -> Dict[str, object]:
    """
    Apply calibrated pre-match absence shock to a single upcoming fixture row,
    returning 100% probabilistically coherent updated 1C markets (1/2, ±1.5, 3:0..0:3, Total Points).
    When `tp_model` is provided, recomputes conditional `tp_mu3..5` with post-shock `p_home`.
    """
    adjuster = PreMatchShockAdjuster(gender=gender)
    p_base = float(row["p_home"])
    p_adj, delta_logit = adjuster.adjust_match_prob(
        p_base,
        home_absent,
        away_absent,
        allow_top1_opposite_stack=allow_top1_opposite_stack,
    )

    hca_l = np.array([float(row["core_hca_logit"])], dtype=np.float64)
    rd_rss_arr: Optional[np.ndarray] = None
    if "core_home_rd" in row.index and "core_away_rd" in row.index:
        hrd = float(row["core_home_rd"])
        ard = float(row["core_away_rd"])
        if math.isfinite(hrd) and math.isfinite(ard):
            rd_rss_arr = np.array([math.hypot(hrd, ard)], dtype=np.float64)

    res_set = set_model.predict_from_match_prob(
        np.array([p_adj], dtype=np.float64),
        hca_match_logit=hca_l,
        rd_rss=rd_rss_arr,
    )

    p_h = float(res_set["p_home"][0])
    p_ex = res_set["p_exact"][0]
    w = np.array([[res_set["p_3sets"][0], res_set["p_4sets"][0], res_set["p_5sets"][0]]], dtype=np.float64)

    if tp_model is not None:
        row_df = pd.DataFrame([row.to_dict()])
        if "gender" not in row_df.columns:
            row_df["gender"] = gender
        if "country" not in row_df.columns:
            row_df["country"] = "PL"
        if "division_tier" not in row_df.columns:
            row_df["division_tier"] = 1
        if "is_post_covid" not in row_df.columns:
            row_df["is_post_covid"] = 1
        avg_pps = (
            np.array([float(row["avg_pts_per_set_ewma"])], dtype=np.float64)
            if "avg_pts_per_set_ewma" in row.index and pd.notna(row["avg_pts_per_set_ewma"])
            else None
        )
        mu, sd = tp_model.predict_mu_sd(row_df, np.array([p_h], dtype=np.float64), avg_pps=avg_pps)
    else:
        mu = np.array([[float(row["tp_mu3"]), float(row["tp_mu4"]), float(row["tp_mu5"])]], dtype=np.float64)
        sd = np.array([[float(row["tp_sd3"]), float(row["tp_sd4"]), float(row["tp_sd5"])]], dtype=np.float64)

    tp_mean = float(np.sum(w * mu))
    tp_med = float(gaussian_mixture_quantile(0.50, w, mu, sd)[0])
    tp_q25 = float(gaussian_mixture_quantile(0.25, w, mu, sd)[0])
    tp_q75 = float(gaussian_mixture_quantile(0.75, w, mu, sd)[0])
    p_o175 = float(1.0 - gaussian_mixture_cdf(np.array([175.5]), w, mu, sd)[0])
    p_o180 = float(1.0 - gaussian_mixture_cdf(np.array([180.5]), w, mu, sd)[0])
    p_o185 = float(1.0 - gaussian_mixture_cdf(np.array([185.5]), w, mu, sd)[0])

    return {
        "delta_shock_logit": round(delta_logit, 4),
        "p_home": round(p_h, 4),
        "p_away": round(1.0 - p_h, 4),
        "fair_odds_home": round(1.0 / p_h, 3),
        "fair_odds_away": round(1.0 / (1.0 - p_h), 3),
        "p_home_m15": round(float(res_set["p_home_m15"][0]), 4),
        "fair_odds_home_m15": round(1.0 / max(float(res_set["p_home_m15"][0]), 1e-4), 3),
        "p_away_m15": round(float(res_set["p_away_m15"][0]), 4),
        "fair_odds_away_m15": round(1.0 / max(float(res_set["p_away_m15"][0]), 1e-4), 3),
        "p_3_0": round(float(p_ex[0]), 4),
        "p_3_1": round(float(p_ex[1]), 4),
        "p_3_2": round(float(p_ex[2]), 4),
        "p_2_3": round(float(p_ex[3]), 4),
        "p_1_3": round(float(p_ex[4]), 4),
        "p_0_3": round(float(p_ex[5]), 4),
        "tp_w3": float(w[0, 0]),
        "tp_w4": float(w[0, 1]),
        "tp_w5": float(w[0, 2]),
        "tp_mu3": round(float(mu[0, 0]), 3),
        "tp_mu4": round(float(mu[0, 1]), 3),
        "tp_mu5": round(float(mu[0, 2]), 3),
        "tp_sd3": round(float(sd[0, 0]), 3),
        "tp_sd4": round(float(sd[0, 1]), 3),
        "tp_sd5": round(float(sd[0, 2]), 3),
        "tp_mean": round(tp_mean, 2),
        "tp_median": round(tp_med, 2),
        "tp_iqr_low": round(tp_q25, 2),
        "tp_iqr_high": round(tp_q75, 2),
        "p_over_175_5": round(p_o175, 4),
        "p_over_180_5": round(p_o180, 4),
        "p_over_185_5": round(p_o185, 4),
        "warnings": list(adjuster.last_warnings),
        "resolved_tags": list(adjuster.last_resolved),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PlusLiga 2026-27 Forecast & Shock CLI (Stage 3)")
    parser.add_argument("--next-n", type=int, default=10, help="Show next N scheduled matches")
    parser.add_argument("--date", type=str, default=None, help="Filter by exact match date YYYY-MM-DD")
    parser.add_argument("--match-id", type=str, default=None, help="Exact match_id to inspect")
    parser.add_argument("--home", type=str, default=None, help="Substring match on home team")
    parser.add_argument("--away", type=str, default=None, help="Substring match on away team")
    parser.add_argument("--no-live", action="store_true", help="Read base upcoming parquet instead of live/")
    parser.add_argument("--stage2", action="store_true", help="Force legacy Stage 2 forecasts")
    parser.add_argument(
        "--home-absent",
        type=str,
        default="",
        help=f"Comma-separated absence tags or 'player:<Name>' ({','.join(sorted(SHOCK_PRESETS_LOGIT['M'].keys()))})",
    )
    parser.add_argument(
        "--away-absent",
        type=str,
        default="",
        help=f"Comma-separated absence tags or 'player:<Name>' ({','.join(sorted(SHOCK_PRESETS_LOGIT['M'].keys()))})",
    )
    args = parser.parse_args()

    df, set_model, tp_model = load_upcoming_and_models(
        use_live=not args.no_live, prefer_stage3=not args.stage2
    )
    sub = df.copy()
    if args.match_id:
        sub = sub.loc[sub["match_id"] == args.match_id]
    if args.date:
        sub = sub.loc[sub["date"] == args.date]
    if args.home:
        sub = sub.loc[sub["home_team"].str.contains(args.home, case=False, na=False)]
    if args.away:
        sub = sub.loc[sub["away_team"].str.contains(args.away, case=False, na=False)]

    if not any([args.match_id, args.date, args.home, args.away]):
        sub = sub.head(args.next_n)

    if len(sub) == 0:
        print("No matching upcoming PL_M 2026-27 fixtures found.")
        return

    home_abs = [t.strip() for t in args.home_absent.split(",") if t.strip()]
    away_abs = [t.strip() for t in args.away_absent.split(",") if t.strip()]
    has_shock = bool(home_abs or away_abs)

    for _, row in sub.iterrows():
        print("=" * 88)
        print(f"{row['date']} {row.get('time', '') or ''} | {row['home_team']} vs {row['away_team']} [{row['match_id']}]")
        print(
            f"  Mode: {row['model_mode']} | Ratings: {row['core_home_rating']:.1f} vs {row['core_away_rating']:.1f} "
            f"| RD_sum: {row['uncertainty_rd_sum']:.1f}"
        )
        print(
            f"  BASE  1/2: {row['p_home']*100:5.1f}% / {row['p_away']*100:5.1f}% "
            f"(Fair {row['fair_odds_home']:.2f} / {row['fair_odds_away']:.2f}) | "
            f"-1.5: {row['p_home_m15']*100:4.1f}% / {row['p_away_m15']*100:4.1f}%"
        )
        print(
            f"  BASE  Sets: 3:0 {row['p_3_0']*100:4.1f}% | 3:1 {row['p_3_1']*100:4.1f}% | 3:2 {row['p_3_2']*100:4.1f}% | "
            f"2:3 {row['p_2_3']*100:4.1f}% | 1:3 {row['p_1_3']*100:4.1f}% | 0:3 {row['p_0_3']*100:4.1f}%"
        )
        print(
            f"  BASE  Total Pts: mean {row['tp_mean']:.1f} | med {row['tp_median']:.1f} "
            f"(IQR {row['tp_iqr_low']:.1f}-{row['tp_iqr_high']:.1f}) | "
            f"P(>175.5)={row['p_over_175_5']*100:4.1f}% | P(>180.5)={row['p_over_180_5']*100:4.1f}% | P(>185.5)={row['p_over_185_5']*100:4.1f}%"
        )
        if has_shock:
            adj = apply_shock_to_row(row, set_model, home_abs, away_abs, gender="M", tp_model=tp_model)
            for w_msg in adj.get("warnings", []):
                print(f"  [WARNING] {w_msg}")
            print(
                f"  >>> SHOCK APPLIED (home_absent={home_abs}, away_absent={away_abs}, "
                f"d_logit={adj['delta_shock_logit']:+.3f}):"
            )
            print(
                f"  SHOCK 1/2: {adj['p_home']*100:5.1f}% / {adj['p_away']*100:5.1f}% "
                f"(Fair {adj['fair_odds_home']:.2f} / {adj['fair_odds_away']:.2f}) | "
                f"-1.5: {adj['p_home_m15']*100:4.1f}% / {adj['p_away_m15']*100:4.1f}%"
            )
            print(
                f"  SHOCK Sets: 3:0 {adj['p_3_0']*100:4.1f}% | 3:1 {adj['p_3_1']*100:4.1f}% | 3:2 {adj['p_3_2']*100:4.1f}% | "
                f"2:3 {adj['p_2_3']*100:4.1f}% | 1:3 {adj['p_1_3']*100:4.1f}% | 0:3 {adj['p_0_3']*100:4.1f}%"
            )
            print(
                f"  SHOCK Total Pts: mean {adj['tp_mean']:.1f} | med {adj['tp_median']:.1f} "
                f"(IQR {adj['tp_iqr_low']:.1f}-{adj['tp_iqr_high']:.1f}) | "
                f"P(>175.5)={adj['p_over_175_5']*100:4.1f}% | P(>180.5)={adj['p_over_180_5']*100:4.1f}% | P(>185.5)={adj['p_over_185_5']*100:4.1f}%"
            )


if __name__ == "__main__":
    main()
