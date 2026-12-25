"""
Core Application Service Layer wrapping the verified Stage 3 Python engine (`src/stage2/*`).

Architectural invariants enforced:
  1. ZERO writes to `data_clean/` or `outputs/stage2/`.
  2. All writes to `data_live/` and `outputs/stage3/live/` are serialized via a global `threading.Lock`.
  3. 100% 1C probabilistic coherence: no manual probability editing; all updates go through
     `run_pl_m_live_update()` or `apply_shock_to_row()`.
  4. Default Polish betting tax `12%` (`tax_rate=0.12`) with explicit `0%` toggle and full risk alerts.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.ai_analyzer import MatchAiAnalyzer
from app.ai_insights_store import (
    DEFAULT_AI_CALIBRATION_STATE_PATH,
    DEFAULT_AI_INSIGHTS_PATH,
    DEFAULT_IT_AI_INSIGHTS_PATH,
    append_ai_insight,
    build_ai_badge,
    build_compact_bundle_insight,
    evaluate_paired_ai_ab,
    read_ai_insights_latest,
    read_calibration_state,
    write_calibration_state,
)
from app.coherent_overlay import compute_coherent_overlay, project_1c_to_target_prob
from app.external_data_store import (
    DEFAULT_EXTERNAL_CUPS_PATH,
    DEFAULT_PREMATCH_LINEUPS_PATH,
    DEFAULT_TEAM_STATS_PATH,
    all_external_live_paths,
    compute_deterministic_cup_fatigue,
    read_external_cups_latest,
    read_prematch_lineups_latest,
    read_set_scores_backfill,
    read_team_stats_latest,
)
from app.post_match_recaps import (
    build_post_match_diagnostics,
    build_team_recap_memory,
    merge_recap,
    read_post_match_recaps_latest,
)
from app.stage9_consensus import compute_stage9_consensus_for_upcoming
from app.stage9_models.glicko2_v2 import TOTAL_POINTS_MODEL_V10
from app.persistence import LivePersistenceSync
from app.runtime_paths import ensure_portable_project_root
from app.schemas import (
    AiRefreshRequest,
    AkoPriceRequest,
    ClosingOddsRequest,
    LiveResultRequest,
    LogBetRequest,
    OuRequest,
    PriceRequest,
    ShockRequest,
)

ensure_portable_project_root()

logger = logging.getLogger("volleyball_app.service")
from src.stage2.bet_ledger import (
    DEFAULT_LEDGER_PATH,
    log_bet as engine_log_bet,
    open_match_exposure_pct,
    read_ledger,
    report_ledger,
    set_closing_odds as engine_set_closing_odds,
    settle_bets as engine_settle_bets,
)
from src.stage2.betting_math import (
    DEFAULT_EV_ANOMALY_THRESHOLD,
    DEFAULT_KELLY_FRAC,
    DEFAULT_PER_MATCH_CAP,
    DEFAULT_TAX_RATE,
    MARKET_KELLY_MULT,
    MARKET_MAX_BET_PCT,
    MARKET_MIN_EV,
    bayesian_shrink_probs,
    devig_odds,
    dynamic_ou_probs,
    ou_line_density,
    price_ako,
    price_market,
)
from src.stage2.core_models import (
    CoreConfig,
    Glicko2ContinuousMargin,
    _apply_calibrator,
    _sigmoid_arr,
)
from src.stage2.coldstart_shock import (
    SHOCK_PRESETS_LOGIT,
    _load_prior_season_player_shock_index,
    _normalize_player_query,
)
from src.stage2.it_live_store import DEFAULT_IT_LIVE_RESULTS_PATH
from src.stage2.live_store import (
    DEFAULT_LIVE_RESULTS_PATH,
    append_live_result,
    combined_live_sha256,
    file_sha256,
    load_pl_m_with_live_overlay,
    read_live_records,
)
from src.stage2.live_update import (
    LIVE_OUTPUT_DIR,
    STAGE3_DIR,
    load_stage3_production_artifacts,
    run_pl_m_live_update,
)
from src.stage2.predict_upcoming import apply_shock_to_row
from src.stage2.set_model import CoherentBo5SetModel, compute_causal_seasonal_sweep_bias
from src.stage2.total_points_model import ThreeModalTotalPointsModel

EXACT_COLS: Tuple[Tuple[str, str], ...] = (
    ("3:0", "p_3_0"),
    ("3:1", "p_3_1"),
    ("3:2", "p_3_2"),
    ("2:3", "p_2_3"),
    ("1:3", "p_1_3"),
    ("0:3", "p_0_3"),
)

PRESET_LABELS_PL: Dict[str, str] = {
    "top1": "Lider zespołu (Top 1)",
    "top1_dominant": "Dominujący lider (>=22% pkt)",
    "top1_balanced": "Lider zbalansowanego składu",
    "top2": "Drugi punktujący (Top 2)",
    "setter": "Rozgrywający (S)",
    "opposite": "Atakujący (OP)",
    "oh": "Przyjmujący (OH)",
    "starter": "Zawodnik szóstkowy",
    "libero": "Libero (L)",
}


def _py(val: Any) -> Any:
    """Convert numpy/pandas values cleanly to JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, dict):
        return {str(k): _py(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_py(v) for v in val]
    return val


def _r(val: Any, ndigits: int = 4) -> Optional[float]:
    v = _py(val)
    if v is None:
        return None
    return round(float(v), ndigits)


def _rd_confidence_label(rd_sum: float) -> str:
    if rd_sum < 109.0:
        return "Wysoka"
    if rd_sum <= 115.0:
        return "Średnia"
    return "Podwyższone RD"


def _compute_plusliga_points(sets_for: int, sets_against: int) -> int:
    if sets_for == 3 and sets_against in (0, 1):
        return 3
    if sets_for == 3 and sets_against == 2:
        return 2
    if sets_for == 2 and sets_against == 3:
        return 1
    return 0


@dataclass
class AppConfig:
    stage3_dir: Path = field(default_factory=lambda: STAGE3_DIR)
    live_output_dir: Path = field(default_factory=lambda: LIVE_OUTPUT_DIR)
    live_results_path: Path = field(default_factory=lambda: DEFAULT_LIVE_RESULTS_PATH)
    ledger_path: Path = field(default_factory=lambda: DEFAULT_LEDGER_PATH)
    ai_insights_path: Path = field(default_factory=lambda: DEFAULT_AI_INSIGHTS_PATH)
    ai_calibration_state_path: Path = field(default_factory=lambda: DEFAULT_AI_CALIBRATION_STATE_PATH)
    app_pin: Optional[str] = None
    persistence: LivePersistenceSync = field(default_factory=LivePersistenceSync.from_env)

    @classmethod
    def from_env(cls) -> "AppConfig":
        pin = (os.environ.get("APP_PIN") or "").strip() or None
        stage3_dir = Path(os.environ.get("APP_STAGE3_DIR", str(STAGE3_DIR)))
        live_output_dir = Path(os.environ.get("APP_LIVE_OUTPUT_DIR", str(LIVE_OUTPUT_DIR)))
        live_results_path = Path(os.environ.get("APP_LIVE_RESULTS_PATH", str(DEFAULT_LIVE_RESULTS_PATH)))
        ledger_path = Path(os.environ.get("APP_LEDGER_PATH", str(DEFAULT_LEDGER_PATH)))
        ai_insights_path = Path(os.environ.get("APP_AI_INSIGHTS_PATH", str(DEFAULT_AI_INSIGHTS_PATH)))
        ai_cal_path = Path(
            os.environ.get("APP_AI_CALIBRATION_STATE_PATH", str(DEFAULT_AI_CALIBRATION_STATE_PATH))
        )
        return cls(
            stage3_dir=stage3_dir,
            live_output_dir=live_output_dir,
            live_results_path=live_results_path,
            ledger_path=ledger_path,
            ai_insights_path=ai_insights_path,
            ai_calibration_state_path=ai_cal_path,
            app_pin=pin,
            persistence=LivePersistenceSync.from_env(),
        )


class VolleyballAppService:
    """Thread-safe production service layer for PlusLiga 2026-27 Stage 3 forecasts & ops."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig.from_env()
        self._write_lock = threading.Lock()
        self._cache_lock = threading.Lock()

        self._core_cfg: Optional[CoreConfig] = None
        self._cal_params: Optional[Dict[str, Any]] = None
        self._set_model: Optional[CoherentBo5SetModel] = None
        self._tp_model: Optional[ThreeModalTotalPointsModel] = None
        self._upcoming_df: Optional[pd.DataFrame] = None
        self._ratings_df: Optional[pd.DataFrame] = None
        self._team_stats: Dict[str, Dict[str, Any]] = {}
        self._h2h_index: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._club_map: Dict[str, str] = {}
        self._model_accuracy: Dict[str, Any] = {}
        self._player_catalog: Optional[List[Dict[str, Any]]] = None
        self._startup_sync_info: Dict[str, Any] = {}
        self._ai_insights: Dict[str, Dict[str, Any]] = {}
        self._ai_calibration_state: Dict[str, Any] = read_calibration_state(self.config.ai_calibration_state_path)
        self._ai_analyzer: Optional[MatchAiAnalyzer] = None
        self._prematch_lineups: Dict[str, Dict[str, Any]] = {}
        self._external_cups: Dict[str, Dict[str, Any]] = {}
        self._team_box_stats: Dict[str, Dict[str, Any]] = {}
        self._settled_results_2026_27: Dict[str, Dict[str, Any]] = {}
        self._recap_diagnostics: Dict[str, Dict[str, Any]] = {}
        self._stage9_consensus: Dict[str, Dict[str, Any]] = {}

    def initialize(self) -> None:
        """Startup initialization: pull remote live files if configured, ensure fresh forecasts, warm cache."""
        with self._write_lock:
            self._startup_sync_info = self.config.persistence.pull_on_startup(
                [
                    self.config.live_results_path,
                    DEFAULT_IT_LIVE_RESULTS_PATH,
                    self.config.ledger_path,
                    self.config.ai_insights_path,
                    DEFAULT_IT_AI_INSIGHTS_PATH,
                    self.config.ai_calibration_state_path,
                    *all_external_live_paths(),
                ]
            )
            self._ai_insights = read_ai_insights_latest(self.config.ai_insights_path)
            self._ai_calibration_state = read_calibration_state(self.config.ai_calibration_state_path)
            self._prematch_lineups = read_prematch_lineups_latest(DEFAULT_PREMATCH_LINEUPS_PATH)
            self._external_cups = read_external_cups_latest(DEFAULT_EXTERNAL_CUPS_PATH)
            self._team_box_stats = read_team_stats_latest(DEFAULT_TEAM_STATS_PATH)
            cfg, art = load_stage3_production_artifacts(self.config.stage3_dir)
            self._core_cfg = cfg
            self._cal_params = art["pre_season_2026_27_pl_m_cal"]["glicko_cal"]
            self._set_model = CoherentBo5SetModel.from_dict(art["final_set_models"]["PL_M"])
            self._tp_model = ThreeModalTotalPointsModel.from_dict(TOTAL_POINTS_MODEL_V10)

            pq_path = self.config.live_output_dir / "pl_m_2026_27_live_predictions.parquet"
            rat_path = self.config.live_output_dir / "pl_m_2026_27_team_ratings.csv"
            needs_rerun = (not pq_path.exists()) or (not rat_path.exists())

            if not needs_rerun:
                last_audit = self._read_last_audit_entry()
                cur_sha = combined_live_sha256(self.config.live_results_path)
                if last_audit is None or last_audit.get("live_file_sha256") != cur_sha:
                    needs_rerun = True

            if needs_rerun:
                res = run_pl_m_live_update(
                    live_path=self.config.live_results_path,
                    stage3_dir=self.config.stage3_dir,
                    output_dir=self.config.live_output_dir,
                    write_outputs=True,
                )
                self._upcoming_df = res["upcoming"]
                self._ratings_df = res["ratings"]
            else:
                self._upcoming_df = pd.read_parquet(pq_path)
                self._ratings_df = pd.read_csv(rat_path)

            self._rebuild_historical_context()

    def _ensure_ready(self) -> None:
        if self._upcoming_df is None or self._ratings_df is None or self._set_model is None:
            self.initialize()

    def _read_audit_entries(self, limit: int = 20) -> List[Dict[str, Any]]:
        log_path = self.config.live_output_dir / "update_audit_log.jsonl"
        if not log_path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                try:
                    entries.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
        return entries[-limit:][::-1]

    def _read_last_audit_entry(self) -> Optional[Dict[str, Any]]:
        entries = self._read_audit_entries(limit=1)
        return entries[0] if entries else None

    def _rebuild_historical_context(self) -> None:
        """Compute strictly read-only team form (last 5, home/away splits, league points) and H2H."""
        played, _, overlay_info = load_pl_m_with_live_overlay(self.config.live_results_path)
        club_map = dict(overlay_info.get("club_map", {}))
        s26 = played.loc[played["season"] == "2026-27"].sort_values(["date", "match_id"])

        team_stats: Dict[str, Dict[str, Any]] = {}
        for cid, cname in club_map.items():
            tm = s26.loc[(s26["home_club_id"] == cid) | (s26["away_club_id"] == cid)]
            home_w = home_l = away_w = away_l = pts = sf_tot = sa_tot = 0
            recent: List[Dict[str, Any]] = []
            for r in tm.itertuples(index=False):
                is_h = str(r.home_club_id) == cid
                sf = int(r.home_sets if is_h else r.away_sets)
                sa = int(r.away_sets if is_h else r.home_sets)
                sf_tot += sf
                sa_tot += sa
                won = sf > sa
                pts += _compute_plusliga_points(sf, sa)
                if is_h:
                    if won:
                        home_w += 1
                    else:
                        home_l += 1
                else:
                    if won:
                        away_w += 1
                    else:
                        away_l += 1
                recent.append(
                    {
                        "date": str(r.date),
                        "venue": "D" if is_h else "W",
                        "opponent": str(r.away_team if is_h else r.home_team),
                        "score": f"{sf}:{sa}",
                        "result": "W" if won else "L",
                    }
                )
            last5 = recent[-5:]
            wins_tot = home_w + away_w
            team_stats[cid] = {
                "club_id": cid,
                "team": cname,
                "league_points": pts,
                "wins_s26": wins_tot,
                "sets_for_s26": sf_tot,
                "sets_against_s26": sa_tot,
                "home_record": f"{home_w}-{home_l}",
                "away_record": f"{away_w}-{away_l}",
                "form": [m["result"] for m in last5],
                "last5": list(reversed(last5)),
            }

        # Store chronological 2026-27 played slice for momentum sparkline trends
        self._s26_played_df = s26.copy()
        # Official league table rank (points -> wins -> set_ratio with sa==0 -> inf)
        ordered_table = sorted(
            team_stats.values(),
            key=lambda st: (
                int(st["league_points"]),
                int(st["wins_s26"]),
                float("inf") if int(st["sets_against_s26"]) == 0 and int(st["sets_for_s26"]) > 0 else (
                    int(st["sets_for_s26"]) / max(int(st["sets_against_s26"]), 1)
                ),
            ),
            reverse=True,
        )
        for trk, st in enumerate(ordered_table, start=1):
            st["table_rank"] = trk

        # Build all-time PlusLiga H2H index for pairs of 2026-27 clubs
        club_set = set(club_map.keys())
        h2h_pairs: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        pl_relevant = played.loc[
            played["home_club_id"].isin(club_set) & played["away_club_id"].isin(club_set)
        ].sort_values(["date", "match_id"])

        for r in pl_relevant.itertuples(index=False):
            hc = str(r.home_club_id)
            ac = str(r.away_club_id)
            key = (hc, ac) if hc < ac else (ac, hc)
            hs = int(r.home_sets)
            as_ = int(r.away_sets)
            h2h_pairs.setdefault(key, []).append(
                {
                    "date": str(r.date),
                    "season": str(r.season),
                    "home_club_id": hc,
                    "away_club_id": ac,
                    "home_team": str(r.home_team),
                    "away_team": str(r.away_team),
                    "home_sets": hs,
                    "away_sets": as_,
                    "score": f"{hs}:{as_}",
                    "winner_club_id": hc if hs > as_ else ac,
                }
            )

        self._ai_insights = read_ai_insights_latest(self.config.ai_insights_path)
        cur_cal_state = read_calibration_state(self.config.ai_calibration_state_path)
        ai_ab_report, updated_cal_state, ai_match_tags = evaluate_paired_ai_ab(
            played, self._ai_insights, cur_cal_state
        )
        if updated_cal_state != cur_cal_state and self.config.ai_insights_path.exists():
            write_calibration_state(updated_cal_state, self.config.ai_calibration_state_path)
        self._ai_calibration_state = updated_cal_state

        stage9_consensus: Dict[str, Dict[str, Any]] = {}
        s9_live_trace: Dict[str, Any] = {}
        try:
            if self._upcoming_df is not None and len(self._upcoming_df) > 0:
                stage9_consensus = compute_stage9_consensus_for_upcoming(
                    played,
                    self._upcoming_df,
                    live_trace_out=s9_live_trace,
                )
        except Exception as exc:
            logger.warning("Stage-9 consensus skipped: %s", exc)

        live_acc = self._compute_live_2026_27_accuracy(
            played,
            ai_match_tags=ai_match_tags,
            v9_live_p_home=s9_live_trace.get("v9_p_home"),
        )
        benchmarks = self._load_static_accuracy_benchmarks()
        model_accuracy = {
            "pl_m_2026_27_live": live_acc,
            "ai_ab_comparison": ai_ab_report,
            **benchmarks,
        }

        settled_results: Dict[str, Dict[str, Any]] = {}
        for r in s26.itertuples(index=False):
            mid = str(r.match_id)
            hs = int(r.home_sets)
            as_ = int(r.away_sets)
            tp_raw = getattr(r, "total_points_true", np.nan)
            tp_val = int(round(float(tp_raw))) if (tp_raw is not None and pd.notna(tp_raw) and np.isfinite(float(tp_raw))) else None
            settled_results[mid] = {
                "status": "played",
                "date": str(r.date),
                "home_sets": hs,
                "away_sets": as_,
                "total_points_true": tp_val,
            }
        for rec in read_live_records(self.config.live_results_path):
            mid = str(rec.get("match_id") or "")
            st = str(rec.get("status") or "").lower()
            if not mid:
                continue
            if st == "walkover":
                settled_results[mid] = {
                    "status": "walkover",
                    "date": str(rec.get("date") or ""),
                    "home_sets": int(rec.get("home_sets") or 0),
                    "away_sets": int(rec.get("away_sets") or 0),
                    "total_points_true": None,
                }
            elif st == "played" and mid in settled_results and rec.get("set_scores"):
                settled_results[mid]["set_scores"] = list(rec["set_scores"])

        # Update causal seasonal sweep_bias on set_model strictly from played 2026-27 matches before upcoming projection
        if self._set_model is not None and isinstance(live_acc, dict) and live_acc.get("causal_sweep_bias") is not None:
            self._set_model.sweep_bias = float(live_acc["causal_sweep_bias"])
        # Coherently project v9.0 Champion (`p_hybrid_home`) through CoherentBo5SetModel + TotalPointsModel
        # so primary cards, detail, Shock, EV pricing, AI overlay & static PWA share ONE coherent truth (`max_ml_err == 0.0`).
        if (
            stage9_consensus
            and self._upcoming_df is not None
            and len(self._upcoming_df) > 0
            and self._set_model is not None
        ):
            unified_rows: List[Dict[str, Any]] = []
            for _, urow in self._upcoming_df.iterrows():
                mid = str(urow["match_id"])
                s9_rec = stage9_consensus.get(mid)
                if s9_rec and s9_rec.get("p_hybrid_home") is not None:
                    raw_p = float(urow["p_home"])
                    snap = project_1c_to_target_prob(
                        urow,
                        self._set_model,
                        self._tp_model,
                        target_p_home=float(s9_rec["p_hybrid_home"]),
                    )
                    snap["raw_1c_p_home"] = raw_p
                    snap["model_mode"] = "v9_Champion_1C"
                    unified_rows.append(snap)
                else:
                    d_row = urow.to_dict()
                    d_row.setdefault("raw_1c_p_home", float(urow["p_home"]))
                    unified_rows.append(d_row)
            self._upcoming_df = pd.DataFrame(unified_rows)

        with self._cache_lock:
            self._club_map = club_map
            self._team_stats = team_stats
            self._h2h_index = h2h_pairs
            self._model_accuracy = model_accuracy
            self._settled_results_2026_27 = settled_results
            self._stage9_consensus = stage9_consensus

    def _load_static_accuracy_benchmarks(self) -> Dict[str, Any]:
        bench_path = Path(__file__).resolve().parent / "model_accuracy_benchmarks.json"
        if not bench_path.exists():
            return {}
        try:
            return json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _compute_live_2026_27_accuracy(
        self,
        played: pd.DataFrame,
        ai_match_tags: Optional[Dict[str, str]] = None,
        v9_live_p_home: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Compute strictly causal pre-match winner & exact-score accuracy for PL_M 2026-27 (including live results).
        Evaluates the primary production predictor (`v9_Champion_1C` when causal trace is available) while
        retaining legacy `1C_v1` metrics in `baseline_1c_v1` for transparent apples-to-apples comparison.
        """
        if self._core_cfg is None or self._cal_params is None or self._set_model is None:
            return {"n": 0}
        mask_26 = (played["season"] == "2026-27").to_numpy()
        n = int(mask_26.sum())
        if n == 0:
            return {"n": 0}

        g_engine = Glicko2ContinuousMargin(
            self._core_cfg.glicko2,
            segment_overrides=self._core_cfg.segment_glicko_overrides,
        )
        g_played, _ = g_engine.run_causal(played, None)

        p26 = played.loc[mask_26].reset_index(drop=True)
        g26 = g_played.loc[mask_26].reset_index(drop=True)

        gd = g26["glicko_diff_logit"].to_numpy(dtype=np.float64)
        gh = g26["glicko_hca_logit"].to_numpy(dtype=np.float64)
        neu = p26["is_neutral_venue"].to_numpy(dtype=bool)
        cal_z, cal_h = _apply_calibrator(gd, gh, neu, self._cal_params)
        p_raw_1c = _sigmoid_arr(cal_z)

        hrd = g26["glicko_home_rd"].to_numpy(dtype=np.float64)
        ard = g26["glicko_away_rd"].to_numpy(dtype=np.float64)
        rd_rss = np.hypot(hrd, ard) if self._core_cfg.use_rd_set_model else None

        # Legacy 1C_v1 baseline metrics (always computed for transparent comparison)
        rs_base = self._set_model.predict_from_match_prob(p_raw_1c, hca_match_logit=cal_h, rd_rss=rd_rss)
        p_h_base = np.clip(rs_base["p_home"], 1e-6, 1.0 - 1e-6)
        p_ex_base = rs_base["p_exact"]
        y_h = p26["y_home"].to_numpy(dtype=np.int64)
        y_ex = p26["y_exact_idx"].to_numpy(dtype=np.int64)
        base_win_hits = int(((p_h_base >= 0.5).astype(np.int64) == y_h).sum())
        base_ll = float(-np.mean(y_h * np.log(p_h_base) + (1.0 - y_h) * np.log(1.0 - p_h_base)))
        base_brier = float(np.mean((p_h_base - y_h) ** 2))
        y_oh_base = np.zeros_like(p_ex_base)
        y_oh_base[np.arange(n), y_ex] = 1.0
        base_rps = float(
            np.mean(np.sum((np.cumsum(p_ex_base, axis=1)[:, :-1] - np.cumsum(y_oh_base, axis=1)[:, :-1]) ** 2, axis=1) / 5.0)
        )

        # Primary production model: strictly causal v9_Champion_1C when trace covers 2026-27
        v9_map = v9_live_p_home or {}
        mids_26 = p26["match_id"].astype(str).tolist()
        v9_hits_cov = sum(1 for m in mids_26 if m in v9_map)
        if v9_hits_cov >= max(1, int(0.8 * n)):
            p_raw = np.array([float(v9_map.get(m, p_raw_1c[i])) for i, m in enumerate(mids_26)], dtype=np.float64)
            model_evaluated = "v9_Champion_1C"
            rs = self._set_model.predict_from_match_prob(p_raw, hca_match_logit=cal_h, rd_rss=rd_rss)
        else:
            p_raw = p_raw_1c
            model_evaluated = "1C_v1"
            rs = rs_base

        p_h = np.clip(rs["p_home"], 1e-6, 1.0 - 1e-6)
        p_ex = rs["p_exact"]
        p_hm15 = rs["p_home_m15"]

        pred_h = (p_h >= 0.5).astype(np.int64)
        win_hits = int((pred_h == y_h).sum())

        conf = np.maximum(p_h, 1.0 - p_h)
        buckets = []
        for lo, hi, blbl, bkey in (
            (0.50, 0.65, "50–65%", "50_65"),
            (0.65, 0.80, "65–80%", "65_80"),
            (0.80, 1.01, "80%+", "80_plus"),
        ):
            m = (conf >= lo) & (conf < hi)
            cnt = int(m.sum())
            if cnt > 0:
                hits = int((pred_h[m] == y_h[m]).sum())
                buckets.append(
                    {
                        "key": bkey,
                        "label": blbl,
                        "n": cnt,
                        "hits": hits,
                        "acc_pct": round(100.0 * hits / cnt, 1),
                        "expected_pct": round(float(conf[m].mean()) * 100.0, 1),
                    }
                )

        order = np.argsort(-p_ex, axis=1)
        top1_hits = int((order[:, 0] == y_ex).sum())
        top2_hits = int(((order[:, 0] == y_ex) | (order[:, 1] == y_ex)).sum())
        top3_hits = int(((order[:, 0] == y_ex) | (order[:, 1] == y_ex) | (order[:, 2] == y_ex)).sum())
        avg_top1_p = round(float(p_ex[np.arange(n), order[:, 0]].mean()) * 100.0, 1)

        y_hm15 = np.isin(y_ex, [0, 1]).astype(np.int64)
        hcp_hits = int(((p_hm15 >= 0.5).astype(np.int64) == y_hm15).sum())

        idx_to_sets = np.array([3, 4, 5, 5, 4, 3])
        y_sets = idx_to_sets[y_ex]
        p_sets = np.column_stack([p_ex[:, 0] + p_ex[:, 5], p_ex[:, 1] + p_ex[:, 4], p_ex[:, 2] + p_ex[:, 3]])
        pred_sets = np.array([3, 4, 5])[np.argmax(p_sets, axis=1)]
        sets_hits = int((pred_sets == y_sets).sum())
        causal_sweep_bias = compute_causal_seasonal_sweep_bias(
            (y_sets == 3).astype(np.float64),
            p_sets[:, 0],
            prior_n=45.0,
        )

        exact_labels = [lbl for lbl, _ in EXACT_COLS]
        per_score = []
        for i, slbl in enumerate(exact_labels):
            pred_cnt = int((order[:, 0] == i).sum())
            actual_cnt = int((y_ex == i).sum())
            hit_cnt = int(((order[:, 0] == i) & (y_ex == i)).sum())
            per_score.append(
                {
                    "score": slbl,
                    "predicted": pred_cnt,
                    "actual": actual_cnt,
                    "hits": hit_cnt,
                    "precision_pct": round(100.0 * hit_cnt / pred_cnt, 1) if pred_cnt > 0 else None,
                }
            )

        # Log-Loss, Brier, AUC, Exact RPS
        ll = float(-np.mean(y_h * np.log(p_h) + (1.0 - y_h) * np.log(1.0 - p_h)))
        brier = float(np.mean((p_h - y_h) ** 2))
        cdf_p = np.cumsum(p_ex, axis=1)[:, :-1]
        y_oh = np.zeros_like(p_ex)
        y_oh[np.arange(n), y_ex] = 1.0
        cdf_y = np.cumsum(y_oh, axis=1)[:, :-1]
        rps = float(np.mean(np.sum((cdf_p - cdf_y) ** 2, axis=1) / 5.0))

        # Live 2026-27 O/U Total Points Audit on real set_scores
        ou_audit: Dict[str, Any] = {"n": 0}
        if self._tp_model is not None and "set_scores_valid" in p26.columns:
            ou_mask = p26["set_scores_valid"].fillna(False).astype(bool).to_numpy(copy=True)
            y_pts_all = pd.to_numeric(p26["total_points_true"], errors="coerce").to_numpy(dtype=np.float64)
            ou_mask = ou_mask & np.isfinite(y_pts_all) & (y_pts_all >= 75.0)
            n_ou = int(ou_mask.sum())
            if n_ou > 0:
                tp_out = self._tp_model.predict_params(
                    p26.loc[ou_mask],
                    p_h[ou_mask],
                    p_sets[ou_mask, 0],
                    p_sets[ou_mask, 1],
                    p_sets[ou_mask, 2],
                    avg_pps=pd.to_numeric(p26.loc[ou_mask].get("avg_pts_per_set_ewma"), errors="coerce").to_numpy(dtype=np.float64)
                    if "avg_pts_per_set_ewma" in p26.columns
                    else None,
                )
                y_ou = y_pts_all[ou_mask]
                mu_ou = tp_out["tp_mean"]
                p_o180 = tp_out["p_over_180_5"]
                y_o180 = (y_ou > 180.5).astype(np.int64)
                ou_audit = {
                    "n": n_ou,
                    "mae_pts": round(float(np.mean(np.abs(y_ou - mu_ou))), 2),
                    "bias_pts": round(float(np.mean(mu_ou - y_ou)), 2),
                    "ou_180_5_acc_pct": round(100.0 * float(np.mean((p_o180 >= 0.5).astype(np.int64) == y_o180)), 1),
                    "ou_180_5_brier": round(float(np.mean((p_o180 - y_o180) ** 2)), 4),
                    "include_proxy_pl": bool(getattr(self._tp_model, "include_proxy", False)),
                }

        # Exact ROC AUC without extra heavy imports
        auc_val: Optional[float] = None
        pos = int(y_h.sum())
        neg = n - pos
        if pos > 0 and neg > 0:
            ranks = pd.Series(p_h).rank(method="average").to_numpy()
            auc_val = round(float((ranks[y_h == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)), 4)

        # Recent 12 verified predictions (newest first)
        recent_checked = []
        for idx in range(n - 1, max(-1, n - 13), -1):
            r = p26.iloc[idx]
            ph = float(p_h[idx])
            pred_side = "home" if ph >= 0.5 else "away"
            pred_team = str(r["home_team"] if pred_side == "home" else r["away_team"])
            pred_prob = ph if pred_side == "home" else (1.0 - ph)
            top1_idx = int(order[idx, 0])
            top2_idx = int(order[idx, 1])
            actual_idx = int(y_ex[idx])
            recent_checked.append(
                {
                    "match_id": str(r["match_id"]),
                    "date": str(r["date"]),
                    "home_team": str(r["home_team"]),
                    "away_team": str(r["away_team"]),
                    "pred_winner_side": pred_side,
                    "pred_winner_team": pred_team,
                    "pred_winner_prob": round(pred_prob, 4),
                    "pred_exact": exact_labels[top1_idx],
                    "pred_exact_prob": round(float(p_ex[idx, top1_idx]), 4),
                    "pred_top2": [exact_labels[top1_idx], exact_labels[top2_idx]],
                    "actual_score": f"{int(r['home_sets'])}:{int(r['away_sets'])}",
                    "winner_hit": bool(pred_h[idx] == y_h[idx]),
                    "exact_top1_hit": bool(top1_idx == actual_idx),
                    "exact_top2_hit": bool(actual_idx in (top1_idx, top2_idx)),
                    "ai_ab_tag": (ai_match_tags or {}).get(str(r["match_id"])),
                }
            )

        # Post-match recaps (deterministic diagnostics vs. strictly causal pre-match forecast)
        try:
            tp_mean_by_idx: Dict[int, float] = {}
            if ou_audit.get("n", 0) > 0:
                ou_idx = np.flatnonzero(ou_mask)
                for k, ii in enumerate(ou_idx):
                    tp_mean_by_idx[int(ii)] = float(mu_ou[k])
            self._recap_diagnostics = self._build_recap_diagnostics(
                p26, p_h, p_ex, tp_mean_by_idx
            )
        except Exception as exc:  # never break accuracy on recap failure
            logger.warning("Post-match recap diagnostics failed: %s", exc)
            self._recap_diagnostics = {}

        return {
            "label": "PlusLiga 2026-27 (Live)",
            "subtitle": f"Bieżący sezon na żywo — {model_evaluated} (stan po {n} meczach)",
            "model_evaluated": model_evaluated,
            "n": n,
            "winner_hits": win_hits,
            "winner_acc_pct": round(100.0 * win_hits / n, 1),
            "exact_top1_hits": top1_hits,
            "exact_top1_pct": round(100.0 * top1_hits / n, 1),
            "exact_top1_expected_pct": avg_top1_p,
            "exact_top2_hits": top2_hits,
            "exact_top2_pct": round(100.0 * top2_hits / n, 1),
            "exact_top3_pct": round(100.0 * top3_hits / n, 1),
            "hcp_m15_hits": hcp_hits,
            "hcp_m15_acc_pct": round(100.0 * hcp_hits / n, 1),
            "sets_hits": sets_hits,
            "sets_acc_pct": round(100.0 * sets_hits / n, 1),
            "log_loss": round(ll, 4),
            "brier": round(brier, 4),
            "auc": auc_val,
            "exact_rps": round(rps, 4),
            "baseline_1c_v1": {
                "winner_hits": base_win_hits,
                "winner_acc_pct": round(100.0 * base_win_hits / n, 1),
                "log_loss": round(base_ll, 4),
                "brier": round(base_brier, 4),
                "exact_rps": round(base_rps, 4),
                "delta_acc_pp": round(100.0 * (win_hits - base_win_hits) / n, 2),
                "delta_ll": round(ll - base_ll, 4),
            },
            "tail_alpha_active": round(float(self._cal_params.get("tail_alpha", 0.0)), 4),
            "causal_sweep_bias": round(float(causal_sweep_bias), 6),
            "ou_live_audit": ou_audit,
            "confidence_buckets": buckets,
            "per_score": per_score,
            "recent_checked": recent_checked,
        }

    def _build_recap_diagnostics(
        self,
        p26: pd.DataFrame,
        p_h: np.ndarray,
        p_ex: np.ndarray,
        tp_mean_by_idx: Dict[int, float],
    ) -> Dict[str, Dict[str, Any]]:
        sets_by_mid: Dict[str, List[str]] = {}
        mvp_by_mid: Dict[str, str] = {}
        for mid, rec in read_set_scores_backfill().items():
            if rec.get("set_scores"):
                sets_by_mid[mid] = list(rec["set_scores"])
            if rec.get("mvp"):
                mvp_by_mid[mid] = str(rec["mvp"])
        for rec in read_live_records(self.config.live_results_path):
            mid = str(rec.get("match_id") or "")
            if mid and str(rec.get("status") or "").lower() == "played" and rec.get("set_scores"):
                sets_by_mid[mid] = list(rec["set_scores"])

        out: Dict[str, Dict[str, Any]] = {}
        for i in range(len(p26)):
            r = p26.iloc[i]
            mid = str(r["match_id"])
            date = str(r["date"])
            ai_rec = self._ai_insights.get(mid)
            ai_snap = None
            if ai_rec and ai_rec.get("eligible_for_ab") and (ai_rec.get("ai_1c") or {}).get("p_home") is not None:
                ai1 = ai_rec["ai_1c"]
                ai_snap = {
                    "p_home": ai1.get("p_home"),
                    "delta_pp": ai1.get("delta_p_home_pp") or 0.0,
                    "factors": [f.get("label_pl") for f in (ai_rec.get("factors_accepted") or []) if isinstance(f, dict)],
                }
            hc, ac = str(r["home_club_id"]), str(r["away_club_id"])
            fat_h = compute_deterministic_cup_fatigue(club_id=hc, match_date=date, cups_by_key=self._external_cups)
            fat_a = compute_deterministic_cup_fatigue(club_id=ac, match_date=date, cups_by_key=self._external_cups)
            # Upcoming-sandwich warnings are future facts relative to date -> keep (they are known pre-match)
            diag = build_post_match_diagnostics(
                match_id=mid,
                date=date,
                home_team=str(r["home_team"]),
                away_team=str(r["away_team"]),
                home_club_id=hc,
                away_club_id=ac,
                home_sets=int(r["home_sets"]),
                away_sets=int(r["away_sets"]),
                set_scores=sets_by_mid.get(mid),
                p_home=float(p_h[i]),
                p_exact=[float(x) for x in p_ex[i]],
                tp_mean=tp_mean_by_idx.get(i),
                ai_snapshot=ai_snap,
                fatigue_home=fat_h,
                fatigue_away=fat_a,
                protocol=self._prematch_lineups.get(mid),
                mvp=mvp_by_mid.get(mid),
            )
            out[mid] = diag
        return out

    def get_post_match_recaps(self) -> Dict[str, Dict[str, Any]]:
        """Deterministic diagnostics merged with stored (validated) Gemini narratives, newest first."""
        self._ensure_ready()
        stored = read_post_match_recaps_latest()
        merged = {mid: merge_recap(d, stored.get(mid)) for mid, d in self._recap_diagnostics.items()}
        return dict(sorted(merged.items(), key=lambda kv: (kv[1]["date"], kv[0]), reverse=True))

    def _get_h2h_summary(self, home_cid: str, away_cid: str) -> Dict[str, Any]:
        key = (home_cid, away_cid) if home_cid < away_cid else (away_cid, home_cid)
        meetings = self._h2h_index.get(key, [])
        home_wins = sum(1 for m in meetings if m["winner_club_id"] == home_cid)
        away_wins = sum(1 for m in meetings if m["winner_club_id"] == away_cid)
        return {
            "total": len(meetings),
            "home_wins": home_wins,
            "away_wins": away_wins,
            "recent": list(reversed(meetings[-5:])),
        }

    def _ratings_lookup(self) -> Dict[str, Dict[str, Any]]:
        assert self._ratings_df is not None
        from app.league_common import compute_club_momentum_trends

        recs = self._ratings_df.to_dict(orient="records")
        final_r = {str(r["club_id"]): float(r["rating"]) for r in recs}
        trends = compute_club_momentum_trends(getattr(self, "_s26_played_df", None), final_r, max_points=10)
        out: Dict[str, Dict[str, Any]] = {}
        for r in recs:
            cid = str(r["club_id"])
            extra = self._team_stats.get(cid, {})
            out[cid] = {
                "rank": int(r["rank"]),
                "table_rank": int(extra.get("table_rank", int(r["rank"]))),
                "club_id": cid,
                "team": str(r["team"]),
                "rating": _r(r["rating"], 2),
                "rd": _r(r["rd"], 2),
                "played": int(r["played"]),
                "wins": int(r["wins"]),
                "losses": int(r["losses"]),
                "sets_for": int(r["sets_for"]),
                "sets_against": int(r["sets_against"]),
                "league_points": int(extra.get("league_points", 0)),
                "home_record": extra.get("home_record", "0-0"),
                "away_record": extra.get("away_record", "0-0"),
                "form": extra.get("form", []),
                "last5": extra.get("last5", []),
                "rating_trend": trends.get(cid, [_r(r["rating"], 1)]),
                "box_stats": self._team_box_stats.get(cid),
            }
        return out

    def _serialize_match(
        self,
        row: pd.Series,
        ratings_map: Dict[str, Dict[str, Any]],
        include_details: bool = False,
        open_exposure_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        hc = str(row["home_club_id"])
        ac = str(row["away_club_id"])
        hr = ratings_map.get(hc, {})
        ar = ratings_map.get(ac, {})
        h_rank = int(hr.get("rank", 99))
        a_rank = int(ar.get("rank", 99))
        p_home = float(row["p_home"])
        p_away = float(row["p_away"])
        rd_sum = float(row["uncertainty_rd_sum"])

        exact_list = [
            {"score": lbl, "prob": _r(row[col], 4), "side": "home" if idx < 3 else "away"}
            for idx, (lbl, col) in enumerate(EXACT_COLS)
        ]
        top_exact = max(exact_list, key=lambda x: x["prob"] or 0.0)
        is_hit = (h_rank <= 4 and a_rank <= 4) or (
            h_rank <= 5 and a_rank <= 5 and abs(p_home - 0.5) <= 0.15
        )
        time_raw = row.get("time", "")
        time_str = "" if pd.isna(time_raw) else str(time_raw).strip()
        if time_str.lower() == "nan":
            time_str = ""

        h2h = self._get_h2h_summary(hc, ac)

        payload: Dict[str, Any] = {
            "match_id": str(row["match_id"]),
            "date": str(row["date"]),
            "time": time_str,
            "home_club_id": hc,
            "away_club_id": ac,
            "home_team": str(row["home_team"]),
            "away_team": str(row["away_team"]),
            "home_rank": h_rank,
            "away_rank": a_rank,
            "home_rating": _r(row["core_home_rating"], 1),
            "away_rating": _r(row["core_away_rating"], 1),
            "home_rd": _r(row["core_home_rd"], 1),
            "away_rd": _r(row["core_away_rd"], 1),
            "rd_sum": _r(rd_sum, 1),
            "rd_confidence": _rd_confidence_label(rd_sum),
            "model_mode": str(row.get("model_mode", "v9_Champion_1C")),
            "raw_1c_p_home": _r(row.get("raw_1c_p_home", p_home), 4),
            "is_hit": bool(is_hit),
            "p_home": _r(p_home, 4),
            "p_away": _r(p_away, 4),
            "fair_odds_home": _r(row["fair_odds_home"], 2),
            "fair_odds_away": _r(row["fair_odds_away"], 2),
            "p_home_m15": _r(row["p_home_m15"], 4),
            "fair_odds_home_m15": _r(row["fair_odds_home_m15"], 2),
            "p_away_m15": _r(row["p_away_m15"], 4),
            "fair_odds_away_m15": _r(row["fair_odds_away_m15"], 2),
            "p_home_p15": _r(1.0 - float(row["p_away_m15"]), 4),
            "p_away_p15": _r(1.0 - float(row["p_home_m15"]), 4),
            "exact_scores": exact_list,
            "top_exact_score": top_exact["score"],
            "top_exact_prob": top_exact["prob"],
            "p_3sets": _r(row["p_3sets"], 4),
            "p_4sets": _r(row["p_4sets"], 4),
            "p_5sets": _r(row["p_5sets"], 4),
            "tp": {
                "mean": _r(row["tp_mean"], 1),
                "median": _r(row["tp_median"], 1),
                "iqr_low": _r(row["tp_iqr_low"], 1),
                "iqr_high": _r(row["tp_iqr_high"], 1),
                "w3": _r(row["tp_w3"], 5),
                "w4": _r(row["tp_w4"], 5),
                "w5": _r(row["tp_w5"], 5),
                "mu3": _r(row["tp_mu3"], 3),
                "mu4": _r(row["tp_mu4"], 3),
                "mu5": _r(row["tp_mu5"], 3),
                "sd3": _r(row["tp_sd3"], 3),
                "sd4": _r(row["tp_sd4"], 3),
                "sd5": _r(row["tp_sd5"], 3),
                "p_over_175_5": _r(row["p_over_175_5"], 4),
                "p_over_180_5": _r(row["p_over_180_5"], 4),
                "p_over_185_5": _r(row["p_over_185_5"], 4),
            },
            "h2h_summary": {
                "total": h2h["total"],
                "home_wins": h2h["home_wins"],
                "away_wins": h2h["away_wins"],
            },
        }
        mid = str(row["match_id"])
        ai_rec = self._ai_insights.get(mid)
        ai_badge = build_ai_badge(ai_rec)
        payload["ai_badge"] = ai_badge
        payload["stage9_consensus"] = self._stage9_consensus.get(mid)
        eff_p_h = float(ai_badge["ai_p_home"]) if (ai_badge and ai_badge.get("has_material_shift") and ai_badge.get("ai_p_home") is not None) else p_home
        payload["is_premium_zone"] = bool(max(eff_p_h, 1.0 - eff_p_h) >= 0.65 and rd_sum <= 112.0)

        lp_rec = self._prematch_lineups.get(mid)
        if lp_rec:
            h_ps = lp_rec.get("home_protocol_status")
            a_ps = lp_rec.get("away_protocol_status")
            payload["lineup_info"] = {
                "status": "protocol_14" if (h_ps == "protocol_14" or a_ps == "protocol_14") else "pre_cut",
                "checked_at_utc": lp_rec.get("checked_at_utc"),
                "venue_name": lp_rec.get("venue_name", ""),
                "venue_city": lp_rec.get("venue_city", ""),
                "is_displaced_venue": bool(lp_rec.get("is_displaced_venue", False)),
                "home_missing": [x.get("player_name") for x in (lp_rec.get("home_missing_key_players") or [])],
                "away_missing": [x.get("player_name") for x in (lp_rec.get("away_missing_key_players") or [])],
            }
        else:
            payload["lineup_info"] = None

        # Deterministic Wave 3 Context Guards: CEV Sandwich / 96h Fatigue, Standings Motivation, Play-Off Return Leg
        m_date_str = str(row["date"])[:10]
        cev_h = compute_deterministic_cup_fatigue(club_id=hc, match_date=m_date_str, cups_by_key=self._external_cups)
        cev_a = compute_deterministic_cup_fatigue(club_id=ac, match_date=m_date_str, cups_by_key=self._external_cups)
        fav_side = "home" if eff_p_h >= 0.5 else "away"
        fav_p = max(eff_p_h, 1.0 - eff_p_h)
        fav_cev = cev_h if fav_side == "home" else cev_a
        fav_trap_risk = bool(fav_p >= 0.76 and (fav_cev.get("has_fatigue") or rd_sum > 110.0))

        # Standings motivation asymmetry in late regular season (uses ACTUAL league table rank, not Glicko rank!)
        motivation_flags: List[str] = []
        pts_sorted = sorted([int(v.get("league_points", 0)) for v in ratings_map.values()], reverse=True)
        n_clubs = len(pts_sorted)
        cut_top8 = pts_sorted[7] if n_clubs >= 8 else 0
        cut_rel = pts_sorted[n_clubs - 2] if n_clubs >= 3 else 0
        from app.league_common import build_motivation_flags, detect_playoff_return_leg

        n_clubs = len(pts_sorted)
        is_po_match = "_PO_" in mid
        motivation_flags = build_motivation_flags(
            home_profile=hr,
            away_profile=ar,
            home_fallback_rank=h_rank,
            away_fallback_rank=a_rank,
            cut_top8=cut_top8,
            cut_rel=cut_rel,
            n_clubs=n_clubs,
            regular_season_games=26,
            late_window_games=7,
            is_playoff=is_po_match,
        )

        playoff_return_leg, clinch_telemetry = detect_playoff_return_leg(
            is_playoff=is_po_match,
            match_date_str=m_date_str,
            home_club_id=hc,
            h2h_recent=h2h.get("recent", []),
            p_3_0=float(row["p_3_0"]),
            p_3_1=float(row["p_3_1"]),
            p_3_2=float(row["p_3_2"]),
            p_2_3=float(row["p_2_3"]),
            p_1_3=float(row["p_1_3"]),
            p_0_3=float(row["p_0_3"]),
        )

        context_guards = {
            "favorite_trap_risk": fav_trap_risk,
            "cev_home": cev_h.get("summary_pl") if cev_h.get("has_fatigue") else None,
            "cev_away": cev_a.get("summary_pl") if cev_a.get("has_fatigue") else None,
            "sandwich_risk": bool(cev_h.get("sandwich_rotation_risk") or cev_a.get("sandwich_rotation_risk")),
            "motivation_flags": motivation_flags,
            "playoff_return_leg_guard": playoff_return_leg,
            "clinch_telemetry": clinch_telemetry,
        }
        payload["context_guards"] = context_guards

        if include_details:
            payload["home_profile"] = hr
            payload["away_profile"] = ar
            payload["h2h"] = h2h
            payload["ai_analysis"] = build_compact_bundle_insight(ai_rec) if ai_rec else None
            payload["open_match_exposure_pct"] = _r(
                (open_exposure_pct if open_exposure_pct is not None else open_match_exposure_pct(mid, self.config.ledger_path)) * 100.0,
                2,
            )
        return payload

    def _get_row(self, match_id: str) -> pd.Series:
        self._ensure_ready()
        assert self._upcoming_df is not None
        sub = self._upcoming_df.loc[self._upcoming_df["match_id"] == match_id]
        if len(sub) != 1:
            raise KeyError(f"Nie znaleziono nadchodzącego meczu o match_id={match_id!r}.")
        return sub.iloc[0]

    def _sorted_upcoming_df(self) -> pd.DataFrame:
        self._ensure_ready()
        assert self._upcoming_df is not None
        df = self._upcoming_df.copy()
        if len(df) == 0:
            return df
        df["_time_sort"] = df["time"].fillna("").astype(str).str.strip().replace({"": "99:99", "nan": "99:99"})
        return df.sort_values(["date", "_time_sort", "match_id"], kind="mergesort").drop(columns=["_time_sort"])

    # ── Read Endpoints ────────────────────────────────────────────────────────

    def get_health(self) -> Dict[str, Any]:
        self._ensure_ready()
        last_audit = self._read_last_audit_entry()
        ai_ts = [
            str(r.get("generated_at_utc", ""))
            for r in self._ai_insights.values()
            if r.get("generated_at_utc")
        ]
        return {
            "status": "ok",
            "storage_backend": self.config.persistence.storage_backend,
            "hf_sync_active": self.config.persistence.is_hf_active,
            "pin_required": bool(self.config.app_pin),
            "live_file_sha256": file_sha256(self.config.live_results_path),
            "upcoming_count": int(len(self._upcoming_df)) if self._upcoming_df is not None else 0,
            "ai_insights_count": len(self._ai_insights),
            "ai_last_generated_utc": max(ai_ts) if ai_ts else None,
            "ai_calibration_mode": self._ai_calibration_state.get("mode", "active"),
            "ai_active_lambda": self._ai_calibration_state.get("active_lambda", 1.0),
            "ai_api_key_configured": bool(
                (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
            ),
            "last_audit": last_audit,
            "startup_sync": self._startup_sync_info,
        }

    def get_ai_status(self) -> Dict[str, Any]:
        self._ensure_ready()
        return {
            "insights_count": len(self._ai_insights),
            "calibration_state": _py(self._ai_calibration_state),
            "api_key_configured": bool(
                (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
            ),
            "ab_comparison": _py(self._model_accuracy.get("ai_ab_comparison")),
        }

    def refresh_ai_insight(
        self,
        match_id: str,
        req: Optional[AiRefreshRequest] = None,
        analyzer: Optional[MatchAiAnalyzer] = None,
    ) -> Dict[str, Any]:
        self._ensure_ready()
        row = self._get_row(match_id)
        det = self.get_match_detail(match_id)
        r = req or AiRefreshRequest()
        eng = analyzer or self._ai_analyzer or MatchAiAnalyzer()
        self._ai_analyzer = eng

        cal_state = read_calibration_state(self.config.ai_calibration_state_path)
        active_lam = 0.0 if cal_state.get("mode") == "shadow" else float(cal_state.get("active_lambda", 1.0))
        active_lam_h = 0.0 if (cal_state.get("mode") == "shadow" or cal_state.get("mode_hard") == "shadow") else float(cal_state.get("active_lambda_hard", active_lam))
        active_lam_s = 0.0 if (cal_state.get("mode") == "shadow" or cal_state.get("mode_soft") == "shadow") else float(cal_state.get("active_lambda_soft", active_lam))

        recap_mem = build_team_recap_memory(
            self.get_post_match_recaps(),
            home_club_id=str(row["home_club_id"]),
            away_club_id=str(row["away_club_id"]),
            home_team=str(row["home_team"]),
            away_team=str(row["away_team"]),
        )
        rec = eng.analyze_match(
            row=row,
            match_detail=det,
            set_model=self._set_model,
            tp_model=self._tp_model,
            mode=r.mode,
            ai_lambda=active_lam,
            ai_lambda_hard=active_lam_h,
            ai_lambda_soft=active_lam_s,
            recap_memory=recap_mem,
            use_decision_gate=True,
        )
        with self._write_lock:
            self.config.persistence.backup_file(self.config.ai_insights_path)
            saved = append_ai_insight(rec, self.config.ai_insights_path)
            self._ai_insights = read_ai_insights_latest(self.config.ai_insights_path)
            self.config.persistence.push_file(
                self.config.ai_insights_path, f"AI insight {saved['match_id']} ({saved['grounding_mode']})"
            )
        return self.get_match_detail(match_id)

    def get_bootstrap(self) -> Dict[str, Any]:
        self._ensure_ready()
        ratings_map = self._ratings_lookup()
        ratings_list = sorted(ratings_map.values(), key=lambda x: x["rank"])
        up_df = self._sorted_upcoming_df()
        matches = [self._serialize_match(row, ratings_map, include_details=False) for _, row in up_df.iterrows()]

        ledger_entries = list(reversed(read_ledger(self.config.ledger_path)))
        ledger_rep = report_ledger(self.config.ledger_path)
        live_records = list(reversed(read_live_records(self.config.live_results_path)))

        presets = [
            {
                "key": k,
                "label": PRESET_LABELS_PL.get(k, k),
                "shock_logit": float(v),
            }
            for k, v in SHOCK_PRESETS_LOGIT["M"].items()
        ]

        return {
            "health": self.get_health(),
            "matches": matches,
            "ratings": ratings_list,
            "clubs": [{"club_id": cid, "team": name} for cid, name in sorted(self._club_map.items(), key=lambda kv: kv[1])],
            "shock_presets": presets,
            "betting_defaults": {
                "default_tax_rate": DEFAULT_TAX_RATE,
                "default_kelly_frac": DEFAULT_KELLY_FRAC,
                "per_match_cap_pct": DEFAULT_PER_MATCH_CAP * 100.0,
                "ev_anomaly_pct": DEFAULT_EV_ANOMALY_THRESHOLD * 100.0,
                "market_min_ev_pct": {k: round(v * 100.0, 2) for k, v in MARKET_MIN_EV.items()},
                "market_max_bet_pct": {k: round(v * 100.0, 2) for k, v in MARKET_MAX_BET_PCT.items()},
                "market_kelly_mult": dict(MARKET_KELLY_MULT),
            },
            "ledger_report": _py(ledger_rep),
            "ledger_entries": _py(ledger_entries),
            "live_records": _py(live_records),
            "settled_results": _py(self._settled_results_2026_27),
            "bundle_generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "audit_log": self._read_audit_entries(limit=10),
            "model_accuracy": _py(self._model_accuracy),
        }

    def get_model_accuracy(self) -> Dict[str, Any]:
        self._ensure_ready()
        return _py(self._model_accuracy)

    def get_match_detail(self, match_id: str) -> Dict[str, Any]:
        row = self._get_row(match_id)
        ratings_map = self._ratings_lookup()
        return self._serialize_match(row, ratings_map, include_details=True)

    def search_players(self, query: str, limit: int = 12) -> List[Dict[str, Any]]:
        """Autocomplete named players from strictly pre-season PMS <= 2025-26."""
        if self._player_catalog is None:
            idx = _load_prior_season_player_shock_index("M", "2025-26")
            uniq: Dict[str, Dict[str, Any]] = {}
            for entry in idx.values():
                tk = str(entry.get("token_key", entry["player_name"]))
                if tk not in uniq or str(entry["season"]) >= str(uniq[tk]["season"]):
                    uniq[tk] = {
                        "player_name": str(entry["player_name"]),
                        "display_name": " ".join(w.capitalize() for w in str(entry["player_name"]).split()),
                        "token_key": tk,
                        "season": str(entry["season"]),
                        "role": str(entry["role"]),
                        "pts_share": float(entry["pts_share"]),
                        "matches": int(entry["matches"]),
                        "shock_logit": float(entry["shock_logit"]),
                    }
            # Sort by most recent season, then highest impact (most negative shock)
            self._player_catalog = sorted(
                uniq.values(),
                key=lambda p: (p["season"], -p["shock_logit"], p["matches"]),
                reverse=True,
            )

        q = _normalize_player_query(query)
        if not q:
            return self._player_catalog[:limit]

        q_tokens = q.split()
        scored: List[Tuple[int, Dict[str, Any]]] = []
        for p in self._player_catalog:
            name = p["player_name"]
            tk = p["token_key"]
            name_words = name.split()
            if name == q or (len(q_tokens) == 1 and q in name_words):
                scored.append((0, p))
            elif name.startswith(q):
                scored.append((1, p))
            elif q in name or q in tk:
                scored.append((2, p))
            elif all(tok in name or tok in tk for tok in q_tokens):
                scored.append((3, p))
        scored.sort(key=lambda pair: (pair[0], -abs(pair[1]["shock_logit"]), -pair[1]["matches"]))
        return [p for _, p in scored[:limit]]

    def get_audit_and_qa(self) -> Dict[str, Any]:
        qa_path = self.config.stage3_dir / "qa_audit_stage3_results.json"
        metrics_path = self.config.stage3_dir / "stage3_full_metrics.json"
        qa_summary = json.loads(qa_path.read_text(encoding="utf-8")) if qa_path.exists() else None
        metrics_summary = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        return {
            "audit_log": self._read_audit_entries(limit=25),
            "stage3_qa": _py(qa_summary),
            "stage3_metrics": _py(metrics_summary),
        }

    # ── Computation Endpoints (Stateless, 100% 1C Coherent) ──────────────────

    def _compute_snapshot(
        self,
        row: pd.Series,
        home_absent: List[str],
        away_absent: List[str],
        allow_top1_opposite_stack: bool = False,
        ai_mode: str = "off",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        assert self._set_model is not None
        mid = str(row["match_id"])
        # Respect Kill-Switch: in shadow mode, never apply AI delta to active overlay
        eff_ai_mode = "off" if self._ai_calibration_state.get("mode") == "shadow" else ai_mode
        ai_rec = self._ai_insights.get(mid) if eff_ai_mode != "off" else None
        return compute_coherent_overlay(
            row,
            self._set_model,
            self._tp_model,
            home_absent=home_absent,
            away_absent=away_absent,
            ai_insight=ai_rec,
            ai_mode=eff_ai_mode,
            allow_top1_opposite_stack=allow_top1_opposite_stack,
        )

    def compute_shock(self, req: ShockRequest) -> Dict[str, Any]:
        row = self._get_row(req.match_id)
        snap, meta = self._compute_snapshot(
            row, req.home_absent, req.away_absent, req.allow_top1_opposite_stack, ai_mode=req.ai_mode
        )
        has_shock = bool(meta["has_manual_shock"] or meta["has_ai_adjustment"])
        p_over, p_under = dynamic_ou_probs(
            float(snap["tp_w3"]),
            float(snap["tp_w4"]),
            float(snap["tp_w5"]),
            float(snap["tp_mu3"]),
            float(snap["tp_mu4"]),
            float(snap["tp_mu5"]),
            float(snap["tp_sd3"]),
            float(snap["tp_sd4"]),
            float(snap["tp_sd5"]),
            float(req.ou_line),
        )
        base_p_home = float(row["p_home"])
        new_p_home = float(snap["p_home"])
        exact_scores = [
            {"score": lbl, "prob": _r(snap[col], 4), "side": "home" if idx < 3 else "away"}
            for idx, (lbl, col) in enumerate(EXACT_COLS)
        ]
        top_exact = max(exact_scores, key=lambda x: x["prob"] or 0.0)
        return {
            "match_id": req.match_id,
            "has_shock": has_shock,
            "delta_shock_logit": _r(snap.get("delta_shock_logit", 0.0), 4),
            "delta_p_home_pp": round((new_p_home - base_p_home) * 100.0, 2),
            "p_home": _r(new_p_home, 4),
            "p_away": _r(float(snap["p_away"]), 4),
            "fair_odds_home": _r(snap["fair_odds_home"], 2),
            "fair_odds_away": _r(snap["fair_odds_away"], 2),
            "p_home_m15": _r(snap["p_home_m15"], 4),
            "fair_odds_home_m15": _r(snap["fair_odds_home_m15"], 2),
            "p_away_m15": _r(snap["p_away_m15"], 4),
            "fair_odds_away_m15": _r(snap["fair_odds_away_m15"], 2),
            "p_home_p15": _r(1.0 - float(snap["p_away_m15"]), 4),
            "p_away_p15": _r(1.0 - float(snap["p_home_m15"]), 4),
            "exact_scores": exact_scores,
            "top_exact_score": top_exact["score"],
            "top_exact_prob": top_exact["prob"],
            "p_3sets": _r(snap["tp_w3"], 4),
            "p_4sets": _r(snap["tp_w4"], 4),
            "p_5sets": _r(snap["tp_w5"], 4),
            "tp": {
                "mean": _r(snap["tp_mean"], 1),
                "median": _r(snap["tp_median"], 1),
                "iqr_low": _r(snap["tp_iqr_low"], 1),
                "iqr_high": _r(snap["tp_iqr_high"], 1),
                "w3": _r(snap["tp_w3"], 5),
                "w4": _r(snap["tp_w4"], 5),
                "w5": _r(snap["tp_w5"], 5),
                "mu3": _r(snap["tp_mu3"], 3),
                "mu4": _r(snap["tp_mu4"], 3),
                "mu5": _r(snap["tp_mu5"], 3),
                "sd3": _r(snap["tp_sd3"], 3),
                "sd4": _r(snap["tp_sd4"], 3),
                "sd5": _r(snap["tp_sd5"], 3),
                "p_over_175_5": _r(snap["p_over_175_5"], 4),
                "p_over_180_5": _r(snap["p_over_180_5"], 4),
                "p_over_185_5": _r(snap["p_over_185_5"], 4),
            },
            "ou": {
                "line": float(req.ou_line),
                "p_over": round(p_over, 4),
                "p_under": round(p_under, 4),
                "fair_odds_over": round(1.0 / p_over, 2),
                "fair_odds_under": round(1.0 / p_under, 2),
            },
            "warnings": list(snap.get("warnings", [])),
            "resolved_tags": _py(snap.get("resolved_tags", [])),
            "prob_source": meta["prob_source"],
            "ai_applied": bool(meta["has_ai_adjustment"]),
            "delta_ai_logit": meta["delta_ai_logit"],
            "rd_sum_eff": _r(snap.get("uncertainty_rd_sum_eff", row["uncertainty_rd_sum"]), 1),
        }

    def compute_ou(self, req: OuRequest) -> Dict[str, Any]:
        row = self._get_row(req.match_id)
        snap, meta = self._compute_snapshot(
            row, req.home_absent, req.away_absent, req.allow_top1_opposite_stack, ai_mode=req.ai_mode
        )
        has_shock = bool(meta["has_manual_shock"] or meta["has_ai_adjustment"])
        p_over, p_under = dynamic_ou_probs(
            float(snap["tp_w3"]),
            float(snap["tp_w4"]),
            float(snap["tp_w5"]),
            float(snap["tp_mu3"]),
            float(snap["tp_mu4"]),
            float(snap["tp_mu5"]),
            float(snap["tp_sd3"]),
            float(snap["tp_sd4"]),
            float(snap["tp_sd5"]),
            float(req.line),
        )
        return {
            "match_id": req.match_id,
            "line": float(req.line),
            "has_shock": has_shock,
            "p_over": round(p_over, 4),
            "p_under": round(p_under, 4),
            "fair_odds_over": round(1.0 / p_over, 2),
            "fair_odds_under": round(1.0 / p_under, 2),
        }

    def compute_price(self, req: PriceRequest) -> Dict[str, Any]:
        row = self._get_row(req.match_id)
        snap, meta = self._compute_snapshot(
            row, req.home_absent, req.away_absent, req.allow_top1_opposite_stack, ai_mode=req.ai_mode
        )
        has_shock = bool(meta["has_manual_shock"] or meta["has_ai_adjustment"])
        rd_eff = float(snap.get("uncertainty_rd_sum_eff", row["uncertainty_rd_sum"]))

        # Optional Market-Implied 1C: anchor p_home to liquid ML market odds and re-derive full 1C matrix
        market_anchored = False
        anchor_ml_p_home: Optional[float] = None
        if req.shrink_mode == "market_implied" and req.market_anchor_ml_odds and len(req.market_anchor_ml_odds) == 2:
            if all(o > 1.0 for o in req.market_anchor_ml_odds):
                assert self._set_model is not None
                q_ml, vig_ml = devig_odds(req.market_anchor_ml_odds, method=req.devig or "power")
                # Blend 35% model + 65% liquid ML market or pure devig when vig is tight
                p_anc_arr, _ = bayesian_shrink_probs(
                    [float(snap["p_home"]), float(snap["p_away"])],
                    [float(q_ml[0]), float(q_ml[1])],
                    rd_sum=rd_eff,
                    vig_pct=vig_ml,
                )
                p_anc_h = float(p_anc_arr[0])
                anchor_ml_p_home = round(p_anc_h, 4)
                hca_eff = float(row.get("core_hca_logit", 0.0))
                set_res = self._set_model.predict_from_match_prob(
                    np.array([p_anc_h], dtype=np.float64),
                    hca_match_logit=np.array([hca_eff], dtype=np.float64),
                    rd_rss=np.array([rd_eff], dtype=np.float64),
                )
                snap = dict(snap)
                snap["p_home"] = float(set_res["p_home"][0])
                snap["p_away"] = 1.0 - snap["p_home"]
                snap["p_home_m15"] = float(set_res["p_home_m15"][0])
                snap["p_away_m15"] = float(set_res["p_away_m15"][0])
                for idx, (_, col) in enumerate(EXACT_COLS):
                    snap[col] = float(set_res["p_exact"][0, idx])
                snap["p_3sets"] = float(set_res["p_3sets"][0])
                snap["p_4sets"] = float(set_res["p_4sets"][0])
                snap["p_5sets"] = float(set_res["p_5sets"][0])
                if self._tp_model is not None:
                    avg_pps_val = float(row.get("avg_pts_per_set_ewma", 45.2))
                    tp_df = pd.DataFrame(
                        [
                            {
                                "gender": "M",
                                "country": "PL",
                                "division_tier": 1,
                                "is_post_covid": 1,
                                "season": "2026-27",
                            }
                        ]
                    )
                    tp_out = self._tp_model.predict_params(
                        tp_df,
                        np.array([snap["p_home"]], dtype=np.float64),
                        np.array([snap["p_3sets"]], dtype=np.float64),
                        np.array([snap["p_4sets"]], dtype=np.float64),
                        np.array([snap["p_5sets"]], dtype=np.float64),
                        avg_pps=np.array([avg_pps_val], dtype=np.float64),
                    )
                    for k in ("tp_w3", "tp_w4", "tp_w5", "tp_mu3", "tp_mu4", "tp_mu5", "tp_sd3", "tp_sd4", "tp_sd5"):
                        snap[k] = float(tp_out[k][0])
                market_anchored = True

        mkt = req.market
        if mkt == "ml":
            if len(req.odds) != 2:
                raise ValueError("Rynek ML wymaga listy 2 pozycji [Gospodarz, Gość] (jedna może być pusta).")
            probs = [float(snap["p_home"]), float(snap["p_away"])]
            labels = ["home", "away"]
        elif mkt == "hcp_m15":
            if len(req.odds) != 2:
                raise ValueError("Rynek Handicap ±1.5 wymaga listy 2 pozycji.")
            if req.side == "away":
                probs = [float(snap["p_away_m15"]), 1.0 - float(snap["p_away_m15"])]
                labels = ["away_m15", "home_p15"]
            else:
                probs = [float(snap["p_home_m15"]), 1.0 - float(snap["p_home_m15"])]
                labels = ["home_m15", "away_p15"]
        elif mkt == "hcp_m25":
            if len(req.odds) != 2:
                raise ValueError("Rynek Handicap ±2.5 wymaga listy 2 pozycji.")
            if req.side == "away":
                p_a25 = float(snap["p_0_3"])
                probs = [p_a25, 1.0 - p_a25]
                labels = ["away_m25", "home_p25"]
            else:
                p_h25 = float(snap["p_3_0"])
                probs = [p_h25, 1.0 - p_h25]
                labels = ["home_m25", "away_p25"]
        elif mkt == "sets_ou_35":
            if len(req.odds) != 2:
                raise ValueError("Rynek O/U 3.5 setów wymaga listy 2 pozycji.")
            p_u35 = float(snap["p_3sets"]) if "p_3sets" in snap else float(snap["tp_w3"])
            probs = [1.0 - p_u35, p_u35]
            labels = ["over_3.5", "under_3.5"]
        elif mkt == "sets_ou_45":
            if len(req.odds) != 2:
                raise ValueError("Rynek O/U 4.5 setów wymaga listy 2 pozycji.")
            p_o45 = float(snap["p_5sets"]) if "p_5sets" in snap else float(snap["tp_w5"])
            probs = [p_o45, 1.0 - p_o45]
            labels = ["over_4.5", "under_4.5"]
        elif mkt == "sets_3way":
            if len(req.odds) != 3:
                raise ValueError("Rynek Dokładna liczba setów wymaga listy 3 pozycji [3 sety, 4 sety, 5 setów].")
            p3 = float(snap["p_3sets"]) if "p_3sets" in snap else float(snap["tp_w3"])
            p4 = float(snap["p_4sets"]) if "p_4sets" in snap else float(snap["tp_w4"])
            p5 = float(snap["p_5sets"]) if "p_5sets" in snap else float(snap["tp_w5"])
            probs = [p3, p4, p5]
            labels = ["3_sets", "4_sets", "5_sets"]
        elif mkt == "exact":
            if len(req.odds) != 6:
                raise ValueError("Rynek Dokładny Wynik wymaga listy 6 pozycji (3:0, 3:1, 3:2, 2:3, 1:3, 0:3).")
            probs = [float(snap[col]) for _, col in EXACT_COLS]
            labels = [lbl for lbl, _ in EXACT_COLS]
        elif mkt == "ou":
            if len(req.odds) != 2:
                raise ValueError("Rynek Total Points O/U wymaga listy 2 pozycji [Over, Under].")
            if req.line is None:
                raise ValueError("Podaj linię punktów (np. 180.5) dla rynku Total Points O/U.")
            p_over, p_under = dynamic_ou_probs(
                float(snap["tp_w3"]),
                float(snap["tp_w4"]),
                float(snap["tp_w5"]),
                float(snap["tp_mu3"]),
                float(snap["tp_mu4"]),
                float(snap["tp_mu5"]),
                float(snap["tp_sd3"]),
                float(snap["tp_sd4"]),
                float(snap["tp_sd5"]),
                float(req.line),
            )
            probs = [p_over, p_under]
            labels = [f"over_{req.line:.1f}", f"under_{req.line:.1f}"]
        else:
            raise ValueError(f"Nieobsługiwany rynek: {mkt}")

        prior_exp = open_match_exposure_pct(str(row["match_id"]), self.config.ledger_path)
        tb_probs = (float(snap["p_3_2"]), float(snap["p_2_3"]))
        ou_dens_info = (
            ou_line_density(
                float(snap["tp_w3"]),
                float(snap["tp_w4"]),
                float(snap["tp_w5"]),
                float(snap["tp_mu3"]),
                float(snap["tp_mu4"]),
                float(snap["tp_mu5"]),
                float(snap["tp_sd3"]),
                float(snap["tp_sd4"]),
                float(snap["tp_sd5"]),
                float(req.line),
            )
            if (mkt == "ou" and req.line is not None)
            else None
        )
        m_dt_s = str(row["date"])[:10]
        fav_cid = str(row["home_club_id"]) if float(snap["p_home"]) >= 0.5 else str(row["away_club_id"])
        fav_cev_fat = compute_deterministic_cup_fatigue(
            club_id=fav_cid, match_date=m_dt_s, cups_by_key=self._external_cups
        )
        priced = price_market(
            probs=probs,
            odds=req.odds,
            labels=labels,
            market=mkt,
            rd_sum=rd_eff,
            model_mode=str(row.get("model_mode", "Core_MatchOnly")),
            has_shock=has_shock,
            devig_method=req.devig,
            tax_rate=req.tax_rate,
            kelly_frac=req.kelly_frac,
            bankroll=req.bankroll,
            existing_match_exposure_pct=prior_exp,
            shrink_mode="raw" if market_anchored else req.shrink_mode,
            super_przewaga=req.super_przewaga,
            exact_tiebreak_probs=tb_probs,
            favorite_trap_risk=bool(fav_cev_fat.get("has_fatigue")),
            ou_density_info=ou_dens_info,
        )
        if meta["has_ai_adjustment"]:
            for sel in priced.get("selections", []):
                sel.setdefault("flags", []).append("AI_ADJUSTED")
        if market_anchored:
            for sel in priced.get("selections", []):
                sel.setdefault("flags", []).append(f"MARKET_IMPLIED_1C(pH={anchor_ml_p_home})")
        priced["match_id"] = str(row["match_id"])
        priced["home_team"] = str(row["home_team"])
        priced["away_team"] = str(row["away_team"])
        priced["has_shock"] = has_shock
        priced["prob_source"] = "market_implied_1c" if market_anchored else meta["prob_source"]
        priced["market_anchored"] = market_anchored
        priced["anchor_ml_p_home"] = anchor_ml_p_home
        priced["ai_applied"] = bool(meta["has_ai_adjustment"])
        priced["ai_mode"] = req.ai_mode
        priced["ai_delta_logit"] = meta["delta_ai_logit"]
        priced["rd_sum"] = _r(rd_eff, 1)
        priced["rd_sum_base"] = _r(row["uncertainty_rd_sum"], 1)
        priced["existing_match_exposure_pct"] = round(prior_exp * 100.0, 2)
        priced["per_match_cap_pct"] = round(DEFAULT_PER_MATCH_CAP * 100.0, 2)
        priced["shock_warnings"] = list(snap.get("warnings", []))
        priced["line"] = req.line
        return _py(priced)

    def compute_ako(self, req: AkoPriceRequest) -> Dict[str, Any]:
        legs_dicts = [l.model_dump() for l in req.legs]
        return _py(
            price_ako(
                legs=legs_dicts,
                promo_preset=req.promo_preset,
                bankroll=req.bankroll,
                kelly_frac=req.kelly_frac,
            )
        )

    # ── Write Endpoints (Serialized via `_write_lock` + Backup + Sync) ───────

    def add_live_result(self, req: LiveResultRequest) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "match_id": req.match_id.strip(),
            "status": req.status,
            "source": req.source,
        }
        if req.date:
            rec["date"] = req.date
        if req.rescheduled_date:
            rec["rescheduled_date"] = req.rescheduled_date
        if req.home_club_id:
            rec["home_club_id"] = req.home_club_id
        if req.away_club_id:
            rec["away_club_id"] = req.away_club_id
        if req.status == "played":
            if req.home_sets is None or req.away_sets is None:
                raise ValueError("Dla statusu 'played' wymagane są pola home_sets oraz away_sets.")
            rec["home_sets"] = int(req.home_sets)
            rec["away_sets"] = int(req.away_sets)
            if req.set_scores:
                cleaned_sets = [s.strip() for s in req.set_scores if s.strip()]
                if cleaned_sets:
                    rec["set_scores"] = cleaned_sets

        with self._write_lock:
            self.config.persistence.backup_file(self.config.live_results_path)
            saved = append_live_result(rec, live_path=self.config.live_results_path)
            self.config.persistence.push_file(
                self.config.live_results_path, f"Add live result {saved['match_id']} ({saved['status']})"
            )

            audit_res = None
            if req.auto_update:
                upd = run_pl_m_live_update(
                    live_path=self.config.live_results_path,
                    stage3_dir=self.config.stage3_dir,
                    output_dir=self.config.live_output_dir,
                    write_outputs=True,
                )
                self._upcoming_df = upd["upcoming"]
                self._ratings_df = upd["ratings"]
                self._rebuild_historical_context()
                audit_res = upd["audit"]

            settle_res = None
            if req.auto_settle and self.config.ledger_path.exists():
                self.config.persistence.backup_file(self.config.ledger_path)
                settle_res = engine_settle_bets(self.config.ledger_path, self.config.live_results_path)
                if settle_res.get("settled_now", 0) > 0:
                    self.config.persistence.push_file(
                        self.config.ledger_path, f"Auto-settle {settle_res['settled_now']} bets"
                    )

        return {
            "saved_record": _py(saved),
            "audit": _py(audit_res),
            "settlement": _py(settle_res),
        }

    def run_forecast_update(self, dry_run: bool = False) -> Dict[str, Any]:
        with self._write_lock:
            upd = run_pl_m_live_update(
                live_path=self.config.live_results_path,
                stage3_dir=self.config.stage3_dir,
                output_dir=self.config.live_output_dir,
                write_outputs=not dry_run,
            )
            if not dry_run:
                self._upcoming_df = upd["upcoming"]
                self._ratings_df = upd["ratings"]
                self._rebuild_historical_context()
            return {
                "dry_run": dry_run,
                "audit": _py(upd["audit"]),
            }

    def _derive_selection_prob(
        self, snap: Dict[str, Any], market: str, selection: str, line: Optional[float]
    ) -> float:
        mkt = market.lower()
        sel = selection.lower().strip()
        if mkt == "ml":
            if sel in ("home", "1"):
                return float(snap["p_home"])
            if sel in ("away", "2"):
                return float(snap["p_away"])
        elif mkt == "hcp_m15":
            if sel in ("home_m15", "home-1.5", "1-1.5"):
                return float(snap["p_home_m15"])
            if sel in ("away_p15", "away+1.5", "2+1.5"):
                return 1.0 - float(snap["p_home_m15"])
            if sel in ("away_m15", "away-1.5", "2-1.5"):
                return float(snap["p_away_m15"])
            if sel in ("home_p15", "home+1.5", "1+1.5"):
                return 1.0 - float(snap["p_away_m15"])
        elif mkt == "hcp_m25":
            if sel in ("home_m25", "home-2.5", "1-2.5"):
                return float(snap["p_3_0"])
            if sel in ("away_p25", "away+2.5", "2+2.5"):
                return 1.0 - float(snap["p_3_0"])
            if sel in ("away_m25", "away-2.5", "2-2.5"):
                return float(snap["p_0_3"])
            if sel in ("home_p25", "home+2.5", "1+2.5"):
                return 1.0 - float(snap["p_0_3"])
        elif mkt == "sets_ou_35":
            p_u35 = float(snap["p_3sets"]) if "p_3sets" in snap else float(snap["tp_w3"])
            if sel in ("over_3.5", "over3.5", "btts_yes", "obie_tak", "tak"):
                return 1.0 - p_u35
            if sel in ("under_3.5", "under3.5", "btts_no", "obie_nie", "nie"):
                return p_u35
        elif mkt == "sets_ou_45":
            p_o45 = float(snap["p_5sets"]) if "p_5sets" in snap else float(snap["tp_w5"])
            if sel in ("over_4.5", "over4.5", "tb_yes", "tiebreak_tak"):
                return p_o45
            if sel in ("under_4.5", "under4.5", "tb_no", "tiebreak_nie"):
                return 1.0 - p_o45
        elif mkt == "sets_3way":
            if sel in ("3_sets", "3", "3_sety"):
                return float(snap["p_3sets"]) if "p_3sets" in snap else float(snap["tp_w3"])
            if sel in ("4_sets", "4", "4_sety"):
                return float(snap["p_4sets"]) if "p_4sets" in snap else float(snap["tp_w4"])
            if sel in ("5_sets", "5", "5_sety"):
                return float(snap["p_5sets"]) if "p_5sets" in snap else float(snap["tp_w5"])
        elif mkt == "exact":
            norm = sel.replace("-", ":")
            for lbl, col in EXACT_COLS:
                if norm == lbl:
                    return float(snap[col])
        elif mkt == "ou":
            use_line = line
            if use_line is None:
                parts = sel.replace(" ", "_").split("_")
                use_line = float(parts[-1])
            p_over, p_under = dynamic_ou_probs(
                float(snap["tp_w3"]),
                float(snap["tp_w4"]),
                float(snap["tp_w5"]),
                float(snap["tp_mu3"]),
                float(snap["tp_mu4"]),
                float(snap["tp_mu5"]),
                float(snap["tp_sd3"]),
                float(snap["tp_sd4"]),
                float(snap["tp_sd5"]),
                float(use_line),
            )
            if sel.startswith("over"):
                return p_over
            if sel.startswith("under"):
                return p_under
        raise ValueError(f"Nie można automatycznie wyliczyć p_model dla market={market!r}, selection={selection!r}.")

    def log_bet(self, req: LogBetRequest) -> Dict[str, Any]:
        row = self._get_row(req.match_id)
        snap, meta = self._compute_snapshot(
            row, req.home_absent, req.away_absent, req.allow_top1_opposite_stack, ai_mode=req.ai_mode
        )
        has_shock = bool(meta["has_manual_shock"] or meta["has_ai_adjustment"])
        p_model = (
            float(req.p_model)
            if req.p_model is not None
            else self._derive_selection_prob(snap, req.market, req.selection, req.line)
        )
        shock_tags = req.shock_tags
        if not shock_tags and has_shock:
            parts = []
            if meta["has_ai_adjustment"]:
                parts.append(f"AI[{req.ai_mode}]:d={meta['delta_ai_logit']:+.3f}")
            if req.home_absent:
                parts.append("H:" + ",".join(req.home_absent))
            if req.away_absent:
                parts.append("A:" + ",".join(req.away_absent))
            shock_tags = " | ".join(parts)

        with self._write_lock:
            self.config.persistence.backup_file(self.config.ledger_path)
            entry, warnings = engine_log_bet(
                match_id=str(row["match_id"]),
                date=str(row["date"]),
                home_team=str(row["home_team"]),
                away_team=str(row["away_team"]),
                market=req.market,
                selection=req.selection,
                odds_taken=req.odds_taken,
                stake_units=req.stake_units,
                p_model=p_model,
                rd_sum=float(row["uncertainty_rd_sum"]),
                bankroll_at_bet=req.bankroll_at_bet,
                tax_rate=req.tax_rate,
                bookmaker=req.bookmaker,
                model_mode=str(row.get("model_mode", "Core_MatchOnly")),
                shock_tags=shock_tags,
                edge_vs_devig=req.edge_vs_devig,
                line=req.line,
                ledger_path=self.config.ledger_path,
            )
            self.config.persistence.push_file(self.config.ledger_path, f"Log bet {entry['bet_id']}")
        return {
            "entry": _py(entry),
            "warnings": warnings,
            "ledger_report": _py(report_ledger(self.config.ledger_path)),
        }

    def set_closing_odds(self, bet_id: str, req: ClosingOddsRequest) -> Dict[str, Any]:
        if req.selection_index >= len(req.closing_odds):
            raise ValueError("selection_index przekracza liczbę podanych kursów zamknięcia.")
        with self._write_lock:
            self.config.persistence.backup_file(self.config.ledger_path)
            entry = engine_set_closing_odds(
                bet_id=bet_id,
                closing_odds_vec=req.closing_odds,
                selection_index=req.selection_index,
                devig_method=req.devig_method,
                ledger_path=self.config.ledger_path,
            )
            self.config.persistence.push_file(self.config.ledger_path, f"Set closing odds {bet_id}")
        return {
            "entry": _py(entry),
            "ledger_report": _py(report_ledger(self.config.ledger_path)),
        }

    def settle_bets(self) -> Dict[str, Any]:
        with self._write_lock:
            self.config.persistence.backup_file(self.config.ledger_path)
            res = engine_settle_bets(self.config.ledger_path, self.config.live_results_path)
            if res.get("settled_now", 0) > 0:
                self.config.persistence.push_file(
                    self.config.ledger_path, f"Settle {res['settled_now']} bets"
                )
        return {
            "settlement": _py(res),
            "ledger_report": _py(report_ledger(self.config.ledger_path)),
            "ledger_entries": _py(list(reversed(read_ledger(self.config.ledger_path)))),
        }
