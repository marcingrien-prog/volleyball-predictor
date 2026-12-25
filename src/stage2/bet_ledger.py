"""
Betting Ledger, Automatic Settlement, and Closing Line Value (CLV) / ROI Tracker for PL_M 2026-27.

Append-only JSONL ledger stored at `data_live/bets_ledger_pl_m_2026_27.jsonl`.
Primary live KPI on small samples (~100 matches): Closing Line Value (`clv_odds_pct`).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Sequence

import numpy as np
import pandas as pd

from src.stage2.betting_math import (
    DEFAULT_PER_MATCH_CAP,
    DEFAULT_TAX_RATE,
    devig_odds,
    effective_odds,
)
from src.stage2.live_store import (
    DATA_LIVE_DIR,
    DEFAULT_LIVE_RESULTS_PATH,
    parse_and_validate_bo5_sets,
    read_live_records,
)

DEFAULT_LEDGER_PATH = DATA_LIVE_DIR / "bets_ledger_pl_m_2026_27.jsonl"


def read_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> List[Dict[str, Any]]:
    """Read bet ledger; latest update per `bet_id` wins."""
    if not ledger_path.exists():
        return []
    by_id: Dict[str, Dict[str, Any]] = {}
    for raw in ledger_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        rec = json.loads(s)
        by_id[str(rec["bet_id"])] = rec
    return list(by_id.values())


def _append_entry(entry: Dict[str, Any], ledger_path: Path = DEFAULT_LEDGER_PATH) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def open_match_exposure_pct(
    match_id: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> float:
    """Return total open stake fraction (stake / bankroll_at_bet) already committed on `match_id`."""
    entries = read_ledger(ledger_path)
    tot = 0.0
    for e in entries:
        if e.get("match_id") == match_id and e.get("status") == "open":
            br = max(float(e.get("bankroll_at_bet", 100.0)), 1e-6)
            tot += float(e.get("stake_units", 0.0)) / br
    return tot


def log_bet(
    match_id: str,
    date: str,
    home_team: str,
    away_team: str,
    market: str,
    selection: str,
    odds_taken: float,
    stake_units: float,
    p_model: float,
    rd_sum: float,
    bankroll_at_bet: float = 100.0,
    tax_rate: float = DEFAULT_TAX_RATE,
    bookmaker: str = "PL_Book",
    model_mode: str = "Core_MatchOnly",
    shock_tags: Optional[str] = None,
    edge_vs_devig: Optional[float] = None,
    line: Optional[float] = None,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> Tuple[Dict[str, Any], List[str]]:
    """Log a new bet with full pre-match model snapshot and correlation warning check."""
    warnings: List[str] = []
    prior_exp = open_match_exposure_pct(match_id, ledger_path)
    new_exp = prior_exp + float(stake_units) / max(float(bankroll_at_bet), 1e-6)
    if prior_exp > 0.0:
        warnings.append(
            f"Correlated exposure warning: match {match_id} already had {prior_exp*100:.2f}% open; "
            f"total is now {new_exp*100:.2f}% (cap {DEFAULT_PER_MATCH_CAP*100:.1f}%)."
        )

    o_eff = effective_odds(float(odds_taken), tax_rate=tax_rate)
    ev = float(p_model) * o_eff - 1.0
    bet_id = f"BET_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6].upper()}"

    entry: Dict[str, Any] = {
        "bet_id": bet_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "match_id": str(match_id),
        "date": str(date),
        "home_team": str(home_team),
        "away_team": str(away_team),
        "market": str(market).lower(),
        "selection": str(selection).lower(),
        "line": float(line) if line is not None else None,
        "bookmaker": str(bookmaker),
        "model_mode": str(model_mode),
        "shock_tags": shock_tags,
        "p_model": round(float(p_model), 5),
        "fair_odds": round(1.0 / max(float(p_model), 1e-6), 4),
        "uncertainty_rd_sum": round(float(rd_sum), 2),
        "odds_taken": round(float(odds_taken), 4),
        "tax_rate": float(tax_rate),
        "odds_eff": round(o_eff, 4),
        "ev_at_bet": round(ev, 5),
        "edge_vs_devig": round(float(edge_vs_devig), 5) if edge_vs_devig is not None else None,
        "stake_units": round(float(stake_units), 4),
        "bankroll_at_bet": round(float(bankroll_at_bet), 4),
        "closing_odds": None,
        "closing_devig_method": None,
        "p_close_devig": None,
        "clv_prob": None,
        "clv_odds_pct": None,
        "status": "open",
        "pnl_units": None,
        "settled_at_utc": None,
    }
    _append_entry(entry, ledger_path)
    return entry, warnings


def set_closing_odds(
    bet_id: str,
    closing_odds_vec: Sequence[float],
    selection_index: int = 0,
    devig_method: str = "power",
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> Dict[str, Any]:
    """Attach closing market odds to an existing bet and compute Closing Line Value (CLV)."""
    entries = {e["bet_id"]: e for e in read_ledger(ledger_path)}
    if bet_id not in entries:
        raise KeyError(f"Unknown bet_id: {bet_id}")
    entry = dict(entries[bet_id])
    q_close, _ = devig_odds(closing_odds_vec, method=devig_method)
    p_close = float(q_close[int(selection_index)])
    o_raw = float(entry.get("odds_taken") or entry["odds_eff"])
    o_eff = float(entry["odds_eff"])
    clv_prob = p_close - (1.0 / o_eff)
    clv_odds_pct = (o_eff * p_close - 1.0) * 100.0
    # Pure market-beating CLV separated from turnover tax drag
    clv_raw_prob = p_close - (1.0 / o_raw)
    clv_raw_pct = (o_raw * p_close - 1.0) * 100.0

    entry["closing_odds"] = [round(float(x), 4) for x in closing_odds_vec]
    entry["closing_devig_method"] = str(devig_method)
    entry["p_close_devig"] = round(p_close, 5)
    entry["clv_prob"] = round(clv_prob, 5)
    entry["clv_odds_pct"] = round(clv_odds_pct, 3)
    entry["clv_raw_prob"] = round(clv_raw_prob, 5)
    entry["clv_raw_pct"] = round(clv_raw_pct, 3)
    _append_entry(entry, ledger_path)
    return entry


def _evaluate_bet_outcome(bet: Dict[str, Any], result_rec: Dict[str, Any]) -> Optional[str]:
    """Return 'won', 'lost', or 'void' for a bet given a validated live result record."""
    status = str(result_rec.get("status", "played")).lower()
    if status == "walkover":
        return "void"
    if status != "played":
        return None

    parsed = parse_and_validate_bo5_sets(
        int(result_rec["home_sets"]),
        int(result_rec["away_sets"]),
        result_rec.get("set_scores"),
    )
    hs, as_ = parsed["home_sets"], parsed["away_sets"]
    mkt = str(bet["market"]).lower()
    sel = str(bet["selection"]).lower()

    if mkt == "ml":
        if sel in ("home", "1"):
            return "won" if hs > as_ else "lost"
        if sel in ("away", "2"):
            return "won" if as_ > hs else "lost"
    elif mkt == "hcp_m15":
        if sel in ("home_m15", "home-1.5", "1-1.5"):
            return "won" if (hs - as_) >= 2 else "lost"
        if sel in ("away_p15", "away+1.5", "2+1.5"):
            return "won" if (hs - as_) < 2 else "lost"
        if sel in ("away_m15", "away-1.5", "2-1.5"):
            return "won" if (as_ - hs) >= 2 else "lost"
        if sel in ("home_p15", "home+1.5", "1+1.5"):
            return "won" if (as_ - hs) < 2 else "lost"
    elif mkt == "hcp_m25":
        if sel in ("home_m25", "home-2.5", "1-2.5"):
            return "won" if (hs == 3 and as_ == 0) else "lost"
        if sel in ("away_p25", "away+2.5", "2+2.5"):
            return "won" if as_ >= 1 else "lost"
        if sel in ("away_m25", "away-2.5", "2-2.5"):
            return "won" if (as_ == 3 and hs == 0) else "lost"
        if sel in ("home_p25", "home+2.5", "1+2.5"):
            return "won" if hs >= 1 else "lost"
    elif mkt == "sets_ou_35":
        tot_sets = hs + as_
        if sel in ("over_3.5", "over3.5", "btts_yes", "obie_tak", "tak"):
            return "won" if tot_sets >= 4 else "lost"
        if sel in ("under_3.5", "under3.5", "btts_no", "obie_nie", "nie"):
            return "won" if tot_sets == 3 else "lost"
    elif mkt == "sets_ou_45":
        tot_sets = hs + as_
        if sel in ("over_4.5", "over4.5", "tb_yes", "tiebreak_tak"):
            return "won" if tot_sets == 5 else "lost"
        if sel in ("under_4.5", "under4.5", "tb_no", "tiebreak_nie"):
            return "won" if tot_sets <= 4 else "lost"
    elif mkt == "sets_3way":
        tot_sets = hs + as_
        if sel in ("3_sets", "3", "3_sety"):
            return "won" if tot_sets == 3 else "lost"
        if sel in ("4_sets", "4", "4_sety"):
            return "won" if tot_sets == 4 else "lost"
        if sel in ("5_sets", "5", "5_sety"):
            return "won" if tot_sets == 5 else "lost"
    elif mkt == "exact":
        actual = f"{hs}:{as_}"
        return "won" if sel.replace("-", ":") == actual else "lost"
    elif mkt == "ou":
        tot = parsed["total_points_true"]
        if not (tot is not None and np.isfinite(tot)):
            return None  # cannot settle O/U without set_scores
        line = bet.get("line")
        if line is None:
            # Parse from selection like "over_180.5"
            parts = sel.replace(" ", "_").split("_")
            line = float(parts[-1])
        line_f = float(line)
        if abs(float(tot) - line_f) < 1e-9:
            return "void"  # integer push
        if sel.startswith("over"):
            return "won" if float(tot) > line_f else "lost"
        if sel.startswith("under"):
            return "won" if float(tot) < line_f else "lost"
    return None


def settle_bets(
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    live_results_path: Path = DEFAULT_LIVE_RESULTS_PATH,
) -> Dict[str, int]:
    """Automatically settle all open bets whose match_id has a played/walkover live result."""
    results_by_id = {str(r["match_id"]): r for r in read_live_records(live_results_path)}
    entries = read_ledger(ledger_path)
    settled_cnt = 0
    still_open = 0

    for e in entries:
        if e.get("status") != "open":
            continue
        res = results_by_id.get(str(e["match_id"]))
        if res is None:
            still_open += 1
            continue
        outcome = _evaluate_bet_outcome(e, res)
        if outcome is None:
            still_open += 1
            continue
        updated = dict(e)
        stake = float(e["stake_units"])
        o_eff = float(e["odds_eff"])
        updated["status"] = outcome
        if outcome == "won":
            updated["pnl_units"] = round(stake * (o_eff - 1.0), 4)
        elif outcome == "lost":
            updated["pnl_units"] = round(-stake, 4)
        else:
            updated["pnl_units"] = 0.0
        updated["settled_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _append_entry(updated, ledger_path)
        settled_cnt += 1

    return {"settled_now": settled_cnt, "still_open": still_open}


def report_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> Dict[str, Any]:
    """Aggregate realized ROI, Expected EV, Max Drawdown, and primary live KPI: CLV."""
    entries = read_ledger(ledger_path)
    if not entries:
        return {"n_total": 0, "message": "Ledger is empty."}

    df = pd.DataFrame(entries)
    settled = df.loc[df["status"].isin(["won", "lost", "void"])].copy()
    has_clv = df.loc[df["clv_odds_pct"].notna()].copy()

    def _agg(sub: pd.DataFrame) -> Dict[str, Any]:
        s_set = sub.loc[sub["status"].isin(["won", "lost", "void"])].copy()
        s_dec = s_set.loc[s_set["status"].isin(["won", "lost"])]
        s_clv = sub.loc[sub["clv_odds_pct"].notna()]
        staked = float(s_dec["stake_units"].sum()) if len(s_dec) else 0.0
        pnl = float(s_set["pnl_units"].fillna(0.0).sum()) if len(s_set) else 0.0
        wins = int((s_set["status"] == "won").sum())
        decided = int(len(s_dec))
        # Max drawdown on chronologically sorted realized PnL
        if len(s_set):
            sort_cols = [c for c in ("date", "settled_at_utc", "timestamp_utc") if c in s_set.columns]
            s_ord = s_set.sort_values(sort_cols, kind="mergesort", na_position="last") if sort_cols else s_set
            cum = s_ord["pnl_units"].fillna(0.0).cumsum().to_numpy(dtype=np.float64)
            peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
            max_dd = float(np.max(peak - cum))
        else:
            max_dd = 0.0
        return {
            "n_bets": int(len(sub)),
            "n_settled": int(len(s_set)),
            "hit_rate_pct": round(100.0 * wins / decided, 2) if decided > 0 else None,
            "staked_units": round(staked, 2),
            "pnl_units": round(pnl, 2),
            "roi_pct": round(100.0 * pnl / staked, 2) if staked > 0 else None,
            "expected_ev_pct": round(float(sub["ev_at_bet"].mean()) * 100.0, 2) if len(sub) else None,
            "n_clv": int(len(s_clv)),
            "mean_clv_pct": round(float(s_clv["clv_odds_pct"].mean()), 2) if len(s_clv) else None,
            "clv_beat_rate_pct": round(float((s_clv["clv_odds_pct"] > 0).mean()) * 100.0, 2)
            if len(s_clv)
            else None,
            "max_drawdown_units": round(max_dd, 2),
        }

    by_market = {str(m): _agg(sub) for m, sub in df.groupby("market")}
    return {
        "overall": _agg(df),
        "by_market": by_market,
        "n_open": int((df["status"] == "open").sum()),
        "n_settled": int(len(settled)),
        "n_with_clv": int(len(has_clv)),
    }
