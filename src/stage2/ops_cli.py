r"""
Unified Production Ops & Betting CLI for PlusLiga 2026-27 (Stage 3).

Default Polish betting tax: 12% (`--tax-rate 0.12`). Use `--tax-rate 0.0` for tax-free books.

Subcommands:
  add-result        Append a validated Bo5 result / walkover / reschedule to data_live/
  update-forecasts  Run deterministic ~1s stateless PL_M re-run -> outputs/stage3/live/
  price             Price EV / Edge / RD-aware Quarter-Kelly on any 1C market (with optional shock)
  log-bet           Record a bet in data_live/bets_ledger_pl_m_2026_27.jsonl
  set-closing       Attach closing odds to compute Closing Line Value (CLV)
  settle-bets       Auto-settle open bets against live_results_pl_m_2026_27.jsonl
  report-ledger     Print realized ROI, Expected EV, Drawdown, and CLV report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd

from src.stage2.bet_ledger import (
    DEFAULT_LEDGER_PATH,
    log_bet,
    open_match_exposure_pct,
    report_ledger,
    set_closing_odds,
    settle_bets,
)
from src.stage2.betting_math import (
    DEFAULT_KELLY_FRAC,
    DEFAULT_TAX_RATE,
    dynamic_ou_probs,
    price_market,
)
from src.stage2.live_store import (
    DEFAULT_LIVE_RESULTS_PATH,
    append_live_result,
)
from src.stage2.live_update import run_pl_m_live_update
from src.stage2.predict_upcoming import apply_shock_to_row, load_upcoming_and_models


def _parse_float_csv(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def cmd_add_result(args: argparse.Namespace) -> None:
    rec = {
        "match_id": args.match_id,
        "status": args.status,
        "source": args.source,
    }
    if args.date:
        rec["date"] = args.date
    if args.rescheduled_date:
        rec["rescheduled_date"] = args.rescheduled_date
    if args.home_club_id:
        rec["home_club_id"] = args.home_club_id
    if args.away_club_id:
        rec["away_club_id"] = args.away_club_id
    if args.status == "played":
        hs, as_ = [int(x) for x in args.score.replace("-", ":").split(":")]
        rec["home_sets"] = hs
        rec["away_sets"] = as_
        if args.sets:
            rec["set_scores"] = [x.strip() for x in args.sets.split(",") if x.strip()]
    saved = append_live_result(rec, live_path=Path(args.live_file))
    print(f"[OK] Saved live record: {json.dumps(saved, ensure_ascii=False)}")


def cmd_update_forecasts(args: argparse.Namespace) -> None:
    res = run_pl_m_live_update(live_path=Path(args.live_file), write_outputs=not args.dry_run)
    audit = res["audit"]
    print(
        f"[LIVE UPDATE] played={audit['pl_m_2026_27_played_total']} | "
        f"upcoming={audit['pl_m_2026_27_upcoming_total']} | "
        f"coherence={audit['coherence_passed']} (max_ml_err={audit['max_ml_err']:.2e}) | "
        f"elapsed={audit['elapsed_s']:.3f}s"
    )
    if args.show_ratings:
        print(res["ratings"].to_string(index=False))


def cmd_price(args: argparse.Namespace) -> None:
    df, set_model, tp_model = load_upcoming_and_models(use_live=not args.no_live, prefer_stage3=True)
    sub = df.loc[df["match_id"] == args.match_id] if args.match_id else df
    if args.home:
        sub = sub.loc[sub["home_team"].str.contains(args.home, case=False, na=False)]
    if args.away:
        sub = sub.loc[sub["away_team"].str.contains(args.away, case=False, na=False)]
    if len(sub) != 1:
        raise ValueError(f"Expected 1 matching fixture, found {len(sub)}. Specify --match-id.")
    row = sub.iloc[0]

    home_abs = [t.strip() for t in (args.home_absent or "").split(",") if t.strip()]
    away_abs = [t.strip() for t in (args.away_absent or "").split(",") if t.strip()]
    has_shock = bool(home_abs or away_abs)

    if has_shock:
        snap = apply_shock_to_row(row, set_model, home_abs, away_abs, gender="M", tp_model=tp_model)
        for w in snap.get("warnings", []):
            print(f"[WARNING] {w}")
    else:
        snap = row.to_dict()

    odds = _parse_float_csv(args.odds)
    mkt = args.market.lower()
    if mkt == "ml":
        probs = [float(snap["p_home"]), float(snap["p_away"])]
        labels = ["home", "away"]
    elif mkt == "hcp_m15":
        if args.side == "away":
            probs = [float(snap["p_away_m15"]), 1.0 - float(snap["p_away_m15"])]
            labels = ["away_m15", "home_p15"]
        else:
            probs = [float(snap["p_home_m15"]), 1.0 - float(snap["p_home_m15"])]
            labels = ["home_m15", "away_p15"]
    elif mkt == "exact":
        probs = [float(snap[c]) for c in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")]
        labels = ["3:0", "3:1", "3:2", "2:3", "1:3", "0:3"]
    elif mkt == "ou":
        if args.line is None:
            raise ValueError("--line is required for --market ou (e.g. --line 180.5)")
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
            float(args.line),
        )
        probs = [p_over, p_under]
        labels = [f"over_{args.line:.1f}", f"under_{args.line:.1f}"]
    else:
        raise ValueError(f"Unsupported market: {mkt}")

    prior_exp = open_match_exposure_pct(str(row["match_id"]), Path(args.ledger_file))
    priced = price_market(
        probs=probs,
        odds=odds,
        labels=labels,
        market=mkt,
        rd_sum=float(row["uncertainty_rd_sum"]),
        model_mode=str(row.get("model_mode", "Core_MatchOnly")),
        has_shock=has_shock,
        devig_method=args.devig,
        tax_rate=args.tax_rate,
        kelly_frac=args.kelly,
        bankroll=args.bankroll,
        existing_match_exposure_pct=prior_exp,
    )
    print(f"=== {row['date']} | {row['home_team']} vs {row['away_team']} [{row['match_id']}] ===")
    print(
        f"Market={priced['market']} | Devig={priced['devig_method']} (vig={priced['vig_pct']:.2f}%) | "
        f"Tax={priced['tax_rate']*100:.0f}% | RD={float(row['uncertainty_rd_sum']):.1f} | "
        f"Multipliers={priced['multipliers']}"
    )
    print(pd.DataFrame(priced["selections"]).to_string(index=False))


def cmd_log_bet(args: argparse.Namespace) -> None:
    df, _, _ = load_upcoming_and_models(use_live=not args.no_live, prefer_stage3=True)
    sub = df.loc[df["match_id"] == args.match_id]
    if len(sub) != 1:
        raise ValueError(f"match_id {args.match_id!r} not found in upcoming fixtures.")
    row = sub.iloc[0]
    p_model = float(args.p_model) if args.p_model is not None else float(row["p_home"])
    entry, warns = log_bet(
        match_id=str(row["match_id"]),
        date=str(row["date"]),
        home_team=str(row["home_team"]),
        away_team=str(row["away_team"]),
        market=args.market,
        selection=args.selection,
        odds_taken=args.odds,
        stake_units=args.stake,
        p_model=p_model,
        rd_sum=float(row["uncertainty_rd_sum"]),
        bankroll_at_bet=args.bankroll,
        tax_rate=args.tax_rate,
        bookmaker=args.book,
        model_mode=str(row.get("model_mode", "Core_MatchOnly")),
        shock_tags=args.shock_tags,
        line=args.line,
        ledger_path=Path(args.ledger_file),
    )
    for w in warns:
        print(f"[WARNING] {w}")
    print(f"[LOGGED] {entry['bet_id']} | EV={entry['ev_at_bet']*100:+.2f}% | eff_odds={entry['odds_eff']:.3f}")


def cmd_set_closing(args: argparse.Namespace) -> None:
    entry = set_closing_odds(
        bet_id=args.bet_id,
        closing_odds_vec=_parse_float_csv(args.odds),
        selection_index=args.selection_index,
        devig_method=args.devig,
        ledger_path=Path(args.ledger_file),
    )
    print(
        f"[CLV] {entry['bet_id']} | p_close_devig={entry['p_close_devig']:.4f} | "
        f"CLV={entry['clv_odds_pct']:+.2f}%"
    )


def cmd_settle(args: argparse.Namespace) -> None:
    res = settle_bets(Path(args.ledger_file), Path(args.live_file))
    print(f"[SETTLE] {res}")


def cmd_report(args: argparse.Namespace) -> None:
    rep = report_ledger(Path(args.ledger_file))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 PlusLiga 2026-27 Production Ops & Betting CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add-result", help="Append validated live match result / walkover / reschedule")
    p_add.add_argument("--match-id", required=True)
    p_add.add_argument("--status", default="played", choices=["played", "walkover", "rescheduled"])
    p_add.add_argument("--score", default=None, help="Set score e.g. '3:1'")
    p_add.add_argument("--sets", default=None, help="Comma-separated set scores e.g. '25:21,23:25,25:18,25:20'")
    p_add.add_argument("--date", default=None)
    p_add.add_argument("--rescheduled-date", default=None)
    p_add.add_argument("--home-club-id", default=None)
    p_add.add_argument("--away-club-id", default=None)
    p_add.add_argument("--source", default="plusliga.pl")
    p_add.add_argument("--live-file", default=str(DEFAULT_LIVE_RESULTS_PATH))
    p_add.set_defaults(func=cmd_add_result)

    p_upd = sub.add_parser("update-forecasts", help="Re-run PL_M live forecasts (~1s)")
    p_upd.add_argument("--live-file", default=str(DEFAULT_LIVE_RESULTS_PATH))
    p_upd.add_argument("--dry-run", action="store_true")
    p_upd.add_argument("--show-ratings", action="store_true")
    p_upd.set_defaults(func=cmd_update_forecasts)

    p_pr = sub.add_parser("price", help="Price EV / Edge / RD-aware Kelly (default tax 12%)")
    p_pr.add_argument("--match-id", default=None)
    p_pr.add_argument("--home", default=None)
    p_pr.add_argument("--away", default=None)
    p_pr.add_argument("--market", required=True, choices=["ml", "hcp_m15", "exact", "ou"])
    p_pr.add_argument("--side", default="home", choices=["home", "away"])
    p_pr.add_argument("--line", type=float, default=None)
    p_pr.add_argument("--odds", required=True, help="Comma-separated decimal odds for the full market")
    p_pr.add_argument("--devig", default=None, choices=["multiplicative", "power", "shin"])
    p_pr.add_argument("--tax-rate", type=float, default=DEFAULT_TAX_RATE)
    p_pr.add_argument("--kelly", type=float, default=DEFAULT_KELLY_FRAC)
    p_pr.add_argument("--bankroll", type=float, default=100.0)
    p_pr.add_argument("--home-absent", default="")
    p_pr.add_argument("--away-absent", default="")
    p_pr.add_argument("--no-live", action="store_true")
    p_pr.add_argument("--ledger-file", default=str(DEFAULT_LEDGER_PATH))
    p_pr.set_defaults(func=cmd_price)

    p_lb = sub.add_parser("log-bet", help="Log a bet to JSONL ledger")
    p_lb.add_argument("--match-id", required=True)
    p_lb.add_argument("--market", required=True, choices=["ml", "hcp_m15", "exact", "ou"])
    p_lb.add_argument("--selection", required=True)
    p_lb.add_argument("--odds", type=float, required=True)
    p_lb.add_argument("--stake", type=float, required=True)
    p_lb.add_argument("--p-model", type=float, default=None)
    p_lb.add_argument("--line", type=float, default=None)
    p_lb.add_argument("--bankroll", type=float, default=100.0)
    p_lb.add_argument("--tax-rate", type=float, default=DEFAULT_TAX_RATE)
    p_lb.add_argument("--book", default="PL_Book")
    p_lb.add_argument("--shock-tags", default=None)
    p_lb.add_argument("--no-live", action="store_true")
    p_lb.add_argument("--ledger-file", default=str(DEFAULT_LEDGER_PATH))
    p_lb.set_defaults(func=cmd_log_bet)

    p_cl = sub.add_parser("set-closing", help="Attach closing odds and compute CLV")
    p_cl.add_argument("--bet-id", required=True)
    p_cl.add_argument("--odds", required=True)
    p_cl.add_argument("--selection-index", type=int, default=0)
    p_cl.add_argument("--devig", default="power", choices=["multiplicative", "power", "shin"])
    p_cl.add_argument("--ledger-file", default=str(DEFAULT_LEDGER_PATH))
    p_cl.set_defaults(func=cmd_set_closing)

    p_st = sub.add_parser("settle-bets", help="Settle open bets from live results JSONL")
    p_st.add_argument("--ledger-file", default=str(DEFAULT_LEDGER_PATH))
    p_st.add_argument("--live-file", default=str(DEFAULT_LIVE_RESULTS_PATH))
    p_st.set_defaults(func=cmd_settle)

    p_rp = sub.add_parser("report-ledger", help="Show CLV / ROI / drawdown ledger report")
    p_rp.add_argument("--ledger-file", default=str(DEFAULT_LEDGER_PATH))
    p_rp.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
