"""
Immutable Live Results Overlay Store & Bo5 Volleyball Validator for Women's Top Leagues:
  - IT_W (Italian Serie A1 Femminile / Lega Volley Femminile 2026-27)
  - PL_W (Polish TAURON Liga Kobiet 2022-27)

NEVER mutates `data_clean/matches_clean.parquet`.
Loads ALL historical tiers (T1 + T2 for IT_W so promoted Serie A2 clubs carry exact historical
Glicko-2 ratings; 2013-22 base for PL_W + 2022-27 append-only JSONL overlay).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.stage2.data_loader import DATA_CLEAN_DIR, _enrich_match_frame
from src.stage2.live_store import (
    DATA_LIVE_DIR,
    _norm_ascii,
    file_sha256,
    parse_and_validate_bo5_sets,
    read_live_records,
)
from src.stage2.metrics import EXACT_SCORE_TO_IDX

DEFAULT_IT_W_LIVE_RESULTS_PATH = DATA_LIVE_DIR / "live_results_it_w_2026_27.jsonl"
DEFAULT_PL_W_LIVE_RESULTS_PATH = DATA_LIVE_DIR / "live_results_pl_w_2026_27.jsonl"

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# ---------------------------------------------------------------------------
# Canonical 14 active Serie A1 Femminile 2026-27 clubs (matching matches_clean.parquet)
# ---------------------------------------------------------------------------
IT_W_2026_27_DEFAULT_CLUBS: Dict[str, str] = {
    "it_w_imoco_volley_conegliano": "Prosecco Doc A.Carraro Imoco Conegliano",
    "it_w_vero_volley_monza_milano": "Numia Vero Volley Milano",
    "it_w_chieri_76_volleyball": "Reale Mutua Fenera Chieri '76",
    "it_w_savino_del_bene_scandicci": "Savino Del Bene Scandicci",
    "it_w_igor_gorgonzola_novara": "Igor Gorgonzola Novara",
    "it_w_megabox_vallefoglia": "Megabox Ond. Savio Vallefoglia",
    "it_w_volley_bergamo": "ChorusLife Volley Bergamo",
    "it_w_omag_mt_san_giovanni_in_marignano": "Omag Consolini Volley 1907",
    "it_w_cda_volley_talmassons": "Cda Volley Talmassons Fvg",
    "it_w_cuneo_granda_volley": "Granda Volley Cuneo",
    "it_w_uyba_volley_busto_arsizio": "Laica Cioccolato Uyba",
    "it_w_il_bisonte_firenze": "Il Bisonte Firenze",
    "it_w_helvia_recina_macerata": "Cbf Balducci Hr Macerata",
    "it_w_millenium_brescia": "Banca Valsabbina Millenium Brescia",
}

IT_W_ALIASES: Dict[str, str] = {
    "conegliano": "it_w_imoco_volley_conegliano",
    "imoco": "it_w_imoco_volley_conegliano",
    "prosecco doc": "it_w_imoco_volley_conegliano",
    "milano": "it_w_vero_volley_monza_milano",
    "numia": "it_w_vero_volley_monza_milano",
    "vero volley": "it_w_vero_volley_monza_milano",
    "chieri": "it_w_chieri_76_volleyball",
    "reale mutua": "it_w_chieri_76_volleyball",
    "fenera": "it_w_chieri_76_volleyball",
    "scandicci": "it_w_savino_del_bene_scandicci",
    "savino del bene": "it_w_savino_del_bene_scandicci",
    "novara": "it_w_igor_gorgonzola_novara",
    "igor": "it_w_igor_gorgonzola_novara",
    "gorgonzola": "it_w_igor_gorgonzola_novara",
    "vallefoglia": "it_w_megabox_vallefoglia",
    "megabox": "it_w_megabox_vallefoglia",
    "bergamo": "it_w_volley_bergamo",
    "choruslife": "it_w_volley_bergamo",
    "san giovanni": "it_w_omag_mt_san_giovanni_in_marignano",
    "marignano": "it_w_omag_mt_san_giovanni_in_marignano",
    "omag": "it_w_omag_mt_san_giovanni_in_marignano",
    "consolini": "it_w_omag_mt_san_giovanni_in_marignano",
    "talmassons": "it_w_cda_volley_talmassons",
    "cda volley": "it_w_cda_volley_talmassons",
    "cuneo": "it_w_cuneo_granda_volley",
    "granda volley": "it_w_cuneo_granda_volley",
    "uyba": "it_w_uyba_volley_busto_arsizio",
    "busto arsizio": "it_w_uyba_volley_busto_arsizio",
    "laica cioccolato": "it_w_uyba_volley_busto_arsizio",
    "eurotek": "it_w_uyba_volley_busto_arsizio",
    "firenze": "it_w_il_bisonte_firenze",
    "il bisonte": "it_w_il_bisonte_firenze",
    "macerata": "it_w_helvia_recina_macerata",
    "balducci": "it_w_helvia_recina_macerata",
    "helvia recina": "it_w_helvia_recina_macerata",
    "brescia": "it_w_millenium_brescia",
    "millenium": "it_w_millenium_brescia",
    "valsabbina": "it_w_millenium_brescia",
    "perugia": "it_w_wealth_planet_perugia_bartoccini",
    "bartoccini": "it_w_wealth_planet_perugia_bartoccini",
    "pinerolo": "it_w_pinerolo_monviso_volley",
    "monviso": "it_w_pinerolo_monviso_volley",
    "roma": "it_w_roma_volley_club",
    "casalmaggiore": "it_w_vbc_casalmaggiore",
    "trentino": "it_w_trentino_volley_w",
}

# ---------------------------------------------------------------------------
# Canonical 12 active TAURON Liga Kobiet 2026-27 clubs (matching matches_clean.parquet)
# ---------------------------------------------------------------------------
PL_W_2026_27_DEFAULT_CLUBS: Dict[str, str] = {
    "pl_w_developres_rzeszow": "KS DevelopRes Rzeszów",
    "pl_w_lks_lodz": "ŁKS Commercecon Łódź",
    "pl_w_budowlani_lodz": "PGE Budowlani Łódź",
    "pl_w_bks_bielsko_biala": "BKS ZGO Bielsko-Biała",
    "pl_w_chemik_police": "LOTTO Chemik Police",
    "pl_w_radomka_radom": "MOYA Radomka Radom",
    "pl_w_uni_opole": "UNI Opole",
    "pl_w_mks_kalisz": "NETLAND MKS Kalisz",
    "pl_w_palac_bydgoszcz": "Metalkas Pałac Bydgoszcz",
    "pl_w_volley_wroclaw": "#VolleyWrocław",
    "pl_w_stal_mielec": "ITA TOOLS STAL Mielec",
    "pl_w_sokol_mogilno": "Sokół & Hagric Mogilno",
}

PL_W_ALIASES: Dict[str, str] = {
    "developres": "pl_w_developres_rzeszow",
    "rzeszow": "pl_w_developres_rzeszow",
    "rysice": "pl_w_developres_rzeszow",
    "pge rysice": "pl_w_developres_rzeszow",
    "lks commercecon": "pl_w_lks_lodz",
    "lks lodz": "pl_w_lks_lodz",
    "commercecon": "pl_w_lks_lodz",
    "budowlani": "pl_w_budowlani_lodz",
    "grot budowlani": "pl_w_budowlani_lodz",
    "pge grot budowlani": "pl_w_budowlani_lodz",
    "pge budowlani": "pl_w_budowlani_lodz",
    "bielsko": "pl_w_bks_bielsko_biala",
    "bks": "pl_w_bks_bielsko_biala",
    "bostik": "pl_w_bks_bielsko_biala",
    "chemik": "pl_w_chemik_police",
    "police": "pl_w_chemik_police",
    "radomka": "pl_w_radomka_radom",
    "radom": "pl_w_radomka_radom",
    "uni opole": "pl_w_uni_opole",
    "opole": "pl_w_uni_opole",
    "kalisz": "pl_w_mks_kalisz",
    "mks kalisz": "pl_w_mks_kalisz",
    "palac": "pl_w_palac_bydgoszcz",
    "bydgoszcz": "pl_w_palac_bydgoszcz",
    "metalkas": "pl_w_palac_bydgoszcz",
    "wroclaw": "pl_w_volley_wroclaw",
    "volleywroclaw": "pl_w_volley_wroclaw",
    "mielec": "pl_w_stal_mielec",
    "stal mielec": "pl_w_stal_mielec",
    "ita tools": "pl_w_stal_mielec",
    "mogilno": "pl_w_sokol_mogilno",
    "sokol": "pl_w_sokol_mogilno",
    "hagric": "pl_w_sokol_mogilno",
    # 2022-26 relegated/former TAURON Liga clubs for full Glicko-2 continuity
    "tarnow": "pl_w_roleski_tarnow",
    "roleski": "pl_w_roleski_tarnow",
    "legionowo": "pl_w_legionovia_legionowo",
    "legionovia": "pl_w_legionovia_legionowo",
    "swiecie": "pl_w_joker_swiecie",
    "joker": "pl_w_joker_swiecie",
    "pila": "pl_w_ptps_pila",
    "nowy dwor": "pl_w_los_nowy_dwor_mazowiecki",
    "eco harpoon": "pl_w_los_nowy_dwor_mazowiecki",
    "los nowy dwor": "pl_w_los_nowy_dwor_mazowiecki",
}

WOMEN_LEAGUE_CONFIG: Dict[str, Dict[str, Any]] = {
    "IT_W": {
        "league_id": "IT_W",
        "country": "IT",
        "gender": "W",
        "league_name": "Serie A1 Femminile",
        "default_live_path": DEFAULT_IT_W_LIVE_RESULTS_PATH,
        "default_clubs": IT_W_2026_27_DEFAULT_CLUBS,
        "aliases": IT_W_ALIASES,
        "prefix": "it_w_",
    },
    "PL_W": {
        "league_id": "PL_W",
        "country": "PL",
        "gender": "W",
        "league_name": "TAURON Liga",
        "default_live_path": DEFAULT_PL_W_LIVE_RESULTS_PATH,
        "default_clubs": PL_W_2026_27_DEFAULT_CLUBS,
        "aliases": PL_W_ALIASES,
        "prefix": "pl_w_",
    },
}


def get_women_league_cfg(league_id: str) -> Dict[str, Any]:
    lg = str(league_id or "").upper().strip()
    if lg not in WOMEN_LEAGUE_CONFIG:
        raise ValueError(f"Unsupported women's league_id={league_id!r}. Expected 'IT_W' or 'PL_W'.")
    return WOMEN_LEAGUE_CONFIG[lg]


def resolve_women_club(
    league_id: str,
    query: str,
    club_map: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve team name, alias, or club_id to canonical `it_w_*` / `pl_w_*` club_id."""
    cfg = get_women_league_cfg(league_id)
    prefix = cfg["prefix"]
    aliases: Dict[str, str] = cfg["aliases"]
    cmap = club_map if club_map is not None else cfg["default_clubs"]

    raw = str(query or "").strip()
    if raw.startswith(prefix) and re.fullmatch(rf"{re.escape(prefix)}[a-z0-9_]+", raw):
        return raw
    if raw in cmap:
        return raw

    qn = _norm_ascii(raw)
    if not qn:
        return f"{prefix}unknown"

    if qn in aliases:
        return aliases[qn]

    # Longest substring / word-boundary alias match
    for alias, cid in sorted(aliases.items(), key=lambda kv: len(kv[0]), reverse=True):
        if re.search(rf"(?:^|\s){re.escape(alias)}(?:$|\s)", qn) or (len(alias) >= 6 and alias in qn):
            return cid

    matches = [cid for cid, cname in cmap.items() if qn in _norm_ascii(cid) or qn in _norm_ascii(cname)]
    if len(matches) == 1:
        return matches[0]

    slug = re.sub(r"[^a-z0-9]+", "_", qn).strip("_")
    return f"{prefix}{slug}" if slug else f"{prefix}unknown"


def load_women_base_frames(league_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """
    Fast PyArrow pushdown load of ALL historical matches for IT_W (T1+T2) or PL_W (T1)
    from immutable `data_clean/matches_clean.parquet`.
    """
    cfg = get_women_league_cfg(league_id)
    pq_path = DATA_CLEAN_DIR / "matches_clean.parquet"
    cols = [
        "match_id",
        "country",
        "gender",
        "season",
        "league",
        "division_tier",
        "phase",
        "round",
        "date",
        "time",
        "home_club_id",
        "home_club_name",
        "home_team_raw",
        "away_club_id",
        "away_club_name",
        "away_team_raw",
        "is_neutral_or_cup",
        "is_covid_empty_arena",
        "home_sets",
        "away_sets",
        "winner",
        "match_format",
        "set_scores_valid",
        "home_points_est",
        "away_points_est",
        "points_source",
        "boxscore_valid",
        "has_player_stats",
    ]
    raw = pd.read_parquet(
        pq_path,
        columns=cols,
        filters=[("country", "==", cfg["country"]), ("gender", "==", cfg["gender"])],
    )
    played_raw = raw.loc[(raw["match_format"] == "bo5") & raw["winner"].notna()].copy()
    sched_raw = raw.loc[raw["match_format"] == "scheduled"].copy()

    played = _enrich_match_frame(played_raw, is_played=True)
    sched = _enrich_match_frame(sched_raw, is_played=False)
    for frame in (played, sched):
        frame["home_team"] = frame["home_team_raw"].fillna(frame["home_club_name"]).astype(str)
        frame["away_team"] = frame["away_team_raw"].fillna(frame["away_club_name"]).astype(str)

    played = played.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)
    sched = sched.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    club_map: Dict[str, str] = dict(cfg["default_clubs"])
    return played, sched, club_map


def validate_women_live_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a single IT_W / PL_W live overlay record before writing or merging."""
    mid = str(rec.get("match_id", "")).strip()
    if not mid:
        raise ValueError("match_id is required.")
    status = str(rec.get("status", "played")).strip().lower()
    if status not in ("played", "walkover", "rescheduled", "scheduled"):
        raise ValueError(f"Invalid status {status!r}.")

    out = dict(rec)
    out["match_id"] = mid
    out["status"] = status
    out.setdefault("recorded_at_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    if out.get("date") and not _DATE_RE.match(str(out["date"])):
        raise ValueError(f"Invalid date format {out['date']!r}; expected YYYY-MM-DD.")
    if out.get("rescheduled_date") and not _DATE_RE.match(str(out["rescheduled_date"])):
        raise ValueError(f"Invalid rescheduled_date {out['rescheduled_date']!r}; expected YYYY-MM-DD.")

    if status in ("played", "scheduled"):
        h_cid = str(out.get("home_club_id") or "").strip()
        a_cid = str(out.get("away_club_id") or "").strip()
        if not h_cid or not a_cid:
            raise ValueError(f"Record {mid!r} requires home_club_id and away_club_id.")
        if h_cid == a_cid:
            raise ValueError(f"Same home and away club_id: {h_cid}")
        if not out.get("date"):
            raise ValueError(f"Record {mid!r} requires date (YYYY-MM-DD).")
        out["home_club_id"] = h_cid
        out["away_club_id"] = a_cid

    if status == "played":
        parsed = parse_and_validate_bo5_sets(
            int(out["home_sets"]),
            int(out["away_sets"]),
            out.get("set_scores"),
        )
        out["home_sets"] = parsed["home_sets"]
        out["away_sets"] = parsed["away_sets"]
        out["winner"] = parsed["winner"]

    return out


def load_women_league_with_live_overlay(
    league_id: str,
    live_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load IT_W or PL_W played & scheduled frames with immutable live JSONL overlay.
    Supports multi-season backfill (e.g. PL_W 2022-23..2025-26) AND live 2026-27 matches cleanly.
    """
    cfg = get_women_league_cfg(league_id)
    lg = cfg["league_id"]
    resolved_path = Path(live_path) if live_path is not None else Path(cfg["default_live_path"])
    played, sched, club_map = load_women_base_frames(lg)

    hist_names: Dict[str, str] = {}
    if len(played) > 0:
        for r in played[["home_club_id", "home_team", "away_club_id", "away_team"]].itertuples(index=False):
            hist_names[str(r.home_club_id)] = str(r.home_team)
            hist_names[str(r.away_club_id)] = str(r.away_team)
    hist_names.update(club_map)

    records = read_live_records(resolved_path)
    if not records:
        return played, sched, {
            "live_records_applied": 0,
            "played_added": 0,
            "scheduled_added": 0,
            "walkovers_excluded": 0,
            "rescheduled": 0,
            "time_updated": 0,
            "live_file_sha256": file_sha256(resolved_path),
            "club_map": club_map,
        }

    sched_idx = sched.set_index("match_id", drop=False) if len(sched) > 0 else pd.DataFrame()
    new_played_rows: List[Dict[str, Any]] = []
    new_sched_rows: List[Dict[str, Any]] = []
    drop_from_sched: set[str] = set()
    reschedule_map: Dict[str, str] = {}
    time_update_map: Dict[str, str] = {}
    n_walkover = 0

    for raw_rec in records:
        rec = validate_women_live_record(raw_rec)
        mid = rec["match_id"]
        status = rec["status"]

        if status == "rescheduled":
            new_dt = rec.get("rescheduled_date") or rec.get("date")
            new_tm = rec.get("time")
            if new_dt:
                reschedule_map[mid] = str(new_dt)
            if new_tm:
                time_update_map[mid] = str(new_tm).strip()
            continue

        if status == "walkover":
            drop_from_sched.add(mid)
            n_walkover += 1
            continue

        season_val = str(rec.get("season", "2026-27"))
        season_yr = int(season_val[:4])
        div_tier = int(rec.get("division_tier", 1))
        league_val = str(rec.get("league", cfg["league_name"]))
        phase_val = str(rec.get("phase", "Regular Season"))
        round_val = rec.get("round")
        is_neu = bool(rec.get("is_neutral_venue", False))
        is_po = bool(
            rec.get(
                "is_playoff",
                bool(re.search(r"play.?off|play.?out|scudetto|final|semifinal|quarter|faza fina", phase_val, re.I)),
            )
        )

        if status == "scheduled":
            h_cid = str(rec["home_club_id"])
            a_cid = str(rec["away_club_id"])
            h_name = str(rec.get("home_team") or club_map.get(h_cid) or hist_names.get(h_cid) or h_cid)
            a_name = str(rec.get("away_team") or club_map.get(a_cid) or hist_names.get(a_cid) or a_cid)
            if season_val == "2026-27" and div_tier == 1:
                club_map[h_cid] = h_name
                club_map[a_cid] = a_name
            new_sched_rows.append(
                {
                    "match_id": mid,
                    "country": cfg["country"],
                    "gender": cfg["gender"],
                    "season": season_val,
                    "season_start_year": season_yr,
                    "segment": lg,
                    "league": league_val,
                    "division_tier": div_tier,
                    "phase": phase_val,
                    "round": round_val,
                    "date": str(rec["date"]),
                    "time": rec.get("time"),
                    "home_club_id": h_cid,
                    "home_club_name": h_name,
                    "home_team_raw": h_name,
                    "home_team": h_name,
                    "away_club_id": a_cid,
                    "away_club_name": a_name,
                    "away_team_raw": a_name,
                    "away_team": a_name,
                    "is_neutral_or_cup": is_neu,
                    "is_neutral_venue": is_neu,
                    "is_home_cup": False,
                    "is_covid_empty_arena": False,
                    "is_post_covid": season_val >= "2021-22",
                    "is_playoff": is_po,
                    "match_format": "scheduled",
                    "set_scores_valid": False,
                    "boxscore_valid": False,
                    "has_player_stats": False,
                }
            )
            continue

        # status == "played"
        drop_from_sched.add(mid)
        parsed = parse_and_validate_bo5_sets(
            int(rec["home_sets"]),
            int(rec["away_sets"]),
            rec.get("set_scores"),
        )
        if len(sched_idx) > 0 and mid in sched_idx.index:
            base_row = sched_idx.loc[mid].to_dict()
            dt = str(rec.get("rescheduled_date") or rec.get("date") or base_row["date"])
            h_cid = str(rec.get("home_club_id") or base_row["home_club_id"])
            a_cid = str(rec.get("away_club_id") or base_row["away_club_id"])
            h_name = str(rec.get("home_team") or base_row["home_team"])
            a_name = str(rec.get("away_team") or base_row["away_team"])
        else:
            dt = str(rec["date"])
            h_cid = str(rec["home_club_id"])
            a_cid = str(rec["away_club_id"])
            h_name = str(rec.get("home_team") or club_map.get(h_cid) or hist_names.get(h_cid) or h_cid)
            a_name = str(rec.get("away_team") or club_map.get(a_cid) or hist_names.get(a_cid) or a_cid)

        if season_val == "2026-27" and div_tier == 1:
            club_map[h_cid] = h_name
            club_map[a_cid] = a_name

        hs, as_ = parsed["home_sets"], parsed["away_sets"]
        new_played_rows.append(
            {
                "match_id": mid,
                "country": cfg["country"],
                "gender": cfg["gender"],
                "season": season_val,
                "season_start_year": season_yr,
                "segment": lg,
                "league": league_val,
                "division_tier": div_tier,
                "phase": phase_val,
                "round": round_val,
                "date": dt,
                "time": rec.get("time"),
                "home_club_id": h_cid,
                "home_club_name": h_name,
                "home_team_raw": h_name,
                "home_team": h_name,
                "away_club_id": a_cid,
                "away_club_name": a_name,
                "away_team_raw": a_name,
                "away_team": a_name,
                "is_neutral_or_cup": is_neu,
                "is_neutral_venue": is_neu,
                "is_home_cup": False,
                "is_covid_empty_arena": False,
                "is_post_covid": season_val >= "2021-22",
                "is_playoff": is_po,
                "home_sets": float(hs),
                "away_sets": float(as_),
                "total_sets": float(hs + as_),
                "winner": parsed["winner"],
                "match_format": "bo5",
                "set_scores": parsed["set_scores_parsed"] if parsed["set_scores_valid"] else None,
                "set_scores_valid": bool(parsed["set_scores_valid"]),
                "home_points_est": parsed["home_points_est"],
                "away_points_est": parsed["away_points_est"],
                "home_point_share": parsed["home_point_share"],
                "total_points_true": parsed["total_points_true"],
                "points_source": parsed["points_source"],
                "boxscore_valid": False,
                "has_player_stats": False,
                "split": "oos_holdout" if season_val >= "2023-24" else "oos_val",
                "is_oos": True,
                "y_home": 1.0 if hs > as_ else 0.0,
                "y_home_m15": 1.0 if (hs - as_) >= 2 else 0.0,
                "y_away_m15": 1.0 if (as_ - hs) >= 2 else 0.0,
                "y_exact_idx": int(EXACT_SCORE_TO_IDX[(hs, as_)]),
            }
        )

    if new_played_rows:
        add_df = pd.DataFrame(new_played_rows)
        if "set_scores" not in played.columns:
            played["set_scores"] = None
        for col in played.columns:
            if col not in add_df.columns:
                add_df[col] = np.nan
        add_df = add_df[played.columns]
        played = add_df.copy() if len(played) == 0 else pd.concat([played, add_df], ignore_index=True)
        played = played.drop_duplicates(subset=["match_id"], keep="last")
        played = played.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    if new_sched_rows:
        add_s = pd.DataFrame(new_sched_rows)
        for col in sched.columns:
            if col not in add_s.columns:
                add_s[col] = np.nan
        add_s = add_s[sched.columns]
        sched = add_s.copy() if len(sched) == 0 else pd.concat([sched, add_s], ignore_index=True)
        sched = sched.drop_duplicates(subset=["match_id"], keep="last")

    if drop_from_sched and len(sched) > 0:
        sched = sched.loc[~sched["match_id"].isin(drop_from_sched)].copy()
    if reschedule_map and len(sched) > 0:
        sched["date"] = sched["match_id"].map(lambda m: reschedule_map.get(m, None)).fillna(sched["date"])
    if time_update_map and len(sched) > 0:
        sched["time"] = sched["match_id"].map(lambda m: time_update_map.get(m, None)).fillna(sched["time"])
    if len(sched) > 0:
        sched = sched.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    return played, sched, {
        "live_records_applied": len(records),
        "played_added": len(new_played_rows),
        "scheduled_added": len(new_sched_rows),
        "walkovers_excluded": n_walkover,
        "rescheduled": len(reschedule_map),
        "time_updated": len(time_update_map),
        "live_file_sha256": file_sha256(resolved_path),
        "club_map": club_map,
    }
