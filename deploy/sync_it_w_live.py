r"""
Automated Italian Serie A1 Femminile (IT_W) 2026-27 Live Results, Boxscore Stats & Club Logos Sync
(100% Pure Python Stdlib, Zero Paid APIs, 0.00 PLN).

Sources:
  1. Schedule & scores (all 182 RS matches in 1 request):
     `https://www.legavolleyfemminile.it/risultati/?campionato=710339&giornata=tutte`
  2. Exact per-set scores (`19:25, 25:18, ...`):
     `https://www.legavolleyfemminile.it/match-center/{mc_id}/`
  3. Official DataVolley Team Stats (`Ace/set`, `Att Perf%`, `Rec Perf%`, `Blk/set`):
     `https://ww5.legavolleyfemminile.it/Statistiche_i.asp?TipoStat=1.4`
  4. Official Club Crests (14 PNGs):
     `https://ww5.legavolleyfemminile.it/imgSocietaSquadra.aspx?idImg={img_id}`

NEVER mutates `data_clean/` or `outputs/stage2/`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.external_data_store import (
    DEFAULT_IT_W_TEAM_STATS_PATH,
    append_team_stats_records,
)
from app.persistence import LivePersistenceSync
from src.stage2.live_store import parse_and_validate_bo5_sets, read_live_records
from src.stage2.women_live_store import (
    DEFAULT_IT_W_LIVE_RESULTS_PATH,
    IT_W_2026_27_DEFAULT_CLUBS,
    resolve_women_club,
)

DEFAULT_LOGOS_DIR = PROJECT_ROOT / "app" / "static" / "logos"
LVF_ALL_URL = "https://www.legavolleyfemminile.it/risultati/?campionato=710339&giornata=tutte"
LVF_MATCH_CENTER_URL = "https://www.legavolleyfemminile.it/match-center/{mc_id}/"
LVF_TEAM_STATS_URL = "https://ww5.legavolleyfemminile.it/Statistiche_i.asp?TipoStat=1.4"
LVF_LOGO_URL = "https://ww5.legavolleyfemminile.it/imgSocietaSquadra.aspx?idImg={img_id}"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def fetch_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_text(url: str, timeout: int = 25) -> str:
    return fetch_bytes(url, timeout=timeout).decode("utf-8", errors="ignore")


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def _parse_it_float(val: str) -> Optional[float]:
    s = str(val or "").strip().replace(",", ".").replace("%", "")
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _is_walkover_sets(sets: List[str]) -> bool:
    return len(sets) == 3 and all(s.strip() in ("25:0", "0:25") for s in sets)


def parse_lvf_matches(html: str, season: str = "2026-27") -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Parse all `<table class="table risultati">` match blocks from legavolleyfemminile.it.
    Returns `(matches, club_id_to_img_id)`.
    """
    tables = re.findall(r'<table class="table risultati".*?</table>', html, re.S)
    matches: List[Dict[str, Any]] = []
    club_img_map: Dict[str, str] = {}
    seen_ids: set[str] = set()

    for idx, tbl in enumerate(tables):
        m_mc = re.search(r"/match-center/(\d+)/?", tbl)
        m_num = re.search(r"#(\d+)", tbl)
        mc_id = m_mc.group(1) if m_mc else (m_num.group(1) if m_num else str(idx + 1))
        mid = f"IT_W_{season}_{mc_id}"
        if mid in seen_ids:
            continue

        # Date DD/MM/YYYY and Time HH:MM in <thead>
        m_date = re.search(r"\b(\d{2})/(\d{2})/(\d{4})\b", tbl)
        if not m_date:
            continue
        iso_date = f"{m_date.group(3)}-{m_date.group(2)}-{m_date.group(1)}"
        m_time = re.search(r"<th[^>]*>\s*(\d{2}:\d{2})\s*</th>", tbl)
        time_str = m_time.group(1) if m_time else ""

        # Venue from 4th <th> if present
        ths = [_clean_text(x) for x in re.findall(r"<th[^>]*>(.*?)</th>", tbl.split("<tbody>")[0], re.S)]
        venue = ths[3] if len(ths) >= 4 and len(ths[3]) >= 4 and ":" not in ths[3] else ""

        # Team rows inside <tbody>
        tbody_m = re.search(r"<tbody>(.*?)</tbody>", tbl, re.S)
        if not tbody_m:
            continue
        trs = re.findall(r"<tr[^>]*>(.*?)</tr>", tbody_m.group(1), re.S)
        if len(trs) < 2:
            continue

        parsed_sides: List[Tuple[Optional[int], str, str, Optional[str]]] = []
        for tr in trs[:2]:
            m_sc = re.search(r'<th[^>]*class="[^"]*num[^"]*"[^>]*>\s*(\d+)\s*</th>', tr)
            sets_val = int(m_sc.group(1)) if m_sc else None
            m_img = re.search(r"imgSocietaSquadra\.aspx\?idImg=(\d+)", tr)
            img_id = m_img.group(1) if m_img else None
            m_a = re.search(r'<a[^>]+href="/club/club/\d+/"[^>]*>(.*?)</a>', tr, re.S)
            t_name = _clean_text(m_a.group(1)) if m_a else _clean_text(tr)
            t_name = re.sub(r"^\d+\s+", "", t_name).strip()
            cid = resolve_women_club("IT_W", t_name, IT_W_2026_27_DEFAULT_CLUBS)
            if img_id and cid.startswith("it_w_") and cid != "it_w_unknown":
                club_img_map[cid] = img_id
            parsed_sides.append((sets_val, t_name, cid, img_id))

        (hs, h_name, h_cid, _), (as_, a_name, a_cid, _) = parsed_sides[0], parsed_sides[1]
        if h_cid == a_cid or h_cid == "it_w_unknown" or a_cid == "it_w_unknown":
            continue

        seen_ids.add(mid)
        is_finished = hs is not None and as_ is not None and max(hs, as_) == 3 and min(hs, as_) in (0, 1, 2)
        matches.append(
            {
                "match_id": mid,
                "mc_id": mc_id,
                "season": season,
                "league": "Serie A1 Femminile",
                "division_tier": 1,
                "phase": "Regular Season",
                "round": (idx // 7) + 1,
                "date": iso_date,
                "time": time_str,
                "venue": venue,
                "home_club_id": h_cid,
                "away_club_id": a_cid,
                "home_team": h_name,
                "away_team": a_name,
                "home_sets": hs if is_finished else None,
                "away_sets": as_ if is_finished else None,
                "status": "played" if is_finished else "scheduled",
            }
        )

    return matches, club_img_map


def fetch_lvf_set_scores(mc_id: str) -> List[str]:
    """Fetch exact per-set scores (`['19:25', '25:18', ...]`) from LVF match-center page."""
    try:
        html = fetch_text(LVF_MATCH_CENTER_URL.format(mc_id=mc_id), timeout=18)
        m_box = re.search(r'class="[^"]*punto-b[^"]*"[^>]*>(.*?)</div>', html, re.S)
        chunk = m_box.group(1) if m_box else html
        pairs = re.findall(r"\b(\d{1,2})\s*[-:]\s*(\d{1,2})\b", chunk)
        sets: List[str] = []
        for a_s, b_s in pairs:
            pa, pb = int(a_s), int(b_s)
            if max(pa, pb) >= 15 and max(pa, pb) <= 45 and abs(pa - pb) >= 2:
                sets.append(f"{pa}:{pb}")
                if len(sets) == 5:
                    break
        return sets
    except Exception:
        return []


def fetch_lvf_team_stats() -> List[Dict[str, Any]]:
    """Fetch official DataVolley team stats for Serie A1 Femminile 2026-27 from Statistiche_i.asp?TipoStat=1.4."""
    html = fetch_text(LVF_TEAM_STATS_URL, timeout=25)
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: List[Dict[str, Any]] = []

    for tr in rows[4:]:
        cols = [_clean_text(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
        if len(cols) < 26:
            continue
        team_raw = cols[0]
        if not team_raw or team_raw.lower().startswith("totale") or team_raw.lower() == "club":
            continue
        cid = resolve_women_club("IT_W", team_raw, IT_W_2026_27_DEFAULT_CLUBS)
        if not cid.startswith("it_w_") or cid == "it_w_unknown":
            continue

        matches_n = int(_parse_it_float(cols[1]) or 0)
        sets_n = int(_parse_it_float(cols[2]) or 0)
        srv_tot = _parse_it_float(cols[6]) or 0.0
        srv_err = _parse_it_float(cols[8]) or 0.0
        aces_per_set = _parse_it_float(cols[9])
        rec_tot = _parse_it_float(cols[11]) or 0.0
        rec_err = _parse_it_float(cols[12]) or 0.0
        rec_neg = _parse_it_float(cols[13]) or 0.0
        rec_perf_pct = _parse_it_float(cols[15])
        att_perf_pct = _parse_it_float(cols[21])
        blk_per_set = _parse_it_float(cols[25])

        serve_err_pct = round((srv_err / srv_tot) * 100.0, 2) if srv_tot > 0 else 14.5
        # LVF reports Prf% (perfect) + Err + Neg -> Pos% ≈ 100 - (Err + Neg)/Tot (bounded cleanly)
        if rec_tot > 0:
            rec_pos_pct = round(max(25.0, min(75.0, (1.0 - (rec_err + rec_neg) / rec_tot) * 100.0)), 1)
        else:
            rec_pos_pct = round(float(rec_perf_pct or 32.0) * 1.65, 1)

        out.append(
            {
                "club_id": cid,
                "team_name": IT_W_2026_27_DEFAULT_CLUBS.get(cid, team_raw),
                "league_id": "IT_W",
                "season": "2026-27",
                "matches": matches_n,
                "sets": sets_n,
                "aces_per_set": round(float(aces_per_set or 1.0), 2),
                "serve_err_pct": serve_err_pct,
                "rec_pos_pct": rec_pos_pct,
                "rec_perf_pct": round(float(rec_perf_pct or 30.0), 1),
                "att_perf_pct": round(float(att_perf_pct or 40.0), 1),
                "blk_per_set": round(float(blk_per_set or 2.2), 2),
                "source": "legavolleyfemminile.it/Statistiche_i.asp?TipoStat=1.4",
                "recorded_at_utc": now_iso,
            }
        )
    return out


def download_lvf_logos(club_img_map: Dict[str, str], logos_dir: Path = DEFAULT_LOGOS_DIR) -> int:
    logos_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for cid, img_id in sorted(club_img_map.items()):
        dst = logos_dir / f"{cid}.png"
        try:
            raw = fetch_bytes(LVF_LOGO_URL.format(img_id=img_id), timeout=20)
            if len(raw) >= 500:
                dst.write_bytes(raw)
                saved += 1
        except Exception as exc:
            print(f"[WARN] Logo download failed for {cid} (idImg={img_id}): {exc}")
    return saved


def sync_it_w(
    live_path: Path = DEFAULT_IT_W_LIVE_RESULTS_PATH,
    stats_path: Path = DEFAULT_IT_W_TEAM_STATS_PATH,
    max_boxscores: int = 120,
    download_logos: bool = False,
    dry_run: bool = False,
    dataset_repo: str = "",
    token: str = "",
) -> Dict[str, Any]:
    sync = LivePersistenceSync(
        storage_backend="hf_dataset" if dataset_repo else "local",
        hf_dataset_repo=dataset_repo or None,
        hf_token=token or os.environ.get("HF_TOKEN") or None,
    )
    if sync.is_hf_active and not dry_run:
        sync.pull_on_startup([live_path, stats_path])

    existing_by_id = {str(r["match_id"]): r for r in read_live_records(live_path)}
    html = fetch_text(LVF_ALL_URL, timeout=30)
    parsed_matches, club_img_map = parse_lvf_matches(html, season="2026-27")
    print(f"[IT_W] Parsed {len(parsed_matches)} matches and {len(club_img_map)} club logos from legavolleyfemminile.it")

    # Fetch exact set scores only for played matches that don't yet have valid set_scores
    need_sets = [
        m for m in parsed_matches
        if m["status"] == "played"
        and not (
            existing_by_id.get(m["match_id"], {}).get("status") == "played"
            and existing_by_id.get(m["match_id"], {}).get("set_scores")
        )
    ][:max_boxscores]

    fetched_sets: Dict[str, List[str]] = {}
    if need_sets:
        print(f"[IT_W] Fetching exact set scores for {len(need_sets)} played matches...")
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(fetch_lvf_set_scores, m["mc_id"]): m for m in need_sets}
            for fut in as_completed(futs):
                m = futs[fut]
                sets = fut.result()
                if sets:
                    fetched_sets[m["match_id"]] = sets

    final_records: List[Dict[str, Any]] = []
    n_played = 0
    n_sched = 0
    n_walkover = 0
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for m in parsed_matches:
        mid = m["match_id"]
        prev = existing_by_id.get(mid, {})
        rec: Dict[str, Any] = {
            "match_id": mid,
            "season": m["season"],
            "league": m["league"],
            "division_tier": 1,
            "phase": m["phase"],
            "round": m["round"],
            "date": m["date"],
            "time": m["time"],
            "venue": m["venue"],
            "home_club_id": m["home_club_id"],
            "away_club_id": m["away_club_id"],
            "home_team": m["home_team"],
            "away_team": m["away_team"],
            "status": m["status"],
            "source": "legavolleyfemminile.it/auto_sync",
            "recorded_at_utc": now_iso,
        }
        if m["status"] == "played":
            hs, as_ = int(m["home_sets"]), int(m["away_sets"])
            sets = fetched_sets.get(mid) or prev.get("set_scores") or []
            if sets and _is_walkover_sets(sets):
                rec["status"] = "walkover"
                n_walkover += 1
            else:
                valid_sets = None
                if sets:
                    try:
                        parse_and_validate_bo5_sets(hs, as_, sets)
                        valid_sets = sets
                    except ValueError:
                        valid_sets = None
                rec["home_sets"] = hs
                rec["away_sets"] = as_
                if valid_sets:
                    rec["set_scores"] = valid_sets
                n_played += 1
        else:
            n_sched += 1
        final_records.append(rec)

    team_stats = fetch_lvf_team_stats()
    print(f"[IT_W] Parsed {len(team_stats)} DataVolley team stats rows from Statistiche_i.asp")

    if not dry_run:
        live_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = live_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in final_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(live_path)

        if team_stats:
            tmp_s = stats_path.with_suffix(".jsonl.tmp")
            with open(tmp_s, "w", encoding="utf-8") as f:
                for r in team_stats:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp_s.replace(stats_path)

        if download_logos and club_img_map:
            n_logos = download_lvf_logos(club_img_map)
            print(f"[IT_W] Downloaded {n_logos}/{len(club_img_map)} official club logos to {DEFAULT_LOGOS_DIR}")

        if sync.is_hf_active:
            sync.push_file(live_path, f"Sync IT_W live ({n_played} played, {n_sched} scheduled)")
            if team_stats:
                sync.push_file(stats_path, f"Sync IT_W team stats ({len(team_stats)} clubs)")

    print(f"[IT_W] Done: played={n_played} | scheduled={n_sched} | walkover={n_walkover} | sets_fetched={len(fetched_sets)}")
    return {"played": n_played, "scheduled": n_sched, "team_stats": len(team_stats), "logos": len(club_img_map)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Italian Serie A1 Femminile (IT_W) 2026-27 (0 PLN)")
    parser.add_argument("--max-boxscores", type=int, default=120)
    parser.add_argument("--download-logos", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset-repo", default="")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    args = parser.parse_args()
    sync_it_w(
        max_boxscores=args.max_boxscores,
        download_logos=args.download_logos,
        dry_run=args.dry_run,
        dataset_repo=args.dataset_repo,
        token=args.token,
    )


if __name__ == "__main__":
    main()
