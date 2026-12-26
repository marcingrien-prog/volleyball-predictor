r"""
100% FREE 24/7 Static Space Deployer for Hugging Face Spaces (`sdk: static`, 0 PLN, NO PRO, ZERO SLEEP!).

Exports all verified Stage 3 forecasts (110 matches + H2H + last-5 form + Power Ranking + Model Accuracy +
Shock player catalog + exact CoherentBo5SetModel & ThreeModalTotalPointsModel weights) into a tiny
`< 1 MB` static PWA bundle (`static/bundle.json`) and uploads directly to Hugging Face Static Spaces.

Usage:
    .\.venv\Scripts\python.exe deploy\deploy_hf_static.py --space-repo Stopiszon/plusliga-predictor
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ai_insights_store import build_compact_bundle_insight
from app.service import VolleyballAppService
from src.stage2.live_update import load_stage3_production_artifacts

STATIC_SPACE_README = """---
title: Volley AI 1C · 4 Ligi (PL + IT)
emoji: 🏐
colorFrom: blue
colorTo: pink
sdk: static
pinned: false
---

# Volley AI 1C (v12.0) — PlusLiga, SuperLega, Serie A1 Femminile & TAURON Liga Kobiet (2026-27)
"""


def build_static_bundle(dst: Path) -> None:
    svc = VolleyballAppService()
    svc.initialize()
    boot = svc.get_bootstrap()
    _, art = load_stage3_production_artifacts(svc.config.stage3_dir)

    # Full match detail snapshots + high-precision fields for exact client-side 1C parity
    # Reuse a single ratings_map & open_exposure_pct=0.0 instead of reloading disk ledger per match
    up_df = svc._sorted_upcoming_df().set_index("match_id", drop=False)
    ratings_map = svc._ratings_lookup()
    matches_detailed = []
    ai_insights_bundle = {}
    for m in boot["matches"]:
        mid = m["match_id"]
        row = up_df.loc[mid]
        det = svc._serialize_match(row, ratings_map, include_details=True, open_exposure_pct=0.0)
        ai_det = det.pop("ai_analysis", None)
        if ai_det:
            ai_insights_bundle[mid] = ai_det
        det["core_hca_logit"] = round(float(row["core_hca_logit"]), 6)
        det["avg_pts_per_set_ewma"] = round(float(row["avg_pts_per_set_ewma"]), 4)
        det["p_home_exact"] = round(float(row["p_home"]), 8)
        det["rd_rss_exact"] = round(float(row["uncertainty_rd_sum"]), 4)
        matches_detailed.append(det)

    # Full pre-season player catalog (PMS <= 2025-26) for instant client-side Shock autocomplete
    svc.search_players("", limit=1)
    players_all = list(svc._player_catalog or [])

    bundle = {
        "bootstrap": boot,
        "matches_detailed": matches_detailed,
        "ai_insights": ai_insights_bundle,
        "post_match_recaps": svc.get_post_match_recaps(),
        "players": players_all,
        "artifacts": {
            "set_model_pl_m": svc._set_model.to_dict() if svc._set_model is not None else art["final_set_models"]["PL_M"],
            "total_points_model": svc._tp_model.to_dict() if svc._tp_model is not None else art["total_points_model"],
        },
    }

    # Layout identical to FastAPI paths: root has index.html, manifest.webmanifest, sw.js; /static/ has CSS/JS/icons/bundle.json
    static_src = PROJECT_ROOT / "app" / "static"
    static_dst = dst / "static"
    shutil.copytree(static_src, static_dst, ignore=shutil.ignore_patterns("bundle*.json"))

    for root_file in ("index.html", "manifest.webmanifest", "sw.js"):
        shutil.copy2(static_src / root_file, dst / root_file)

    (static_dst / "bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    def _slim_secondary_bootstrap(raw_boot: dict) -> dict:
        """
        Strip heavy keys already stored at bundle top-level (`match_details` -> `matches_detailed`,
        `post_match_recaps`, `players`, `ai_insights`, `artifacts`) and trim detail-only subtrees
        from list-card items in `bootstrap.matches` without mutating the in-memory FastAPI cache.
        Cuts mobile JSON bundle size by >55% (~4.1 MB saved across IT_M + IT_W + PL_W).
        """
        drop_top = {"match_details", "post_match_recaps", "players", "ai_insights", "artifacts"}
        slim = {k: v for k, v in raw_boot.items() if k not in drop_top}
        slim["health"] = {**(raw_boot.get("health") or {}), "static_mode": True, "storage_backend": "browser_localStorage"}
        slim_matches = []
        for m in raw_boot.get("matches") or []:
            mc = {k: v for k, v in m.items() if k not in ("h2h", "home_profile", "away_profile", "total_points")}
            slim_matches.append(mc)
        slim["matches"] = slim_matches
        return slim

    # Also build lazy-loaded Italian SuperLega (IT_M) static bundle (0 PLN, zero PL_M boot overhead!)
    try:
        from app.it_service import build_it_m_bootstrap
        it_boot = build_it_m_bootstrap()
        it_bundle = {
            "league_id": "IT_M",
            "bootstrap": _slim_secondary_bootstrap(it_boot),
            "matches_detailed": list((it_boot.get("match_details") or {}).values()),
            "ai_insights": it_boot.get("ai_insights") or {},
            "post_match_recaps": it_boot.get("post_match_recaps") or {},
            "players": it_boot.get("players") or [],
            "artifacts": it_boot.get("artifacts") or {},
        }
        (static_dst / "bundle_it_m.json").write_text(
            json.dumps(it_bundle, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"[WARN] Could not build bundle_it_m.json: {exc}")

    # Also build lazy-loaded Women's Top Leagues bundles (IT_W Serie A1 Femminile & PL_W TAURON Liga, 0 PLN!)
    for w_lg in ("IT_W", "PL_W"):
        fname = f"bundle_{w_lg.lower()}.json"
        try:
            from app.women_service import build_women_bootstrap
            w_boot = build_women_bootstrap(w_lg)
            w_bundle = {
                "league_id": w_lg,
                "bootstrap": _slim_secondary_bootstrap(w_boot),
                "matches_detailed": list((w_boot.get("match_details") or {}).values()),
                "ai_insights": w_boot.get("ai_insights") or {},
                "post_match_recaps": w_boot.get("post_match_recaps") or {},
                "players": w_boot.get("players") or [],
                "artifacts": w_boot.get("artifacts") or {},
            }
            (static_dst / fname).write_text(
                json.dumps(w_bundle, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[WARN] Could not build {fname}: {exc}")

    (dst / "README.md").write_text(STATIC_SPACE_README, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy PlusLiga Stage 4 OLED PWA to FREE Hugging Face Static Space (0 PLN)")
    parser.add_argument("--space-repo", required=True, help="e.g. Stopiszon/plusliga-predictor")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="Hugging Face Write Token (or set HF_TOKEN)")
    parser.add_argument("--dry-run", action="store_true", help="Build static bundle locally and print size without uploading")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="hf_plusliga_static_") as tmp:
        stage_dir = Path(tmp)
        build_static_bundle(stage_dir)
        total_kb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / 1024.0
        b_sizes = {
            f: round((stage_dir / "static" / f).stat().st_size / 1024.0, 1)
            for f in ("bundle.json", "bundle_it_m.json", "bundle_it_w.json", "bundle_pl_w.json")
            if (stage_dir / "static" / f).exists()
        }
        print(f"[STAGE] Gotowy darmowy pakiet Static PWA v12.0: {total_kb:.1f} KB (bundles KB={b_sizes})")
        if args.dry_run:
            print("[DRY-RUN] Pominieto wysylke do Hugging Face.")
            return

        token = (args.token or "").strip().strip('"').strip("'")
        if not token:
            token = input("Wklej swoj token Hugging Face (hf_..., Ctrl+V dziala normalnie) i nacisnij Enter: ").strip().strip('"').strip("'")
        if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", token):
            raise SystemExit(
                f"[BLAD] Nieprawidlowy format tokenu (dlugosc={len(token)}). "
                "Token musi zaczynac sie od 'hf_' i zawierac tylko litery/cyfry."
            )

        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=token)
        who = api.whoami()
        print(f"[1/3] Zalogowano jako: {who.get('name', 'OK')}")

        api.create_repo(
            repo_id=args.space_repo,
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )
        print(f"[2/3] Darmowy Static Space gotowy: https://huggingface.co/spaces/{args.space_repo}")

        print("[3/3] Wysylanie plikow PWA na Hugging Face Static Space...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.space_repo,
            repo_type="space",
            commit_message="Deploy PlusLiga 2026-27 Static PWA (OLED Night Stadium, 0 PLN 24/7)",
        )
        slug = args.space_repo.replace("/", "-").lower()
        print("\n[SUCCESS] APLIKACJA JEST JUZ ONLINE 24/7 ZA 0 ZL (ZERO USYPIANIA)!")
        print(f"  Strona Space:   https://huggingface.co/spaces/{args.space_repo}")
        print(f"  Adres na tel.:  https://{slug}.static.hf.space")
        print("  Plik .apk:      wejdz na https://www.pwabuilder.com i wklej powyzszy adres .static.hf.space")
        print("  Lub Chrome tel: otworz link -> menu (3 kropki) -> 'Zainstaluj aplikacje'")


if __name__ == "__main__":
    main()
