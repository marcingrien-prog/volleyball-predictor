r"""
1-Command 4-League Live Sync & Static PWA Publisher (0.00 PLN).

Syncs ALL 4 leagues sequentially:
  1. IT_M (Italian SuperLega — legavolley.it)
  2. IT_W (Italian Serie A1 Femminile — legavolleyfemminile.it)
  3. PL_W (Polish TAURON Liga Kobiet — tauronligakobiet.pl)
  4. PL_M (Polish PlusLiga — plusliga.pl) + builds & publishes all 4 bundles to HF Static Space!

Works identically locally (Windows PowerShell / Task Scheduler) and on CI/CD.

Usage:
    .\.venv\Scripts\python.exe deploy\sync_all_4_leagues.py `
        --dataset-repo Stopiszon/plusliga-live-data `
        --space-repo Stopiszon/plusliga-predictor
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_step(label: str, cmd: list[str]) -> int:
    print(f"\n=== [{label}] ===")
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    print(f"=== [{label}] exit_code={res.returncode} ===")
    return int(res.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync all 4 volleyball leagues and publish Static PWA (0 PLN)")
    ap.add_argument("--dataset-repo", default=os.environ.get("HF_DATASET_REPO", "Stopiszon/plusliga-live-data"))
    ap.add_argument("--space-repo", default=os.environ.get("HF_SPACE_REPO", "Stopiszon/plusliga-predictor"))
    ap.add_argument("--max-boxscores", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    common_ds = ["--dataset-repo", args.dataset_repo] if args.dataset_repo else []
    dry = ["--dry-run"] if args.dry_run else []

    rc_it_m = _run_step(
        "1/4 SuperLega (IT_M)",
        [py, "deploy/sync_superlega_live.py", *common_ds, "--max-boxscores", str(args.max_boxscores), *dry],
    )
    rc_it_w = _run_step(
        "2/4 Serie A1 Femminile (IT_W)",
        [py, "deploy/sync_it_w_live.py", *common_ds, "--max-boxscores", str(args.max_boxscores), *dry],
    )
    rc_pl_w = _run_step(
        "3/4 TAURON Liga Kobiet (PL_W)",
        [py, "deploy/sync_pl_w_live.py", *common_ds, "--max-boxscores", str(args.max_boxscores), *dry],
    )
    pl_cmd = [py, "deploy/sync_plusliga_live.py", *common_ds, *dry]
    if args.space_repo and not args.dry_run:
        pl_cmd.extend(["--space-repo", args.space_repo, "--force-publish"])
    rc_pl_m = _run_step("4/4 PlusLiga (PL_M) + 4-League Static Space Publish", pl_cmd)

    print(
        f"\n[SUMMARY] IT_M={rc_it_m} | IT_W={rc_it_w} | PL_W={rc_pl_w} | PL_M+PUBLISH={rc_pl_m}"
    )
    if rc_pl_m != 0:
        raise SystemExit(rc_pl_m)


if __name__ == "__main__":
    main()
