r"""
Zero-Docker, Zero-Git 1-Command Deployer to FREE Hugging Face Spaces (2 vCPU / 16 GB RAM).

Prerequisites:
  1. Free Hugging Face account + Write Access Token (`HF_TOKEN`).
  2. Install huggingface_hub in `.venv`:
       uv pip install --python .venv\Scripts\python.exe huggingface_hub
  3. Run:
       .venv\Scripts\python.exe deploy\deploy_hf_space.py --space-repo <user>/plusliga-predictor --dataset-repo <user>/plusliga-live-data --pin 1234

Uploads ONLY the lightweight app + 10.7 MB read-only Parquet/JSON artifacts (never the 794 MB raw JSONLs,
never `outputs/stage2/`). Configures private HF Dataset persistence so `data_live/` survives restarts.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: PlusLiga 2026-27 Predictor
emoji: 🏐
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# PlusLiga 2026-27 Analytics (Stage 3 Engine + Mobile-First PWA)
"""

FILES_TO_COPY = [
    "Dockerfile",
    "requirements-prod.txt",
    "data_clean/matches_clean.parquet",
    "data_clean/player_match_stats_clean.parquet",
    "outputs/stage3/production_artifacts.json",
    "outputs/stage3/stage3_core_config.json",
    "outputs/stage3/stage3_candidate_manifest.json",
    "outputs/stage3/qa_audit_stage3_results.json",
    "outputs/stage3/stage3_full_metrics.json",
]

DIRS_TO_COPY = [
    "app",
    "src/stage2",
]


def stage_bundle(dst: Path) -> None:
    (dst / "README.md").write_text(SPACE_README, encoding="utf-8")
    for rel in FILES_TO_COPY:
        src = PROJECT_ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Brak wymaganego pliku: {src}")
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)

    for rel_dir in DIRS_TO_COPY:
        src_dir = PROJECT_ROOT / rel_dir
        target_dir = dst / rel_dir
        shutil.copytree(
            src_dir,
            target_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy PlusLiga Stage 4 PWA to free Hugging Face Spaces")
    parser.add_argument("--space-repo", required=True, help="e.g. username/plusliga-predictor")
    parser.add_argument("--dataset-repo", required=True, help="Private dataset for data_live/, e.g. username/plusliga-live-data")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="Hugging Face Write Token (or set HF_TOKEN)")
    parser.add_argument("--pin", default="", help="Optional PIN protecting write endpoints (recommended on public Space)")
    parser.add_argument("--private-space", action="store_true", help="Create Space as private")
    parser.add_argument("--dry-run", action="store_true", help="Only stage bundle locally and print size without uploading")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="hf_plusliga_stage_") as tmp:
        stage_dir = Path(tmp)
        stage_bundle(stage_dir)
        total_mb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"[STAGE] Gotowy lekki pakiet wdrozeniowy: {total_mb:.2f} MB (bez 794 MB archiwalnych JSONL)")
        if args.dry_run:
            print("[DRY-RUN] Pominieto wysylke do Hugging Face.")
            return

        token = (args.token or "").strip().strip('"').strip("'")
        if not token:
            token = input("Wklej swoj token Hugging Face (hf_..., Ctrl+V dziala normalnie) i nacisnij Enter: ").strip().strip('"').strip("'")
        if not token:
            raise SystemExit("Brak tokenu Hugging Face — przerwano wdrozenie.")
        if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", token):
            raise SystemExit(
                f"[BLAD] Nieprawidlowy format tokenu (dlugosc={len(token)}, zaczyna sie od={token[:4]!r}). "
                "Token musi zaczynac sie od 'hf_' i zawierac tylko litery i cyfry bez spacji."
            )

        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=token)
        who = api.whoami()
        print(f"[1/4] Zalogowano w Hugging Face jako: {who.get('name', 'OK')}")

        # 2. Ensure private Dataset repo for durable data_live/ JSONL storage
        api.create_repo(repo_id=args.dataset_repo, repo_type="dataset", private=True, exist_ok=True)
        print(f"[2/4] Prywatny Dataset gotowy: https://huggingface.co/datasets/{args.dataset_repo}")

        # Upload existing local data_live files if any exist
        for live_name in ("live_results_pl_m_2026_27.jsonl", "bets_ledger_pl_m_2026_27.jsonl"):
            local_live = PROJECT_ROOT / "data_live" / live_name
            if local_live.exists():
                api.upload_file(
                    path_or_fileobj=str(local_live),
                    path_in_repo=live_name,
                    repo_id=args.dataset_repo,
                    repo_type="dataset",
                    commit_message=f"Seed initial {live_name}",
                )

        # 3. Create Docker Space & set secrets/variables
        api.create_repo(
            repo_id=args.space_repo,
            repo_type="space",
            space_sdk="docker",
            private=args.private_space,
            exist_ok=True,
        )
        api.add_space_variable(args.space_repo, "STORAGE_BACKEND", "hf_dataset")
        api.add_space_variable(args.space_repo, "HF_DATASET_REPO", args.dataset_repo)
        api.add_space_secret(args.space_repo, "HF_TOKEN", token)
        if args.pin:
            api.add_space_secret(args.space_repo, "APP_PIN", args.pin)
        print(f"[3/4] Space Docker i sekrety skonfigurowane: {args.space_repo}")

        # 4. Upload staged bundle
        print("[4/4] Wysylanie pakietu (~11.3 MB) na Hugging Face Spaces...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.space_repo,
            repo_type="space",
            commit_message="Deploy PlusLiga 2026-27 Stage 4 PWA (OLED Night Stadium)",
        )
        slug = args.space_repo.replace("/", "-").lower()
        print("\n[SUCCESS] Wdrozenie wyslane! Hugging Face buduje kontener Docker (~2 min).")
        print(f"  Strona Space:   https://huggingface.co/spaces/{args.space_repo}")
        print(f"  Adres na tel.:  https://{slug}.hf.space")
        print("  Android Chrome: otworz link -> menu (3 kropki) -> 'Zainstaluj aplikacje'")


if __name__ == "__main__":
    main()
