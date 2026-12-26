r"""
Zero-Git-CLI 1-Command Uploader for Private GitHub Auto-Sync Repo (`~12 MB`).

Uses GitHub REST Git Data API (`httpx`, already in `.venv`) to create a private repository
and push ONLY the minimal production files needed for the 0-PLN GitHub Actions daily cron
(`.github/workflows/daily_plusliga_sync.yml`, `app/`, `src/stage2/`, `deploy/`, 10.7 MB Parquet/JSON).
Never uploads `.venv/`, never uploads 794 MB raw JSONLs, never uploads `outputs/stage2/`.

Usage:
    .\.venv\Scripts\python.exe deploy\push_to_github.py --repo-name volleyball-predictor
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPLICIT_FILES = [
    ".gitignore",
    ".github/workflows/daily_plusliga_sync.yml",
    ".github/workflows/ai_match_intelligence.yml",
    ".github/workflows/ci.yml",
    "requirements-prod.txt",
    "DEPLOY_ANDROID_GUIDE.md",
    "data_clean/matches_clean.parquet",
    "data_clean/player_match_stats_clean.parquet",
    "outputs/stage3/production_artifacts.json",
    "outputs/stage3/stage3_core_config.json",
    "outputs/stage3/stage3_candidate_manifest.json",
    "outputs/stage3/qa_audit_stage3_results.json",
    "outputs/stage3/stage3_full_metrics.json",
    "tests/test_stage4_app.py",
    "tests/test_stage5_ai_analyzer.py",
    "tests/test_stage6_modernization.py",
    "tests/test_stage11_thinking_models.py",
    "tests/test_stage12_v10_audit.py",
]

EXPLICIT_DIRS = [
    "app",
    "src/stage2",
    "deploy",
]


def collect_files() -> List[Tuple[str, Path]]:
    files: Dict[str, Path] = {}
    for rel in EXPLICIT_FILES:
        p = PROJECT_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Brak wymaganego pliku: {p}")
        files[rel.replace("\\", "/")] = p

    for rel_dir in EXPLICIT_DIRS:
        base = PROJECT_ROOT / rel_dir
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            rel_posix = p.relative_to(PROJECT_ROOT).as_posix()
            if rel_posix in (
                "app/static/bundle.json",
                "app/static/bundle_it_m.json",
                "app/static/bundle_it_w.json",
                "app/static/bundle_pl_w.json",
            ):
                continue
            files[rel_posix] = p

    return sorted(files.items(), key=lambda kv: kv[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Push PlusLiga auto-sync bundle (~12 MB) to a private GitHub repo without Git CLI")
    parser.add_argument("--repo-name", default="volleyball-predictor", help="Target GitHub repository name")
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""), help="GitHub PAT with repo + workflow scopes")
    parser.add_argument("--public", action="store_true", help="Create public repo instead of private (default: private)")
    parser.add_argument("--dry-run", action="store_true", help="List files & size without contacting GitHub")
    args = parser.parse_args()

    items = collect_files()
    total_mb = sum(p.stat().st_size for _, p in items) / (1024 * 1024)
    print(f"[STAGE] Przygotowano {len(items)} plikow ({total_mb:.2f} MB, bez .venv i 794 MB archiwalnych JSONL).")
    if args.dry_run:
        for rel, _ in items[:10]:
            print(f"  - {rel}")
        if len(items) > 10:
            print(f"  ... oraz {len(items) - 10} kolejnych plikow")
        print("[DRY-RUN] Zakonczono bez kontaktu z GitHub.")
        return

    token = (args.token or "").strip().strip('"').strip("'")
    if not token:
        token = input("Wklej swoj GitHub Personal Access Token (repo + workflow, Ctrl+V dziala) i nacisnij Enter: ").strip().strip('"').strip("'")
    if not token or len(token) < 20:
        raise SystemExit("[BLAD] Nieprawidlowy token GitHub.")

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    with httpx.Client(base_url="https://api.github.com", headers=headers, timeout=60.0) as client:
        # 1. Verify GitHub login & scopes
        r_user = client.get("/user")
        if r_user.status_code != 200:
            raise SystemExit(f"[BLAD AUTORYZACJI] GitHub odrzucil token (HTTP {r_user.status_code}): {r_user.text}")
        owner = r_user.json()["login"]
        scopes = r_user.headers.get("x-oauth-scopes", "")
        print(f"[1/4] Zalogowano na GitHub jako: {owner} (scopes: {scopes or 'fine-grained'})")
        if scopes and ("workflow" not in scopes or "repo" not in scopes):
            raise SystemExit(
                "[BLAD UPRAWNIEN] Token Classic musi miec zaznaczone oba uprawnienia: 'repo' oraz 'workflow'!\n"
                "Wygeneruj go tutaj: https://github.com/settings/tokens/new?scopes=repo,workflow&description=plusliga-autosync"
            )

        # 2. Ensure repository exists
        repo_full = f"{owner}/{args.repo_name}"
        r_repo = client.get(f"/repos/{repo_full}")
        if r_repo.status_code == 404:
            r_create = client.post(
                "/user/repos",
                json={
                    "name": args.repo_name,
                    "private": not args.public,
                    "auto_init": True,
                    "description": "PlusLiga 2026-27 Stage 3 Engine & Automated Daily HF Static PWA Sync",
                },
            )
            if r_create.status_code not in (200, 201):
                raise SystemExit(f"[BLAD] Nie udalo sie utworzyc repozytorium {repo_full}: {r_create.status_code} {r_create.text}")
            repo_data = r_create.json()
            print(f"[2/4] Utworzono {'publiczne' if args.public else 'prywatne'} repozytorium: https://github.com/{repo_full}")
        elif r_repo.status_code == 200:
            repo_data = r_repo.json()
            print(f"[2/4] Uzywam istniejacego repozytorium: https://github.com/{repo_full}")
        else:
            raise SystemExit(f"[BLAD] Nie mozna odczytac repozytorium {repo_full}: {r_repo.status_code} {r_repo.text}")

        branch = repo_data.get("default_branch", "main")
        r_ref = client.get(f"/repos/{repo_full}/git/ref/heads/{branch}")
        if r_ref.status_code != 200:
            raise SystemExit(
                f"[BLAD] Repozytorium {repo_full} nie ma jeszcze pierwszego commita na galezi '{branch}'. "
                "Utworz repozytorium z opcja 'Add a README file' lub podaj nowa nazwe --repo-name."
            )
        parent_sha = r_ref.json()["object"]["sha"]
        r_commit = client.get(f"/repos/{repo_full}/git/commits/{parent_sha}")
        base_tree_sha = r_commit.json()["tree"]["sha"]

        # 3. Upload blobs & build Git tree
        print(f"[3/4] Wysylanie {len(items)} plikow ({total_mb:.2f} MB) do GitHub...")
        tree_entries = []
        for idx, (rel_path, full_path) in enumerate(items, start=1):
            raw_bytes = full_path.read_bytes()
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            r_blob = client.post(
                f"/repos/{repo_full}/git/blobs",
                json={"content": b64, "encoding": "base64"},
            )
            if r_blob.status_code not in (200, 201):
                raise SystemExit(f"[BLAD] Upload pliku {rel_path} nie powiodl sie: {r_blob.status_code} {r_blob.text}")
            tree_entries.append(
                {
                    "path": rel_path,
                    "mode": "100644",
                    "type": "blob",
                    "sha": r_blob.json()["sha"],
                }
            )
            if idx % 10 == 0 or idx == len(items):
                print(f"  postep: {idx}/{len(items)} plikow...")

        # 4. Create tree, commit & advance branch
        r_tree = client.post(
            f"/repos/{repo_full}/git/trees",
            json={"base_tree": base_tree_sha, "tree": tree_entries},
        )
        if r_tree.status_code not in (200, 201):
            raise SystemExit(f"[BLAD] Nie udalo sie utworzyc drzewa Git: {r_tree.status_code} {r_tree.text}")

        r_new_commit = client.post(
            f"/repos/{repo_full}/git/commits",
            json={
                "message": "Deploy Volley AI v12.0 — 4-League PWA (PL_M, IT_M, IT_W, PL_W · 0 PLN)",
                "tree": r_tree.json()["sha"],
                "parents": [parent_sha],
            },
        )
        if r_new_commit.status_code not in (200, 201):
            raise SystemExit(f"[BLAD] Nie udalo sie utworzyc commita: {r_new_commit.status_code} {r_new_commit.text}")

        r_upd = client.patch(
            f"/repos/{repo_full}/git/refs/heads/{branch}",
            json={"sha": r_new_commit.json()["sha"], "force": False},
        )
        if r_upd.status_code != 200:
            raise SystemExit(f"[BLAD] Nie udalo sie zaktualizowac galezi {branch}: {r_upd.status_code} {r_upd.text}")

        print(f"[4/4] [SUCCESS] Projekt wyslany do https://github.com/{repo_full}!")
        print("\nOSTATNI KROK (15 sekund w przegladarce):")
        print(f"  1. Otworz: https://github.com/{repo_full}/settings/secrets/actions/new")
        print("     Name:   HF_TOKEN")
        print("     Secret: Twoj token Hugging Face (hf_...)")
        print(f"  2. Przetestuj od razu: https://github.com/{repo_full}/actions")
        print("     Kliknij 'Daily PlusLiga Auto-Sync (0 PLN)' -> 'Run workflow'")


if __name__ == "__main__":
    main()
