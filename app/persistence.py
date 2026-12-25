"""
Safe Persistence & Dual-Deploy Sync Layer for `data_live/`.

Supports two zero-cost deployment modes:
  - `local`: Local disk JSONL storage with automatic rolling backups in `data_live/backups/`.
  - `hf_dataset`: Local disk + automatic pull on startup & atomic commit on every write
    to a private Hugging Face Dataset repository (for 24/7 free Hugging Face Spaces Docker).

NEVER touches `data_clean/`, `outputs/stage2/`, or any read-only research artifacts.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger("volleyball_app.persistence")


class LivePersistenceSync:
    """Manages local backups and optional Hugging Face Dataset synchronization for `data_live/`."""

    def __init__(
        self,
        storage_backend: str = "local",
        hf_dataset_repo: Optional[str] = None,
        hf_token: Optional[str] = None,
        enable_backups: bool = True,
        max_backups_per_file: int = 20,
    ) -> None:
        self.storage_backend = str(storage_backend or "local").strip().lower()
        self.hf_dataset_repo = (hf_dataset_repo or "").strip() or None
        self.hf_token = (hf_token or "").strip() or None
        self.enable_backups = bool(enable_backups)
        self.max_backups_per_file = int(max_backups_per_file)
        self._lock = threading.Lock()
        self._hf_api = None

        if self.storage_backend == "hf_dataset":
            if not self.hf_dataset_repo or not self.hf_token:
                logger.warning(
                    "STORAGE_BACKEND=hf_dataset requested, but HF_DATASET_REPO or HF_TOKEN is missing. "
                    "Falling back to local persistence."
                )
                self.storage_backend = "local"
            else:
                try:
                    from huggingface_hub import HfApi  # type: ignore

                    self._hf_api = HfApi(token=self.hf_token)
                except Exception as exc:  # pragma: no cover
                    logger.warning(
                        "huggingface_hub unavailable (%s); falling back to local persistence.", exc
                    )
                    self.storage_backend = "local"

    @property
    def is_hf_active(self) -> bool:
        return self.storage_backend == "hf_dataset" and self._hf_api is not None and bool(self.hf_dataset_repo)

    def backup_file(self, path: Path) -> Optional[Path]:
        """Create a timestamped rolling backup in `<parent>/backups/` before mutating a JSONL file."""
        with self._lock:
            if not self.enable_backups or not path.exists() or path.stat().st_size == 0:
                return None
            backup_dir = path.parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            dst = backup_dir / f"{path.stem}_{ts}{path.suffix}"
            tmp_dst = backup_dir / f".{path.stem}_{ts}.tmp"
            shutil.copy2(path, tmp_dst)
            os.replace(tmp_dst, dst)

            # Prune oldest backups beyond retention limit
            existing = sorted(
                backup_dir.glob(f"{path.stem}_*{path.suffix}"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in existing[self.max_backups_per_file :]:
                try:
                    old.unlink()
                except OSError:
                    pass
            return dst

    @staticmethod
    def _validate_downloaded_file(downloaded_path: Path, suffix: str) -> bool:
        """Basic parseability guard so corrupt remote downloads never overwrite valid local data."""
        try:
            if not downloaded_path.exists() or downloaded_path.stat().st_size == 0:
                return False
            suf = suffix.lower()
            if suf == ".json":
                json.loads(downloaded_path.read_text(encoding="utf-8"))
            elif suf == ".jsonl":
                valid_lines = 0
                for raw in downloaded_path.read_text(encoding="utf-8").splitlines():
                    s = raw.strip()
                    if not s or s.startswith("#"):
                        continue
                    json.loads(s)
                    valid_lines += 1
                    if valid_lines >= 3:
                        break
            return True
        except Exception:
            return False

    def pull_on_startup(self, local_paths: Iterable[Path]) -> dict:
        """Pull persisted live JSONL files from private HF Dataset on container startup."""
        status = {"backend": self.storage_backend, "pulled": [], "missing_remote": [], "errors": []}
        if not self.is_hf_active:
            return status

        from huggingface_hub import hf_hub_download  # type: ignore

        for local_path in local_paths:
            filename = local_path.name
            try:
                downloaded = Path(
                    hf_hub_download(
                        repo_id=self.hf_dataset_repo,
                        repo_type="dataset",
                        filename=filename,
                        token=self.hf_token,
                    )
                )
                if not self._validate_downloaded_file(downloaded, local_path.suffix):
                    msg = f"Remote {filename} failed integrity check; kept local copy"
                    logger.warning(msg)
                    status["errors"].append(msg)
                    continue
                local_path.parent.mkdir(parents=True, exist_ok=True)
                if local_path.exists():
                    self.backup_file(local_path)
                tmp_target = local_path.parent / f".{local_path.name}.pull.tmp"
                shutil.copy2(downloaded, tmp_target)
                os.replace(tmp_target, local_path)
                status["pulled"].append(filename)
            except Exception as exc:
                msg = str(exc)
                if "404" in msg or "EntryNotFound" in type(exc).__name__ or "Not Found" in msg:
                    status["missing_remote"].append(filename)
                else:
                    logger.warning("Failed to pull %s from HF Dataset: %s", filename, exc)
                    status["errors"].append(f"{filename}: {msg}")
        return status

    def push_file(self, local_path: Path, commit_message: str, retries: int = 2) -> bool:
        """Upload a mutated JSONL file to private HF Dataset with bounded backoff retries."""
        if not self.is_hf_active or not local_path.exists():
            return False
        for attempt in range(max(1, int(retries) + 1)):
            try:
                self._hf_api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=local_path.name,
                    repo_id=self.hf_dataset_repo,
                    repo_type="dataset",
                    commit_message=commit_message,
                )
                return True
            except Exception as exc:  # pragma: no cover
                if attempt < retries:
                    time.sleep(0.75 * (attempt + 1))
                    continue
                logger.error("Failed to push %s to HF Dataset after %d attempts: %s", local_path.name, attempt + 1, exc)
                return False
        return False

    @classmethod
    def from_env(cls) -> "LivePersistenceSync":
        return cls(
            storage_backend=os.environ.get("STORAGE_BACKEND", "local"),
            hf_dataset_repo=os.environ.get("HF_DATASET_REPO"),
            hf_token=os.environ.get("HF_TOKEN"),
            enable_backups=os.environ.get("APP_ENABLE_BACKUPS", "1") != "0",
        )
