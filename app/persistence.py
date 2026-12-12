"""
Safe Persistence & Dual-Deploy Sync Layer for `data_live/`.

Supports two zero-cost deployment modes:
  - `local`: Local disk JSONL storage with automatic rolling backups in `data_live/backups/`.
  - `hf_dataset`: Local disk + automatic pull on startup & atomic commit on every write
    to a private Hugging Face Dataset repository (for 24/7 free Hugging Face Spaces Docker).

NEVER touches `data_clean/`, `outputs/stage2/`, or any read-only research artifacts.
"""

from __future__ import annotations

import logging
import os
import shutil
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
        if not self.enable_backups or not path.exists() or path.stat().st_size == 0:
            return None
        backup_dir = path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        dst = backup_dir / f"{path.stem}_{ts}{path.suffix}"
        shutil.copy2(path, dst)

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

    def pull_on_startup(self, local_paths: Iterable[Path]) -> dict:
        """Pull persisted live JSONL files from private HF Dataset on container startup."""
        status = {"backend": self.storage_backend, "pulled": [], "missing_remote": [], "errors": []}
        if not self.is_hf_active:
            return status

        from huggingface_hub import hf_hub_download  # type: ignore

        for local_path in local_paths:
            filename = local_path.name
            try:
                downloaded = hf_hub_download(
                    repo_id=self.hf_dataset_repo,
                    repo_type="dataset",
                    filename=filename,
                    token=self.hf_token,
                )
                local_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(downloaded, local_path)
                status["pulled"].append(filename)
            except Exception as exc:
                msg = str(exc)
                if "404" in msg or "EntryNotFound" in type(exc).__name__ or "Not Found" in msg:
                    status["missing_remote"].append(filename)
                else:
                    logger.warning("Failed to pull %s from HF Dataset: %s", filename, exc)
                    status["errors"].append(f"{filename}: {msg}")
        return status

    def push_file(self, local_path: Path, commit_message: str) -> bool:
        """Upload a mutated JSONL file to private HF Dataset (no-op in local mode)."""
        if not self.is_hf_active or not local_path.exists():
            return False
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
            logger.error("Failed to push %s to HF Dataset: %s", local_path.name, exc)
            return False

    @classmethod
    def from_env(cls) -> "LivePersistenceSync":
        return cls(
            storage_backend=os.environ.get("STORAGE_BACKEND", "local"),
            hf_dataset_repo=os.environ.get("HF_DATASET_REPO"),
            hf_token=os.environ.get("HF_TOKEN"),
            enable_backups=os.environ.get("APP_ENABLE_BACKUPS", "1") != "0",
        )
