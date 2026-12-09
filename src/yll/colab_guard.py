"""Fail-closed identity checks for resumable Colab experiments."""

from __future__ import annotations

import json
from pathlib import Path


def require_dataset_config(manifest: dict, expected_config: dict) -> None:
    """Reject cached datasets built with different or unrecorded settings."""
    if manifest.get("config") != expected_config:
        raise ValueError("Dataset configuration differs or is missing; use a new directory/cache.")


def require_run_identity(run_dir: Path, identity: dict) -> dict:
    """Record identity before training; refuse unverifiable or changed prior runs."""
    record = run_dir / "yll_run_identity.json"
    if run_dir.exists():
        if not record.is_file():
            raise ValueError("Existing run has no identity record; choose a new RUN_NAME.")
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved != identity:
            raise ValueError("Existing run settings or inputs differ; choose a new RUN_NAME.")
        return saved
    run_dir.mkdir(parents=True, exist_ok=False)
    with record.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(identity, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    return identity
