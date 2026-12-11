"""Download the raw datasets from Hugging Face into `data/raw/` (Milestone 1 task 2).

Who&When is small (~8.7 MB) so we take every file. Who&When Pro ships one JSONL per modality and
the non-text ones are huge (image 6.8 GB, image_gui 11.2 GB, video 21 MB), so we take **only** the
text split plus the two tiny metadata files we need for the week-1 checks: `README.md` (the dataset
card, for the licence text) and `taxonomy.yaml` (the error-mode codes and families).

`data/raw/` is git-ignored; only `data/raw/MANIFEST.json` is committed, and it pins the HF commit
sha, the file list, sizes and sha256 of everything we downloaded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import MANIFEST_PATH, RAW_DIR

log = get_logger("data.download")

# Files huggingface_hub writes for its own bookkeeping inside `local_dir`.
_INTERNAL_PREFIXES = (".cache", ".huggingface")


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset to download."""

    name: str
    repo_id: str
    # None = every file in the repo.
    allow_patterns: tuple[str, ...] | None = None
    note: str = ""


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="who_when",
        repo_id="Kevin355/Who_and_When",
        allow_patterns=None,
        note="All files: 2 parquet configs (Algorithm-Generated, Hand-Crafted) + 184 raw JSONs.",
    ),
    DatasetSpec(
        name="who_when_pro",
        repo_id="Leoxx/whowhen_pro",
        allow_patterns=("data/text.jsonl", "README.md", "taxonomy.yaml"),
        note=(
            "Text split only; the image/image_gui/video splits are 18 GB "
            "and out of scope (04 §1 WON'T)."
        ),
    ),
)


@dataclass
class DownloadResult:
    """What we downloaded for one dataset, as recorded in the manifest."""

    spec: DatasetSpec
    hf_commit_sha: str
    local_dir: Path
    files: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(int(f["bytes"]) for f in self.files)


def sha256_of(path: Path, *, chunk_bytes: int = 1 << 20) -> str:
    """Streamed sha256, so a 75 MB JSONL never lands in memory at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def collect_files(local_dir: Path) -> list[dict[str, Any]]:
    """Describe every downloaded file: repo-relative path, size, sha256.

    Sorted by the posix path string, not by `Path`, so the manifest order is identical on
    Windows and Linux (Path comparison is case-insensitive on Windows).
    """
    entries: list[dict[str, Any]] = []
    for path in local_dir.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(local_dir)
        if relative.parts and relative.parts[0] in _INTERNAL_PREFIXES:
            continue
        entries.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_of(path),
            }
        )
    entries.sort(key=lambda entry: entry["path"])
    return entries


def build_manifest(results: list[DownloadResult]) -> dict[str, Any]:
    """Build the manifest dict. Pure function, so it is unit-testable without the hub."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    datasets: dict[str, Any] = {}
    for result in results:
        datasets[result.spec.name] = {
            "repo_id": result.spec.repo_id,
            "repo_type": "dataset",
            "hf_commit_sha": result.hf_commit_sha,
            "allow_patterns": list(result.spec.allow_patterns)
            if result.spec.allow_patterns
            else None,
            "note": result.spec.note,
            "downloaded_at": now,
            "local_dir": f"data/raw/{result.spec.name}",
            "n_files": len(result.files),
            "total_bytes": result.total_bytes,
            "files": result.files,
        }
    return {
        "schema_version": 1,
        "generated_at": now,
        "datasets": datasets,
    }


def write_manifest(results: list[DownloadResult], path: Path | None = None) -> dict[str, Any]:
    """Write `data/raw/MANIFEST.json` and return what was written."""
    path = MANIFEST_PATH if path is None else path
    manifest = build_manifest(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(
        "wrote manifest",
        extra={"event": "manifest_written", "path": str(path), "n_datasets": len(results)},
    )
    return manifest


def download_dataset(spec: DatasetSpec, *, force: bool = False) -> DownloadResult:
    """Download one dataset into `data/raw/<name>/` and return its manifest entry."""
    from huggingface_hub import HfApi, snapshot_download

    local_dir = RAW_DIR / spec.name
    local_dir.mkdir(parents=True, exist_ok=True)

    info = HfApi().dataset_info(spec.repo_id)
    log.info(
        "downloading %s", spec.repo_id, extra={"event": "download_start", "sha": info.sha}
    )
    snapshot_download(
        repo_id=spec.repo_id,
        repo_type="dataset",
        revision=info.sha,
        local_dir=str(local_dir),
        allow_patterns=list(spec.allow_patterns) if spec.allow_patterns else None,
        force_download=force,
    )

    result = DownloadResult(
        spec=spec,
        hf_commit_sha=info.sha,
        local_dir=local_dir,
        files=collect_files(local_dir),
    )
    log.info(
        "downloaded %s: %d files, %.1f MB",
        spec.repo_id,
        len(result.files),
        result.total_bytes / 1e6,
        extra={"event": "download_done"},
    )
    return result


def download_all(
    *, force: bool = False, specs: tuple[DatasetSpec, ...] = DATASETS
) -> dict[str, Any]:
    """Download every dataset and write the manifest. Called by `agentdoctor data download`."""
    results = [download_dataset(spec, force=force) for spec in specs]
    manifest = write_manifest(results)
    for result in results:
        print(
            f"{result.spec.name:14s} {result.spec.repo_id:28s} "
            f"{result.hf_commit_sha[:12]}  {len(result.files):4d} files  "
            f"{result.total_bytes / 1e6:8.2f} MB"
        )
    print(f"\nmanifest: {MANIFEST_PATH}")
    return manifest
