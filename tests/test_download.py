"""Task 2 tests: the manifest writer, with the Hugging Face hub mocked out."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentdoctor.data import download as dl


TEXT_LINE = b'{"id": "a"}\n'


def _make_tree(root: Path) -> None:
    (root / "data").mkdir(parents=True)
    # bytes, not write_text: on Windows write_text would turn "\n" into "\r\n"
    (root / "data" / "text.jsonl").write_bytes(TEXT_LINE)
    (root / "README.md").write_bytes(b"license: cc-by-4.0\n")
    # huggingface_hub bookkeeping, which must not appear in the manifest
    (root / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (root / ".cache" / "huggingface" / "download" / "x.metadata").write_text("x", encoding="utf-8")


def test_collect_files_skips_hub_internals_and_sorts(tmp_path: Path) -> None:
    _make_tree(tmp_path)
    files = dl.collect_files(tmp_path)

    assert [f["path"] for f in files] == ["README.md", "data/text.jsonl"]
    assert all(len(f["sha256"]) == 64 for f in files)
    assert files[1]["bytes"] == len(TEXT_LINE)


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "f.bin"
    payload = b"x" * (3 << 20)  # larger than one read chunk
    path.write_bytes(payload)

    assert dl.sha256_of(path) == hashlib.sha256(payload).hexdigest()


def test_build_manifest_records_sha_patterns_and_totals(tmp_path: Path) -> None:
    _make_tree(tmp_path)
    result = dl.DownloadResult(
        spec=dl.DatasetSpec("who_when_pro", "Leoxx/whowhen_pro", ("data/text.jsonl",), "note"),
        hf_commit_sha="0bd196c8a040841c4ae167ab33cc8151de246f1f",
        local_dir=tmp_path,
        files=dl.collect_files(tmp_path),
    )

    manifest = dl.build_manifest([result])
    entry = manifest["datasets"]["who_when_pro"]

    assert manifest["schema_version"] == 1
    assert entry["repo_id"] == "Leoxx/whowhen_pro"
    assert entry["hf_commit_sha"] == "0bd196c8a040841c4ae167ab33cc8151de246f1f"
    assert entry["allow_patterns"] == ["data/text.jsonl"]
    assert entry["repo_type"] == "dataset"
    assert entry["n_files"] == 2
    assert entry["total_bytes"] == result.total_bytes
    assert entry["local_dir"] == "data/raw/who_when_pro"


def test_build_manifest_keeps_none_for_all_files(tmp_path: Path) -> None:
    result = dl.DownloadResult(
        spec=dl.DatasetSpec("who_when", "Kevin355/Who_and_When", None),
        hf_commit_sha="59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c",
        local_dir=tmp_path,
        files=[],
    )
    entry = dl.build_manifest([result])["datasets"]["who_when"]
    assert entry["allow_patterns"] is None


def test_write_manifest_round_trips(tmp_path: Path) -> None:
    _make_tree(tmp_path)
    result = dl.DownloadResult(
        spec=dl.DatasetSpec("who_when_pro", "Leoxx/whowhen_pro", ("data/text.jsonl",)),
        hf_commit_sha="abc123",
        local_dir=tmp_path,
        files=dl.collect_files(tmp_path),
    )
    out = tmp_path / "MANIFEST.json"

    written = dl.write_manifest([result], out)
    reloaded = json.loads(out.read_text(encoding="utf-8"))

    assert reloaded == written
    assert out.read_text(encoding="utf-8").endswith("\n")


def test_download_all_uses_the_mocked_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`download_all` must pass allow_patterns through and pin the revision to the repo sha."""
    calls: list[dict] = []

    class FakeInfo:
        sha = "deadbeef" * 5

    class FakeApi:
        def dataset_info(self, repo_id: str, **_kw: object) -> FakeInfo:
            return FakeInfo()

    def fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        local = Path(str(kwargs["local_dir"]))
        local.mkdir(parents=True, exist_ok=True)
        (local / "text.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
        return str(local)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(dl, "RAW_DIR", tmp_path)
    monkeypatch.setattr(dl, "MANIFEST_PATH", tmp_path / "MANIFEST.json")

    spec = dl.DatasetSpec("who_when_pro", "Leoxx/whowhen_pro", ("data/text.jsonl",))
    manifest = dl.download_all(specs=(spec,))

    assert len(calls) == 1
    assert calls[0]["allow_patterns"] == ["data/text.jsonl"]
    assert calls[0]["revision"] == FakeInfo.sha
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["force_download"] is False
    assert manifest["datasets"]["who_when_pro"]["hf_commit_sha"] == FakeInfo.sha
    assert (tmp_path / "MANIFEST.json").is_file()


def test_dataset_specs_match_the_plan() -> None:
    by_name = {spec.name: spec for spec in dl.DATASETS}

    assert by_name["who_when"].repo_id == "Kevin355/Who_and_When"
    assert by_name["who_when"].allow_patterns is None, "Who&When: all files (docs/09 task 2)"

    pro = by_name["who_when_pro"]
    assert pro.repo_id == "Leoxx/whowhen_pro"
    assert pro.allow_patterns is not None
    assert "data/text.jsonl" in pro.allow_patterns
    # image / image_gui / video are 18 GB and out of scope (04 §1 WON'T)
    assert not any("image" in p or "video" in p for p in pro.allow_patterns)
