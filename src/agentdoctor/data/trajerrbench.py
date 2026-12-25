"""TrajErrBench (tau2-bench part, English edition) — the third dataset (DEC-099).

Source: `THU-KEG/TrajDebug`, `data/trajerrbench/en/tau2bench`, 400 failed trajectories drawn from
tau2-bench's `airline` and `retail` domains. Paper: arXiv:2608.06346 (TRAJDEBUG, EMNLP 2026
Findings).

**What this dataset is, stated plainly because it bounds every number computed from it.** Each run
is **one** LLM agent with tools, talking to a **simulated user**, inside one tau2-bench domain. It
is not a multi-agent team. `agents` is therefore `["assistant"]` and `label.agent` is `None`, so
`Run.is_multi_agent` is False by DEC-021's definition, and the "which agent" half of failure
attribution does not exist here. Only the "which step" half does.

**Three things about the mapping that a later reader needs and cannot infer:**

1. **Step numbering.** The source numbers messages from **0** and includes the domain-policy system
   prompt as message 0. Our schema numbers steps from **1** (`Step.idx >= 1`). The mapping is
   therefore `our_idx = their_step + 1`, uniformly, for the trajectory **and** for the label - see
   `SOURCE_STEP_OFFSET`. Nothing is dropped and nothing is renumbered beyond that shift, so a
   reported step index can always be turned back into a source index by subtracting one.
2. **Only assistant turns are blamable.** The source marks exactly the assistant messages
   `judgable: true`. The simulated user's turns and the tool results are not candidate steps, even
   though they are numbered and shown.
3. **The English edition is not the edition the paper evaluates.** `data/README.md` of the source
   repository states "The paper evaluates the Chinese edition." Our numbers are therefore **not**
   comparable with the paper's, and the report says so rather than inviting the comparison.

Licences are recorded separately for the annotations and for the task text, because they differ:
the repository's MIT licence covers TRAJDEBUG's code and its **original annotations** only, and
explicitly does not relicense task text, trajectories or environments coming from tau2-bench.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import RAW_DIR
from agentdoctor.schema import Label, Meta, Run, Step, Task

log = get_logger("data.trajerrbench")

#: Where the shallow clone lives. Git-ignored (`data/raw/*`); only the manifest is committed.
LOCAL_DIR = RAW_DIR / "trajdebug"
SUBSET_DIR = Path("data/trajerrbench/en/tau2bench")

GITHUB_URL = "https://github.com/THU-KEG/TrajDebug"
ARXIV_ID = "2608.06346"

#: Our `Step.idx` is 1-based (`Field(ge=1)`); the source's `step` is 0-based. One constant, used
#: for the trajectory and for the label, so the two can never drift apart.
SOURCE_STEP_OFFSET = 1

#: `<domain>_failed_<model>_<uuid>.json`. The model is in the middle and may contain `-`, so the
#: uuid is anchored to the end rather than split on.
FILENAME_RE = re.compile(
    r"^(?P<domain>[a-z0-9]+)_failed_(?P<model>.+)_(?P<uuid>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\.json$"
)

#: An assistant turn that calls tools serialises them as `[tool_calls]\n- name({json})`, one line
#: per call. Measured over all 400 files: 2,987 of 5,429 assistant turns carry this block, 3,439
#: call lines in total, 0 unparsed, 26 distinct tool names - and 3,439 is exactly the number of
#: `tool`-role messages, so calls and results pair one-to-one.
TOOL_BLOCK_PREFIX = "[tool_calls]\n"
TOOL_CALL_RE = re.compile(r"^- (?P<name>[A-Za-z_][A-Za-z0-9_]*)\((?P<args>.*)\)$")


#: Licences, recorded SEPARATELY for the annotations and the task text because they are not the
#: same licence. Quoted from `LICENSE` and `data/README.md` of the source repository at the pinned
#: commit, not paraphrased, because the distinction is the whole point: the permissive licence
#: covers what TRAJDEBUG wrote and not what it redistributes.
LICENCES: dict[str, dict[str, str]] = {
    "annotations": {
        "licence": "MIT",
        "holder": "Copyright (c) 2026 TRAJDEBUG contributors",
        "file": "LICENSE",
        "covers": (
            "TRAJDEBUG code and its original annotations - i.e. the `metadata.annotation` block "
            "(`critical_error_step`, `critical_error_type`) that this project treats as the label."
        ),
        "quote": (
            "The repository's MIT license applies to TRAJDEBUG code and original annotations."
        ),
    },
    "task_text": {
        "licence": "upstream tau2-bench terms; NOT relicensed by TRAJDEBUG",
        "holder": "tau2-bench authors",
        "file": "data/README.md",
        "covers": (
            "The task text, trajectories and environment - i.e. `task_description` and every "
            "message in `messages[]`, which is what both LLM arms are shown."
        ),
        "quote": (
            "It does not relicense task text, trajectories, environments, repositories, or other "
            "material originating from the upstream benchmarks. Those components remain subject "
            "to their respective licenses and terms: tau^2-Bench [...]. Before redistributing or "
            "using the data beyond research reproduction, review the current upstream terms."
        ),
        "our_use": (
            "Research reproduction only. Nothing from this dataset is redistributed: data/raw/ is "
            "git-ignored, no trajectory text is committed, and the paper quotes no task text."
        ),
    },
}


class UnusableRecord(ValueError):
    """A record that cannot be parsed into the common schema. Never swallowed silently."""


@dataclass
class LabelAudit:
    """What the label check found. Counts only — by DEC-099 no label VALUE is ever recorded here.

    The brief for this dataset forbids printing, counting or summarising the error labels, and
    permits code only to check that they exist and are valid. That is exactly the boundary this
    object sits on: `n_step_present` and `n_step_in_range` are facts about the *schema*, not about
    the distribution of blame, and no field here can be used to reconstruct where any label points.
    """

    n_records: int = 0
    n_step_present: int = 0
    n_step_in_range: int = 0
    n_step_on_judgable: int = 0
    n_type_present: int = 0
    files_without_type: list[str] = field(default_factory=list)
    files_with_unusable_step: list[str] = field(default_factory=list)

    @property
    def step_label_complete(self) -> bool:
        """Every record has a step label that resolves to a step of its own trajectory."""
        return (
            self.n_records > 0
            and self.n_step_present == self.n_records
            and self.n_step_in_range == self.n_records
        )


@dataclass(frozen=True)
class SourceRecord:
    """One parsed source file, before it becomes a `Run`."""

    filename: str
    domain: str
    agent_model: str
    uuid: str
    task_description: str
    pair_id: str
    reward: int
    messages: list[dict[str, Any]]
    annotation: dict[str, Any]

    @property
    def run_id(self) -> str:
        """Stable, readable, and traceable back to the source file."""
        return f"te_{self.domain}_{_short_model(self.agent_model)}_{self.uuid[:8]}"


def _short_model(model: str) -> str:
    """`deepseek-reasoner` -> `dr`, `gpt-5` -> `g5`, `qwen3-max` -> `qm`.

    Only for readability inside a run id; `subset` carries the full model name, so nothing depends
    on this being reversible, and `load_all` asserts the resulting ids are unique rather than
    trusting this to be collision-free.
    """
    parts = [part for part in model.replace(".", "").split("-") if part]
    if len(parts) == 1:
        return parts[0][:4]
    return "".join(part[0] for part in parts)


def subset_dir(root: Path | None = None) -> Path:
    return (LOCAL_DIR if root is None else root) / SUBSET_DIR


def source_files(root: Path | None = None) -> list[Path]:
    """Every `.json` in the subset, sorted by name so the order is identical on every machine."""
    directory = subset_dir(root)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"{directory} is missing. Clone the source with "
            f"`agentdoctor third download` (it writes into the git-ignored data/raw/)."
        )
    return sorted(directory.glob("*.json"), key=lambda p: p.name)


def read_record(path: Path) -> SourceRecord:
    """Parse one source file. Raises `UnusableRecord` rather than guessing at a missing field."""
    match = FILENAME_RE.match(path.name)
    if match is None:
        raise UnusableRecord(f"{path.name}: filename does not match <domain>_failed_<model>_<uuid>")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:  # pragma: no cover - would mean a corrupt checkout
        raise UnusableRecord(f"{path.name}: not valid JSON ({error})") from error

    messages = raw.get("messages")
    metadata = raw.get("metadata")
    if not isinstance(messages, list) or not messages:
        raise UnusableRecord(f"{path.name}: no messages")
    if not isinstance(metadata, dict):
        raise UnusableRecord(f"{path.name}: no metadata")

    extra = metadata.get("extra") or {}
    annotation = metadata.get("annotation")
    return SourceRecord(
        filename=path.name,
        domain=match["domain"],
        agent_model=match["model"],
        uuid=match["uuid"],
        task_description=str(metadata.get("task_description") or ""),
        pair_id=str(extra.get("pair_id") or ""),
        reward=int(metadata.get("reward") or 0),
        messages=messages,
        annotation=annotation if isinstance(annotation, dict) else {},
    )


def _step_kind_and_tool(role: str, content: str) -> tuple[str, str | None, dict[str, Any] | None]:
    """Map one source message to (kind, tool_name, tool_args).

    An assistant turn carrying a `[tool_calls]` block becomes a `tool_call` step; a `tool` turn
    becomes a `tool_result`. Everything else - including the simulated user's turns and the domain
    policy - is a `message`. The step keeps its full original text either way, so classifying a
    turn never removes anything the model or the scorer would otherwise see.
    """
    if role == "tool":
        return "tool_result", None, None
    if role == "assistant" and content.startswith(TOOL_BLOCK_PREFIX):
        for line in content.split("\n")[1:]:
            call = TOOL_CALL_RE.match(line)
            if call is None:
                continue
            args: dict[str, Any] | None
            try:
                parsed = json.loads(call["args"]) if call["args"].strip() else {}
                args = parsed if isinstance(parsed, dict) else {"_raw": call["args"]}
            except json.JSONDecodeError:
                # Recorded rather than dropped: the argument text is still shown to the model in
                # `content`, so a tool call we cannot parse is a missing *feature*, not missing
                # context.
                args = {"_unparsed": call["args"]}
            return "tool_call", call["name"], args
        return "tool_call", None, None
    return "message", None, None


def to_run(record: SourceRecord, *, group_id: str = "", split: str | None = None) -> Run:
    """Convert one source record into the common schema (03 §3.7).

    The label's `step` is shifted by `SOURCE_STEP_OFFSET` exactly as the trajectory is. When the
    source step does not resolve to a step of this run, `step_valid` is set False and `raw_step`
    keeps what the source said (DEC-053) - the run stays, but nothing can score a step hit on it.
    """
    steps: list[Step] = []
    judgable: set[int] = set()
    for message in record.messages:
        source_idx = int(message.get("step", len(steps)))
        role = str(message.get("role") or "message")
        content = str(message.get("content") or "")
        kind, tool_name, tool_args = _step_kind_and_tool(role, content)
        idx = source_idx + SOURCE_STEP_OFFSET
        if bool(message.get("judgable")):
            judgable.add(idx)
        steps.append(
            Step(
                idx=idx,
                agent=role,
                kind=kind,
                content=content,
                tool_name=tool_name,
                tool_args=tool_args,
            )
        )

    expected = list(range(SOURCE_STEP_OFFSET, SOURCE_STEP_OFFSET + len(steps)))
    if [step.idx for step in steps] != expected:
        raise UnusableRecord(
            f"{record.filename}: source steps are not contiguous from 0; "
            f"got {[s.idx - SOURCE_STEP_OFFSET for s in steps][:5]}..."
        )

    raw_step = record.annotation.get("critical_error_step")
    step_valid = isinstance(raw_step, int) and not isinstance(raw_step, bool)
    mapped = (int(raw_step) + SOURCE_STEP_OFFSET) if step_valid else None
    if mapped is not None and not 1 <= mapped <= len(steps):
        step_valid = False
    error_type = record.annotation.get("critical_error_type")

    label = Label(
        # One agent with tools. DEC-021 makes `label.agent` the thing that marks a run as
        # multi-agent, so leaving it None is not a gap - it is the accurate statement that there is
        # no "which agent" question to answer here.
        agent=None,
        step=mapped if step_valid else None,
        mode=str(error_type) if isinstance(error_type, str) and error_type.strip() else None,
        family="unknown",
        step_valid=step_valid,
        raw_step=None if raw_step is None else str(raw_step),
        reason=None if step_valid else "critical_error_step does not resolve to a step of this run",
    )

    return Run(
        run_id=record.run_id,
        source="trajerrbench",
        task=Task(question=record.task_description, reference_answer=None),
        agents=["assistant"],
        steps=steps,
        label=label,
        meta=Meta(
            framework="tau2bench",
            benchmark=record.domain,
            group_id=group_id,
            subset=record.agent_model,
            split=split,  # type: ignore[arg-type]
            label_route=f"source_step+{SOURCE_STEP_OFFSET}" if step_valid else "unresolved",
        ),
    )


def audit_labels(records: list[SourceRecord], runs: list[Run]) -> LabelAudit:
    """Check that labels EXIST and are VALID. Records no label value (DEC-099).

    Validity has three levels, and they are separated because they mean different things:
    present at all, resolving to a step of this run, and landing on a turn the source marks
    `judgable` (i.e. an assistant turn). A label that is present and in range but points at a
    simulated-user turn is still usable for a step-exact metric; it is reported so that the one
    record where this happens is on the record rather than discovered later.
    """
    audit = LabelAudit(n_records=len(records))
    by_id = {run.run_id: run for run in runs}
    for record in records:
        run = by_id.get(record.run_id)
        if run is None:  # pragma: no cover - to_run is called for every record
            continue
        raw = record.annotation.get("critical_error_step")
        if isinstance(raw, int) and not isinstance(raw, bool):
            audit.n_step_present += 1
        if run.label.step_valid and run.label.step is not None:
            audit.n_step_in_range += 1
            judgable = {
                step.idx
                for step, message in zip(run.steps, record.messages, strict=True)
                if bool(message.get("judgable"))
            }
            if run.label.step in judgable:
                audit.n_step_on_judgable += 1
        else:
            audit.files_with_unusable_step.append(record.filename)
        error_type = record.annotation.get("critical_error_type")
        if isinstance(error_type, str) and error_type.strip():
            audit.n_type_present += 1
        else:
            audit.files_without_type.append(record.filename)
    return audit


# --------------------------------------------------------------- provenance / manifest


def source_commit(root: Path | None = None) -> str:
    """The git commit the local clone is checked out at. Read from the clone, never assumed."""
    import subprocess

    directory = LOCAL_DIR if root is None else root
    result = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise FileNotFoundError(
            f"{directory} is not a git clone, so its source commit cannot be read: "
            f"{result.stderr.strip()}"
        )
    return result.stdout.strip()


def manifest_entry(root: Path | None = None) -> dict[str, Any]:
    """Describe the subset for `data/raw/MANIFEST.json`: commit, per-file sha256, licences."""
    from datetime import UTC, datetime

    from agentdoctor.data.download import sha256_of

    files = [
        {
            "path": (SUBSET_DIR / path.name).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_of(path),
        }
        for path in source_files(root)
    ]
    return {
        "repo_id": "THU-KEG/TrajDebug",
        "repo_type": "github",
        "git_commit_sha": source_commit(root),
        "arxiv": ARXIV_ID,
        "url": GITHUB_URL,
        "subset": SUBSET_DIR.as_posix(),
        "allow_patterns": [(SUBSET_DIR / "*.json").as_posix()],
        "note": (
            "TrajErrBench, tau2-bench part, ENGLISH edition. The source repository's "
            "data/README.md states that the paper evaluates the CHINESE edition, so our numbers "
            "are not comparable with the paper's. Hashes cover the 400 subset files only; the "
            "clone also contains other datasets and the authors' own detection outputs, which we "
            "do not read. 16 files under outputs/ could not be checked out on Windows (path "
            "longer than the OS limit); none of them is under data/, so the subset is complete."
        ),
        "downloaded_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "local_dir": "data/raw/trajdebug",
        "n_files": len(files),
        "total_bytes": sum(int(f["bytes"]) for f in files),
        "licences": LICENCES,
        "files": files,
    }


def merge_into_manifest(
    entry: dict[str, Any], *, name: str = "trajerrbench", path: Path | None = None
) -> dict[str, Any]:
    """Add or replace one dataset in `data/raw/MANIFEST.json`, leaving the others untouched.

    `write_manifest` rebuilds the whole file from a list of `DownloadResult`s, which would drop the
    two Hugging Face datasets; this dataset comes from GitHub and has no `DownloadResult`.
    """
    from datetime import UTC, datetime

    from agentdoctor.paths import MANIFEST_PATH

    path = MANIFEST_PATH if path is None else path
    manifest: dict[str, Any] = (
        json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema_version": 1}
    )
    from agentdoctor.data.third_split import write_lf

    manifest.setdefault("datasets", {})[name] = entry
    manifest["generated_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    path.parent.mkdir(parents=True, exist_ok=True)
    # LF, like everything else in this repository (`.gitattributes`): a committed file that git
    # normalises on the way in no longer matches the file on disk.
    write_lf(path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def load_all(root: Path | None = None) -> tuple[list[SourceRecord], list[Run]]:
    """Read and convert every record. Groups and splits are assigned afterwards."""
    records = [read_record(path) for path in source_files(root)]
    runs = [to_run(record) for record in records]
    ids = [run.run_id for run in runs]
    if len(set(ids)) != len(ids):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        raise UnusableRecord(f"run ids are not unique: {duplicates[:5]}")
    log.info(
        "parsed %d trajerrbench records", len(runs), extra={"event": "trajerrbench_parsed"}
    )
    return records, runs
