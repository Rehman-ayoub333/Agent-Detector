"""Low-level readers for the raw dataset files, shared by the checks (task 3) and parsers (task 4).

Nothing here produces the common step schema; it only gives typed access to the raw rows and the
two things that are genuinely tricky about this data:

* **Who&When step indices are 0-based.** `mistake_step` indexes `history` directly, in both
  subsets. Measured on the real files (see `reports/week1_checks.md`): on Algorithm-Generated,
  `mistake_agent == history[step].name` holds exclusively for 103/126 rows against 2/126 for the
  1-based reading; on Hand-Crafted the same test using the message `role` gives 40 vs 0.
* **Who&When Pro addresses the failing step differently per framework.** `ground_truth.step` is an
  int for smolagents/alfagent, a `"round.position"` string for magentic-one, and absent for the
  five other frameworks, which address the step through `round`/`position`, `stage` or an
  `is_injected` marker instead. `resolve_label_step` tries each route in a fixed order and only
  accepts a unique hit.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentdoctor.paths import RAW_DIR

WHO_WHEN_DIR = RAW_DIR / "who_when"
WWP_DIR = RAW_DIR / "who_when_pro"
WWP_TEXT_PATH = WWP_DIR / "data" / "text.jsonl"
WWP_TAXONOMY_PATH = WWP_DIR / "taxonomy.yaml"
WWP_CARD_PATH = WWP_DIR / "README.md"

WHO_WHEN_SUBSETS = ("Algorithm-Generated", "Hand-Crafted")

# Who&When Pro mode-code prefix -> one of the 6 families (DEC-028, 04 §5).
# Confirmed against the dataset's own taxonomy.yaml: P=perception, R=reasoning, PL=planning,
# A=action, V=verification, C=coordination.
MODE_PREFIX_TO_FAMILY = {
    "P": "perception",
    "R": "reasoning",
    "PL": "planning",
    "A": "action",
    "V": "verification",
    "C": "coordination",
}

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_LEADING_WORD = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)")


# --------------------------------------------------------------------------- helpers


def normalise_whitespace(text: Any) -> str:
    """Lowercase and collapse whitespace. Used for `group_id` (the seed task)."""
    return _WS.sub(" ", str(text or "")).strip().lower()


def normalise_for_match(text: Any) -> str:
    """Lowercase, drop punctuation, collapse whitespace. For GAIA-overlap matching (DEC-023)."""
    return _WS.sub(" ", _PUNCT.sub(" ", str(text or "").lower())).strip()


def as_str(value: Any) -> str | None:
    """Nested Who&When Pro values are serialised as strings ('True', '0'), so compare as text."""
    if value is None:
        return None
    return str(value).strip()


def family_of_mode(mode: str | None) -> str:
    """Map a WWP mode code such as `A.4` or `PL.1` to one of the 6 families, else 'unknown'."""
    if not mode:
        return "unknown"
    prefix = str(mode).split(".", 1)[0].strip().upper()
    return MODE_PREFIX_TO_FAMILY.get(prefix, "unknown")


def group_id_for(benchmark: str, query: Any) -> str:
    """`group_id` = (benchmark, seed task), per DEC-022.

    The seed task is `task.query`: 6,257 text traces share only 2,599 distinct queries, because
    Who&When Pro injects several faults into the same seed task. Splitting by row would leak.
    """
    digest = hashlib.sha256(normalise_whitespace(query).encode("utf-8")).hexdigest()[:16]
    return f"{benchmark}:{digest}"


def parse_json_field(value: Any) -> Any:
    """Who&When Pro stores `task`, `trajectory`, `ground_truth` and `extras` as JSON strings."""
    if value is None or isinstance(value, dict | list):
        return value
    text = str(value).strip()
    if not text:
        return None
    return json.loads(text)


# --------------------------------------------------------------------------- Who&When Pro


@dataclass
class WwpRow:
    """One raw Who&When Pro text row."""

    run_id: str
    framework: str
    benchmark: str
    query: str
    reference_answer: str | None
    trajectory: list[dict[str, Any]]
    ground_truth: dict[str, Any]
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def label_agent(self) -> str | None:
        """The agent label, from `ground_truth.agent` **only**.

        `debate` and `dylan` instead carry a `ground_truth.agents` *list* (see
        `responsible_agents`). We deliberately do not fall back to it: DEC-021 and 03 §2 both
        define the multi-agent count and agent-level accuracy by `agent` being non-null, so using
        the list would inflate M above the 2,073 the week-1 checks report.
        """
        agent = self.ground_truth.get("agent")
        return None if agent is None else str(agent)

    @property
    def responsible_agents(self) -> list[str]:
        """`ground_truth.agents`, the round-level agent list used by debate and dylan."""
        agents = self.ground_truth.get("agents")
        if isinstance(agents, list):
            return [str(agent) for agent in agents]
        return []

    @property
    def mode(self) -> str | None:
        mode = self.ground_truth.get("mode")
        return None if mode is None else str(mode)

    @property
    def is_multi_agent(self) -> bool:
        """DEC-021 / 03 §2: a trace counts as multi-agent iff `ground_truth.agent` is not null."""
        return self.ground_truth.get("agent") is not None

    @property
    def group_id(self) -> str:
        return group_id_for(self.benchmark, self.query)

    @property
    def agents(self) -> list[str]:
        """Distinct agent names appearing in the trajectory, in order of first appearance."""
        seen: list[str] = []
        for entry in self.trajectory:
            name = entry.get("agent") or entry.get("agent_id") or entry.get("role")
            name = as_str(name)
            if name and name not in seen:
                seen.append(name)
        return seen


def iter_wwp_rows(path: Path | None = None, *, limit: int | None = None) -> Iterator[WwpRow]:
    """Stream the 75 MB text split one line at a time, so memory stays flat on 8 GB RAM."""
    path = WWP_TEXT_PATH if path is None else path
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                return
            if not line.strip():
                continue
            raw = json.loads(line)
            task = parse_json_field(raw["task"]) or {}
            answer = task.get("answer")
            yield WwpRow(
                run_id=raw["id"],
                framework=raw["framework"],
                benchmark=raw["benchmark"],
                query=task.get("query", ""),
                reference_answer=None if answer is None else str(answer),
                trajectory=parse_json_field(raw["trajectory"]) or [],
                ground_truth=parse_json_field(raw["ground_truth"]) or {},
                extras=parse_json_field(raw.get("extras")) or {},
            )


def _unique_hit(trajectory: list[dict[str, Any]], predicate) -> tuple[int | None, bool]:
    """Return (1-based index, ambiguous?) for the entries matching `predicate`."""
    hits = [i for i, entry in enumerate(trajectory, start=1) if predicate(entry)]
    if len(hits) == 1:
        return hits[0], False
    return None, len(hits) > 1


def resolve_label_step(
    ground_truth: dict[str, Any], trajectory: list[dict[str, Any]]
) -> tuple[int | None, str]:
    """Resolve the labelled failing step to a 1-based index into `trajectory`.

    Routes are tried in this order; each is accepted only on a unique match:

    1. `step_number == int(gt.step)` — smolagents, alfagent
    2. `gt.step == 0` with a single `planning` entry — smolagents plan-level labels (PL.1)
    3. `(round, position)` from `gt.round`/`gt.position` or a `"round.position"` step string
       — magentic-one, mathchat, macnet
    4. `stage == gt.stage` — metagpt
    5. `round == gt.round` alone — debate, dylan, whose labels are round-level, not step-level
    6. the `is_injected` entry, which is the decisive step by construction (03 §3.4)

    Returns `(index, route)`, or `(None, reason)` when nothing resolves uniquely.
    """
    step = ground_truth.get("step")

    as_int: int | None = None
    if step is not None:
        try:
            as_int = int(step)
        except (TypeError, ValueError):
            as_int = None

    if as_int is not None and as_int != 0:
        idx, ambiguous = _unique_hit(
            trajectory, lambda e: as_str(e.get("step_number")) == str(as_int)
        )
        if idx is not None:
            return idx, "step_number"
        if ambiguous:
            return None, "step_number_ambiguous"

    if as_int == 0:
        # smolagents numbers action steps from 1 and calls the plan "step 0".
        idx, ambiguous = _unique_hit(trajectory, lambda e: e.get("kind") == "planning")
        if idx is not None:
            return idx, "planning_step_zero"
        if ambiguous:
            return None, "planning_step_zero_ambiguous"

    rnd, pos = ground_truth.get("round"), ground_truth.get("position")
    if rnd is None and isinstance(step, str) and "." in step:
        rnd, pos = step.split(".", 1)
    if rnd is not None and pos is not None:
        idx, ambiguous = _unique_hit(
            trajectory,
            lambda e: as_str(e.get("round")) == as_str(rnd)
            and as_str(e.get("position")) == as_str(pos),
        )
        if idx is not None:
            return idx, "round_position"
        if ambiguous:
            return None, "round_position_ambiguous"

    if ground_truth.get("stage") is not None:
        idx, ambiguous = _unique_hit(
            trajectory, lambda e: as_str(e.get("stage")) == as_str(ground_truth["stage"])
        )
        if idx is not None:
            return idx, "stage"
        if ambiguous:
            return None, "stage_ambiguous"

    if rnd is not None:
        idx, ambiguous = _unique_hit(trajectory, lambda e: as_str(e.get("round")) == as_str(rnd))
        if idx is not None:
            return idx, "round"
        if ambiguous:
            return None, "round_ambiguous"

    idx, ambiguous = _unique_hit(trajectory, lambda e: as_str(e.get("is_injected")) == "True")
    if idx is not None:
        return idx, "is_injected"
    if ambiguous:
        return None, "is_injected_ambiguous"

    return None, "unresolved"


# --------------------------------------------------------------------------- Who&When


@dataclass
class WhoWhenRow:
    """One raw Who&When row. `mistake_step` is kept exactly as stored: **0-based**."""

    subset: str
    question_id: str
    question: str
    reference_answer: str | None
    history: list[dict[str, Any]]
    mistake_agent: str | None
    mistake_step_raw: int
    mistake_reason: str | None
    mistake_type: str | None = None

    @property
    def run_id(self) -> str:
        short = "ag" if self.subset == "Algorithm-Generated" else "hc"
        return f"ww_{short}_{self.question_id[:16]}"

    @property
    def n_steps(self) -> int:
        return len(self.history)

    @property
    def label_step_1based(self) -> int:
        """Our schema indexes steps from 1, so a 0-based raw index becomes `raw + 1`."""
        return self.mistake_step_raw + 1

    @property
    def label_step_in_range(self) -> bool:
        return 1 <= self.label_step_1based <= self.n_steps

    def agent_of(self, position: int) -> str | None:
        """Agent that owns the message at 0-based `position`."""
        if not 0 <= position < len(self.history):
            return None
        return who_when_agent_of(self.history[position], self.subset)


def who_when_agent_of(message: dict[str, Any], subset: str) -> str | None:
    """Agent name for one history message.

    Algorithm-Generated messages carry `name` (`role` is only user/assistant). Hand-Crafted has no
    `name`; its `role` *is* the speaker, sometimes with a parenthetical
    ("Orchestrator (thought)", "Orchestrator (-> WebSurfer)"), so we keep the leading word.
    """
    if subset == "Algorithm-Generated":
        return as_str(message.get("name")) or None
    role = as_str(message.get("role"))
    if not role:
        return None
    match = _LEADING_WORD.match(role)
    return match.group(1) if match else role


def iter_who_when_rows(
    subset: str, *, directory: Path | None = None, limit: int | None = None
) -> Iterator[WhoWhenRow]:
    """Read one Who&When subset from its parquet file."""
    import pandas as pd

    directory = WHO_WHEN_DIR if directory is None else directory
    frame = pd.read_parquet(directory / f"{subset}.parquet")
    if limit is not None:
        frame = frame.head(limit)

    for _, row in frame.iterrows():
        # Hand-Crafted renamed two columns: ground_truth -> groundtruth, is_correct -> is_corrected,
        # and added mistake_type.
        answer = row["ground_truth"] if "ground_truth" in frame.columns else row.get("groundtruth")
        mistake_type = row.get("mistake_type") if "mistake_type" in frame.columns else None
        if mistake_type is not None:
            mistake_type = as_str(mistake_type)
            if mistake_type in {"nan", "None", ""}:
                mistake_type = None
        history = list(row["history"]) if row["history"] is not None else []
        yield WhoWhenRow(
            subset=subset,
            question_id=str(row["question_ID"]),
            question=str(row["question"]),
            reference_answer=None if answer is None else str(answer),
            history=[dict(message) for message in history],
            mistake_agent=as_str(row["mistake_agent"]) or None,
            mistake_step_raw=int(row["mistake_step"]),
            mistake_reason=as_str(row["mistake_reason"]) or None,
            mistake_type=mistake_type,
        )


def iter_all_who_when_rows(*, directory: Path | None = None) -> Iterator[WhoWhenRow]:
    for subset in WHO_WHEN_SUBSETS:
        yield from iter_who_when_rows(subset, directory=directory)
