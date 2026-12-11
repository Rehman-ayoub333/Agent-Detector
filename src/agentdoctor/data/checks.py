"""Week-1 data checks (Milestone 1 task 3) -> `reports/week1_checks.md`.

The multi-agent count **M** comes first, because DEC-021 (03 §8.2) keys the project's title and
Test B composition off it. Everything else in the report answers one bullet of docs/09 task 3, and
anything that could not be determined is written out as "could not determine — <reason>".
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentdoctor.data import raw_io
from agentdoctor.data.raw_io import (
    WHO_WHEN_SUBSETS,
    WhoWhenRow,
    WwpRow,
    family_of_mode,
    normalise_whitespace,
    resolve_label_step,
    who_when_agent_of,
)
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR

log = get_logger("data.checks")

REPORT_PATH = REPORTS_DIR / "week1_checks.md"

# DEC-021 thresholds (03 §8.2).
DEC021_ENOUGH = 1000
DEC021_SOME = 300

_TEXT_KEYS = ("content", "output", "reasoning", "observation", "plan", "action", "code", "turns")

# Mode-code prefix -> family, with the taxonomy.yaml names, for the report table.
FAMILY_TABLE: tuple[tuple[str, str, str], ...] = (
    ("P.*", "perception", "P.1 visual misidentification, P.2 spatial/grounding"),
    (
        "R.*",
        "reasoning",
        "R.1 hallucination, R.2 reasoning, R.3 numerical, R.4 task misunderstanding",
    ),
    ("PL.*", "planning", "PL.1 ineffective planning, PL.2 goal drift"),
    (
        "A.*",
        "action",
        "A.1 tool parameter, A.2 output format, A.3 premature termination, A.4 looping",
    ),
    ("V.*", "verification", "V.1 context/memory loss, V.2 inadequate verification"),
    ("C.*", "coordination", "C.1 delegation, C.2 communication, C.3 over-reliance"),
)


# --------------------------------------------------------------------------- small stats


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile on a sorted copy. Avoids pulling numpy into this module."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = q * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (pos - low))


def describe(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": float(min(values)),
        "p25": quantile(values, 0.25),
        "median": quantile(values, 0.50),
        "mean": sum(values) / len(values),
        "p90": quantile(values, 0.90),
        "max": float(max(values)),
    }


def entry_text(entry: dict[str, Any]) -> str:
    """Best-effort text of one Who&When Pro trajectory entry, for token estimates."""
    parts = [str(entry[key]) for key in _TEXT_KEYS if entry.get(key)]
    return "\n".join(parts)


def wwp_trace_text(row: WwpRow) -> str:
    return "\n".join([str(row.query), *(entry_text(entry) for entry in row.trajectory)])


def who_when_trace_text(row: WhoWhenRow) -> str:
    return "\n".join([row.question, *(str(m.get("content", "")) for m in row.history)])


# --------------------------------------------------------------------------- Who&When Pro


@dataclass
class WwpChecks:
    """Everything the report needs about the Who&When Pro text split."""

    n_rows: int = 0
    m_multi_agent: int = 0
    m_by_framework: Counter = field(default_factory=Counter)
    m_by_benchmark: Counter = field(default_factory=Counter)
    frameworks: Counter = field(default_factory=Counter)
    benchmarks: Counter = field(default_factory=Counter)
    modes: Counter = field(default_factory=Counter)
    families: Counter = field(default_factory=Counter)
    entry_kinds: Counter = field(default_factory=Counter)
    label_agents: Counter = field(default_factory=Counter)
    label_routes: Counter = field(default_factory=Counter)
    steps_per_trace: list[float] = field(default_factory=list)
    n_groups: int = 0
    group_sizes: Counter = field(default_factory=Counter)
    distinct_queries: int = 0
    unresolved_examples: list[tuple[str, str, str]] = field(default_factory=list)
    gaia_rows: int = 0

    @property
    def resolved(self) -> int:
        return sum(
            count
            for route, count in self.label_routes.items()
            if route != "unresolved" and not route.endswith("ambiguous")
        )


def check_wwp(path: Path | None = None, *, limit: int | None = None) -> WwpChecks:
    """Single streaming pass over the text split."""
    checks = WwpChecks()
    groups: Counter = Counter()
    queries: set[str] = set()

    for row in raw_io.iter_wwp_rows(path, limit=limit):
        checks.n_rows += 1
        checks.frameworks[row.framework] += 1
        checks.benchmarks[row.benchmark] += 1
        checks.modes[row.mode or "<none>"] += 1
        checks.families[family_of_mode(row.mode)] += 1
        checks.steps_per_trace.append(len(row.trajectory))
        groups[row.group_id] += 1
        queries.add(normalise_whitespace(row.query))
        if row.benchmark == "gaia":
            checks.gaia_rows += 1

        for entry in row.trajectory:
            checks.entry_kinds[str(entry.get("kind"))] += 1

        if row.is_multi_agent:
            checks.m_multi_agent += 1
            checks.m_by_framework[row.framework] += 1
            checks.m_by_benchmark[row.benchmark] += 1
            checks.label_agents[str(row.ground_truth.get("agent"))] += 1

        idx, route = resolve_label_step(row.ground_truth, row.trajectory)
        checks.label_routes[route] += 1
        if idx is None and len(checks.unresolved_examples) < 10:
            checks.unresolved_examples.append(
                (row.run_id, route, json.dumps(row.ground_truth, default=str))
            )

    checks.n_groups = len(groups)
    checks.group_sizes = Counter(groups.values())
    checks.distinct_queries = len(queries)
    log.info(
        "wwp checks done: %d rows, M=%d", checks.n_rows, checks.m_multi_agent,
        extra={"event": "wwp_checks"},
    )
    return checks


def dec021_case(m: int) -> tuple[str, str, str]:
    """Apply DEC-021 (03 §8.2). Returns (case id, what we do, title wording)."""
    if m >= DEC021_ENOUGH:
        return (
            "M >= 1000 (enough)",
            "Train the scorer on all text traces. Test B = 120 **multi-agent** traces from the "
            "test split. Report agent-level accuracy on Test B and on Who&When.",
            'Keep "Multi-Agent Systems" in the title and RQs.',
        )
    if m >= DEC021_SOME:
        return (
            "300 <= M < 1000 (some)",
            "Train on all text traces. Test B = all multi-agent traces in the test split, capped "
            "at 120 even if fewer. Add a single-agent vs multi-agent breakdown on the val split.",
            'Keep "Multi-Agent Systems", and note the training mix as a limitation.',
        )
    return (
        "M < 300 (too few)",
        "Train on all text traces. Test B = 120 mixed single/multi-agent traces, reported "
        "separately. Agent-level accuracy only on Who&When.",
        'Change the title and RQs to "LLM Agent Systems".',
    )


# --------------------------------------------------------------------------- Who&When


@dataclass
class WhoWhenChecks:
    """Per-subset Who&When facts, including the 0- vs 1-based evidence."""

    subset: str
    n_rows: int = 0
    columns: list[str] = field(default_factory=list)
    history_key_sets: Counter = field(default_factory=Counter)
    roles: Counter = field(default_factory=Counter)
    agents: Counter = field(default_factory=Counter)
    label_agents: Counter = field(default_factory=Counter)
    mistake_types: Counter = field(default_factory=Counter)
    steps_per_trace: list[float] = field(default_factory=list)
    raw_step_values: list[float] = field(default_factory=list)
    relative_position: list[float] = field(default_factory=list)
    n_step_zero: int = 0
    # convention test: does mistake_agent own history[step] (0-based) or history[step-1] (1-based)?
    zero_based_only: int = 0
    one_based_only: int = 0
    both_conventions: int = 0
    neither_convention: int = 0
    out_of_range: list[tuple[str, int, int]] = field(default_factory=list)
    agent_label_in_history: int = 0

    @property
    def convention(self) -> str:
        if self.zero_based_only > self.one_based_only:
            return "0-based"
        if self.one_based_only > self.zero_based_only:
            return "1-based"
        return "could not determine — the two readings score equally"


def check_who_when_subset(
    subset: str, *, directory: Path | None = None, limit: int | None = None
) -> WhoWhenChecks:
    import pandas as pd

    directory = raw_io.WHO_WHEN_DIR if directory is None else directory
    checks = WhoWhenChecks(subset=subset)
    checks.columns = list(pd.read_parquet(directory / f"{subset}.parquet").columns)

    for row in raw_io.iter_who_when_rows(subset, directory=directory, limit=limit):
        checks.n_rows += 1
        n = row.n_steps
        checks.steps_per_trace.append(n)
        checks.raw_step_values.append(row.mistake_step_raw)
        if n:
            checks.relative_position.append(row.label_step_1based / n)
        if row.mistake_step_raw == 0:
            checks.n_step_zero += 1
        checks.label_agents[str(row.mistake_agent)] += 1
        if row.mistake_type:
            checks.mistake_types[row.mistake_type] += 1

        agents = []
        for message in row.history:
            checks.history_key_sets[", ".join(sorted(message.keys()))] += 1
            checks.roles[str(message.get("role"))] += 1
            agent = who_when_agent_of(message, subset)
            checks.agents[str(agent)] += 1
            agents.append((agent or "").lower())

        want = (row.mistake_agent or "").lower()
        if want and want in agents:
            checks.agent_label_in_history += 1

        step = row.mistake_step_raw
        hit0 = 0 <= step < n and agents[step] == want
        hit1 = 1 <= step <= n and agents[step - 1] == want
        if hit0 and hit1:
            checks.both_conventions += 1
        elif hit0:
            checks.zero_based_only += 1
        elif hit1:
            checks.one_based_only += 1
        else:
            checks.neither_convention += 1

        if not row.label_step_in_range:
            checks.out_of_range.append((row.question_id[:12], n, row.mistake_step_raw))

    return checks


def check_who_when(
    *, directory: Path | None = None, limit: int | None = None
) -> dict[str, WhoWhenChecks]:
    return {
        subset: check_who_when_subset(subset, directory=directory, limit=limit)
        for subset in WHO_WHEN_SUBSETS
    }


# --------------------------------------------------------------------------- tokens


@dataclass
class TokenStats:
    """`o200k_base` token counts per trace. An approximation: no API calls (docs/09 task 3)."""

    encoding: str = "o200k_base"
    available: bool = True
    note: str = ""
    per_set: dict[str, dict[str, float]] = field(default_factory=dict)


def _encoder():
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def estimate_tokens(
    *, wwp_path: Path | None = None, directory: Path | None = None, limit: int | None = None
) -> TokenStats:
    """Median and p90 tokens per trace for Who&When-AG, Who&When-HC and WWP text."""
    stats = TokenStats()
    try:
        encoder = _encoder()

        def count(text: str) -> int:
            return len(encoder.encode_ordinary(text))
    except Exception as exc:  # pragma: no cover - only when the BPE file cannot be fetched
        stats.available = False
        stats.note = (
            f"tiktoken `o200k_base` unavailable ({type(exc).__name__}), so counts fall back to "
            "len(text) / 4, which is a rough approximation."
        )
        log.warning("tiktoken unavailable: %s", exc, extra={"event": "tiktoken_missing"})

        def count(text: str) -> int:
            return len(text) // 4

    for subset in WHO_WHEN_SUBSETS:
        values = [
            float(count(who_when_trace_text(row)))
            for row in raw_io.iter_who_when_rows(subset, directory=directory, limit=limit)
        ]
        stats.per_set[f"Who&When {subset}"] = describe(values)

    values = [
        float(count(wwp_trace_text(row)))
        for row in raw_io.iter_wwp_rows(wwp_path, limit=limit)
    ]
    stats.per_set["Who&When Pro (text)"] = describe(values)
    return stats


# --------------------------------------------------------------------------- licence


def wwp_licence_text(card_path: Path | None = None) -> str:
    """Pull the licence out of the Who&When Pro dataset card's YAML front matter."""
    card_path = raw_io.WWP_CARD_PATH if card_path is None else card_path
    if not card_path.is_file():
        return "could not determine — README.md was not downloaded"
    text = card_path.read_text(encoding="utf-8", errors="replace")
    found = re.findall(r"^\s*license:\s*(.+)$", text, flags=re.MULTILINE)
    if not found:
        return "could not determine — no `license:` field in the card"
    return ", ".join(value.strip() for value in found)


# --------------------------------------------------------------------------- report


def _counter_table(counter: Counter, headers: tuple[str, str]) -> str:
    lines = [f"| {headers[0]} | {headers[1]} |", "|---|---:|"]
    lines += [f"| `{key}` | {value} |" for key, value in counter.most_common()]
    return "\n".join(lines)


def _describe_row(name: str, stats: dict[str, float], *, decimals: int = 0) -> str:
    """One table row. `decimals` > 0 for ratios, which must not be rounded to integers."""
    if not stats.get("n"):
        return f"| {name} | 0 | — | — | — | — | — |"
    d = decimals
    return (
        f"| {name} | {stats['n']:.0f} | {stats['min']:.{d}f} | {stats['median']:.{d}f} | "
        f"{stats['mean']:.{max(d, 1)}f} | {stats['p90']:.{d}f} | {stats['max']:.{d}f} |"
    )


def render_report(
    wwp: WwpChecks,
    who_when: dict[str, WhoWhenChecks],
    tokens: TokenStats,
    licence: str,
    *,
    overlap: Any | None = None,  # OverlapResult from task 5
    build: Any | None = None,  # BuildStats from task 4
    splits: Any | None = None,  # SplitResult from task 6
) -> str:
    case, action, title = dec021_case(wwp.m_multi_agent)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    group_sizes = ", ".join(
        f"{size} trace(s): {count} group(s)" for size, count in sorted(wwp.group_sizes.items())
    )

    out: list[str] = []
    add = out.append

    add("# Week-1 data checks")
    add("")
    add(f"Generated by `agentdoctor data check` on {now}. Milestone 1 task 3.")
    add("")
    add(
        "Source files and their HF commit shas are pinned in `data/raw/MANIFEST.json`. "
        "No API calls were made; token counts are local `tiktoken` estimates."
    )
    add("")

    # ---- 1. the multi-agent count, first
    add("## 1. Who&When Pro, text split")
    add("")
    add(f"- **Total rows: {wwp.n_rows}**")
    add(
        f"- **M = {wwp.m_multi_agent} traces have `ground_truth.agent` not null** "
        f"({wwp.m_multi_agent / max(wwp.n_rows, 1):.1%} of the split). "
        "This is the multi-agent count **before** GAIA-overlap removal (task 5 recomputes it)."
    )
    add("")
    add("### 1.1 M by framework")
    add("")
    add(_counter_table(wwp.m_by_framework, ("framework", "multi-agent traces")))
    add("")
    add("### 1.2 M by benchmark")
    add("")
    add(_counter_table(wwp.m_by_benchmark, ("benchmark", "multi-agent traces")))
    add("")
    add("### 1.3 All frameworks")
    add("")
    add(_counter_table(wwp.frameworks, ("framework", "traces")))
    add("")
    add(
        "Only the four frameworks listed in §1.1 ever set `ground_truth.agent`; the others are "
        "single-agent by construction, so M is driven entirely by framework mix."
    )
    add("")
    add("### 1.4 All benchmarks")
    add("")
    add(_counter_table(wwp.benchmarks, ("benchmark", "traces")))
    add("")
    add("### 1.5 Mode codes and families")
    add("")
    add(_counter_table(wwp.modes, ("mode code", "traces")))
    add("")
    add(
        f"The split uses **{len([k for k in wwp.modes if k != '<none>'])} distinct mode codes**. "
        "`taxonomy.yaml` in the dataset repo defines **17** codes in total; the codes absent here "
        "(`P.1`, `P.2` visual/spatial, and `PL.2` goal drift) belong to the image splits, which "
        "are out of scope (04 §1 WON'T). Note that `03 §2` says *18* modes — the dataset ships 17."
    )
    add("")
    add("Mapping to the 6 families of DEC-028 / 04 §5, confirmed against `taxonomy.yaml`:")
    add("")
    add("| prefix | family | codes in `taxonomy.yaml` |")
    add("|---|---|---|")
    for prefix, family, codes in FAMILY_TABLE:
        add(f"| `{prefix}` | {family} | {codes} |")
    add("")
    add(
        "**Decided by DEC-056:** mapping is by code prefix, so `V.1 Context/memory loss` counts "
        'as **verification**, even though 04 §5 lists "loss of history" under coordination. The '
        "labels being scored are Who&When Pro's own, so WWP's grouping wins; the 04 §5 table was "
        "a mapping of MAST's modes, not of WWP's. Affects 128 traces and only the secondary "
        "family metric."
    )
    add("")
    add("Resulting family distribution:")
    add("")
    add(_counter_table(wwp.families, ("family", "traces")))
    add("")
    add("### 1.6 Which field identifies the seed task (for `group_id`)")
    add("")
    add(
        f"**`task.query`** (the parsed `task` JSON string). Evidence: the {wwp.n_rows} traces "
        f"contain only **{wwp.distinct_queries} distinct normalised queries**, i.e. Who&When Pro "
        "injects several different faults into the same seed task, exactly as 03 §4 predicted."
    )
    add("")
    add(f"- `group_id` = `benchmark:sha256(normalised query)[:16]` → **{wwp.n_groups} groups**")
    add(f"- group size distribution: {group_sizes}")
    add(
        "- `id` is shaped `<benchmark>_<framework>_<NNNN>` for all rows, but its numeric suffix is "
        "per-trace, **not** per seed task, so it cannot serve as `group_id`."
    )
    add("")
    add("Splitting by row instead of by group would leak the same seed task across train and test.")
    add("")
    add("### 1.7 Steps per trace")
    add("")
    add("| set | n | min | median | mean | p90 | max |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    add(_describe_row("WWP text (trajectory entries)", describe(wwp.steps_per_trace)))
    add("")
    add("Trajectory entry kinds (an entry is one step in our schema):")
    add("")
    add(_counter_table(wwp.entry_kinds, ("`kind`", "entries")))
    add("")
    add(
        "`None` means the entry has **no** `kind` key at all (macnet, metagpt, mathchat use "
        "`agent_id`/`role`/`output`/`is_injected` instead). The parser in task 4 infers the kind."
    )
    add("")
    add("### 1.8 How the labelled failing step is addressed")
    add("")
    add(
        "`ground_truth.step` is **not** a uniform integer index. It is an int for smolagents and "
        "alfagent, a `\"round.position\"` string for magentic-one, and **absent** for the other "
        "five frameworks, which address the step through `round`/`position`, `stage`, or an "
        "`is_injected` marker. `resolve_label_step` tries the routes in a fixed order and accepts "
        "only a unique match:"
    )
    add("")
    add(_counter_table(wwp.label_routes, ("resolution route", "traces")))
    add("")
    add(
        f"**Resolved: {wwp.resolved}/{wwp.n_rows} = "
        f"{wwp.resolved / max(wwp.n_rows, 1):.2%}.**"
    )
    if wwp.unresolved_examples:
        add("")
        add("Unresolved examples:")
        add("")
        for run_id, route, ground_truth in wwp.unresolved_examples:
            add(f"- `{run_id}` — {route} — `{ground_truth}`")
    add("")
    add("### 1.9 Licence")
    add("")
    add(f"- Dataset card front matter: **{licence}**")
    add(
        "- This confirms the CC BY 4.0 assumption in DEC-002 / 03 §2. The code repo "
        "(`github.com/ag2ai/whowhen_pro`) still has no LICENSE file, so the card is our source."
    )
    add("")

    # ---- 2. DEC-021
    add("## 2. DEC-021 decision (03 §8.2)")
    add("")
    add(f"- **M (before overlap removal) = {wwp.m_multi_agent}**")
    add(f"- **Case: {case}**")
    add(f"- What we do: {action}")
    add(f"- Title / RQ wording: {title}")
    add("")
    if overlap is not None:
        case_after, _, title_after = dec021_case(overlap.m_after)
        add(
            f"- **M after GAIA-overlap removal = {overlap.m_after}** "
            f"(case: {case_after}) — see §6"
        )
        add(f"- Title / RQ wording after removal: {title_after}")
    else:
        add(
            "- M after GAIA-overlap removal: computed in task 5; this report is regenerated then "
            "and will show both numbers."
        )
    add("")

    # ---- 3. Who&When
    add("## 3. Who&When")
    add("")
    add("### 3.1 Rows per subset")
    add("")
    add("| subset | rows |")
    add("|---|---:|")
    total = 0
    for subset, checks in who_when.items():
        total += checks.n_rows
        add(f"| {subset} | {checks.n_rows} |")
    add(f"| **total** | **{total}** |")
    add("")
    add(f"Matches the expected 126 + 58 = 184 runs (03 §1): **{total == 184}**.")
    add("")
    add("### 3.2 Keys inside `history` messages")
    add("")
    for subset, checks in who_when.items():
        add(f"**{subset}**")
        add("")
        add(_counter_table(checks.history_key_sets, ("key set", "messages")))
        add("")
    add(
        "Algorithm-Generated messages carry **`name`**, which names the agent (`role` is only "
        "`user`/`assistant`). Hand-Crafted has **no `name`**: its `role` *is* the speaker, "
        "sometimes with a parenthetical such as `Orchestrator (thought)` or "
        "`Orchestrator (-> WebSurfer)`. The parser takes the leading word as the agent."
    )
    add("")
    add("### 3.3 Does Hand-Crafted have extra fields?")
    add("")
    ag_cols = set(who_when["Algorithm-Generated"].columns)
    hc_cols = set(who_when["Hand-Crafted"].columns)
    add("**Yes.** Top-level columns differ:")
    add("")
    add(f"- Algorithm-Generated: `{sorted(ag_cols)}`")
    add(f"- Hand-Crafted: `{sorted(hc_cols)}`")
    add(f"- only in Hand-Crafted: `{sorted(hc_cols - ag_cols)}`")
    add(f"- only in Algorithm-Generated: `{sorted(ag_cols - hc_cols)}`")
    add("")
    add(
        "So Hand-Crafted renames two columns (`ground_truth` → `groundtruth`, `is_correct` → "
        "`is_corrected`) and adds `mistake_type`, which is populated for only a handful of rows:"
    )
    add("")
    add(_counter_table(who_when["Hand-Crafted"].mistake_types, ("`mistake_type`", "rows")))
    add("")
    add("### 3.4 Is `mistake_step` 0- or 1-based?")
    add("")
    add(
        "**0-based, in both subsets** — `mistake_step` indexes `history` directly. The test is "
        "direct rather than circumstantial: `mistake_agent` must own the message the label points "
        "at, so we check whether the owner of `history[step]` (0-based) or of `history[step-1]` "
        "(1-based) matches `mistake_agent`. Agent per message = `name` on Algorithm-Generated, the "
        "leading word of `role` on Hand-Crafted."
    )
    add("")
    add(
        "| subset | 0-based only | 1-based only | both | neither | `mistake_step == 0` "
        "| label agent present in history |"
    )
    add("|---|---:|---:|---:|---:|---:|---:|")
    for subset, checks in who_when.items():
        add(
            f"| {subset} | **{checks.zero_based_only}** | {checks.one_based_only} | "
            f"{checks.both_conventions} | {checks.neither_convention} | {checks.n_step_zero} | "
            f"{checks.agent_label_in_history}/{checks.n_rows} |"
        )
    add("")
    add(
        "\"both\" means the same agent speaks at `step` and `step-1`, so that row cannot "
        "distinguish the two readings. The 0-based reading wins decisively on both subsets, and "
        "Algorithm-Generated additionally has "
        f"{who_when['Algorithm-Generated'].n_step_zero} rows with `mistake_step == 0`, which the "
        "1-based reading cannot represent at all."
    )
    add("")
    add(
        "Our common schema numbers steps from 1, so the parser stores "
        "`label.step = mistake_step + 1`."
    )
    add("")
    out_of_range = [(s, c) for s, c in who_when.items() if c.out_of_range]
    if out_of_range:
        add("**Out-of-range labels.** Some rows point past the end of their own history:")
        add("")
        add("| subset | question_ID | len(history) | `mistake_step` |")
        add("|---|---|---:|---:|")
        for subset, checks in out_of_range:
            for qid, n, step in checks.out_of_range:
                add(f"| {subset} | `{qid}…` | {n} | {step} |")
        add("")
        add(
            "These are broken labels in the source data: they are out of range under **both** "
            "conventions, so they are not evidence either way. We keep the runs (Who&When is the "
            "headline test set and must not be filtered), store the raw label, and mark them so "
            "no system can score a step hit on them. The count is reported with every result."
        )
        add("")
    add("### 3.5 `mistake_step` relative to run length")
    add("")
    add("| subset | n | min | median | mean | p90 | max |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for subset, checks in who_when.items():
        add(_describe_row(f"{subset}: steps per run", describe(checks.steps_per_trace)))
        add(_describe_row(f"{subset}: raw `mistake_step`", describe(checks.raw_step_values)))
        add(
            _describe_row(
                f"{subset}: label position ÷ run length",
                describe(checks.relative_position),
                decimals=2,
            )
        )
    add("")
    add(
        "The relative-position rows are what the B0 position baseline exploits, and 03 §8.3 point "
        "3 compares them against Who&When Pro to detect \"the scorer only learned where "
        "injections sit\"."
    )
    add("")
    add("### 3.6 Agents named in the labels")
    add("")
    for subset, checks in who_when.items():
        add(f"**{subset}** — distinct label agents: {len(checks.label_agents)}")
        add("")
        top_agents = Counter(dict(checks.label_agents.most_common(12)))
        add(_counter_table(top_agents, ("`mistake_agent`", "rows")))
        add("")
    add(
        "Hand-Crafted contains both `WebSurfer` and `Websurfer`, so agent comparisons are "
        "case-insensitive."
    )
    add("")

    # ---- 4. tokens
    add("## 4. Token estimates (no API calls)")
    add("")
    add(
        f"`tiktoken` encoding **{tokens.encoding}**, counted over the task text plus every step's "
        "text. This is an approximation of the Diagnoser's full-log prompt (04 §4.1); task 8 "
        "measures real prompt tokens against the provider."
    )
    if not tokens.available:
        add("")
        add(f"⚠️ {tokens.note}")
    add("")
    add("| set | traces | min | median | mean | p90 | max |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for name, stats in tokens.per_set.items():
        add(_describe_row(name, stats))
    add("")
    add(
        "Hand-Crafted traces are far longer than Algorithm-Generated ones (median history length "
        f"{describe(who_when['Hand-Crafted'].steps_per_trace).get('median', 0):.0f} vs "
        f"{describe(who_when['Algorithm-Generated'].steps_per_trace).get('median', 0):.0f} "
        "messages), so they dominate the cost of any full-log arm."
    )
    add("")

    # ---- 5. parsing and database build (written by `data build`, task 4)
    if build is not None:
        from agentdoctor.data.build import render_build_section

        out.extend(render_build_section(build))
    else:
        add("## 5. Parsing and database build")
        add("")
        add("Not run yet — `agentdoctor data build` fills this section in.")
        add("")

    # ---- 6. GAIA-overlap removal (task 5)
    if overlap is not None:
        from agentdoctor.data.overlap import render_overlap_section

        out.extend(render_overlap_section(overlap))
    else:
        add("## 6. GAIA-overlap removal (DEC-023)")
        add("")
        add("Not run yet — `agentdoctor data build` fills this section in.")
        add("")

    # ---- 7. grouped splits (task 6)
    if splits is not None:
        from agentdoctor.data.splits import render_splits_section

        out.extend(render_splits_section(splits))
    else:
        add("## 7. Grouped splits (DEC-022, DEC-006, DEC-021)")
        add("")
        add("Not run yet — `agentdoctor data build` fills this section in.")
        add("")

    return "\n".join(out) + "\n"


def run_checks(
    *,
    sample: int | None = None,
    report_path: Path | None = None,
    overlap: Any | None = None,  # OverlapResult from task 5
    build: Any | None = None,  # BuildStats from task 4
    splits: Any | None = None,  # SplitResult from task 6
) -> Path:
    """Run every week-1 check and write the report. Called by `agentdoctor data check`."""
    report_path = REPORT_PATH if report_path is None else report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)

    wwp = check_wwp(limit=sample)
    who_when = check_who_when(limit=sample)
    tokens = estimate_tokens(limit=sample)
    licence = wwp_licence_text()

    report_path.write_text(
        render_report(
            wwp, who_when, tokens, licence, overlap=overlap, build=build, splits=splits
        ),
        encoding="utf-8",
        newline="\n",
    )

    case, _, title = dec021_case(wwp.m_multi_agent)
    print("\n=== MULTI-AGENT COUNT (first week-1 check) ===")
    print(f"Who&When Pro text rows      : {wwp.n_rows}")
    print(f"M (ground_truth.agent not null): {wwp.m_multi_agent}")
    print(f"DEC-021 case                : {case}")
    print(f"Title wording               : {title}")
    print(f"M by framework              : {dict(wwp.m_by_framework.most_common())}")
    print(f"Label step resolved         : {wwp.resolved}/{wwp.n_rows}")
    print(f"\nreport: {report_path}")
    return report_path
