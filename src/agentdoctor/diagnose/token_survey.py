"""Prompt-size survey across the evaluation sets (M2 part 3, read-only, $0).

Measures the **real** prompt the Diagnoser would send — `build_diagnoser_input` through the v0
prompt file, including the few-shot block — and counts it with tiktoken. Nothing is changed: no
labels, no `MAX_STEP_CHARS`, no prompt. The point is to find out how many runs are large enough to
be refused or truncated before anyone decides what to do about it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agentdoctor.logging_setup import get_logger

log = get_logger("diagnose.token_survey")

THRESHOLDS = (6_000, 8_000, 16_000, 32_000)
SURVEY_SETS = ("promptdev", "routerfit", "testB", "testA")


@dataclass
class SetTokens:
    """Prompt-token distribution for one evaluation set."""

    name: str
    tokens: list[int] = field(default_factory=list)
    run_ids: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.tokens)

    def quantile(self, q: float) -> float:
        if not self.tokens:
            return 0.0
        ordered = sorted(self.tokens)
        position = min(len(ordered) - 1, int(q * (len(ordered) - 1)))
        return float(ordered[position])

    @property
    def median(self) -> float:
        return self.quantile(0.5)

    @property
    def p90(self) -> float:
        return self.quantile(0.9)

    @property
    def maximum(self) -> int:
        return max(self.tokens) if self.tokens else 0

    def above(self, threshold: int) -> int:
        return sum(1 for value in self.tokens if value > threshold)

    def largest(self, n: int = 5) -> list[tuple[str, int]]:
        pairs = sorted(zip(self.run_ids, self.tokens, strict=True), key=lambda p: -p[1])
        return pairs[:n]


def survey_sets(
    *,
    sets: tuple[str, ...] = SURVEY_SETS,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
) -> dict[str, SetTokens]:
    """Count prompt tokens for every run in each set."""
    import tiktoken

    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.diagnose.diagnoser import build_messages, load_fewshot, load_prompt

    encoder = tiktoken.get_encoding("o200k_base")
    prompt = load_prompt()
    fewshot = load_fewshot()

    results: dict[str, SetTokens] = {}
    with db.open_db(db_path) as conn:
        for name in sets:
            bucket = SetTokens(name=name)
            for run in load_runs_for_set(conn, name, splits_dir=splits_dir):
                messages = build_messages(run, prompt=prompt, fewshot=fewshot)
                text = "\n".join(str(message["content"]) for message in messages)
                bucket.tokens.append(len(encoder.encode_ordinary(text)))
                bucket.run_ids.append(run.run_id)
            results[name] = bucket
            log.info(
                "%s: %d runs, median %.0f, p90 %.0f tokens",
                name,
                bucket.n,
                bucket.median,
                bucket.p90,
                extra={"event": "token_survey"},
            )
    return results


def render_section(results: dict[str, SetTokens]) -> list[str]:
    """A markdown section for `reports/prompt_dev.md`."""
    out: list[str] = []
    add = out.append

    add("## Prompt size across the evaluation sets")
    add("")
    add(
        "Measured on the **real** prompt — `build_diagnoser_input` through `diagnoser_v0.md`, "
        "few-shot block included — and counted with tiktoken `o200k_base`. Nothing was changed: "
        "`MAX_STEP_CHARS` is untouched and no labels were read."
    )
    add("")
    add("| set | runs | median | p90 | max | " + " | ".join(
        f"> {threshold // 1000}k" for threshold in THRESHOLDS
    ) + " |")
    add("|---|---:|---:|---:|---:|" + "---:|" * len(THRESHOLDS))
    for bucket in results.values():
        counts = " | ".join(
            f"{bucket.above(threshold)} ({bucket.above(threshold) / max(bucket.n, 1):.0%})"
            for threshold in THRESHOLDS
        )
        add(
            f"| {bucket.name} | {bucket.n} | {bucket.median:,.0f} | {bucket.p90:,.0f} | "
            f"{bucket.maximum:,} | {counts} |"
        )
    add("")

    add("Largest runs per set:")
    add("")
    add("| set | run | prompt tokens |")
    add("|---|---|---:|")
    for bucket in results.values():
        for run_id, tokens in bucket.largest(3):
            add(f"| {bucket.name} | `{run_id}` | {tokens:,} |")
    add("")
    return out
