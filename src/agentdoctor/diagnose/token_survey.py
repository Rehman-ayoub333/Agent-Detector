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
# `val` is in the list because DEC-065's acceptance check is "zero over-cap on Test A and val".
SURVEY_SETS = ("promptdev", "routerfit", "testB", "testA", "val")


@dataclass
class SetTokens:
    """Prompt-token distribution for one evaluation set."""

    name: str
    tokens: list[int] = field(default_factory=list)
    run_ids: list[str] = field(default_factory=list)
    # DEC-065: the same prompts after the cap and trim.
    trimmed_tokens: list[int] = field(default_factory=list)
    n_trimmed_prompts: int = 0
    steps_dropped: int = 0

    def over_cap(self, cap: int) -> int:
        """How many prompts are still over `cap` after trimming. DEC-065 requires 0."""
        return sum(1 for value in self.trimmed_tokens if value > cap)

    @property
    def trimmed_max(self) -> int:
        return max(self.trimmed_tokens) if self.trimmed_tokens else 0
    # DEC-065: the same prompts after the cap and trim are applied.
    trimmed_tokens: list[int] = field(default_factory=list)
    n_trimmed_prompts: int = 0
    steps_dropped: int = 0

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
    with_trim: bool = True,
) -> dict[str, SetTokens]:
    """Count prompt tokens for every run in each set, before and after the DEC-065 trim."""
    import tiktoken

    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.diagnose.diagnoser import (
        build_messages,
        capped_messages,
        load_fewshot,
        load_prompt,
    )

    encoder = tiktoken.get_encoding("o200k_base")
    prompt = load_prompt()
    fewshot = load_fewshot()

    def count(messages: list[dict[str, str]]) -> int:
        return len(encoder.encode_ordinary("\n".join(str(m["content"]) for m in messages)))

    results: dict[str, SetTokens] = {}
    with db.open_db(db_path) as conn:
        for name in sets:
            bucket = SetTokens(name=name)
            for run in load_runs_for_set(conn, name, splits_dir=splits_dir):
                messages = build_messages(run, prompt=prompt, fewshot=fewshot)
                bucket.tokens.append(count(messages))
                bucket.run_ids.append(run.run_id)
                if with_trim:
                    capped, trim = capped_messages(conn, run, prompt=prompt, fewshot=fewshot)
                    bucket.trimmed_tokens.append(count(capped))
                    bucket.n_trimmed_prompts += int(trim.trimmed)
                    bucket.steps_dropped += trim.n_trimmed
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

    from agentdoctor.diagnose.trim import CAP_ESTIMATED_TOKENS, CAP_METERED_TOKENS

    add(f"### After the DEC-065 trim (cap {CAP_ESTIMATED_TOKENS:,} estimated / "
        f"{CAP_METERED_TOKENS:,} metered tokens)")
    add("")
    add(
        "The same prompts, rebuilt through the cap. **The acceptance check is that `over cap` is "
        "0 on Test A and val**: a prompt still over the cap would be refused by Groq however "
        "long we waited. Steps are dropped farthest-from-the-top-k first, and the scorer's top-k "
        "steps are never dropped."
    )
    add("")
    add("| set | runs | trimmed prompts | steps dropped | max after | over cap |")
    add("|---|---:|---:|---:|---:|---:|")
    for bucket in results.values():
        if not bucket.trimmed_tokens:
            continue
        add(
            f"| {bucket.name} | {bucket.n} | {bucket.n_trimmed_prompts} "
            f"({bucket.n_trimmed_prompts / max(bucket.n, 1):.0%}) | {bucket.steps_dropped:,} | "
            f"{bucket.trimmed_max:,} | **{bucket.over_cap(CAP_ESTIMATED_TOKENS)}** |"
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
