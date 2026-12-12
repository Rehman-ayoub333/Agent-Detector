"""Re-project the plan's cost after the DEC-064 model switch, from measured numbers only.

Three things are measured rather than assumed, which is what makes the $20 answer trustworthy:

1. **Per-call tokens** come from `llm_calls` — the ledger, not an estimate.
2. **Per-set prompt sizes** come from the token survey (`diagnose/token_survey.py`), so a Test A
   trace is not priced as if it were a prompt-dev one. They are local `o200k` estimates.
3. **The tokenizer gap** between that estimate and Anthropic's own count is calibrated from the
   strong model's real ledger rows: for every `ok` row the prompt is rebuilt, estimated locally,
   and compared with the `input_tokens` the API actually billed. Claude's tokenizer produces
   materially more tokens for the same text than `o200k`, so skipping this step would understate
   the strong arms.

With no strong rows in the ledger yet (before the first batch), the calibration factor is
unavailable and `calibrate` returns `None`; the caller then has to say so in the printed report
rather than quietly projecting at 1.0.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from agentdoctor.eval.plan_cost import PLAN_SETS, PlanProjection, TokenProfile, project_plan
from agentdoctor.llm.pricing import is_free_tier, model_for_role
from agentdoctor.logging_setup import get_logger

log = get_logger("eval.strong_plan")

# The sets whose prompt sizes the plan needs, plus promptdev for the calibration rows.
SURVEY_FOR_PLAN = ("promptdev", "routerfit", "testA", "testB")


def _median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


@dataclass
class Measured:
    """Per-call token usage measured from the ledger for one model."""

    model: str
    n_calls: int = 0
    input_tokens: float = 0.0
    output_tokens: float = 0.0
    thinking_tokens: float = 0.0

    @property
    def measured(self) -> bool:
        return self.n_calls > 0


@dataclass
class Calibration:
    """How Anthropic's tokenizer compares with our local `o200k` estimate."""

    model: str
    n_rows: int = 0
    factor: float = 1.0
    estimated: float = 0.0
    actual: float = 0.0
    run_ids: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.n_rows > 0


def measure(conn: sqlite3.Connection, model: str, *, purposes: tuple[str, ...] = ()) -> Measured:
    """Mean tokens per successful call for `model`, straight out of `llm_calls`."""
    sql = (
        "SELECT COUNT(*) AS n, AVG(input_tokens) AS i, AVG(output_tokens) AS o, "
        "AVG(thinking_tokens) AS t FROM llm_calls WHERE status = 'ok' AND model = ?"
    )
    args: list[object] = [model]
    if purposes:
        sql += f" AND purpose IN ({','.join('?' * len(purposes))})"
        args.extend(purposes)
    row = conn.execute(sql, args).fetchone()
    return Measured(
        model=model,
        n_calls=int(row["n"] or 0),
        input_tokens=float(row["i"] or 0.0),
        output_tokens=float(row["o"] or 0.0),
        thinking_tokens=float(row["t"] or 0.0),
    )


def calibrate(
    conn: sqlite3.Connection,
    model: str,
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
) -> Calibration:
    """Compare the API's own `input_tokens` with our local estimate, on the same prompts.

    Only rows that carry a `run_id` we can still rebuild a prompt for are usable.
    """
    import tiktoken

    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.diagnose.diagnoser import build_messages, load_fewshot, load_prompt

    rows = conn.execute(
        "SELECT run_id, input_tokens FROM llm_calls "
        "WHERE status = 'ok' AND model = ? AND run_id IS NOT NULL AND input_tokens > 0",
        (model,),
    ).fetchall()
    billed = {str(row["run_id"]): int(row["input_tokens"]) for row in rows}
    if not billed:
        return Calibration(model=model)

    encoder = tiktoken.get_encoding("o200k_base")
    prompt = load_prompt()
    fewshot = load_fewshot()

    result = Calibration(model=model)
    for set_name in SURVEY_FOR_PLAN:
        for run in load_runs_for_set(conn, set_name, splits_dir=splits_dir):
            if run.run_id not in billed:
                continue
            messages = build_messages(run, prompt=prompt, fewshot=fewshot)
            text = "\n".join(str(message["content"]) for message in messages)
            result.estimated += len(encoder.encode_ordinary(text))
            result.actual += billed[run.run_id]
            result.run_ids.append(run.run_id)
            result.n_rows += 1

    if result.estimated > 0:
        result.factor = result.actual / result.estimated
    log.info(
        "tokenizer calibration on %d rows: factor %.3f",
        result.n_rows,
        result.factor,
        extra={"event": "tokenizer_calibration", "model": model},
    )
    return result


def build_profiles(
    conn: sqlite3.Connection,
    *,
    survey: dict[str, object] | None = None,
    splits_dir: Path | None = None,
) -> tuple[dict[str, TokenProfile], Calibration, dict[str, float]]:
    """Measured token profiles for the `cheap` and `strong` roles, plus the calibration used."""
    from agentdoctor.diagnose.token_survey import survey_sets

    cheap_model, cheap_provider, cheap_params = model_for_role("cheap")
    strong_model, strong_provider, strong_params = model_for_role("strong")

    buckets = survey if survey is not None else survey_sets(
        sets=SURVEY_FOR_PLAN, splits_dir=splits_dir
    )
    # Two choices here, both deliberate:
    #
    # * the **median**, because the survey's distribution is right-skewed by a handful of very
    #   long traces and the mean would price every call as if it were one of them;
    # * the **post-trim** size where the survey measured one, because after DEC-065 that is the
    #   prompt actually sent — pricing the untrimmed size would overstate Test A in particular.
    estimated_by_set = {
        name: float(_median(bucket.trimmed_tokens) if bucket.trimmed_tokens else bucket.median)
        for name, bucket in buckets.items()
    }

    cheap = measure(conn, cheap_model)
    strong = measure(conn, strong_model)
    calibration = calibrate(conn, strong_model, splits_dir=splits_dir)

    profiles: dict[str, TokenProfile] = {}

    if cheap.measured:
        # Groq's own counts came from the same `o200k`-family tokenizer, so the local estimate
        # needs no correction; the measured mean is used directly for the sets it covers.
        cheap_factor = (
            cheap.input_tokens / estimated_by_set["promptdev"]
            if estimated_by_set.get("promptdev")
            else 1.0
        )
        profiles["cheap"] = TokenProfile(
            model=cheap_model,
            input_tokens=cheap.input_tokens,
            output_tokens=cheap.output_tokens,
            thinking_tokens=cheap.thinking_tokens,
            free_tier=is_free_tier(cheap_provider),
            batch=False,
            measured_on="ledger",
            n_calls_measured=cheap.n_calls,
            input_tokens_by_set={
                name: value * cheap_factor for name, value in estimated_by_set.items()
            },
        )

    if strong.measured:
        profiles["strong"] = TokenProfile(
            model=strong_model,
            input_tokens=strong.input_tokens,
            output_tokens=strong.output_tokens,
            thinking_tokens=0.0,  # Anthropic reports thinking inside output_tokens
            free_tier=is_free_tier(strong_provider),
            batch=True,  # DEC-064
            measured_on="ledger",
            n_calls_measured=strong.n_calls,
            input_tokens_by_set={
                name: value * calibration.factor for name, value in estimated_by_set.items()
            },
        )

    return profiles, calibration, estimated_by_set


def format_projection(
    projection: PlanProjection,
    profiles: dict[str, TokenProfile],
    calibration: Calibration,
    estimated_by_set: dict[str, float],
    *,
    cap: float = 20.0,
    spent: float = 0.0,
) -> str:
    """The printed report. Every number traces back to a measurement or a named assumption."""
    lines: list[str] = []
    lines.append("=== FULL-PLAN COST PROJECTION (DEC-064, batch pricing) ===")
    lines.append("")

    lines.append("Measured per call, from the ledger:")
    for role in ("cheap", "strong"):
        profile = profiles.get(role)
        if profile is None:
            lines.append(f"  {role:<7} NOT MEASURED YET - no `ok` rows in llm_calls")
            continue
        transport = "batch" if profile.batch else "standard"
        lines.append(
            f"  {role:<7} {profile.model:<20} {profile.input_tokens:>7,.0f} in / "
            f"{profile.output_tokens:>5,.0f} out  ({profile.n_calls_measured} calls, {transport})"
        )
    lines.append("")

    if calibration.available:
        lines.append(
            f"Tokenizer calibration: {calibration.n_rows} real rows, "
            f"{calibration.actual:,.0f} billed vs {calibration.estimated:,.0f} estimated "
            f"-> factor {calibration.factor:.3f}"
        )
    else:
        lines.append(
            "Tokenizer calibration: UNAVAILABLE (no strong-model rows yet) - the strong arms "
            "below are projected at factor 1.000 and will move once a batch has run."
        )
    lines.append("")

    lines.append(
        "Median prompt tokens per set (local estimate after the DEC-065 trim, "
        "before calibration):"
    )
    for name in SURVEY_FOR_PLAN:
        if name in estimated_by_set:
            lines.append(f"  {name:<10} {estimated_by_set[name]:>8,.0f}")
    lines.append("")

    lines.append(f"| {'arm':<4} | {'set':<9} | {'calls':>6} | {'list $':>9} | {'paid $':>9} |")
    lines.append(f"|{'-' * 6}|{'-' * 11}|{'-' * 8}|{'-' * 11}|{'-' * 11}|")
    for line in projection.lines:
        lines.append(
            f"| {line.arm:<4} | {line.dataset:<9} | {line.n_calls:>6,} | "
            f"{line.list_usd:>9.4f} | {line.paid_usd:>9.4f} |"
        )
    lines.append("")

    for arm, (calls, listed, paid) in sorted(projection.by_arm().items()):
        lines.append(f"  {arm}: {calls:,} calls, list ${listed:.4f}, paid ${paid:.4f}")
    lines.append("")

    total = projection.paid_usd
    lines.append(f"TOTAL projected paid: ${total:.4f} of the ${cap:.2f} cap (DEC-004)")
    lines.append(f"Already spent:        ${spent:.4f}")
    lines.append(f"Projected end state:  ${total + spent:.4f}")
    if total + spent > cap:
        lines.append("")
        lines.append(f"*** OVER THE CAP by ${total + spent - cap:.4f} - STOP AND ASK (DEC-058) ***")
    else:
        lines.append(f"Head-room left:       ${cap - total - spent:.4f}")

    lines.append("")
    lines.append("Assumptions still in force:")
    for assumption in projection.assumptions:
        lines.append(f"  - {assumption}")
    return "\n".join(lines)


def project(
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    cap: float = 20.0,
) -> tuple[PlanProjection, str]:
    """Measure, project and format in one call. Returns `(projection, report text)`."""
    from agentdoctor.data import db
    from agentdoctor.llm.budget import read_spend

    with db.open_db(db_path) as conn:
        profiles, calibration, estimated = build_profiles(conn, splits_dir=splits_dir)
        spent = read_spend(conn).paid_usd

    projection = project_plan(profiles, sets=PLAN_SETS)
    report = format_projection(
        projection, profiles, calibration, estimated, cap=cap, spent=spent
    )
    return projection, report
