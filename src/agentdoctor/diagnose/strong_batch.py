"""Run the strong arm (A2) through the Anthropic Message Batches API (DEC-064).

This is the arm-level wrapper around `agentdoctor.llm.batch`: it turns runs into batch items with
exactly the prompt `diagnose_run` would have sent, submits one batch, falls back to the standard
API for whatever the batch did not answer, and validates each reply against `Diagnosis`.

`smoke` is the 3-item live check Rehman asked for before any real spend.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentdoctor.llm.batch import AnthropicBatchRunner, BatchItem, BatchRun, run_with_fallback
from agentdoctor.llm.pricing import is_free_tier, model_for_role
from agentdoctor.logging_setup import get_logger
from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA, Diagnosis, Run

log = get_logger("diagnose.strong_batch")


@dataclass
class StrongResult:
    """One run's diagnosis from the strong arm, with how it was served."""

    run_id: str
    diagnosis: Diagnosis
    status: str
    transport: str
    input_tokens: int = 0
    output_tokens: int = 0
    list_usd: float = 0.0
    paid_usd: float = 0.0
    error: str | None = None

    @property
    def abstained(self) -> bool:
        return self.diagnosis.abstain


@dataclass
class StrongBatchOutcome:
    """The whole batch: results plus the numbers the report needs."""

    model: str
    batch_id: str | None = None
    results: list[StrongResult] = field(default_factory=list)
    turnaround_seconds: float = 0.0
    served_from_cache: int = 0
    submitted: int = 0
    prompt_hash: str = ""

    @property
    def n_abstain(self) -> int:
        return sum(1 for result in self.results if result.abstained)

    @property
    def n_fallback(self) -> int:
        return sum(1 for result in self.results if result.transport == "standard")

    @property
    def list_usd(self) -> float:
        return sum(result.list_usd for result in self.results)

    @property
    def paid_usd(self) -> float:
        return sum(result.paid_usd for result in self.results)

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for result in self.results:
            out[result.status] = out.get(result.status, 0) + 1
        return out


def build_items(
    runs: list[Run],
    *,
    prompt: Any = None,
    fewshot: list[dict[str, str]] | None = None,
    view: str = "full",
) -> list[BatchItem]:
    """One batch item per run, carrying the prompt `diagnose_run` would have sent."""
    from agentdoctor.diagnose.diagnoser import build_messages, load_fewshot, load_prompt

    prompt = load_prompt() if prompt is None else prompt
    fewshot = load_fewshot() if fewshot is None else fewshot
    return [
        BatchItem(
            custom_id=run.run_id,
            messages=build_messages(run, prompt=prompt, fewshot=fewshot, view=view),
            run_id=run.run_id,
        )
        for run in runs
    ]


def run_strong_batch(
    conn: sqlite3.Connection,
    runs: list[Run],
    *,
    purpose: str = "arm",
    view: str = "full",
    role: str = "strong",
    with_fallback: bool = True,
    runner: AnthropicBatchRunner | None = None,
    fallback_client: Any = None,
) -> StrongBatchOutcome:
    """Diagnose every run in one batch. Model and params come from config (docs/09 rule 11)."""
    from agentdoctor.diagnose.diagnoser import load_fewshot, load_prompt

    model, provider, params = model_for_role(role)
    prompt = load_prompt()
    fewshot = load_fewshot()
    items = build_items(runs, prompt=prompt, fewshot=fewshot, view=view)

    runner = runner or AnthropicBatchRunner(conn)
    arguments: dict[str, Any] = {
        "model": model,
        "items": items,
        "schema": DIAGNOSER_JSON_SCHEMA,
        "params": params,
        "purpose": purpose,
        "free_tier": is_free_tier(provider),
    }

    if with_fallback:
        run: BatchRun = run_with_fallback(
            runner, fallback_client=fallback_client, **arguments
        )
    else:
        run = runner.run(**arguments)

    outcome = StrongBatchOutcome(
        model=model,
        batch_id=run.batch_id,
        turnaround_seconds=run.turnaround_seconds,
        served_from_cache=run.served_from_cache,
        submitted=run.submitted,
        prompt_hash=prompt.short_hash,
    )

    # Matched by run id, never by position: batch results come back in any order.
    by_id = run.by_id()
    for item_run in runs:
        item_outcome = by_id[item_run.run_id]
        diagnosis = Diagnosis(abstain=True)
        status = item_outcome.status
        if item_outcome.parsed is not None:
            try:
                candidate = Diagnosis.model_validate(item_outcome.parsed)
            except Exception as exc:
                # Valid JSON that breaks the schema is still an invalid answer (DEC-034).
                log.warning(
                    "schema validation failed: %s",
                    exc,
                    extra={"event": "schema_invalid", "run_id": item_run.run_id},
                )
                status = "invalid_schema"
            else:
                if candidate.is_valid_for(len(item_run.steps)):
                    diagnosis = candidate
                else:
                    # A step outside 1..n counts as invalid (04 §4.1 point 3).
                    status = "step_out_of_range"

        record = item_outcome.record
        outcome.results.append(
            StrongResult(
                run_id=item_run.run_id,
                diagnosis=diagnosis,
                status=status,
                transport=item_outcome.transport,
                input_tokens=record.input_tokens if record else 0,
                output_tokens=record.output_tokens if record else 0,
                list_usd=record.list_price_usd if record and not item_outcome.cached else 0.0,
                paid_usd=record.billed_usd if record and not item_outcome.cached else 0.0,
                error=item_outcome.error,
            )
        )

    return outcome


# --------------------------------------------------------------------------- smoke test


def smoke(
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    n: int = 3,
    dataset: str = "promptdev",
) -> StrongBatchOutcome:
    """One live batch of `n` real prompt-dev traces (DEC-064's acceptance check).

    Purpose `smoke` so the spend lands in its own ledger bucket, exactly as the M1 live tests did.
    """
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db

    with db.open_db(db_path) as conn:
        runs = load_runs_for_set(conn, dataset, splits_dir=splits_dir)[:n]
        if not runs:
            raise RuntimeError(f"no runs in {dataset!r}; run `agentdoctor data build` first")
        return run_strong_batch(conn, runs, purpose="smoke")


def format_smoke(outcome: StrongBatchOutcome) -> str:
    lines = [
        "=== STRONG-ARM BATCH SMOKE TEST (DEC-064) ===",
        f"model:      {outcome.model}",
        f"batch id:   {outcome.batch_id}",
        f"turnaround: {outcome.turnaround_seconds:.1f}s for {outcome.submitted} submitted "
        f"({outcome.served_from_cache} from cache)",
        f"statuses:   {outcome.counts}",
        f"fallbacks:  {outcome.n_fallback}",
        f"cost:       list ${outcome.list_usd:.6f}, paid ${outcome.paid_usd:.6f}",
        "",
    ]
    for result in outcome.results:
        diagnosis = result.diagnosis
        lines.append(
            f"  {result.run_id}: {result.status:<16} step={diagnosis.step} "
            f"agent={diagnosis.agent!r} type={diagnosis.failure_type} "
            f"conf={diagnosis.confidence:.2f} abstain={diagnosis.abstain} "
            f"[{result.input_tokens} in / {result.output_tokens} out, {result.transport}]"
        )
        if result.error:
            lines.append(f"      error: {result.error}")
    return "\n".join(lines)
