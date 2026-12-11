"""Run a diagnosis arm over an evaluation set, with a mandatory dry-run first (06 §7.1).

Milestone 1 uses only the two full-log arms:

* **A1** cheap model, full log
* **A2** strong model, full log

A3/A4 need the filtered view, which is M3 work.

`--dry-run` prints the projected cost and calls nothing. docs/09 rule 5 requires it before every
paid batch, and anything projecting over $0.10 paid stops for Rehman.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from agentdoctor.baselines.run_baselines import load_runs_for_set
from agentdoctor.data import db
from agentdoctor.diagnose.diagnoser import diagnose_run, load_fewshot, load_prompt
from agentdoctor.llm.budget import BudgetGuard
from agentdoctor.llm.client import LlmClient
from agentdoctor.llm.pricing import is_free_tier, model_for_role
from agentdoctor.logging_setup import get_logger
from agentdoctor.schema import Run

log = get_logger("diagnose.arms")

# Arm -> (model role, view). 04 §3.1.
ARMS = {
    "A1": ("cheap", "full"),
    "A2": ("strong", "full"),
    "A3": ("cheap", "filtered"),
    "A4": ("strong", "filtered"),
}

M1_ARMS = ("A1", "A2")

# docs/09 rule 5: stop and ask above this.
ASK_FIRST_USD = 0.10


class NeedsApproval(RuntimeError):
    """A batch projects more paid spend than docs/09 rule 5 allows without asking."""


@dataclass
class DryRun:
    """What `--dry-run` reports."""

    arm: str
    dataset: str
    model: str
    seeds: tuple[int, ...]
    n_runs: int
    n_calls: int
    n_cached: int
    free_tier: bool
    median_input_tokens: float
    mean_input_tokens: float
    p90_input_tokens: float
    max_output_tokens: int
    list_usd: float = 0.0
    paid_usd: float = 0.0
    prompt_hash: str = ""

    @property
    def needs_approval(self) -> bool:
        return self.paid_usd > ASK_FIRST_USD

    def describe(self) -> str:
        lines = [
            f"=== DRY RUN: arm {self.arm} on {self.dataset} ===",
            f"model            : {self.model}" + ("  (free tier)" if self.free_tier else ""),
            f"prompt           : v0 {self.prompt_hash}",
            f"runs             : {self.n_runs}",
            f"seeds            : {','.join(str(s) for s in self.seeds)}",
            f"calls to make    : {self.n_calls}  (already cached: {self.n_cached})",
            f"input tokens/call: median {self.median_input_tokens:.0f}, "
            f"mean {self.mean_input_tokens:.0f}, p90 {self.p90_input_tokens:.0f}",
            f"max output/call  : {self.max_output_tokens}",
            f"projected list $ : {self.list_usd:.4f}",
            f"projected paid $ : {self.paid_usd:.4f}",
        ]
        if self.needs_approval:
            lines.append("")
            lines.append(
                f"*** This batch projects more than ${ASK_FIRST_USD:.2f} paid. "
                "docs/09 rule 5 says stop and ask Rehman. ***"
            )
        return "\n".join(lines)


@dataclass
class ArmResult:
    """Outcome of a real arm run."""

    arm: str
    dataset: str
    model: str
    seeds: tuple[int, ...] = ()
    n_runs: int = 0
    n_calls: int = 0
    n_cached: int = 0
    n_abstain: int = 0
    n_invalid_json: int = 0
    list_usd: float = 0.0
    paid_usd: float = 0.0
    input_tokens: list[int] = field(default_factory=list)
    output_tokens: list[int] = field(default_factory=list)
    thinking_tokens: list[int] = field(default_factory=list)
    latencies_ms: list[int] = field(default_factory=list)
    prompt_hash: str = ""
    predictions: list[tuple[str, int, int | None, str | None, str, float, bool]] = field(
        default_factory=list
    )


def _token_estimates(runs: list[Run], messages_for) -> list[int]:
    return [LlmClient.estimate_input_tokens(messages_for(run)) for run in runs]


def dry_run_arm(
    conn: sqlite3.Connection,
    *,
    arm: str,
    dataset: str,
    seeds: tuple[int, ...] = (0,),
    splits_dir: Path | None = None,
    limit: int | None = None,
) -> DryRun:
    """Project an arm's cost without calling anything."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known: {sorted(ARMS)}")
    role, view = ARMS[arm]
    if view != "full":
        raise ValueError(f"arm {arm} needs the filtered view, which is Milestone 3 work")

    model, provider, params = model_for_role(role)
    runs = load_runs_for_set(conn, dataset, splits_dir=splits_dir)
    if limit is not None:
        runs = runs[:limit]

    prompt = load_prompt()
    fewshot = load_fewshot()
    from agentdoctor.diagnose.diagnoser import build_messages

    def messages_for(run: Run) -> list[dict[str, str]]:
        return build_messages(run, prompt=prompt, fewshot=fewshot, view=view)

    tokens = _token_estimates(runs, messages_for)
    max_output = int(params.get("max_output_tokens", 800))
    free_tier = is_free_tier(provider)

    # Count the calls the cache would already serve, so the projection is not inflated.
    from agentdoctor.llm import cache as cache_mod
    from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA

    n_cached = 0
    for run in runs:
        for seed in seeds:
            key = cache_mod.cache_key(
                model=model,
                messages=messages_for(run),
                schema=DIAGNOSER_JSON_SCHEMA,
                params=params,
                seed=seed,
            )
            if cache_mod.lookup(conn, key) is not None:
                n_cached += 1

    n_calls = len(runs) * len(seeds) - n_cached
    mean_input = sum(tokens) / len(tokens) if tokens else 0.0
    ordered = sorted(tokens)

    guard = BudgetGuard(conn)
    projection = guard.project_batch(
        model,
        n_calls=max(0, n_calls),
        input_tokens_per_call=mean_input,
        max_output_tokens=max_output,
        free_tier=free_tier,
    )

    return DryRun(
        arm=arm,
        dataset=dataset,
        model=model,
        seeds=seeds,
        n_runs=len(runs),
        n_calls=max(0, n_calls),
        n_cached=n_cached,
        free_tier=free_tier,
        median_input_tokens=ordered[len(ordered) // 2] if ordered else 0.0,
        mean_input_tokens=mean_input,
        p90_input_tokens=ordered[int(len(ordered) * 0.9)] if ordered else 0.0,
        max_output_tokens=max_output,
        list_usd=projection.list_usd,
        paid_usd=projection.billed_usd,
        prompt_hash=prompt.short_hash,
    )


def run_arm(
    conn: sqlite3.Connection,
    *,
    arm: str,
    dataset: str,
    seeds: tuple[int, ...] = (0,),
    splits_dir: Path | None = None,
    limit: int | None = None,
    purpose: str = "pilot",
    client: LlmClient | None = None,
    approve_over_limit: bool = False,
) -> ArmResult:
    """Run an arm for real. Refuses to start if the dry run needs Rehman's approval."""
    projection = dry_run_arm(
        conn, arm=arm, dataset=dataset, seeds=seeds, splits_dir=splits_dir, limit=limit
    )
    print(projection.describe())
    if projection.needs_approval and not approve_over_limit:
        raise NeedsApproval(
            f"arm {arm} on {dataset} projects ${projection.paid_usd:.4f} paid, over the "
            f"${ASK_FIRST_USD:.2f} limit in docs/09 rule 5. Ask Rehman, then pass "
            "approve_over_limit=True."
        )

    role, view = ARMS[arm]
    model, _, _ = model_for_role(role)
    runs = load_runs_for_set(conn, dataset, splits_dir=splits_dir)
    if limit is not None:
        runs = runs[:limit]

    client = LlmClient(conn=conn) if client is None else client
    prompt = load_prompt()
    fewshot = load_fewshot()

    result = ArmResult(
        arm=arm,
        dataset=dataset,
        model=model,
        seeds=seeds,
        n_runs=len(runs),
        prompt_hash=prompt.short_hash,
    )

    for seed in seeds:
        for run in runs:
            outcome = diagnose_run(
                client,
                run,
                role=role,
                seed=seed,
                purpose=purpose,
                prompt=prompt,
                fewshot=fewshot,
                view=view,
            )
            record = outcome.record
            result.n_calls += 1
            if record.cached:
                result.n_cached += 1
            else:
                result.input_tokens.append(record.input_tokens)
                result.output_tokens.append(record.output_tokens)
                result.thinking_tokens.append(record.thinking_tokens)
                result.latencies_ms.append(record.latency_ms)
                result.list_usd += record.list_price_usd
                result.paid_usd += record.billed_usd
            if record.status == "invalid_json":
                result.n_invalid_json += 1
            if outcome.abstained:
                result.n_abstain += 1

            diagnosis = outcome.diagnosis
            result.predictions.append(
                (
                    run.run_id,
                    seed,
                    diagnosis.step,
                    diagnosis.agent,
                    diagnosis.failure_type,
                    diagnosis.confidence,
                    diagnosis.abstain,
                )
            )

    _store_arm_predictions(conn, result)
    log.info(
        "arm %s on %s: %d calls, %d abstain, list $%.4f, paid $%.4f",
        arm,
        dataset,
        result.n_calls,
        result.n_abstain,
        result.list_usd,
        result.paid_usd,
        extra={"event": "arm_done"},
    )
    return result


def _store_arm_predictions(conn: sqlite3.Connection, result: ArmResult) -> None:
    config_hash = f"{result.dataset}:{result.prompt_hash}"
    conn.execute(
        "DELETE FROM predictions WHERE system = ? AND config_hash = ?",
        (result.arm, config_hash),
    )
    conn.executemany(
        "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
        "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                uuid.uuid4().hex,
                run_id,
                result.arm,
                seed,
                agent,
                step,
                family,
                confidence,
                int(abstain),
                json.dumps([]),
                0.0,
                0,
                config_hash,
            )
            for run_id, seed, step, agent, family, confidence, abstain in result.predictions
        ],
    )
    conn.commit()


def main_arm(
    *,
    arm: str,
    dataset: str,
    seeds: str = "0",
    dry_run: bool = True,
    limit: int | None = None,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    purpose: str = "pilot",
    approve: bool = False,
) -> DryRun | ArmResult:
    """`agentdoctor arms run`."""
    seed_tuple = tuple(int(s) for s in seeds.split(",") if s.strip())
    with db.open_db(db_path) as conn:
        if dry_run:
            projection = dry_run_arm(
                conn, arm=arm, dataset=dataset, seeds=seed_tuple, splits_dir=splits_dir,
                limit=limit,
            )
            print(projection.describe())
            return projection
        return run_arm(
            conn,
            arm=arm,
            dataset=dataset,
            seeds=seed_tuple,
            splits_dir=splits_dir,
            limit=limit,
            purpose=purpose,
            approve_over_limit=approve,
        )
