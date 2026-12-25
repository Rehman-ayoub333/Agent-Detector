"""Run a diagnosis arm over an evaluation set, with a mandatory dry-run first (06 §7.1).

Four arms (04 §3.1):

* **A1** cheap model, full log      * **A3** cheap model, filtered view
* **A2** strong model, full log     * **A4** strong model, filtered view

The filtered view is DEC-011's shape — task + agents + step 1 + top-k ±1 + last step, with `k`
relative to the trace length (DEC-067) — so A3/A4 are defined by the scorer's ranking and refuse to
run over unscored runs (`require_scored`) rather than degenerating into "first and last step".

`--dry-run` prints the projected cost and calls nothing. docs/09 rule 5 requires it before every
paid batch, and anything projecting over $0.10 paid stops for Rehman.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agentdoctor.baselines.run_baselines import load_runs_for_set
from agentdoctor.data import db
from agentdoctor.diagnose.diagnoser import diagnose_run, load_fewshot, load_prompt
from agentdoctor.llm.budget import BudgetGuard
from agentdoctor.llm.client import LlmClient
from agentdoctor.llm.pricing import is_free_tier, model_for_role
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import RESULTS_DIR
from agentdoctor.schema import Run

log = get_logger("diagnose.arms")

# Arm -> (model role, view). 04 §3.1.
ARMS = {
    "A1": ("cheap", "full"),
    "A2": ("strong", "full"),
    "A3": ("cheap", "filtered"),
    "A4": ("strong", "filtered"),
    # DEC-093: the second cheap model, filtered view, for one follow-up run. NOT a frozen arm and
    # not part of any pre-specified result - A1-A4 are the four the paper reports.
    "A5": ("cheap_120b", "filtered"),
    # DEC-099, the third dataset. Both use the SAME frozen prompt and the SAME filtered view as
    # A3/A4, because Test 3's whole question is whether a different MODEL changes the routing -
    # changing the view as well would answer neither question.
    #
    # A6 is Test 3 candidate (a)'s second opinion: a disagreement between A3 and A6 is the
    # escalation signal, so A6 is called on EVERY run and its cost is charged on every run.
    "A6": ("cheap_haiku", "filtered"),
    # A7 is the side comparison. Calibration set only, never in a router, never in the main
    # result; `analysis --dry` and the policy freeze do not read it, exactly as for A5.
    "A7": ("side_opus", "filtered"),
}

#: The four arms the pre-specified analysis reports. A5 is deliberately excluded: `analysis --dry`,
#: the policy freeze and every M4 table read these, and a follow-up arm must not change what a
#: frozen result is computed from.
FROZEN_ARMS: tuple[str, ...] = ("A1", "A2", "A3", "A4")

M1_ARMS = ("A1", "A2")

# docs/09 rule 5: stop and ask above this.
ASK_FIRST_USD = 0.10


class NeedsApproval(RuntimeError):
    """A batch projects more paid spend than docs/09 rule 5 allows without asking."""


class NotScored(RuntimeError):
    """A filtered arm was asked to run over runs the scorer has not scored."""


def require_scored(
    conn: sqlite3.Connection, runs: list[Run], *, arm: str, scorer_version: str = "v1"
) -> None:
    """Refuse a filtered arm whose runs have no `step_scores` rows.

    The filtered view is *defined* by the scorer's ranking (DEC-011). With no ranking the view
    silently degenerates to "first step + last step", which would still produce answers, still cost
    money, and quietly stop being the arm the paper names. The 16 Dec `step_scores` incident — the
    table held only `testA` and nothing else — is exactly how that happens unnoticed, so this is
    checked before the dry run prices anything rather than trusted.
    """
    if not runs:
        return
    missing = [
        run.run_id
        for run in runs
        if not conn.execute(
            "SELECT 1 FROM step_scores WHERE run_id = ? AND scorer_version = ? LIMIT 1",
            (run.run_id, scorer_version),
        ).fetchone()
    ]
    if missing:
        raise NotScored(
            f"arm {arm} uses the filtered view, but {len(missing)} of {len(runs)} runs have no "
            f"{scorer_version} step scores (e.g. {missing[:3]}). Run `agentdoctor scorer score` "
            "first — without a ranking the filtered view is not the arm it claims to be."
        )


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
    # DEC-065 / DEC-064: how many prompts were trimmed, and how the batch behaved.
    n_trimmed_prompts: int = 0
    turnaround_seconds: float = 0.0
    batch_ids: list[str] = field(default_factory=list)
    n_fallback: int = 0
    predictions: list[tuple[str, int, int | None, str | None, str, float, bool]] = field(
        default_factory=list
    )


def _token_estimates(runs: list[Run], messages_for) -> list[int]:
    return [LlmClient.estimate_input_tokens(messages_for(run)) for run in runs]


def _role_config(role: str) -> dict:
    """The raw `configs/models.yaml` entry for a role, for flags like DEC-064's `batch`."""
    from agentdoctor.llm.pricing import load_models

    return dict((load_models().get("roles") or {}).get(role) or {})


def uses_batch(role: str) -> bool:
    """Whether this role's calls go through the Message Batches API (DEC-064)."""
    return bool(_role_config(role).get("batch", False))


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

    model, provider, params = model_for_role(role)
    runs = load_runs_for_set(conn, dataset, splits_dir=splits_dir)
    if limit is not None:
        runs = runs[:limit]
    if view == "filtered":
        require_scored(conn, runs, arm=arm)

    prompt = load_prompt()
    fewshot = load_fewshot()
    from agentdoctor.diagnose.diagnoser import capped_messages

    def messages_for(run: Run) -> list[dict[str, str]]:
        # The capped prompt (DEC-065) is what gets sent, so it is what gets priced and what the
        # cache key is computed from.
        messages, _ = capped_messages(conn, run, prompt=prompt, fewshot=fewshot, view=view)
        return messages

    tokens = _token_estimates(runs, messages_for)
    max_output = int(params.get("max_output_tokens", 800))
    free_tier = is_free_tier(provider)
    # DEC-064: a role with `batch: true` is priced at the Batch API's list price.
    batched = uses_batch(role)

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
        batch=batched,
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
    run_log: Path | None = None,
    resume_batch_id: str | None = None,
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

    # DEC-069: nothing paid runs on a drifted prompt. A frozen result has to be traceable to the
    # exact text that produced it, and discovering a mismatch after the spend is too late.
    from agentdoctor.freeze import is_frozen, require_frozen

    if is_frozen():
        require_frozen()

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

    if uses_batch(role):
        # DEC-064: the strong arm goes through the Message Batches API. One batch per seed, with
        # the standard API picking up whatever the batch failed, expired or garbled.
        _run_batched_arm(
            conn,
            result,
            runs,
            role=role,
            seeds=seeds,
            view=view,
            purpose=purpose,
            resume_batch_id=resume_batch_id,
        )
        _store_arm_predictions(conn, result)
        append_run_log(result, path=run_log)
        log.info(
            "arm %s on %s (batch): %d calls, %d abstain, list $%.4f, paid $%.4f",
            arm,
            dataset,
            result.n_calls,
            result.n_abstain,
            result.list_usd,
            result.paid_usd,
            extra={"event": "arm_done"},
        )
        return result

    _print_eta(role, projection)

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
                arm=arm,  # DEC-078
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
            if record.trimmed:  # DEC-065
                result.n_trimmed_prompts += 1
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
    append_run_log(result, path=run_log)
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


RUN_LOG_PATH = RESULTS_DIR / "arm_runs.md"

RUN_LOG_HEADER = """# Arm runs

Appended by `agentdoctor arms run`, one row per finished run. The database holds the predictions
and the cost ledger but is not committed (it contains raw trace text), so without this file the
repository would carry no record of which runs actually happened.

**No accuracy metric appears here.** DEC-060 withholds every test-set metric until after the
router freeze, and a file in git is exactly the place such a number would leak from. The columns
are deliberately limited to what a run *cost* and how it behaved.

`abstain` is not the same column as `invalid`: an unrepairable schema failure is counted as
invalid, but a run can also abstain with perfectly valid JSON, and DEC-034's 5% ceiling is about
abstentions. They coincided until 19 Dec 2026, when A3 recorded **two abstentions and zero
invalids** — and the row said `0`, because only `n_invalid_json` was ever written. Since the
database is not committed, that made the committed record silently understate the quantity the
escalation-policy freeze gates on. Rows written before the column existed carry `—`.

| finished (UTC) | arm | set | prompt | runs | calls | cached | trimmed | invalid | abstain \
| list $ | paid $ | batch / turnaround |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
"""


def append_run_log(result: ArmResult, *, path: Path | None = None) -> Path:
    """Record one finished run in `results/arm_runs.md`, creating the file if needed."""
    path = RUN_LOG_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_text(RUN_LOG_HEADER, encoding="utf-8", newline="\n")

    batch = ""
    if result.batch_ids:
        ids = ", ".join(f"`{b}`" for b in result.batch_ids if b)
        batch = f"{ids} / {result.turnaround_seconds:.0f} s"
        if result.n_fallback:
            batch += f" / {result.n_fallback} fallback"
    row = (
        f"| {datetime.now(UTC).strftime('%Y-%m-%d %H:%M')} | {result.arm} | {result.dataset} | "
        f"`{result.prompt_hash}` | {result.n_runs} | {result.n_calls} | {result.n_cached} | "
        f"{result.n_trimmed_prompts} | {result.n_invalid_json} | {result.n_abstain} | "
        f"{result.list_usd:.4f} | {result.paid_usd:.4f} | {batch or '—'} |\n"
    )
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(row)
    return path


def _print_eta(role: str, projection: DryRun) -> None:
    """Print how long a sequential run will take under the TPM budget (DEC-066).

    Worth printing because the number is surprising: at 8,000 tokens a minute, a prompt of ~3,400
    tokens plus a 2,000-token output reservation occupies most of the window, so the pacer allows
    roughly one call a minute whatever the model's own latency is. A 184-trace set is hours, not
    minutes, and that is the schedule rather than a fault.
    """
    from agentdoctor.llm.pricing import pacing_seconds

    tpm = pacing_seconds().get(f"{projection.model.split('/')[0]}_tpm") or pacing_seconds().get(
        "groq_tpm", 0.0
    )
    if not tpm or projection.n_calls <= 0:
        return
    requested = projection.mean_input_tokens + projection.max_output_tokens
    calls_per_minute = max(0.1, tpm / max(requested, 1.0))
    minutes = projection.n_calls / calls_per_minute
    print(
        f"ETA: {projection.n_calls} calls at ~{calls_per_minute:.2f}/min under the "
        f"{tpm:,.0f} TPM budget = about {minutes / 60:.1f} h "
        f"({requested:,.0f} tokens requested per call). Cached items are skipped, so a resumed "
        "run is faster."
    )


def _run_batched_arm(
    conn: sqlite3.Connection,
    result: ArmResult,
    runs: list[Run],
    *,
    role: str,
    seeds: tuple[int, ...],
    view: str,
    purpose: str,
    resume_batch_id: str | None = None,
) -> None:
    """Fill `result` from one batch per seed (DEC-064).

    The per-call bookkeeping is deliberately identical to the sequential path, so an A1 row and an
    A2 row in `reports/prompt_dev.md` mean the same thing. Two batch-only numbers are added:
    `turnaround_seconds` and `n_trimmed_prompts`.
    """
    from agentdoctor.diagnose.strong_batch import run_strong_batch

    for seed in seeds:
        outcome = run_strong_batch(
            conn,
            runs,
            purpose=purpose,
            view=view,
            role=role,
            seed=seed,
            arm=result.arm,
            resume_batch_id=resume_batch_id,
        )
        result.prompt_hash = outcome.prompt_hash
        result.turnaround_seconds += outcome.turnaround_seconds
        result.batch_ids.append(outcome.batch_id or "")
        result.n_fallback += outcome.n_fallback

        # `experiments` is where a run's own metadata belongs (06 §4). Without this the batch
        # id and turnaround would live only in a log line, and `reports/prompt_dev.md` could no
        # longer be rebuilt from the database alone.
        conn.execute(
            "INSERT OR REPLACE INTO experiments (exp_id, config_yaml, started_at, finished_at, "
            "paid_usd, notes) VALUES (?,?,?,?,?,?)",
            (
                f"{result.arm}:{result.dataset}:seed{seed}",
                f"role={role} view={view} prompt={outcome.prompt_hash}",
                datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                outcome.paid_usd,
                json.dumps(
                    {
                        "batch_ids": [outcome.batch_id] if outcome.batch_id else [],
                        "turnaround_seconds": outcome.turnaround_seconds,
                        "n_fallback": outcome.n_fallback,
                        "n_trimmed_prompts": outcome.n_trimmed_prompts,
                        "served_from_cache": outcome.served_from_cache,
                    }
                ),
            ),
        )
        conn.commit()

        for item in outcome.results:
            result.n_calls += 1
            if item.input_tokens == 0 and item.status == "ok" and item.list_usd == 0.0:
                result.n_cached += 1
            else:
                result.input_tokens.append(item.input_tokens)
                result.output_tokens.append(item.output_tokens)
                result.thinking_tokens.append(0)
                result.list_usd += item.list_usd
                result.paid_usd += item.paid_usd
            if item.trimmed:
                result.n_trimmed_prompts += 1
            if item.status in {"invalid_json", "invalid_schema", "step_out_of_range"}:
                result.n_invalid_json += 1
            if item.abstained:
                result.n_abstain += 1

            diagnosis = item.diagnosis
            result.predictions.append(
                (
                    item.run_id,
                    seed,
                    diagnosis.step,
                    diagnosis.agent,
                    diagnosis.failure_type,
                    diagnosis.confidence,
                    diagnosis.abstain,
                )
            )


def _store_arm_predictions(conn: sqlite3.Connection, result: ArmResult) -> None:
    config_hash = f"{result.dataset}:{result.prompt_hash}"
    # Delete only the **(run, seed) pairs this invocation is about to write**.
    #
    # Two earlier scopes were both too wide. A blanket delete threw away the other seeds each
    # time one finished (DEC-033 wants 3, and at ~1.4 calls/minute under the 8,000 TPM budget
    # they have to run in separate sessions). Narrowing it to the seed was still too wide once
    # DEC-070's daily runner existed: that runner calls this once a day on a *slice* of a set,
    # so a seed-wide delete wiped the previous days' rows and reinserted only today's slice —
    # Test B went 34 stored -> 23 on 15 Dec 2026 for exactly that reason. DEC-070 promises the
    # runner is resume-safe and skips "a set whose predictions are all stored for that seed",
    # which assumes these rows accumulate across days, so the wide delete broke a documented
    # guarantee rather than merely being untidy.
    #
    # Nothing paid for was ever lost: every answer stays in the `llm_calls` cache, so a replay
    # rebuilds the rows for $0. What was lost was the derived table the reports read.
    pairs = sorted({(run_id, seed) for run_id, seed, *_ in result.predictions})
    if pairs:
        conn.executemany(
            "DELETE FROM predictions WHERE system = ? AND config_hash = ? "
            "AND run_id = ? AND COALESCE(seed, 0) = ?",
            [(result.arm, config_hash, run_id, seed) for run_id, seed in pairs],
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
    resume_batch_id: str | None = None,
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
            resume_batch_id=resume_batch_id,
            arm=arm,
            dataset=dataset,
            seeds=seed_tuple,
            splits_dir=splits_dir,
            limit=limit,
            purpose=purpose,
            approve_over_limit=approve,
        )
