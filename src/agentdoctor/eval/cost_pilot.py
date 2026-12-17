"""The token/cost pilot and `reports/cost_pilot.md` (Milestone 1 task 8).

1. **A1** (cheap, full log) on the 30 prompt-dev traces, seed 0.
2. **A2** (strong, full log, thinking `low`) on 10 of them.
3. The free-tier check for the strong model and its fallback.
4. The projection for the **whole** plan at the new Groq price (DEC-047), and a recommendation
   on DEC-012 — a recommendation only; changing DEC-012 is Rehman's call.

Only the prompt-dev sample is ever called: docs/09 forbids any LLM call on Who&When or on
Test B / the calibration set (router-fit) during M1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agentdoctor.data import db
from agentdoctor.diagnose.arms import ArmResult, DryRun, dry_run_arm, run_arm
from agentdoctor.diagnose.diagnoser import load_prompt
from agentdoctor.eval.plan_cost import (
    PlanProjection,
    TokenProfile,
    project_plan,
    r14_options,
)
from agentdoctor.llm.budget import budget_usd, read_spend
from agentdoctor.llm.pricing import is_free_tier, model_for_role, price_for
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR

log = get_logger("eval.cost_pilot")

REPORT_PATH = REPORTS_DIR / "cost_pilot.md"

PILOT_SET = "promptdev"
N_STRONG = 10
M1_CAP_USD = 0.50  # docs/09 rule 5


@dataclass
class PilotOutcome:
    """Everything the report needs."""

    dry_runs: dict[str, DryRun] = field(default_factory=dict)
    arms: dict[str, ArmResult] = field(default_factory=dict)
    projection: PlanProjection | None = None
    free_tier_notes: list[str] = field(default_factory=list)
    paid_usd: float = 0.0
    list_usd: float = 0.0
    executed: bool = False
    statuses: dict[str, dict[str, int]] = field(default_factory=dict)
    accuracy: dict[str, tuple[int, int, int]] = field(default_factory=dict)


def arm_result_from_db(
    conn, *, arm: str, dataset: str, role: str, splits_dir: Path | None = None
) -> ArmResult | None:
    """Rebuild an arm's measured result from the ledger, without calling anything.

    Every number the pilot reports is already in `llm_calls` and `predictions`, so the report can
    be regenerated for free. That matters in practice: the first pilot run was killed by a shell
    timeout *after* both arms had finished and stored their answers, and re-running it to get the
    report would have paid for the failed calls a second time.

    `llm_calls` records the model but not the arm, so the model is what distinguishes A1 from A2 —
    true while each role maps to one model (configs/models.yaml).
    """
    model, _, _ = model_for_role(role)

    calls = conn.execute(
        "SELECT status, input_tokens, output_tokens, thinking_tokens, latency_ms, "
        "list_price_usd, billed_usd FROM llm_calls WHERE purpose = 'pilot' AND model = ?",
        (model,),
    ).fetchall()
    predictions = conn.execute(
        "SELECT abstain FROM predictions WHERE system = ? AND config_hash LIKE ?",
        (arm, f"{dataset}:%"),
    ).fetchall()
    if not calls or not predictions:
        return None

    result = ArmResult(
        arm=arm,
        dataset=dataset,
        model=model,
        seeds=(0,),
        n_runs=len(predictions),
        prompt_hash=load_prompt().short_hash,
    )
    for call in calls:
        result.n_calls += 1
        result.list_usd += float(call["list_price_usd"] or 0.0)
        result.paid_usd += float(call["billed_usd"] or 0.0)
        if call["status"] == "ok":
            result.input_tokens.append(call["input_tokens"] or 0)
            result.output_tokens.append(call["output_tokens"] or 0)
            result.thinking_tokens.append(call["thinking_tokens"] or 0)
            result.latencies_ms.append(call["latency_ms"] or 0)
        elif call["status"] == "invalid_json":
            result.n_invalid_json += 1
    result.n_abstain = sum(int(row["abstain"]) for row in predictions)
    return result


def call_status_counts(conn, model: str) -> dict[str, int]:
    """Pilot call outcomes per status, so the report can show the failures honestly."""
    rows = conn.execute(
        "SELECT status, COUNT(*) AS n FROM llm_calls WHERE purpose = 'pilot' AND model = ? "
        "GROUP BY status ORDER BY n DESC",
        (model,),
    )
    return {row["status"]: row["n"] for row in rows}


def _median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


def _mean(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def token_profile_from(result: ArmResult | None, fallback: DryRun, role: str) -> TokenProfile:
    """Measured profile when the arm ran, else the dry run's local estimate."""
    model, provider, _ = model_for_role(role)
    free_tier = is_free_tier(provider)
    if result is not None and result.input_tokens:
        return TokenProfile(
            model=model,
            input_tokens=_mean(result.input_tokens),
            output_tokens=_mean(result.output_tokens),
            thinking_tokens=_mean(result.thinking_tokens),
            free_tier=free_tier,
            measured_on=f"{result.dataset} ({len(result.input_tokens)} calls)",
            n_calls_measured=len(result.input_tokens),
        )
    return TokenProfile(
        model=model,
        input_tokens=fallback.mean_input_tokens,
        output_tokens=float(fallback.max_output_tokens),
        thinking_tokens=0.0,
        free_tier=free_tier,
        measured_on="not measured — local tiktoken estimate, max output assumed",
        n_calls_measured=0,
    )


def check_free_tier() -> list[str]:
    """What can be verified about the Gemini free tier without a key."""
    return [
        "**The two official Google pages disagree, so this is unresolved from documentation "
        "alone.** The pricing page (`aistudio.google.com/docs/pricing`, checked 11 Dec 2026) "
        "lists `gemini-4-hydrogen` and `gemini-3.5-flash-lite` as **\"Free of charge\"** on the "
        "free tier. The rate-limits page (`aistudio.google.com/docs/rate-limits`, same day) lists "
        "both as **\"Not supported\"** on the free tier, requiring at least a paid Tier 1 key.",
        "`configs/models.yaml` therefore sets `free_tier: {gemini: false}`, which is the safe "
        "assumption for the $20 guard: it over-counts spend rather than under-counting it.",
        "**This matters for DEC-036**, which assumed the strong arms run free. If Hydrogen is "
        "paid-only, the strong arms come out of the $20 and the projection below is the one that "
        "counts.",
        "**Rehman: please read the AI Studio rate-limit dashboard** for your own key and report "
        "which tier it shows and whether billing is enabled. The API's own response is the only "
        "authority here, and the live smoke test records it.",
    ]


def observed_free_tier_notes(conn) -> list[str]:
    """What the ledger shows after real calls, which settles part of the question empirically."""
    rows = conn.execute(
        "SELECT model, status, COUNT(*) AS n, SUM(billed_usd) AS paid "
        "FROM llm_calls WHERE provider = 'gemini' GROUP BY model, status ORDER BY n DESC"
    ).fetchall()
    if not rows:
        return ["No Gemini call has been made yet, so nothing is settled empirically."]

    notes = [
        "**What the real calls showed** (every Gemini call in the ledger, so this includes the "
        "one `smoke` call from the live test as well as the pilot's):"
    ]
    for row in rows:
        notes.append(
            f"- `{row['model']}`: {row['n']} call(s) with status `{row['status']}`, "
            f"our computed cost ${row['paid'] or 0:.6f}"
        )

    rate_limited = sum(row["n"] for row in rows if row["status"] == "error_429")
    if rate_limited:
        notes.append(
            f"- **{rate_limited} of them were HTTP 429 rate limits.** The model is reachable, so "
            "DEC-058's stop-and-ask trigger (refused / limit 0 / billing required) did **not** "
            "fire. But being throttled this hard on a 10-trace batch is the signature of a free "
            "or very low tier, not of a paid Tier 1 key."
        )
    notes.append(
        "- ⚠️ **Our `billed_usd` is computed from `configs/models.yaml`, not reported by Google.** "
        "The config currently assumes paid, which is the safe setting for the $20 guard. Whether "
        "these calls actually cost anything can only be read from Rehman's AI Studio or Cloud "
        "billing page — so the free-tier question is answered for *access* and *rate limits*, "
        "but not yet for *money*."
    )
    notes.append(
        "- **Consequence for the plan:** at the observed throughput the strong arms would take "
        "many hours of wall-clock time across 404 traces, mostly spent in backoff. That is an M4 "
        "scheduling risk (R3), not a budget risk — see the projection in §4, which still fits."
    )
    return notes


def accuracy_from_db(conn, arm: str, *, dataset: str = PILOT_SET) -> tuple[int, int, int] | None:
    """(step hits, agent hits, n) for a stored arm on one split, scored against the labels.

    The `config_hash` filter is **not** optional and is the same one `arm_result_from_db` uses.
    Without it this query scores every row the arm has ever stored, and §2.2 of the report calls
    itself "Prompt-dev accuracy" while silently aggregating Test A and Test B — a DEC-060 breach
    that appears by itself as soon as a test split is populated, with nothing in the output to
    say so. Found on 17 Dec 2026, when regenerating the report for a wording change printed
    A1 over 250 runs and A2 over 434 instead of 30 and 10.
    """
    row = conn.execute(
        "SELECT COUNT(*) AS n, "
        "SUM(CASE WHEN p.step = l.step AND l.step_valid = 1 THEN 1 ELSE 0 END) AS hits, "
        "SUM(CASE WHEN p.agent IS NOT NULL AND l.agent IS NOT NULL "
        "     AND LOWER(p.agent) = LOWER(l.agent) THEN 1 ELSE 0 END) AS ahits "
        "FROM predictions p JOIN labels l ON l.run_id = p.run_id "
        "WHERE p.system = ? AND p.config_hash LIKE ?",
        (arm, f"{dataset}:%"),
    ).fetchone()
    if not row or not row["n"]:
        return None
    return int(row["hits"] or 0), int(row["ahits"] or 0), int(row["n"])


def report_only_outcome(
    *, db_path: Path | None = None, splits_dir: Path | None = None
) -> PilotOutcome:
    """Rebuild the pilot outcome from the ledger. Makes no calls and costs nothing."""
    outcome = PilotOutcome(executed=True)

    with db.open_db(db_path) as conn:
        outcome.dry_runs["A1"] = dry_run_arm(
            conn, arm="A1", dataset=PILOT_SET, seeds=(0,), splits_dir=splits_dir
        )
        outcome.dry_runs["A2"] = dry_run_arm(
            conn, arm="A2", dataset=PILOT_SET, seeds=(0,), splits_dir=splits_dir,
            limit=N_STRONG,
        )

        for arm, role in (("A1", "cheap"), ("A2", "strong")):
            result = arm_result_from_db(
                conn, arm=arm, dataset=PILOT_SET, role=role, splits_dir=splits_dir
            )
            if result is not None:
                outcome.arms[arm] = result
                outcome.statuses[arm] = call_status_counts(conn, result.model)
            hits = accuracy_from_db(conn, arm)
            if hits is not None:
                outcome.accuracy[arm] = hits

        outcome.free_tier_notes = check_free_tier() + observed_free_tier_notes(conn)

        profiles = {
            "cheap": token_profile_from(outcome.arms.get("A1"), outcome.dry_runs["A1"], "cheap"),
            "strong": token_profile_from(outcome.arms.get("A2"), outcome.dry_runs["A2"], "strong"),
        }
        outcome.projection = project_plan(profiles)

        spend = read_spend(conn)
        outcome.paid_usd = spend.paid_usd
        outcome.list_usd = spend.list_usd

    return outcome


def run_pilot(
    *,
    dry_run: bool = True,
    approve: bool = False,
    strong_limit: int = N_STRONG,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
) -> PilotOutcome:
    """Dry-run or execute the pilot."""
    outcome = PilotOutcome(executed=not dry_run)

    with db.open_db(db_path) as conn:
        outcome.dry_runs["A1"] = dry_run_arm(
            conn, arm="A1", dataset=PILOT_SET, seeds=(0,), splits_dir=splits_dir
        )
        outcome.dry_runs["A2"] = dry_run_arm(
            conn,
            arm="A2",
            dataset=PILOT_SET,
            seeds=(0,),
            splits_dir=splits_dir,
            limit=strong_limit,
        )

        print(outcome.dry_runs["A1"].describe())
        print()
        print(outcome.dry_runs["A2"].describe())
        total_paid = sum(d.paid_usd for d in outcome.dry_runs.values())
        print(f"\nPILOT TOTAL projected paid: ${total_paid:.4f} (M1 cap ${M1_CAP_USD:.2f})")

        if not dry_run:
            outcome.arms["A1"] = run_arm(
                conn,
                arm="A1",
                dataset=PILOT_SET,
                seeds=(0,),
                splits_dir=splits_dir,
                purpose="pilot",
                approve_over_limit=approve,
            )
            outcome.arms["A2"] = run_arm(
                conn,
                arm="A2",
                dataset=PILOT_SET,
                seeds=(0,),
                splits_dir=splits_dir,
                limit=strong_limit,
                purpose="pilot",
                approve_over_limit=approve,
            )
            outcome.free_tier_notes = check_free_tier() + observed_free_tier_notes(conn)
        else:
            outcome.free_tier_notes = check_free_tier()

        profiles = {
            "cheap": token_profile_from(outcome.arms.get("A1"), outcome.dry_runs["A1"], "cheap"),
            "strong": token_profile_from(outcome.arms.get("A2"), outcome.dry_runs["A2"], "strong"),
        }
        outcome.projection = project_plan(profiles)

        spend = read_spend(conn)
        outcome.paid_usd = spend.paid_usd
        outcome.list_usd = spend.list_usd

    return outcome


# --------------------------------------------------------------------------- report


def recommend_dec012(outcome: PilotOutcome) -> list[str]:
    """Apply the ADR-4 / DEC-046 rule and state a recommendation. Rehman decides."""
    lines: list[str] = []
    projection = outcome.projection
    strong = outcome.arms.get("A2")
    cheap = outcome.arms.get("A1")

    lines.append(
        "The rule in `decisions.md` (ADR-4, carried into DEC-046) is: keep the approved strong "
        "model unless its free quota is under 50 requests/day or unavailable, **or** the pilot "
        "shows the cheap and strong models within 3 points on prompt-dev, which would make the "
        "routing question weak."
    )
    lines.append("")

    if projection is not None and not projection.fits_budget(budget_usd()):
        lines.append(
            f"- **Budget:** the full plan projects **${projection.paid_usd:.2f} paid**, which is "
            f"over the ${budget_usd():.2f} cap. On budget grounds alone this points at the "
            "fallback `gemini-3.5-flash-lite`, or at the R14 options below."
        )
    elif projection is not None:
        lines.append(
            f"- **Budget:** the full plan projects **${projection.paid_usd:.2f} paid**, inside "
            f"the ${budget_usd():.2f} cap, so budget does not force a switch."
        )

    if strong is None or cheap is None:
        lines.append(
            "- **Accuracy gap:** not measurable yet — the pilot has not run against the API. "
            "The cheap-vs-strong comparison on prompt-dev is what triggers the ADR-4 "
            "within-3-points clause, so this recommendation is **provisional**."
        )
        lines.append("")
        lines.append(
            "**Provisional recommendation: keep `gemini-4-hydrogen`** (DEC-012 as set by "
            "DEC-046), and re-check once the pilot has run. Nothing measured so far argues "
            "against it."
        )
        return lines

    a1 = outcome.accuracy.get("A1")
    a2 = outcome.accuracy.get("A2")
    if a1 and a2:
        lines.append(
            f"- **Accuracy gap: cannot be evaluated from this pilot.** A1 scored "
            f"{a1[0]}/{a1[2]} = {a1[0] / a1[2]:.0%} and A2 {a2[0]}/{a2[2]} = "
            f"{a2[0] / a2[2]:.0%}, but on different sample sizes, and "
            f"{strong.n_abstain}/{strong.n_runs} of A2's answers were abstains forced by rate "
            "limits rather than by the model. ADR-4's within-3-points trigger needs a clean "
            "comparison, so it is **not** fired — it is simply untested."
        )
    lines.append(
        "- **Free quota:** ADR-4's other trigger is a free quota under 50 requests/day, or none "
        "at all. What we saw was **per-minute throttling, not a daily ceiling**: the key made "
        "about two dozen Gemini calls in one session, was throttled repeatedly, and still "
        "completed. So the under-50-per-day trigger is **not** demonstrated either."
    )
    lines.append("")
    lines.append(
        "**Recommendation: keep `gemini-4-hydrogen` (no change to DEC-012), and do not switch to "
        "`gemini-3.5-flash-lite` yet.** Reasons:"
    )
    lines.append("")
    lines.append(
        "1. Neither ADR-4 trigger has actually fired — one is untested, the other was not seen."
    )
    lines.append(
        "2. The problem the pilot exposed is **throughput, not model choice**. The fallback is a "
        "weaker model on the same account, so it would most likely meet the same per-minute "
        "limits while making the cheap-vs-strong gap smaller, which is the opposite of what RQ2 "
        "needs."
    )
    lines.append(
        f"3. Budget is not the constraint: ${projection.paid_usd:.2f} of "
        f"${budget_usd():.2f} projected."
    )
    lines.append("")
    lines.append(
        "**What to do instead, before the 8 Jan freeze:** fix the two call-level failures in "
        "§2.1 (raise the cheap arm's output budget; handle oversized requests), then re-run both "
        "arms on prompt-dev — cached successes make that nearly free — and re-check the "
        "within-3-points rule on a clean comparison. If throughput is still the blocker at M4, "
        "the fix is pacing and Groq's Batch API (R14), not a different strong model."
    )
    return lines


def render_report(outcome: PilotOutcome) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out: list[str] = []
    add = out.append
    projection = outcome.projection

    add("# Token and cost pilot")
    add("")
    add(f"Generated by `agentdoctor pilot` on {now}. Milestone 1 task 8.")
    add("")
    if not outcome.executed:
        add(
            "⚠️ **Dry run only — no API call has been made.** The API keys are not in `.env` yet, "
            "so every number below that depends on a real response is marked as an estimate. "
            "Re-run `agentdoctor pilot` once the keys exist to replace them with measurements."
        )
        add("")
    add(
        f"Only the **{PILOT_SET}** sample is ever called. docs/09 forbids any LLM call on "
        "Who&When or on Test B / the calibration set (router-fit) during M1."
    )
    add("")

    add("## 1. Pilot batches")
    add("")
    add(
        "| arm | model | set | runs | calls | input tokens/call (est.) "
        "| projected list $ | projected paid $ |"
    )
    add("|---|---|---|---:|---:|---|---:|---:|")
    for arm, dry in outcome.dry_runs.items():
        add(
            f"| {arm} | `{dry.model}` | {dry.dataset} | {dry.n_runs} | {dry.n_calls} | "
            f"median {dry.median_input_tokens:.0f}, mean {dry.mean_input_tokens:.0f}, "
            f"p90 {dry.p90_input_tokens:.0f} | {dry.list_usd:.4f} | {dry.paid_usd:.4f} |"
        )
    total_paid = sum(d.paid_usd for d in outcome.dry_runs.values())
    total_list = sum(d.list_usd for d in outcome.dry_runs.values())
    add(f"| **total** | | | | | | **{total_list:.4f}** | **{total_paid:.4f}** |")
    add("")
    if outcome.arms:
        add(
            "`calls` here is what a **re-run** would still cost: successful calls are cached and "
            "free, so only the failed ones would be paid for again. What the pilot actually spent "
            "is in §2 and §7."
        )
    else:
        add(
            f"The pilot's projected paid cost is **${total_paid:.4f}**, against the "
            f"${M1_CAP_USD:.2f} that docs/09 rule 5 allows for all of M1."
        )
    add("")

    if outcome.arms:
        add("## 2. Measured tokens and latency")
        add("")
        add(
            "| arm | model | calls | input (median/mean) | output (median/mean) | thinking "
            "| latency ms (median) | list $ | paid $ |"
        )
        add("|---|---|---:|---|---|---:|---:|---:|---:|")
        for arm, result in outcome.arms.items():
            add(
                f"| {arm} | `{result.model}` | {len(result.input_tokens)} | "
                f"{_median(result.input_tokens):.0f} / {_mean(result.input_tokens):.0f} | "
                f"{_median(result.output_tokens):.0f} / {_mean(result.output_tokens):.0f} | "
                f"{_mean(result.thinking_tokens):.0f} | "
                f"{_median(result.latencies_ms):.0f} | {result.list_usd:.4f} | "
                f"{result.paid_usd:.4f} |"
            )
        add("")

        if outcome.statuses:
            add("### 2.1 Call outcomes — the pilot's most important finding")
            add("")
            add("| arm | model | " + " | ".join(
                sorted({s for counts in outcome.statuses.values() for s in counts})
            ) + " |")
            all_statuses = sorted({s for counts in outcome.statuses.values() for s in counts})
            add("|---|---|" + "---:|" * len(all_statuses))
            for arm, counts in outcome.statuses.items():
                cells = " | ".join(str(counts.get(status, 0)) for status in all_statuses)
                add(f"| {arm} | `{outcome.arms[arm].model}` | {cells} |")
            add("")
            add(
                "**Neither arm ran cleanly, and the two failed for different reasons.** This is "
                "exactly what a pilot is for, and both have to be fixed before the 8 Jan freeze."
            )
            add("")
            a1_status = outcome.statuses.get("A1", {})
            a1_bad = sum(
                n
                for status, n in a1_status.items()
                if status.startswith("error") and status != "error_429"
            )
            if a1_bad:
                add(
                    f"- **A1 (cheap): {a1_bad} of 30 traces never produced an answer.** "
                    f"`error_400` is Groq's strict-schema `json_validate_failed` with an empty "
                    "generation — `gpt-oss-20b` spends completion tokens on reasoning before it "
                    "emits JSON, and the 800-token cap leaves nothing for the answer on a long "
                    "trace. `error_413` is a request too large for the endpoint. Those 6 traces "
                    "become abstains, which DEC-034 counts as **wrong**."
                )
            a2_429 = outcome.statuses.get("A2", {}).get("error_429", 0)
            if a2_429:
                add(
                    f"- **A2 (strong): {a2_429} rate-limit responses.** The key reaches "
                    "`gemini-4-hydrogen`, but on a tightly rate-limited tier: successful calls "
                    f"averaged {_median(outcome.arms['A2'].latencies_ms):.0f} ms once backoff is "
                    "included, and two traces exhausted all 5 attempts. See §3."
                )
            add("")
            add(
                f"**Invalid/abstain rate: A1 {outcome.arms['A1'].n_abstain}/30 = "
                f"{outcome.arms['A1'].n_abstain / 30:.0%}"
                + (
                    f", A2 {outcome.arms['A2'].n_abstain}/{outcome.arms['A2'].n_runs} = "
                    f"{outcome.arms['A2'].n_abstain / max(outcome.arms['A2'].n_runs, 1):.0%}"
                    if "A2" in outcome.arms
                    else ""
                )
                + ".** DEC-034 caps this at 5% before the prompt freeze, so **both arms breach "
                "it** and the prompt and output budget get fixed rather than the traces dropped."
            )
            add("")

        if outcome.accuracy:
            add("### 2.2 Prompt-dev accuracy (n is small; this is a smoke check, not a result)")
            add("")
            add("| arm | step exact | agent | abstains |")
            add("|---|---|---|---:|")
            for arm, (hits, agent_hits, n) in outcome.accuracy.items():
                abstains = outcome.arms[arm].n_abstain if arm in outcome.arms else 0
                add(
                    f"| {arm} | {hits}/{n} = {hits / n:.1%} | {agent_hits}/{n} = "
                    f"{agent_hits / n:.1%} | {abstains} |"
                )
            add("")
            add(
                "⚠️ **These two numbers are not comparable, so ADR-4's \"cheap and strong within "
                "3 points\" rule cannot be applied to them.** A1 ran on 30 traces and A2 on 10; "
                "and A2's score is dominated by rate-limit failures rather than by the model's "
                "ability — half of its answers were forced abstains. A fair comparison needs the "
                "fixes in §2.1 first."
            )
            add("")
    else:
        add("## 2. Measured tokens and latency")
        add("")
        add("Not measured yet — no API key, so no call was made.")
        add("")

    add("## 3. Gemini free tier")
    add("")
    for note in outcome.free_tier_notes:
        add(f"- {note}" if not note.startswith(("-", "Observed", "No Gemini")) else note)
    add("")

    add("## 4. Projected cost of the whole plan")
    add("")
    if projection is None:
        add("Not computed.")
    else:
        add(
            "Arms A1–A4 over the sets in 03 §8.5, cheap on 3 seeds and strong on 1 (DEC-033), "
            "priced with the **new** Groq rate (DEC-047)."
        )
        add("")
        add("| arm | model | set | runs | seeds | calls | list $ | paid $ |")
        add("|---|---|---|---:|---:|---:|---:|---:|")
        for line in projection.lines:
            add(
                f"| {line.arm} | `{line.model}` | {line.dataset} | {line.n_runs} | "
                f"{line.seeds} | {line.n_calls} | {line.list_usd:.4f} | {line.paid_usd:.4f} |"
            )
        add(
            f"| **total** | | | | | **{projection.n_calls}** | "
            f"**{projection.list_usd:.2f}** | **{projection.paid_usd:.2f}** |"
        )
        add("")
        add("Per arm:")
        add("")
        add("| arm | calls | list $ | paid $ |")
        add("|---|---:|---:|---:|")
        for arm, (calls, listed, paid) in sorted(projection.by_arm().items()):
            add(f"| {arm} | {calls} | {listed:.2f} | {paid:.2f} |")
        add("")
        add("Assumptions:")
        add("")
        for assumption in projection.assumptions:
            add(f"- {assumption}")
        add("")
        cap = budget_usd()
        if projection.fits_budget(cap):
            add(
                f"**The plan fits: ${projection.paid_usd:.2f} paid against the ${cap:.2f} cap**, "
                f"leaving ${cap - projection.paid_usd:.2f}."
            )
        else:
            add(
                f"### ⚠️ The plan does **not** fit: ${projection.paid_usd:.2f} paid against the "
                f"${cap:.2f} cap"
            )
            add("")
            add("R14 options from `07_plan_risks.md`:")
            add("")
            for option in r14_options(projection, cap):
                add(f"- {option}")
        add("")

    add("## 5. Recommendation on DEC-012")
    add("")
    add(
        "**This is a recommendation only.** docs/09 task 8 is explicit that Claude Code does not "
        "change DEC-012; Rehman does."
    )
    add("")
    for line in recommend_dec012(outcome):
        add(line)
    add("")

    add("## 6. Prices used")
    add("")
    add("| model | input $/1M | output $/1M | effective from | source |")
    add("|---|---:|---:|---|---|")
    for role in ("cheap", "strong", "strong_fallback"):
        model, _, _ = model_for_role(role)
        price = price_for(model)
        add(
            f"| `{model}` ({role}) | {price.input_per_1m:.2f} | {price.output_per_1m:.2f} | "
            f"{price.effective_from} | {price.source} |"
        )
    add("")
    add(
        "Gemini thinking tokens are billed as output tokens (06 §1), so they are added to the "
        "output side everywhere above."
    )
    add("")

    add("## 7. Spend so far")
    add("")
    add(f"- paid: **${outcome.paid_usd:.4f}** of ${budget_usd():.2f}")
    add(f"- list price: **${outcome.list_usd:.4f}** (reported cost, DEC-014)")
    add(f"- M1 limit: ${M1_CAP_USD:.2f}")
    add("")
    return "\n".join(out) + "\n"


def write_report(outcome: PilotOutcome, path: Path | None = None) -> Path:
    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(outcome), encoding="utf-8", newline="\n")
    return path


def main_pilot(
    *,
    dry_run: bool = True,
    approve: bool = False,
    strong_limit: int = N_STRONG,
    db_path: Path | None = None,
    report_only: bool = False,
) -> PilotOutcome:
    """`agentdoctor pilot`."""
    if report_only:
        outcome = report_only_outcome(db_path=db_path)
    else:
        outcome = run_pilot(
            dry_run=dry_run, approve=approve, strong_limit=strong_limit, db_path=db_path
        )
    path = write_report(outcome)
    if outcome.projection:
        print(
            f"\nfull-plan projection: ${outcome.projection.paid_usd:.2f} paid / "
            f"${outcome.projection.list_usd:.2f} list, "
            f"{'fits' if outcome.projection.fits_budget(budget_usd()) else 'OVER'} the cap"
        )
    print(f"report: {path}")
    return outcome
