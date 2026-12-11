"""The token/cost pilot and `reports/cost_pilot.md` (Milestone 1 task 8).

1. **A1** (cheap, full log) on the 30 prompt-dev traces, seed 0.
2. **A2** (strong, full log, thinking `low`) on 10 of them.
3. The free-tier check for the strong model and its fallback.
4. The projection for the **whole** plan at the new Groq price (DEC-047), and a recommendation
   on DEC-012 — a recommendation only; changing DEC-012 is Rehman's call.

Only the prompt-dev sample is ever called: docs/09 forbids any LLM call on Who&When or on
Test B / router-fit during M1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agentdoctor.data import db
from agentdoctor.diagnose.arms import ArmResult, DryRun, dry_run_arm, run_arm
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
    """What the ledger shows after real calls, which settles the question empirically."""
    rows = conn.execute(
        "SELECT model, free_tier, status, COUNT(*) AS n, SUM(billed_usd) AS paid "
        "FROM llm_calls WHERE provider = 'gemini' GROUP BY model, free_tier, status"
    ).fetchall()
    if not rows:
        return ["No Gemini call has been made yet, so nothing is settled empirically."]
    notes = ["Observed from the ledger after the real calls:"]
    for row in rows:
        notes.append(
            f"- `{row['model']}`: {row['n']} call(s), status `{row['status']}`, "
            f"free_tier flag {row['free_tier']}, billed ${row['paid'] or 0:.6f}"
        )
    return notes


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
    else:
        lines.append(
            "- **Accuracy gap:** see the prompt-dev accuracy table; if the cheap and strong "
            "models land within 3 points there, ADR-4's second trigger has fired."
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
        "Who&When or on Test B / router-fit during M1."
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
        add("| arm | abstains | invalid JSON |")
        add("|---|---:|---:|")
        for arm, result in outcome.arms.items():
            add(f"| {arm} | {result.n_abstain} | {result.n_invalid_json} |")
        add("")
        add(
            "DEC-034 caps the invalid rate at 5% before the prompt freeze; above that the prompt "
            "gets fixed rather than the traces dropped."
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
) -> PilotOutcome:
    """`agentdoctor pilot`."""
    outcome = run_pilot(dry_run=dry_run, approve=approve, strong_limit=strong_limit,
                        db_path=db_path)
    path = write_report(outcome)
    if outcome.projection:
        print(
            f"\nfull-plan projection: ${outcome.projection.paid_usd:.2f} paid / "
            f"${outcome.projection.list_usd:.2f} list, "
            f"{'fits' if outcome.projection.fits_budget(budget_usd()) else 'OVER'} the cap"
        )
    print(f"report: {path}")
    return outcome
