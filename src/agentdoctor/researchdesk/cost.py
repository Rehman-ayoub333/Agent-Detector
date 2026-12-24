"""What M6 would cost at current list prices. **Projection only — it spends nothing.**

Reads `configs/pricing.yaml`, the same dated price list the ledger uses, so a projection cannot
quietly use a stale number. Every figure is tokens x list price, the convention of DEC-014.

03 §3.6 puts the whole of M6 at "about $3-5 on gpt-oss-20b/120b". This module replaces that
estimate with an itemised arithmetic one at the prices in force, and prices a **smaller option**
beside the full plan so the decision is a choice rather than a single number.

**Nothing here may be read as permission to run.** DEC-090 allows the build only; DEC-091 lists the
preconditions a real run needs, and a dry run against the remaining budget is one of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
PRICING = REPO / "configs" / "pricing.yaml"

AGENT_MODEL = "openai/gpt-oss-20b"
INJECTOR_MODEL = "openai/gpt-oss-120b"

#: Measured from the app's own prompts on the test fixtures, rounded up to a round number so the
#: projection errs high. A real run replaces these with ledger figures.
TOKENS_PER_AGENT_CALL_IN = 1_200
TOKENS_PER_AGENT_CALL_OUT = 180
TOKENS_PER_INJECTOR_CALL_IN = 900
TOKENS_PER_INJECTOR_CALL_OUT = 220
TOKENS_PER_FIXER_CALL_IN = 1_500
TOKENS_PER_FIXER_CALL_OUT = 260

#: One clean run is roughly this many model calls: 1 planner + ~3 researcher + 1 verifier.
CALLS_PER_RUN = 5


def list_price(model: str, *, on: date | None = None) -> tuple[float, float]:
    """(input, output) USD per 1M tokens in force on `on`. Raises if the model is not priced."""
    data = yaml.safe_load(PRICING.read_text(encoding="utf-8")) or {}
    entry = (data.get("models") or {}).get(model)
    if not entry:
        raise KeyError(f"{model!r} is not in {PRICING.name}; a projection must not invent a price")
    when = on or date.today()
    applicable = [
        price
        for price in entry["prices"]
        if date.fromisoformat(str(price["effective_from"])) <= when
    ]
    if not applicable:
        raise KeyError(f"{model!r} has no price effective on {when}")
    newest = max(applicable, key=lambda p: date.fromisoformat(str(p["effective_from"])))
    return float(newest["input"]), float(newest["output"])


def _usd(model: str, calls: int, tokens_in: int, tokens_out: int, on: date | None = None) -> float:
    price_in, price_out = list_price(model, on=on)
    return calls * (tokens_in * price_in + tokens_out * price_out) / 1_000_000


@dataclass(frozen=True)
class Line:
    stage: str
    model: str
    calls: int
    usd: float


@dataclass(frozen=True)
class Plan:
    """One costed plan. `name` distinguishes the full plan from the smaller option."""

    name: str
    lines: tuple[Line, ...]
    note: str

    @property
    def total_usd(self) -> float:
        return sum(line.usd for line in self.lines)

    @property
    def total_calls(self) -> int:
        return sum(line.calls for line in self.lines)


def build_plan(
    *,
    name: str,
    seed_questions: int,
    stability_runs: int,
    kept_per_fault: int,
    fault_types: int,
    attribution_cap: int,
    rq3_traces: int,
    on: date | None = None,
    note: str = "",
) -> Plan:
    """Itemise one plan. Arithmetic only; every count is an argument, nothing is hidden."""
    injections_attempted = kept_per_fault * fault_types * 2  # ~50% kept (03 §3.4 step 5)
    lines = (
        Line(
            "seed sampling: clean runs for stability",
            AGENT_MODEL,
            seed_questions * stability_runs * CALLS_PER_RUN,
            _usd(
                AGENT_MODEL,
                seed_questions * stability_runs * CALLS_PER_RUN,
                TOKENS_PER_AGENT_CALL_IN,
                TOKENS_PER_AGENT_CALL_OUT,
                on,
            ),
        ),
        Line(
            "injection: rewriting one step",
            INJECTOR_MODEL,
            injections_attempted,
            _usd(
                INJECTOR_MODEL,
                injections_attempted,
                TOKENS_PER_INJECTOR_CALL_IN,
                TOKENS_PER_INJECTOR_CALL_OUT,
                on,
            ),
        ),
        Line(
            "injection: live continuation after the injected step",
            AGENT_MODEL,
            injections_attempted * 2,
            _usd(
                AGENT_MODEL,
                injections_attempted * 2,
                TOKENS_PER_AGENT_CALL_IN,
                TOKENS_PER_AGENT_CALL_OUT,
                on,
            ),
        ),
        Line(
            "attribution: diagnosing the kept traces",
            AGENT_MODEL,
            attribution_cap,
            _usd(
                AGENT_MODEL,
                attribution_cap,
                TOKENS_PER_AGENT_CALL_IN * 3,
                TOKENS_PER_AGENT_CALL_OUT,
                on,
            ),
        ),
        Line(
            "RQ3: one Fixer patch per trace",
            AGENT_MODEL,
            rq3_traces,
            _usd(
                AGENT_MODEL,
                rq3_traces,
                TOKENS_PER_FIXER_CALL_IN,
                TOKENS_PER_FIXER_CALL_OUT,
                on,
            ),
        ),
        Line(
            "RQ3: 3 fix runs + 3 control runs + 2 regression runs",
            AGENT_MODEL,
            rq3_traces * 8 * CALLS_PER_RUN,
            _usd(
                AGENT_MODEL,
                rq3_traces * 8 * CALLS_PER_RUN,
                TOKENS_PER_AGENT_CALL_IN,
                TOKENS_PER_AGENT_CALL_OUT,
                on,
            ),
        ),
    )
    return Plan(name=name, lines=lines, note=note)


def full_plan(on: date | None = None) -> Plan:
    """03 §3.2 and §3.6 as written: 300 seeds x 3, 25 kept per fault, 150 diagnosed, 100 RQ3."""
    return build_plan(
        name="full plan (03 §3.2, §3.6 as written)",
        seed_questions=300,
        stability_runs=3,
        kept_per_fault=25,
        fault_types=7,
        attribution_cap=150,
        rq3_traces=100,
        on=on,
        note=(
            "Every count is the spec's own. The replayed prefix of each RQ3 run is re-read from "
            "cache and costs nothing, so only the live continuation is priced."
        ),
    )


def smaller_plan(on: date | None = None) -> Plan:
    """A reduced option: fewer seeds, 15 kept per fault, 60 diagnosed, 40 for RQ3.

    **What it costs in evidence, stated plainly:** 15 traces per fault type is below 03 §3.6's
    target of 25 and would make a per-fault-type T8 row an illustration rather than a result; 40
    traces makes the pooled RQ3 interval roughly 1.6x wider than 100 would. It is a real option,
    not a free one.
    """
    return build_plan(
        name="smaller option (reduced seeds and traces)",
        seed_questions=120,
        stability_runs=3,
        kept_per_fault=15,
        fault_types=7,
        attribution_cap=60,
        rq3_traces=40,
        on=on,
        note=(
            "Below 03 §3.6's >= 25 per fault type, so per-fault rows become illustrative and the "
            "pooled interval widens by roughly 1.6x. Choose it for budget, not for speed."
        ),
    )


def render(plans: tuple[Plan, ...], *, budget_remaining: float | None = None) -> str:
    """A markdown projection. Prints prices and their source date, never a bare total."""
    price_in, price_out = list_price(AGENT_MODEL)
    inj_in, inj_out = list_price(INJECTOR_MODEL)
    lines = [
        "# M6 / ResearchDesk cost projection",
        "",
        "> **Projection only. Nothing was run and no API call was made ($0).** Generated by "
        "`agentdoctor researchdesk cost`, which reads `configs/pricing.yaml` — the same dated "
        "price list the ledger uses — so this cannot quote a stale price. Tokens x list price, "
        "the convention of DEC-014.",
        "",
        f"**Prices in force:** `{AGENT_MODEL}` ${price_in:.2f} / ${price_out:.2f} per 1M tokens "
        f"(in / out) · `{INJECTOR_MODEL}` ${inj_in:.2f} / ${inj_out:.2f}.",
        "",
        "**Per-call token estimates** (rounded up, so the projection errs high): agent call "
        f"{TOKENS_PER_AGENT_CALL_IN} in / {TOKENS_PER_AGENT_CALL_OUT} out; injector "
        f"{TOKENS_PER_INJECTOR_CALL_IN} / {TOKENS_PER_INJECTOR_CALL_OUT}; Fixer "
        f"{TOKENS_PER_FIXER_CALL_IN} / {TOKENS_PER_FIXER_CALL_OUT}. A replayed prefix is re-read "
        "from cache and is **not** priced, because it makes no call.",
        "",
    ]
    for plan in plans:
        lines += [
            f"## {plan.name}",
            "",
            "| stage | model | calls | USD |",
            "|---|---|---:|---:|",
        ]
        for line in plan.lines:
            lines.append(
                f"| {line.stage} | `{line.model}` | {line.calls:,} | ${line.usd:.4f} |"
            )
        lines += [
            f"| **total** | | **{plan.total_calls:,}** | **${plan.total_usd:.4f}** |",
            "",
            plan.note,
            "",
        ]
    if budget_remaining is not None:
        lines += [
            "## Against the remaining budget",
            "",
            f"Remaining under the $20 cap: **${budget_remaining:.4f}**.",
            "",
        ]
        for plan in plans:
            share = 100.0 * plan.total_usd / budget_remaining if budget_remaining else float("inf")
            fits = "fits" if plan.total_usd <= budget_remaining else "**DOES NOT FIT**"
            lines.append(
                f"* {plan.name}: ${plan.total_usd:.4f} = {share:.1f}% of what is left — {fits}."
            )
        lines.append("")
    lines += [
        "## What this does not authorise",
        "",
        "DEC-090 permits the **build** only. A real run additionally needs DEC-091's "
        "preconditions: the dev/test seed split committed, the Fixer confirmed blind to fault "
        "metadata by test, and this projection re-run against the budget at the time. **The "
        "numbers above are not a decision to spend.**",
        "",
    ]
    return "\n".join(lines) + "\n"
