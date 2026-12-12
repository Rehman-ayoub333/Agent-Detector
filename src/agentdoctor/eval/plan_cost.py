"""Project the cost of the whole experiment plan against the $20 cap (task 8, DEC-047).

The plan comes from 03 §8.5 and DEC-033: arms A1-A4 over the evaluation sets, **cheap models on
3 seeds, strong on 1**. Output tokens are projected from the pilot's measured values, not guessed.

If the projection exceeds $20, the fallbacks are R14 in `07_plan_risks.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentdoctor.llm.pricing import cost_of

# Sets each arm runs over, with their sizes (03 §8.5 after DEC-006).
# routerfit is M3, Tests A and B are M2/M4; all of it is projected here so the $20 question is
# answered once, in M1, rather than discovered in February.
PLAN_SETS: dict[str, int] = {
    "routerfit": 100,
    "testA": 184,
    "testB": 120,
}

CHEAP_SEEDS = 3  # DEC-033
STRONG_SEEDS = 1  # DEC-033

# Which arms use which model role, and which view (04 §3.1).
PLAN_ARMS: dict[str, tuple[str, str]] = {
    "A1": ("cheap", "full"),
    "A2": ("strong", "full"),
    "A3": ("cheap", "filtered"),
    "A4": ("strong", "filtered"),
}

# A filtered view is task + agents + step 1 + top-k ±1 + last step (DEC-011), so it is far shorter
# than a full log. Measured properly in M3; until then this fraction is an explicit assumption.
FILTERED_INPUT_FRACTION = 0.45


@dataclass
class TokenProfile:
    """Measured per-call token usage for one model, from the pilot."""

    model: str
    input_tokens: float
    output_tokens: float
    thinking_tokens: float = 0.0
    free_tier: bool = False
    # DEC-064: the strong arm runs on the Message Batches API, so its calls are costed at the
    # batch list price (50% off). The fallback arm is the same model at the standard price.
    batch: bool = False
    measured_on: str = ""
    n_calls_measured: int = 0
    # Per-set input tokens, measured rather than assumed: a Test A trace is far longer than a
    # prompt-dev one, so one average would misprice the plan. Falls back to `input_tokens`.
    input_tokens_by_set: dict[str, float] = field(default_factory=dict)


@dataclass
class PlanLine:
    """One (arm, set) line of the projection."""

    arm: str
    dataset: str
    model: str
    n_runs: int
    seeds: int
    n_calls: int
    input_tokens: float
    output_tokens: float
    list_usd: float
    paid_usd: float


@dataclass
class PlanProjection:
    """The whole plan."""

    lines: list[PlanLine] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)

    @property
    def list_usd(self) -> float:
        return sum(line.list_usd for line in self.lines)

    @property
    def paid_usd(self) -> float:
        return sum(line.paid_usd for line in self.lines)

    @property
    def n_calls(self) -> int:
        return sum(line.n_calls for line in self.lines)

    def by_arm(self) -> dict[str, tuple[int, float, float]]:
        out: dict[str, tuple[int, float, float]] = {}
        for line in self.lines:
            calls, listed, paid = out.get(line.arm, (0, 0.0, 0.0))
            out[line.arm] = (calls + line.n_calls, listed + line.list_usd, paid + line.paid_usd)
        return out

    def fits_budget(self, cap: float = 20.0) -> bool:
        return self.paid_usd <= cap


def project_plan(
    profiles: dict[str, TokenProfile],
    *,
    sets: dict[str, int] | None = None,
    arms: dict[str, tuple[str, str]] | None = None,
    filtered_fraction: float = FILTERED_INPUT_FRACTION,
    on: str | None = None,
) -> PlanProjection:
    """Project every (arm, set) combination.

    `profiles` maps the model role (`cheap` / `strong`) to its measured token profile.
    """
    sets = PLAN_SETS if sets is None else sets
    arms = PLAN_ARMS if arms is None else arms
    projection = PlanProjection()

    projection.assumptions = [
        f"cheap arms run {CHEAP_SEEDS} seeds, strong arms {STRONG_SEEDS} (DEC-033)",
        f"a filtered view is {filtered_fraction:.0%} of a full log's input tokens (DEC-011); "
        "measured for real in M3",
        "output and thinking tokens per call come from the M1 pilot's measurements",
        "every call is counted as a cache miss, so this is an upper bound on a clean run",
    ]

    for arm, (role, view) in sorted(arms.items()):
        profile = profiles.get(role)
        if profile is None:
            continue
        seeds = CHEAP_SEEDS if role == "cheap" else STRONG_SEEDS
        scale = 1.0 if view == "full" else filtered_fraction

        for dataset, n_runs in sets.items():
            n_calls = n_runs * seeds
            per_set = profile.input_tokens_by_set.get(dataset, profile.input_tokens)
            input_tokens = per_set * scale
            cost = cost_of(
                profile.model,
                input_tokens=round(n_calls * input_tokens),
                output_tokens=round(n_calls * profile.output_tokens),
                thinking_tokens=round(n_calls * profile.thinking_tokens),
                on=on,
                free_tier=profile.free_tier,
                batch=profile.batch,
            )
            projection.lines.append(
                PlanLine(
                    arm=arm,
                    dataset=dataset,
                    model=profile.model,
                    n_runs=n_runs,
                    seeds=seeds,
                    n_calls=n_calls,
                    input_tokens=input_tokens,
                    output_tokens=profile.output_tokens + profile.thinking_tokens,
                    list_usd=cost.list_usd,
                    paid_usd=cost.billed_usd,
                )
            )
    return projection


def r14_options(projection: PlanProjection, cap: float = 20.0) -> list[str]:
    """The R14 fallbacks from 07_plan_risks.md, with this projection's numbers filled in."""
    over = projection.paid_usd - cap
    cheap_paid = sum(
        line.paid_usd for line in projection.lines if line.model.startswith("openai")
    )
    options = [
        "**Groq Batch API, 50% off** on the cheap arms. The cheap arms project "
        f"${cheap_paid:.2f}, so batching them saves about half of that.",
        "**Shrink Test B** from 120 traces. Test B is already down from 200 (DEC-006); each "
        "trace removed saves one call per arm per seed.",
        "**Cheap arms on 1 seed instead of 3** (changes DEC-033). This cuts the cheap arms to a "
        "third but loses the stability estimate, so it is a last resort.",
        "**Strong arms on the Gemini free tier**, if the key turns out to have one — that alone "
        "removes the strong arms from the paid total (DEC-036).",
        "**Fall back to the DEC-046 fallback model** `gemini-3.5-flash-lite` at $0.30/$2.50, "
        "which is 5x cheaper in and 3x cheaper out than Hydrogen.",
    ]
    if over > 0:
        options.insert(0, f"The projection is **${over:.2f} over** the ${cap:.2f} cap.")
    return options
