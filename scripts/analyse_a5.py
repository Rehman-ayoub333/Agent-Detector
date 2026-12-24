"""DEC-093's second cheap model (`openai/gpt-oss-120b`, arm A5), analysed. $0, no API call.

**A FOLLOW-UP PLANNED AFTER THE TEST SETS WERE OPENED.** It is not pre-specified, it revises no
frozen number, and it may not be read as a headline. `reports/m4_results.md` is untouched.

**The policy is DEC-093's no-fit rule**: escalate iff the cheap answer's step disagrees with the
scorer's top step. **The frozen policy's coefficients are NOT applied to 120b outputs** — they were
fitted on 20b's own confidence, abstention and step distance, and feeding another model's outputs
through them and calling the result calibrated would be the same category of error as the withdrawn
claim in §(b) of `reports/m4_exploratory.md`. The no-fit rule needs no calibration, which is exactly
why DEC-093 names it.

**The strong answers are reused from the database.** Not one new strong call was made.

**And the honest bound on what this can show:** both cheap models are `openai/gpt-oss-*` on one
provider. This compares a 20B with a 120B of the same family, so it bounds *"does the size of the
cheap model matter"* and does **not** answer *"does the choice of cheap model matter"*.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from explore_m4 import (  # noqa: E402
    CALIBRATION,
    TEST_SETS,
    arm_answers,
    arm_cost,
    boot_ci,
    connect,
    load_view,
    pct,
    purpose_for,
    random_draws_at_rate,
    signal_table,
)

OUT = Path(__file__).resolve().parents[1] / "reports" / "second_cheap_model.md"
A5 = "A5"
#: Every A5 call was logged under this purpose, on all three sets (see `a5_view`).
A5_PURPOSE = "test_arms"

#: From `reports/m4_exploratory.md` §(h.1): the escalation rate above which a cascade stops being
#: cheaper than the model it exists to avoid, and the rate above which it breaks the 50% cost bar.
BREAK_EVEN = 0.870
HALF_COST = 0.370


def a5_view(set_name: str) -> dict[str, object]:
    """A5's answers, the stored strong answers, the scorer signals and both arms' costs."""
    with connect() as conn:
        cheap = arm_answers(conn, set_name, A5, 0)
        strong = arm_answers(conn, set_name, "A4", None)
        shared = tuple(sorted(set(cheap) & set(strong)))
        #: A5's calls were all logged under `test_arms`, including the ones on the calibration
        #: set, because the run was issued as one follow-up batch rather than as part of the
        #: calibration pipeline. A4's rows keep the pipeline's own purpose, so the two lookups
        #: differ on purpose - reading A5 under `routerfit_arms` would find no rows and price it
        #: at zero, which is how a free lunch gets into a cost table.
        cheap_usd = arm_cost(conn, shared, A5, 0, A5_PURPOSE)
        strong_usd = arm_cost(conn, shared, "A4", 0, purpose_for(set_name))
    signals = signal_table(set_name, shared, cheap)
    usable = tuple(r for r in shared if r in signals)
    return {
        "run_ids": usable,
        "cheap_correct": np.array([cheap[r]["correct"] for r in usable], dtype=float),
        "strong_correct": np.array([strong[r]["correct"] for r in usable], dtype=float),
        "disagree": np.array(
            [1.0 - signals[r]["cheap_matches_scorer_top1"] for r in usable], dtype=float
        ).astype(bool),
        "cheap_usd": cheap_usd,
        "strong_usd": strong_usd,
        "abstained": sum(1 for r in usable if cheap[r]["abstain"]),
    }


def main() -> int:
    lines = [
        "**What this is.** DEC-093's second cheap model, `openai/gpt-oss-120b`, on the same frozen "
        "prompt and the same filtered view as the 20b arm, one seed, on the calibration set and "
        "both test sets. **The strong answers are reused from the database — not one new strong "
        "call was made.** Total spend **$0.5989** against DEC-093's amended $1.05 limit.",
        "",
        "> ⚠️ **A FOLLOW-UP PLANNED AFTER THE TEST SETS WERE OPENED.** It is not pre-specified, it "
        "revises no frozen number, `reports/m4_results.md` is untouched, and it may not be read as "
        "a headline.",
        "",
        "> ⚠️ **Both cheap models are `openai/gpt-oss-*` on one provider.** This compares a 20B "
        "with a 120B **of the same family**, so it bounds *\"does the SIZE of the cheap model "
        "matter\"* and does **not** answer *\"does the CHOICE of cheap model matter\"*. A reviewer "
        "asking for a second *vendor* has not been answered.",
        "",
        "**The policy is DEC-093's no-fit rule**: escalate iff the cheap answer's step disagrees "
        "with the scorer's top step. **The frozen policy's coefficients are deliberately NOT "
        "applied** to 120b outputs — they were fitted on 20b's own confidence, abstention and step "
        "distance, and treating them as calibrated for another model would repeat the error §(b) "
        "made. The no-fit rule needs no calibration, and §(h.5) showed it reproduces the frozen "
        "policy's decisions on the 20b arm anyway.",
        "",
        "## 1. The cheap arm alone, 120b against 20b",
        "",
        "| set | n | 20b (A3) | **120b (A5)** | difference | 20b $/run | **120b $/run** |",
        "|---|---:|---|---|---|---:|---:|",
    ]

    gathered: dict[str, dict] = {}
    for set_name in (CALIBRATION, *TEST_SETS):
        new = a5_view(set_name)
        old = load_view(set_name, with_signals=False)
        gathered[set_name] = {"new": new, "old": old}
        n_point, n_low, n_high = boot_ci(new["cheap_correct"])  # type: ignore[arg-type]
        o_point, o_low, o_high = boot_ci(old.cheap_correct)
        label = "calibration" if set_name == CALIBRATION else set_name
        lines.append(
            f"| {label} | {len(new['run_ids'])} | "  # type: ignore[arg-type]
            f"{pct(o_point)} [{pct(o_low)}, {pct(o_high)}] | "
            f"**{pct(n_point)} [{pct(n_low)}, {pct(n_high)}]** | "
            f"{100 * (n_point - o_point):+.1f} points | "
            f"${old.cheap_usd:.6f} | **${new['cheap_usd']:.6f}** |"
        )

    lines += [
        "",
        "## 2. The no-fit escalation rule on the 120b arm",
        "",
        "Escalate iff the 120b answer's step disagrees with the scorer's top step; otherwise keep "
        "it. Strong answers reused. The control escalates the **same number of runs chosen "
        "uniformly at random**, 1,000 draws, interval over draws — as §(g) constructs it.",
        "",
        "| set | escalation rate | routed accuracy | random at the same rate | difference | p "
        "| $/run | % of always-strong | beats random? |",
        "|---|---:|---|---|---|---:|---:|---:|---|",
    ]

    verdicts: dict[str, dict] = {}
    for set_name in (CALIBRATION, *TEST_SETS):
        new = gathered[set_name]["new"]
        escalate = new["disagree"]
        routed = np.where(escalate, new["strong_correct"], new["cheap_correct"])
        point, low, high = boot_ci(routed)
        rate = float(escalate.mean())
        draws = random_draws_at_rate(new["cheap_correct"], new["strong_correct"], rate)
        delta = point - draws
        cost = float(new["cheap_usd"] + rate * new["strong_usd"])
        p_value = float(np.mean(draws >= point))
        beats = point > float(np.quantile(draws, 0.975))
        verdicts[set_name] = {
            "rate": rate,
            "accuracy": point,
            "cost": cost,
            "p": p_value,
            "beats": beats,
            "delta": float(delta.mean()),
        }
        label = "calibration" if set_name == CALIBRATION else set_name
        lines.append(
            f"| {label} | {pct(rate)} | {pct(point)} [{pct(low)}, {pct(high)}] | "
            f"{pct(float(draws.mean()))} [{pct(float(np.quantile(draws, 0.025)))}, "
            f"{pct(float(np.quantile(draws, 0.975)))}] | "
            f"{100 * float(delta.mean()):+.1f} "
            f"[{100 * float(np.quantile(delta, 0.025)):+.1f}, "
            f"{100 * float(np.quantile(delta, 0.975)):+.1f}] | {p_value:.3f} | "
            f"${cost:.6f} | {100 * cost / new['strong_usd']:.1f}% | "
            f"{'**yes**' if beats else 'no'} |"
        )

    lines += [
        "",
        "## 3. Does the early-warning rule fire?",
        "",
        f"§(h)'s rule stops a deployment when the escalation rate's one-sided 95% lower bound "
        f"exceeds the **half-cost limit of {pct(HALF_COST)}**; the **break-even rate is "
        f"{pct(BREAK_EVEN)}**, above which the cascade costs more than always-strong.",
        "",
        "| set | realised escalation rate | above half-cost? | above break-even? | would the rule "
        "fire? |",
        "|---|---:|---|---|---|",
    ]
    for set_name in (CALIBRATION, *TEST_SETS):
        rate = verdicts[set_name]["rate"]
        label = "calibration" if set_name == CALIBRATION else set_name
        lines.append(
            f"| {label} | {pct(rate)} | {'**yes**' if rate > HALF_COST else 'no'} | "
            f"{'**yes**' if rate > BREAK_EVEN else 'no'} | "
            f"{'**FIRES**' if rate > HALF_COST else 'stays silent'} |"
        )

    a, b = verdicts["testA"], verdicts["testB"]
    cal = verdicts[CALIBRATION]
    new_a = gathered["testA"]["new"]
    old_a = gathered["testA"]["old"]
    cheap_delta = 100 * (
        boot_ci(new_a["cheap_correct"])[0] - boot_ci(old_a.cheap_correct)[0]
    )
    lines += [
        "",
        "## 4. What it shows",
        "",
        "* **Out of domain the bigger cheap model does not rescue the policy.** The no-fit rule "
        f"on 120b reaches {pct(a['accuracy'])} at a {pct(a['rate'])} escalation rate and "
        f"{100 * a['cost'] / new_a['strong_usd']:.1f}% of always-strong, and it "
        f"{'beats' if a['beats'] else '**does not beat**'} a matched random control "
        f"({100 * a['delta']:+.1f} points, p = {a['p']:.3f}). The 20b arm reached 33.7% at "
        "103.1% of always-strong, also not beating its control. **Changing the cheap model's size "
        "changes neither verdict.**",
        f"* **In domain it holds up**, at {pct(b['accuracy'])} and {pct(b['rate'])} escalation "
        f"and {100 * b['cost'] / gathered['testB']['new']['strong_usd']:.1f}% of always-strong, "
        f"{'beating' if b['beats'] else 'not beating'} its control by "
        f"{100 * b['delta']:+.1f} points (p = {b['p']:.3f}).",
        f"* **On the calibration set** it escalates {pct(cal['rate'])} and reaches "
        f"{pct(cal['accuracy'])}, {'beating' if cal['beats'] else 'not beating'} its control.",
        f"* **The cheap arm itself moves {cheap_delta:+.1f} points out of domain** for about "
        f"{new_a['cheap_usd'] / old_a.cheap_usd:.1f}x the price per run. Whether that is worth "
        "paying is a question about the operating point, not about the escalation policy.",
        "* **The early-warning rule's verdict is unchanged by the model swap** (§3), which is the "
        "useful negative here: the rate-based alarm is a property of the *policy's* behaviour, not "
        "of which cheap model sits underneath it.",
        "",
        "## 5. What this does NOT establish",
        "",
        "* **It is not a second vendor.** Both models are `openai/gpt-oss-*` on Groq. Limitation 8 "
        "of the paper asks for a second cheap model and this answers the *size* half of that "
        "question only; the *choice* half is still open.",
        "* **It is one seed**, against the cheap arm's three elsewhere, so run-to-run variance is "
        "not separated from a real difference.",
        "* **It is not pre-specified.** It was planned after the test sets were opened, and no "
        "number here may be quoted as a headline or used to revise a frozen result.",
        "* **The no-fit rule is not the frozen policy.** It is the rule DEC-093 names because it "
        "needs no calibration; the frozen policy's coefficients were deliberately not applied.",
    ]

    global_out = OUT
    header = [
        "# DEC-093 — a second cheap model (`openai/gpt-oss-120b`)",
        "",
        "> **POST-HOC FOLLOW-UP, NOT PRE-SPECIFIED.** Planned after the test sets were opened. "
        "Revises no frozen number; `reports/m4_results.md` is untouched. **$0.5989 spent against a "
        "$1.05 limit; no Anthropic call.** Generated by `scripts/analyse_a5.py`.",
        "",
    ]
    global_out.write_text("\n".join([*header, *lines]) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {global_out}")
    for name, v in verdicts.items():
        print(
            f"  {name}: rate {v['rate']:.1%}, acc {v['accuracy']:.1%}, "
            f"beats_random={v['beats']}, p={v['p']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
