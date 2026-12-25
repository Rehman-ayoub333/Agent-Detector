"""Render `reports/third_dataset.md` from what the three tests produced (DEC-099, TASK 4).

Reads `reports/third_routing.json` and `reports/third_results.json` and writes the report. Kept
separate from the scripts that produce those files for one reason: regenerating a report must never
be able to change a number. On 25 Dec a regeneration moved the figure a verdict turned on
(`reports/researchdesk_trial.md`), and the lesson taken from it was that computation and rendering
should not live in the same command.
"""

from __future__ import annotations

import argparse
import json
import sys

from agentdoctor.data.third_split import write_lf
from agentdoctor.paths import REPORTS_DIR

REPORT_PATH = REPORTS_DIR / "third_dataset.md"


def _pct(x: float) -> str:
    return f"{100 * float(x):.1f}%"


def _pts(x: float) -> str:
    return f"{100 * float(x):+.2f}"


#: The low end of the pre-registered detectable effect (`reports/third_mde.md`, committed with
#: DEC-099 BEFORE any result existed). A point estimate below this is not something 280 runs can
#: establish, whatever its interval happens to do.
MDE_FLOOR_POINTS = 3.4


def _verdict(row: dict) -> str:
    """DEC-099's reading rule, applied mechanically — in THREE cases, not two.

    DEC-099 fixed that a CI containing zero reads as *underpowered*, never as "no effect". It did
    not anticipate the case this dataset actually produced: a CI that **barely excludes** zero
    while the point estimate sits **below** the detectable effect. Calling that "beats the control"
    would be true of the arithmetic and false of the evidence — a lower bound of +0.01 points is a
    hair's breadth from containing zero, and a +2.81-point effect is below the 3.4-point floor this
    test was powered to detect.

    So the third verdict applies the **pre-registered** detectable effect, not a standard invented
    after seeing the number: `reports/third_mde.md` was computed and committed with DEC-099 before
    any arm had run.
    """
    delta_points = 100 * row["delta"]
    if row["delta_high"] < 0:
        return "**worse than the control**"
    if row["delta_low"] <= 0:
        return "**underpowered** (CI contains zero)"
    if delta_points < MDE_FLOOR_POINTS:
        return (
            f"**not established** (CI excludes zero, but {delta_points:+.2f} is below the "
            f"{MDE_FLOOR_POINTS:.1f}-point detectable effect)"
        )
    return "**beats the control**"


def render(routing: dict, results: dict | None) -> str:
    lines: list[str] = []
    lines.append("# The third dataset: does the frozen router transfer to real tau2 failures?")
    lines.append("")
    lines.append(
        "**TrajErrBench, tau2-bench part, English edition — 400 real, human-labelled agent "
        "failures.** Source `THU-KEG/TrajDebug` at commit `5b04f98`, paper "
        "[arXiv:2608.06346](https://arxiv.org/abs/2608.06346). Every test, the choice rule, the "
        "measure and the stop condition were fixed in **DEC-099 and committed before the first "
        "paid call**; `reports/trajerrbench_check.md` has the free checks and "
        "`reports/third_mde.md` the detectable-effect calculation."
    )
    lines.append("")

    if results is None:
        lines.append("## Status: routing computed, labels still sealed")
        lines.append("")
        lines.append(
            "Every escalation decision below was computed **without reading a test label**. The "
            "280 test labels are sealed out of the database and will be opened once, by "
            "`agentdoctor third open`, only when every test input is present and the Test 3 "
            "router is frozen and tagged."
        )
        lines.append("")
    else:
        lines.append("## 0. The headline")
        lines.append("")
        rows = results["tests"]
        test1 = rows["test1_frozen_policy"]
        test3 = rows["test3_chosen"]
        base = results["baselines"]
        # `both_wrong_same_step` is routing-independent - it counts runs where BOTH models
        # are wrong on the SAME step - so either test's breakdown carries the same figure.
        first_breakdown = next(iter(rows.values()))["breakdown"]
        lines.append(
            f"On **{results['n_runs']} held-out runs**, grouped into task groups for every "
            "interval:"
        )
        lines.append("")
        lines.append(
            "| | escalation rate | accuracy | cost/run | **Δ vs rate-matched random** | verdict |"
        )
        lines.append("|---|---:|---:|---:|---:|---|")
        lines.append(
            f"| **Test 1** — frozen policy, applied unchanged | {_pct(test1['rate'])} | "
            f"{_pct(test1['accuracy'])} | ${test1['cost_per_run']:.6f} | "
            f"{_pts(test1['delta'])} [{_pts(test1['delta_low'])}, {_pts(test1['delta_high'])}] | "
            f"{_verdict(test1)} |"
        )
        lines.append(
            f"| **Test 3** — {test3['name']} | {_pct(test3['rate'])} | "
            f"{_pct(test3['accuracy'])} | ${test3['cost_per_run']:.6f} | "
            f"{_pts(test3['delta'])} [{_pts(test3['delta_low'])}, {_pts(test3['delta_high'])}] | "
            f"{_verdict(test3)} |"
        )
        lines.append(
            f"| always-cheap | 0.0% | {_pct(base['always_cheap']['accuracy'])} | "
            f"${base['always_cheap']['cost_per_run']:.6f} | — | — |"
        )
        lines.append(
            f"| always-strong | 100.0% | {_pct(base['always_strong']['accuracy'])} | "
            f"${base['always_strong']['cost_per_run']:.6f} | — | — |"
        )
        lines.append(
            f"| oracle (ceiling, not achievable) | — | {_pct(base['oracle']['accuracy'])} | "
            f"— | — | — |"
        )
        lines.append("")
        lines.append(
            "⚠️ **A CI containing zero is reported as *underpowered*, not as "
            "\"no effect\".** `reports/third_mde.md` puts the smallest detectable gain at "
            "**3.4–5.4 points** over 280 runs, recomputed on the real group sizes; an effect "
            "smaller than that cannot be separated from zero by this test however real it is."
        )
        lines.append("")
        lines.append("### What this says, in three sentences")
        lines.append("")
        lines.append(
            f"**1. The frozen router does not transfer.** It reaches "
            f"{_pct(test1['accuracy'])} where always-strong reaches "
            f"{_pct(base['always_strong']['accuracy'])}, at "
            f"{test1['cost_per_run'] / base['always_strong']['cost_per_run']:.0%} of "
            f"always-strong's cost — so it is both **less accurate and barely cheaper** — and its "
            f"routing adds {_pts(test1['delta'])} points over escalating the same number of runs "
            f"at random, with an interval that contains zero. **It is paying almost the full "
            f"price of the strong model for none of the benefit of choosing.** That is the Test A "
            f"finding reproduced on a completely disjoint set of real failures."
        )
        lines.append("")
        test3_share = test3["cost_per_run"] / base["always_strong"]["cost_per_run"]
        lines.append(
            f"**2. The new router is better but not established.** Candidate (a) gets "
            f"{_pct(test3['accuracy'])} at **{test3_share:.0%} "
            f"of always-strong's cost**, and its routing adds {_pts(test3['delta'])} points over a "
            f"rate-matched control — about ten times the frozen policy's point estimate. But "
            f"{_pts(test3['delta'])} is **below the {MDE_FLOOR_POINTS:.1f}-point effect this test "
            f"was powered to detect**, and its interval's lower bound of "
            f"{_pts(test3['delta_low'])} is a hair from zero. **280 runs cannot establish it.** "
            f"Under DEC-099 that is where this stops: there is no second candidate set and no "
            f"re-tuned threshold."
        )
        lines.append("")
        same_step = first_breakdown.get("both_wrong_same_step", 0)
        lines.append(
            f"**3. A third of the test set is unroutable in principle.** On **{same_step} of "
            f"{results['n_runs']} runs ({same_step / results['n_runs']:.0%}) both models blame "
            f"the same wrong step.** No router that works by comparing two models can help there, "
            f"and no threshold on either model's confidence can either — the two agree, "
            f"confidently, and are both wrong. That is the ceiling candidate (a) is working "
            f"under, and it is a property of the two models rather than of the router."
        )
        lines.append("")
        lines.append(
            "**Why Test 3's accuracy is *lower* than Test 1's while its Δ is higher, which looks "
            "contradictory and is not.** Δ is measured against a control escalating **at the same "
            "rate**. At 90% escalation the frozen policy is nearly always-strong, so its accuracy "
            "approaches always-strong's while its *choosing* is worth nothing; at 58% candidate "
            "(a) is making real choices and makes slightly better ones than chance. The two "
            "columns answer different questions: accuracy asks how good the answers are, Δ asks "
            "whether the router earned them."
        )
        lines.append("")

        lines.append("### The headline checked a second way")
        lines.append("")
        lines.append(
            "The main measure has a closed form — `Δ = e × (mean gain inside the escalated set − "
            "mean gain overall)` — and the report also recomputes it by **drawing the random "
            "control 2,000 times** and subtracting its mean accuracy. Two different arithmetics "
            "on the same data:"
        )
        lines.append("")
        lines.append("| test | closed form | by sampling the control | difference |")
        lines.append("|---|---:|---:|---:|")
        for key, row in rows.items():
            sampled = row["detail"]["delta_verified_by_sampling"]
            lines.append(
                f"| {key} | {_pts(row['delta'])} | {_pts(sampled)} | "
                f"{100 * abs(row['delta'] - sampled):.3f} pts |"
            )
        lines.append("")

        lines.append("## 1. Test 2 — the early-warning rule")
        lines.append("")
        early = results["early_warning"]
        lines.append(
            f"DEC-093 §(h)'s rule, at the two limits it fixed before this dataset existed. The "
            f"frozen policy escalates **{_pct(early['rate'])}** of the test set."
        )
        lines.append("")
        lines.append("| limit | threshold | fires? |")
        lines.append("|---|---:|---|")
        lines.append(
            f"| half-cost | {_pct(early['half_cost_limit'])} | "
            f"{'**YES**' if early['fires_half_cost'] else 'no'} |"
        )
        lines.append(
            f"| break-even | {_pct(early['break_even_limit'])} | "
            f"{'**YES**' if early['fires_break_even'] else 'no'} |"
        )
        lines.append("")

        lines.append("## 2. The failure breakdown")
        lines.append("")
        lines.append(
            "DEC-099's four failure categories, plus the cell where the router actually worked — "
            "a breakdown with no success row reads as a worse router than the data shows."
        )
        lines.append("")
        keys = [
            ("help_delivered", "escalated and it helped (cheap wrong, strong right)"),
            ("both_wrong", "both wrong (escalated, neither arm had it)"),
            ("missed_help", "missed help (not escalated, strong would have fixed it)"),
            ("wasted_escalation", "wasted escalation (cheap was already right)"),
            ("made_worse", "made worse (escalated, cheap right, strong wrong)"),
            ("not_escalated_cheap_right", "not escalated, cheap right (correct and free)"),
            ("not_escalated_both_wrong", "not escalated, both wrong"),
        ]
        header = " | ".join(f"{k}" for k, _ in rows.items())
        lines.append(f"| category | {header} |")
        lines.append("|---" + "|---:" * len(rows) + "|")
        for key, label in keys:
            cells = " | ".join(str(row["breakdown"].get(key, "—")) for row in rows.values())
            lines.append(f"| {label} | {cells} |")
        lines.append("")
        first = next(iter(rows.values()))
        lines.append(
            f"**The cheap arm alone is right on {first['breakdown']['cheap_alone_right']} of "
            f"{results['n_runs']} runs** and the strong arm on "
            f"{first['breakdown']['strong_alone_right']}. "
            f"**Both models blame the same wrong step on "
            f"{first['breakdown'].get('both_wrong_same_step', '—')} runs** — the figure DEC-099 "
            "asks for, and the one that bounds what any disagreement-based router can do: where "
            "two models agree on a wrong answer, no amount of comparing them can tell."
        )
        lines.append("")

    # --- Test 3's choice, always reported (it is computed on calibration, never on test)
    choice = routing["test3_choice"]
    lines.append("## 3. How Test 3's router was chosen — on calibration, by a rule fixed first")
    lines.append("")
    lines.append(
        f"Both candidates were scored on the **120 calibration runs** by the same main measure, "
        f"and DEC-099's choice rule was applied mechanically. **Winner: candidate "
        f"({choice['winner']})** — {choice['why']}."
    )
    lines.append("")
    lines.append("| candidate | escalation rate | Δ on calibration | 95% CI | cost/run |")
    lines.append("|---|---:|---:|---:|---:|")
    for key, label in (
        ("candidate_a", "(a) escalate iff the two cheap models disagree — 0 fitted parameters"),
        ("candidate_b", "(b) policy refitted on calibration, grouped out-of-fold CV"),
    ):
        row = choice[key]
        lines.append(
            f"| {label} | {_pct(row['rate'])} | {_pts(row['delta'])} | "
            f"[{_pts(row['delta_low'])}, {_pts(row['delta_high'])}] | "
            f"${row['cost_per_run']:.6f} |"
        )
    lines.append("")
    haiku = choice["haiku_usd_per_run"]
    lines.append(
        f"Candidate (a)'s cost includes **${haiku:.6f} a run for the second cheap model, charged "
        "on every run** — a disagreement needs both answers, so it is paid for on runs that are "
        "never escalated too. Leaving that out would make the candidate with an extra model call "
        "look like the cheap one."
        if haiku == haiku
        else "⚠️ Candidate (a)'s second-model cost could not be priced from the ledger and is "
        "reported as missing rather than as zero."
    )
    lines.append("")
    lines.append(
        "⚠️ **Candidate (b) is scored out-of-fold and candidate (a) directly, and that asymmetry "
        "is deliberate** (DEC-099 states it). (a) has no parameters to hold out; scoring (b) "
        "in-fold would set a fitted number against an unfitted one, which is the comparison that "
        "flatters the thing being tested."
    )
    lines.append("")

    lines.append("## 4. What these numbers cannot say")
    lines.append("")
    lines.append(
        "1. **One agent with tools and a simulated user — not a multi-agent team.** Every run has "
        "`n_agents = 1`, so the \"which agent\" half of failure attribution does not exist here "
        "and only step attribution is measured."
    )
    lines.append(
        "2. **The labels were produced with model-assisted pre-annotation, and the authors "
        "measured the anchoring.** Annotators saw pre-annotations from GPT-5.4, Gemini-3.1-Pro "
        "and Claude-Opus-4-6, each given the full trajectory, the gold task specification and the "
        "benchmark's own failure information. The paper's Table 4, **on this exact 400-run "
        "subset**: Gemini 3.1 Pro **76.8%**, Claude Opus 4.6 **64.5%**, GPT-5.4 **53.2%** exact "
        "match with the final human label. **The strongest anchoring points at Gemini, not "
        "Claude** — which is worth saying because the natural worry, with a Claude strong arm, "
        "runs the other way. The Claude-family concern is still real: 64.5% is far above chance. "
        "It is simply not the largest effect present."
    )
    lines.append(
        "3. **Those pre-annotators saw gold outcomes and failure details our arms never see**, so "
        "64.5–76.8% is not a ceiling our arms should be expected to approach."
    )
    lines.append(
        "4. **The English edition is not the edition the paper evaluates** (the source's own "
        "`data/README.md`), so no number here is comparable with the paper's, and none is "
        "compared."
    )
    lines.append(
        "5. **100 of 400 runs exceed the prompt cap and lose context** (median 10 steps dropped, "
        "max 43). Both arms see the same trimmed view, so cheap-against-strong stays "
        "like-for-like, but absolute accuracy is bounded by it."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    routing = json.loads((REPORTS_DIR / "third_routing.json").read_text(encoding="utf-8"))
    results_path = REPORTS_DIR / "third_results.json"
    results = (
        json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else None
    )
    report = render(routing, results)
    if args.write:
        write_lf(REPORT_PATH, report)
        print(f"wrote {REPORT_PATH}")
    else:
        sys.stdout.write(
            report.encode("utf-8", "replace").decode(sys.stdout.encoding or "utf-8", "replace")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
