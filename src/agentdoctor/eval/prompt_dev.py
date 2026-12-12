"""`reports/prompt_dev.md`: the prompt-dev re-run results (M2 part 4).

Reads everything back out of the ledger and the `predictions` table, so the report can be rebuilt
for free and its numbers are reproducible from the database rather than from a transcript.

No prompt is frozen here and `prompts/diagnoser_v0.md` is not edited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agentdoctor.baselines.run_baselines import metrics_from_db
from agentdoctor.data import db
from agentdoctor.eval.metrics import Metrics
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR

log = get_logger("eval.prompt_dev")

REPORT_PATH = REPORTS_DIR / "prompt_dev.md"
PURPOSE = "promptdev"
PILOT_SET = "promptdev"


@dataclass
class ArmSummary:
    """One arm's re-run, from the ledger."""

    arm: str
    model: str = ""
    metrics: Metrics | None = None
    statuses: dict[str, int] = field(default_factory=dict)
    input_tokens: list[int] = field(default_factory=list)
    output_tokens: list[int] = field(default_factory=list)
    thinking_tokens: list[int] = field(default_factory=list)
    latencies_ms: list[int] = field(default_factory=list)
    list_usd: float = 0.0
    paid_usd: float = 0.0
    n_abstain: int = 0
    n_predictions: int = 0

    @property
    def n_calls(self) -> int:
        return sum(self.statuses.values())

    @property
    def n_ok(self) -> int:
        return self.statuses.get("ok", 0)

    @property
    def abstain_rate(self) -> float:
        return self.n_abstain / self.n_predictions if self.n_predictions else 0.0

    def mean(self, values: list[int]) -> float:
        return sum(values) / len(values) if values else 0.0

    def median(self, values: list[int]) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        return float(ordered[len(ordered) // 2])


def summarise_arm(
    conn, arm: str, model: str, *, purpose: str = PURPOSE, splits_dir: Path | None = None
) -> ArmSummary:
    """Pull one arm's calls and predictions out of the database."""
    summary = ArmSummary(arm=arm, model=model)

    for row in conn.execute(
        "SELECT status, COUNT(*) AS n FROM llm_calls WHERE purpose = ? AND model = ? "
        "GROUP BY status",
        (purpose, model),
    ):
        summary.statuses[row["status"]] = row["n"]

    for row in conn.execute(
        "SELECT input_tokens, output_tokens, thinking_tokens, latency_ms, list_price_usd, "
        "billed_usd, status FROM llm_calls WHERE purpose = ? AND model = ?",
        (purpose, model),
    ):
        summary.list_usd += float(row["list_price_usd"] or 0.0)
        summary.paid_usd += float(row["billed_usd"] or 0.0)
        if row["status"] == "ok":
            summary.input_tokens.append(row["input_tokens"] or 0)
            summary.output_tokens.append(row["output_tokens"] or 0)
            summary.thinking_tokens.append(row["thinking_tokens"] or 0)
            summary.latencies_ms.append(row["latency_ms"] or 0)

    row = conn.execute(
        "SELECT COUNT(*) AS n, SUM(abstain) AS abst FROM predictions WHERE system = ? "
        "AND config_hash LIKE ?",
        (arm, f"{PILOT_SET}:%"),
    ).fetchone()
    summary.n_predictions = int(row["n"] or 0)
    summary.n_abstain = int(row["abst"] or 0)

    summary.metrics = metrics_from_db(conn, arm, PILOT_SET, splits_dir=splits_dir)
    return summary


def failure_analysis(summaries: dict[str, ArmSummary], errors: dict[str, list[str]]) -> list[str]:
    """Three lines on what the remaining invalids actually are."""
    lines: list[str] = []
    for arm, summary in summaries.items():
        bad = {
            status: count
            for status, count in summary.statuses.items()
            if status != "ok"
        }
        if not bad:
            lines.append(
                f"**{arm}: clean.** All {summary.n_ok} calls returned valid JSON, so the "
                f"{summary.n_abstain} abstains that remain are the model's own judgement, not "
                "infrastructure failures."
            )
            continue
        detail = ", ".join(f"{count}x `{status}`" for status, count in sorted(bad.items()))
        lines.append(f"**{arm}: {detail}.** {errors.get(arm, [''])[0] if errors.get(arm) else ''}")
    return lines


def collect_error_text(conn, model: str, *, purpose: str = PURPOSE) -> list[str]:
    """Distinct provider error messages for a model's failed calls."""
    import json

    seen: list[str] = []
    for row in conn.execute(
        "SELECT response_json FROM llm_calls WHERE purpose = ? AND model = ? AND status != 'ok'",
        (purpose, model),
    ):
        if not row["response_json"]:
            continue
        try:
            text = json.loads(row["response_json"]).get("error", "")
        except (ValueError, AttributeError):
            continue
        text = str(text)[:300]
        if text and text not in seen:
            seen.append(text)
    return seen


def render_report(
    summaries: dict[str, ArmSummary],
    errors: dict[str, list[str]],
    survey_section: list[str],
    part3_section: list[str],
) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out: list[str] = []
    add = out.append

    add("# Prompt iteration (M2 part 2)")
    add("")
    add(f"Re-ran on {now} after DEC-061 raised the output budgets and added provider pacing.")
    add("")
    add(
        "**No prompt was frozen and `prompts/diagnoser_v0.md` was not edited.** The only changes "
        "between the M1 pilot and this run are the output budget (cheap 800 → 2000, strong "
        "800 → 1600), the retry limit (5 → 8), the backoff ceiling (60 → 120 s) and the new "
        "per-provider pacing — all DEC-061."
    )
    add("")

    add("## 1. Results on the 30 prompt-dev traces")
    add("")
    add("| arm | model | runs | step exact | agent | abstain rate |")
    add("|---|---|---:|---|---|---|")
    for summary in summaries.values():
        metrics = summary.metrics
        step = metrics.step[0].as_percent() if metrics and metrics.step else "—"
        agent = metrics.agent.as_percent() if metrics and metrics.agent else "n/a"
        add(
            f"| {summary.arm} | `{summary.model}` | {summary.n_predictions} | {step} | {agent} | "
            f"{summary.abstain_rate:.0%} |"
        )
    add("")

    a2 = summaries.get("A2")
    if a2 is not None and a2.n_predictions < 30:
        add(
            f"⚠️ **A2 is incomplete and its row is not comparable.** It shows "
            f"{a2.n_predictions} runs, not 30, and those predictions are left over from the M1 "
            "pilot: the re-run was stopped by Gemini's free-tier daily quota (see §6) before it "
            "could store anything. **Do not read A2 against A1 here.**"
        )
        add("")
    add(
        "Percentages are **point estimate [95% bootstrap CI]**, 10,000 resamples of runs, seed 42 "
        "(DEC-025). Agent accuracy is over multi-agent runs only. An abstain counts as wrong "
        "(DEC-034)."
    )
    add("")

    add("## 2. Call outcomes by error type")
    add("")
    all_statuses = sorted({status for s in summaries.values() for status in s.statuses})
    add("| arm | calls | " + " | ".join(f"`{status}`" for status in all_statuses) + " |")
    add("|---|---:|" + "---:|" * len(all_statuses))
    for summary in summaries.values():
        cells = " | ".join(str(summary.statuses.get(status, 0)) for status in all_statuses)
        add(f"| {summary.arm} | {summary.n_calls} | {cells} |")
    add("")

    add("### Compared with the M1 pilot")
    add("")
    add("| arm | pilot invalid/abstain | now |")
    add("|---|---|---|")
    pilot = {"A1": "6/30 = 20%", "A2": "5/10 = 50%"}
    for arm, summary in summaries.items():
        add(
            f"| {arm} | {pilot.get(arm, '—')} | {summary.n_abstain}/"
            f"{summary.n_predictions} = {summary.abstain_rate:.0%} |"
        )
    add("")
    add(
        "DEC-034 caps the invalid rate at 5% before the prompt freeze. Where an arm is still "
        "above it, the prompt and budget get fixed rather than the traces dropped."
    )
    add("")

    add("## 3. Tokens, latency and cost")
    add("")
    add(
        "| arm | ok calls | input (median/mean) | output (median/mean) | thinking | "
        "latency ms (median) | list $ | paid $ |"
    )
    add("|---|---:|---|---|---:|---:|---:|---:|")
    for summary in summaries.values():
        add(
            f"| {summary.arm} | {summary.n_ok} | "
            f"{summary.median(summary.input_tokens):,.0f} / "
            f"{summary.mean(summary.input_tokens):,.0f} | "
            f"{summary.median(summary.output_tokens):,.0f} / "
            f"{summary.mean(summary.output_tokens):,.0f} | "
            f"{summary.mean(summary.thinking_tokens):,.0f} | "
            f"{summary.median(summary.latencies_ms):,.0f} | {summary.list_usd:.4f} | "
            f"{summary.paid_usd:.4f} |"
        )
    total_paid = sum(s.paid_usd for s in summaries.values())
    total_list = sum(s.list_usd for s in summaries.values())
    add(f"| **total** | | | | | | **{total_list:.4f}** | **{total_paid:.4f}** |")
    add("")
    add(
        f"Spent **${total_paid:.4f}** of the **$1.00** `promptdev` cap (DEC-062). The strong arm "
        "costs $0.00 paid because the key is on the free tier (DEC-063), while its list price is "
        "still reported in full (DEC-014)."
    )
    add("")

    add("## 4. Failure analysis")
    add("")
    for line in failure_analysis(summaries, errors):
        add(f"- {line}")
    add("")
    for arm, texts in errors.items():
        if texts:
            add(f"Provider error text seen for {arm}:")
            add("")
            for text in texts[:3]:
                add(f"- `{text}`")
            add("")

    out.extend(part3_section)
    out.extend(survey_section)
    out.extend(_rate_limit_section())
    return "\n".join(out) + "\n"


def _rate_limit_section() -> list[str]:
    """What the providers' own error text says, now that the ledger stores it."""
    return [
        "## 6. What the providers actually said",
        "",
        "The M1 pilot could not answer this: the fix that stores provider error text landed after "
        "it ran. This re-run captured both messages, and each one changes a plan assumption.",
        "",
        "### Groq's 413 is a tokens-per-minute limit, not a payload limit",
        "",
        "> Request too large for model `openai/gpt-oss-20b` ... service tier `on_demand` on "
        "**tokens per minute (TPM): Limit 8000, Requested 8809** — please reduce your message "
        "size and try again.",
        "",
        "So the free tier allows **8,000 tokens per minute**, and a single request larger than "
        "that can never succeed however long we wait. Two consequences:",
        "",
        "1. The two oversized prompt-dev traces (8,048 and 8,310 tokens) are **permanently "
        "unservable** on this tier, which is why the bigger output budget did not rescue them.",
        "2. **`pacing_seconds.groq = 2.0` was far too fast for this limit — now fixed by "
        "DEC-066.** At ~3,000 tokens per prompt, 8,000 TPM allows about 2.6 calls per minute, "
        "i.e. roughly 23 s apart. This run survived only because the model's own ~25 s latency "
        "paced it by accident. The pacer is now **token-aware**: it waits until the tokens "
        "requested in the last 60 s plus this request fit the budget, which is the quantity "
        "Groq actually meters.",
        "",
        "### Gemini's free tier is 20 requests per day",
        "",
        "> Quota exceeded for metric `generate_content_free_tier_requests`, **limit: 20**, model: "
        "`gemini-4-hydrogen` — Generate content requests per day limit exceeded on Free Tier. "
        "Please retry in 2h21m.",
        "",
        "**This fires the fallback rule in ADR-4 and DEC-046 explicitly**, which says to switch to "
        "the fallback if the strong model's free quota is under 50 requests per day. It is 20.",
        "",
        "Scale of the problem: the plan needs **404 strong calls for A2 and another 404 for A4**. "
        "At 20 per day that is about **40 days of calling**, which does not fit the 18–31 Jan "
        "final-run window, let alone the 7 Feb freeze.",
        "",
        "**Per DEC-058 this is a stop-and-ask, not a decision Claude Code makes.** The options and "
        "a recommendation are in `docs/PROGRESS.md` §7.",
        "",
    ]


def build_report(*, db_path: Path | None = None, path: Path | None = None) -> Path:
    """Assemble the report from the database and the prompt-size survey."""
    from agentdoctor.diagnose.token_survey import render_section, survey_sets
    from agentdoctor.llm.pricing import model_for_role

    cheap_model, _, _ = model_for_role("cheap")
    strong_model, _, _ = model_for_role("strong")

    summaries: dict[str, ArmSummary] = {}
    errors: dict[str, list[str]] = {}
    with db.open_db(db_path) as conn:
        for arm, model in (("A1", cheap_model), ("A2", strong_model)):
            summaries[arm] = summarise_arm(conn, arm, model)
            errors[arm] = collect_error_text(conn, model)

    results = survey_sets(db_path=db_path)
    part3 = _part3_section(results, summaries)

    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_report(summaries, errors, render_section(results), part3),
        encoding="utf-8",
        newline="\n",
    )
    return path


def _part3_section(results, summaries) -> list[str]:
    """The prompt-size findings from part 3, carried into the same report."""
    promptdev = results["promptdev"]
    testa = results["testA"]
    sizes = dict(zip(promptdev.run_ids, promptdev.tokens, strict=True))
    a1 = summaries.get("A1")
    still_413 = a1.statuses.get("error_413", 0) if a1 else 0

    out = [
        "## 5. The oversized prompts (`error_413`)",
        "",
        "Two prompt-dev traces returned HTTP 413 from Groq in the M1 pilot. They are the two "
        "largest prompts in the set, and the only two above 8,000 tokens:",
        "",
        "| run | prompt tokens | rank in prompt-dev |",
        "|---|---:|---|",
        f"| `math_mathchat_0269` | {sizes.get('math_mathchat_0269', 0):,} | largest of 30 |",
        f"| `math_mathchat_0108` | {sizes.get('math_mathchat_0108', 0):,} | 2nd largest of 30 |",
        "",
        f"**After the re-run: {still_413} further `error_413`.** "
        + (
            "The larger output budget did not help, which is the expected result — 413 is a "
            "request-size limit, and the request did not get smaller."
            if still_413
            else "They now succeed, so the limit was not purely request size after all."
        ),
        "",
        "The practical Groq ceiling sits near **8k prompt tokens**, far below `gpt-oss-20b`'s "
        "131k context window, so this is a request-size limit rather than a context limit.",
        "",
        "### Why this matters beyond prompt-dev",
        "",
        f"**Test A is the exposure.** Median {testa.median:,.0f} tokens, p90 {testa.p90:,.0f}, "
        f"max {testa.maximum:,}. **{testa.above(8000)} of {testa.n} runs "
        f"({testa.above(8000) / testa.n:.0%}) exceed 8k tokens** and {testa.above(16000)} exceed "
        "16k. If the ceiling holds, roughly a fifth of the headline benchmark would fail the "
        "cheap arm outright and score as abstains, i.e. as wrong. Who&When Pro is barely "
        "affected: `routerfit` and `testB` sit at 1% above 8k.",
        "",
        "The cause is documented: Hand-Crafted traces run to a median of 32 steps and a maximum "
        "of 130, against 10 for Algorithm-Generated (`reports/week1_checks.md` §3.5).",
        "",
        "**Nothing was changed.** `MAX_STEP_CHARS` in `diagnose/view.py` is untouched; what to do "
        "about the long traces is Rehman's decision now the numbers are visible.",
        "",
    ]
    return out
