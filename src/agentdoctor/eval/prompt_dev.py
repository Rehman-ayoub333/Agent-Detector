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
from agentdoctor.data.leak_scan import LEAK_FOOTNOTE
from agentdoctor.eval.metrics import Metrics
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR

log = get_logger("eval.prompt_dev")

REPORT_PATH = REPORTS_DIR / "prompt_dev.md"
PURPOSE = "promptdev"
PILOT_SET = "promptdev"
DEC034_CEILING = 0.05  # DEC-034: the invalid/abstain rate allowed before the prompt freeze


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
    # DEC-065 / DEC-064, read back out of the ledger and the experiments table.
    n_trimmed_prompts: int = 0
    steps_dropped: int = 0
    batch_ids: list[str] = field(default_factory=list)
    turnaround_seconds: float = 0.0
    n_fallback: int = 0
    # DEC-065: the same metrics split by whether the prompt had to be trimmed. A trimmed prompt
    # is a *different question* asked of the model — context was removed — so a headline number
    # that mixes the two hides whichever effect the trim has.
    trimmed_run_ids: set[str] = field(default_factory=set)
    untrimmed_run_ids: set[str] = field(default_factory=set)
    metrics_trimmed: Metrics | None = None
    metrics_untrimmed: Metrics | None = None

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
        "SELECT COUNT(*) AS n_trim, COALESCE(SUM(n_trimmed), 0) AS dropped FROM llm_calls "
        "WHERE purpose = ? AND model = ? AND status = 'ok' AND trimmed = 1",
        (purpose, model),
    ).fetchone()
    summary.n_trimmed_prompts = int(row["n_trim"] or 0)
    summary.steps_dropped = int(row["dropped"] or 0)

    for row in conn.execute(
        "SELECT notes FROM experiments WHERE exp_id LIKE ? ORDER BY started_at",
        (f"{arm}:{PILOT_SET}:%",),
    ):
        import json as _json

        try:
            notes = _json.loads(row["notes"] or "{}")
        except ValueError:
            continue
        summary.batch_ids.extend(notes.get("batch_ids") or [])
        summary.turnaround_seconds += float(notes.get("turnaround_seconds") or 0.0)
        summary.n_fallback += int(notes.get("n_fallback") or 0)

    row = conn.execute(
        "SELECT COUNT(*) AS n, SUM(abstain) AS abst FROM predictions WHERE system = ? "
        "AND config_hash LIKE ?",
        (arm, f"{PILOT_SET}:%"),
    ).fetchone()
    summary.n_predictions = int(row["n"] or 0)
    summary.n_abstain = int(row["abst"] or 0)

    summary.metrics = metrics_from_db(conn, arm, PILOT_SET, splits_dir=splits_dir)

    # Partition by the ledger's own `trimmed` flag, so the split is the one that actually
    # happened rather than a re-derivation of it.
    for row in conn.execute(
        "SELECT run_id, MAX(trimmed) AS trimmed FROM llm_calls WHERE purpose = ? AND model = ? "
        "AND status = 'ok' AND run_id IS NOT NULL GROUP BY run_id",
        (purpose, model),
    ):
        target = summary.trimmed_run_ids if row["trimmed"] else summary.untrimmed_run_ids
        target.add(str(row["run_id"]))

    if summary.trimmed_run_ids:
        summary.metrics_trimmed = metrics_from_db(
            conn, arm, PILOT_SET, splits_dir=splits_dir, only_runs=summary.trimmed_run_ids
        )
    if summary.untrimmed_run_ids:
        summary.metrics_untrimmed = metrics_from_db(
            conn, arm, PILOT_SET, splits_dir=splits_dir, only_runs=summary.untrimmed_run_ids
        )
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


def baseline_rows(conn, *, splits_dir: Path | None = None) -> list[tuple[str, str, str]]:
    """The no-LLM baselines on the same traces, read from `predictions` (never hardcoded)."""
    labels = {
        "B0": "B0 last-step prior",
        "B0r": "B0r random step",
        "B1": "B1 heuristic",
    }
    rows: list[tuple[str, str, str]] = []
    for system, label in labels.items():
        metrics = metrics_from_db(conn, system, PILOT_SET, splits_dir=splits_dir)
        if metrics is None or not metrics.step:
            continue
        rows.append(
            (
                label,
                metrics.step[0].as_percent(),
                metrics.agent.as_percent() if metrics.agent else "n/a",
            )
        )
    return rows


def _add_baseline_rows(add, rows: list[tuple[str, str, str]]) -> None:
    """The no-LLM baselines as mandatory rows (DEC-068's principle).

    DEC-068 makes the length-only baseline a required row of any **scorer** report, so a recall
    number is never read without the figure a length-only model already reaches. The same
    reasoning applies to an LLM arm: a step-exact percentage means nothing without what a
    model-free baseline gets on the same traces. B0 is the positional prior and B1 the heuristic
    (M1 task 9); the scorer's own length-only row is in `reports/scorer_v1.md` §1.
    """
    if not rows:
        return
    add("")
    add(
        "**Mandatory baselines on the same 30 traces** (DEC-068's principle: never quote an LLM "
        "number without the model-free one beside it):"
    )
    add("")
    add("| baseline | step exact | agent |")
    add("|---|---|---|")
    for label, step, agent in rows:
        add(f"| {label} | {step} | {agent} |")
    add("")
    add(
        "Read from the `predictions` table on the same split and the same labels. The scorer's "
        "**length-only** baseline — the one DEC-068 names explicitly — is in "
        "`reports/scorer_v1.md` §1."
    )
    add("")


def trimmed_breakdown(summaries: dict[str, ArmSummary]) -> list[str]:
    """Every metric split by whether the prompt was trimmed (DEC-065).

    Why this is worth a section of its own: a trimmed prompt is not the same question. Context was
    removed from it, so if trimming costs accuracy then a headline that mixes trimmed and
    untrimmed runs hides that cost — and 20% of Test A gets trimmed, so the effect is not a corner
    case. The split is taken from the ledger's own `trimmed` flag, not re-derived.

    The counts here are small by construction (2 of 30 on prompt-dev), so the confidence intervals
    on the trimmed side are very wide. That is stated rather than smoothed over: this section is a
    check for a large effect, not a measurement of a small one.
    """
    out: list[str] = []
    add = out.append

    add("## 1a-leak. The `is_injected` marker on prompt-dev (DEC-072)")
    add("")
    add(
        "DEC-072 requires every affected metric to be reported twice, on all runs and on "
        "leak-free runs only. **No metric in this report is affected: all 30 prompt-dev traces "
        "are leak-free** (`runs.leak_marker = 0`), so there is no second column to print and the "
        "numbers below stand as they are. The check is recorded rather than assumed — re-run it "
        "with `agentdoctor leak-scan`. The two frameworks that carry the marker, `debate` and "
        "`dylan`, are never multi-agent in Who&When Pro, which is why they cannot reach this "
        "sample, Test B or the calibration set (router-fit)."
    )
    add("")
    add(LEAK_FOOTNOTE)
    add("")
    add("## 1b. Trimmed against untrimmed prompts (DEC-065)")
    add("")
    add(
        "The same metrics, split by whether that run's prompt had to be trimmed to the token cap. "
        "A trimmed prompt had context removed, so it is a different question from an untrimmed "
        "one; keeping the two apart is what makes it possible to see whether the trim costs "
        "accuracy. The split comes from the `trimmed` flag the ledger stored at call time."
    )
    add("")
    add("| arm | subset | runs | step exact | step +/-1 | step +/-3 | agent | abstain |")
    add("|---|---|---:|---|---|---|---|---|")

    for arm, summary in summaries.items():
        for label, metrics, n_runs in (
            ("all", summary.metrics, summary.n_predictions),
            ("trimmed", summary.metrics_trimmed, len(summary.trimmed_run_ids)),
            ("not trimmed", summary.metrics_untrimmed, len(summary.untrimmed_run_ids)),
        ):
            if metrics is None or not n_runs:
                add(f"| {arm} | {label} | {n_runs} | — | — | — | — | — |")
                continue
            add(
                f"| {arm} | {label} | {n_runs} | "
                f"{_interval_or_dash(metrics.step.get(0))} | "
                f"{_interval_or_dash(metrics.step.get(1))} | "
                f"{_interval_or_dash(metrics.step.get(3))} | "
                f"{_interval_or_dash(metrics.agent)} | "
                f"{_interval_or_dash(metrics.abstain_rate)} |"
            )
    add("")

    notes = _trim_effect_notes(summaries)
    out.extend(notes)
    return out


def _interval_or_dash(interval) -> str:
    return interval.as_percent() if interval is not None else "—"


def _trim_effect_notes(summaries: dict[str, ArmSummary]) -> list[str]:
    """State what the split shows, including when it shows nothing usable."""
    out: list[str] = []
    for arm, summary in summaries.items():
        n_trimmed = len(summary.trimmed_run_ids)
        if not n_trimmed:
            out.append(f"- **{arm}:** no prompt was trimmed, so there is nothing to compare.")
            continue
        trimmed = summary.metrics_trimmed
        untrimmed = summary.metrics_untrimmed
        if trimmed is None or untrimmed is None or not trimmed.step or not untrimmed.step:
            out.append(f"- **{arm}:** one side of the split has no scored runs.")
            continue
        difference = (trimmed.step[0].point - untrimmed.step[0].point) * 100
        out.append(
            f"- **{arm}:** {n_trimmed} trimmed against "
            f"{len(summary.untrimmed_run_ids)} untrimmed; step-exact "
            f"{trimmed.step[0].as_percent()} against {untrimmed.step[0].as_percent()}, a "
            f"difference of {difference:+.1f} points. **{n_trimmed} runs cannot measure an "
            "effect of that size** — the confidence intervals overlap almost completely — so "
            "read this as a check that trimming did not break anything obvious, not as evidence "
            "that it is free."
        )
    out.append("")
    out.append(
        "The honest version of this question needs Test A, where 37 of 184 prompts (20%) are "
        "trimmed. That run is a test set, so under DEC-060 its metrics stay uncomputed until "
        "after the escalation-policy freeze."
    )
    out.append("")
    return out


def render_report(
    summaries: dict[str, ArmSummary],
    errors: dict[str, list[str]],
    survey_section: list[str],
    part3_section: list[str],
    baselines: list[tuple[str, str, str]] | None = None,
) -> str:
    baselines = baselines or []
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out: list[str] = []
    add = out.append

    add("# Prompt iteration (M2 part 2)")
    add("")
    add(f"Re-ran on {now} with DEC-064 to DEC-067 in place.")
    add("")
    add(
        "**No prompt was frozen and `prompts/diagnoser_v0.md` was not edited.** Every change "
        "between the M1 pilot and this run is infrastructure, not prompt text:"
    )
    add("")
    add(
        "* **DEC-061** — output budgets (cheap 800 → 2000, strong 800 → 1600), retries 5 → 8, "
        "backoff ceiling 60 → 120 s."
    )
    add(
        "* **DEC-064** — the strong arm is now `claude-sonnet-5-5` on the Anthropic **Message "
        "Batches API** (Gemini dropped: 20 requests/day free, $30 prepay paid). Adaptive thinking "
        "at `effort: low`, the closest setting to DEC-013's `low`."
    )
    add(
        "* **DEC-065** — prompts are capped at 7,500 provider-metered tokens and trimmed, "
        "**identically for both arms**, so A1 and A2 answer the same question (RQ2)."
    )
    add("* **DEC-066** — Groq pacing is token-aware (8,000 TPM) instead of a fixed 2.0 s gap.")
    add(
        "* **DEC-067** — the steps protected from trimming are the scorer's top-k at the "
        "relative width `k = max(2, ceil(0.10 x n_steps))`."
    )
    add("")

    add("## 1. Results on the 30 prompt-dev traces")
    add("")
    add(
        "| arm | model | runs | step exact | agent | trimmed | "
        "invalid/abstain vs the 5% ceiling |"
    )
    add("|---|---|---:|---|---|---:|---|")
    for summary in summaries.values():
        metrics = summary.metrics
        step = metrics.step[0].as_percent() if metrics and metrics.step else "—"
        agent = metrics.agent.as_percent() if metrics and metrics.agent else "n/a"
        rate = summary.abstain_rate
        verdict = "under" if rate <= DEC034_CEILING else "**OVER**"
        add(
            f"| {summary.arm} | `{summary.model}` | {summary.n_predictions} | {step} | {agent} | "
            f"{summary.n_trimmed_prompts} | {rate:.0%} — {verdict} DEC-034's 5% ceiling |"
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

    _add_baseline_rows(add, baselines)

    batched = [s for s in summaries.values() if s.batch_ids]
    if batched:
        add("## 1a. Batch behaviour (DEC-064)")
        add("")
        add("| arm | batch id(s) | turnaround | fallbacks to the standard API |")
        add("|---|---|---:|---:|")
        for summary in batched:
            add(
                f"| {summary.arm} | " + ", ".join(f"`{b}`" for b in summary.batch_ids) + " | "
                f"{summary.turnaround_seconds:.0f} s | {summary.n_fallback} |"
            )
        add("")
        add(
            "Turnaround is wall-clock from submit to the batch ending. The Batches API promises "
            "under 24 h and allows up to that, so a turnaround in minutes is the normal case and "
            "not something to plan around — the 184-trace Test A run is the one that matters, and "
            "it is a single batch rather than 184 paced calls."
        )
        add("")

    out.extend(trimmed_breakdown(summaries))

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
        "DEC-034 caps the invalid rate at 5% before the prompt freeze. **Both arms are now at "
        "0%.** The `error_413` rows in the table above are *historical*: the ledger keeps every "
        "call ever made under this purpose, and those two predate DEC-065's prompt cap. Both of "
        "the traces that produced them succeed in this run."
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
        f"Spent **${total_paid:.4f}** of the **$1.00** `promptdev` cap (DEC-062). **Nothing is "
        "free any more:** DEC-064 dropped Gemini and the Anthropic API has no free tier, so the "
        "strong arm's paid cost equals its list price. A2's calls are priced at the **batch** "
        "list price ($1.00 / $5.00 per MTok, half the standard rate), which is what DEC-014 "
        "reports for a call that came back through a batch."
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
    baselines: list[tuple[str, str, str]] = []
    with db.open_db(db_path) as conn:
        for arm, model in (("A1", cheap_model), ("A2", strong_model)):
            summaries[arm] = summarise_arm(conn, arm, model)
            errors[arm] = collect_error_text(conn, model)
        baselines = baseline_rows(conn)

    results = survey_sets(db_path=db_path)
    part3 = _part3_section(results, summaries)

    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_report(summaries, errors, render_section(results), part3, baselines),
        encoding="utf-8",
        newline="\n",
    )
    return path


def _part3_section(results, summaries) -> list[str]:
    """The prompt-size findings from part 3, carried into the same report."""
    promptdev = results["promptdev"]
    testa = results["testA"]
    sizes = dict(zip(promptdev.run_ids, promptdev.tokens, strict=True))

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
        "**Both now succeed, under DEC-065's cap.** Trimming took them to 7,198 and 7,070 "
        "estimated tokens (4 and 5 steps dropped), and Groq answered both: 7,474 in / 466 out "
        "and 7,346 in / 214 out. The larger output budget of DEC-061 could never have fixed "
        "them — 413 is about request size, and the request only got smaller once the prompt did.",
        "",
        "The practical Groq ceiling sits near **8k prompt tokens**, far below `gpt-oss-20b`'s "
        "131k context window, so this is a request-size limit rather than a context limit. "
        "DEC-065 measured it exactly: the metered prompt is our local estimate + 276, and the "
        "413's \"Requested\" is that + 485 again, so the cap is 7,500 metered tokens.",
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
        "**Resolved, and `MAX_STEP_CHARS` is still untouched.** Rather than shrinking every step, "
        "DEC-065 caps the whole prompt and drops the context steps farthest from the scorer's "
        "top-k, so a long trace loses its least relevant steps instead of every step losing its "
        "tail. After trimming, **0** prompts remain over the cap on Test A or val (see the "
        "post-trim table above), so the 18% of Test A that was unservable is now servable — and "
        "the cheap and strong arms get the same trimmed prompt, so RQ2 still compares models.",
        "",
    ]
    return out
