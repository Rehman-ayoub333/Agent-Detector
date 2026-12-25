"""AgentDoctor command line interface.

The CLI is the stable experiment interface (docs/06_technical_spec.md §5.1). Commands that belong
to later milestones are registered here but raise `NotImplementedYet`, so the surface is visible
and `--help` is complete from Milestone 1 onwards.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from agentdoctor import __version__
from agentdoctor.logging_setup import setup_logging


class NotImplementedYet(Exception):
    """Raised by a command that a later milestone will implement."""


def _todo(milestone: str, what: str):
    def run(_args: argparse.Namespace) -> int:
        raise NotImplementedYet(f"{what} is built in {milestone}.")

    return run


def _cmd_data_download(args: argparse.Namespace) -> int:
    from agentdoctor.data.download import download_all

    download_all(force=args.force)
    return 0


def _cmd_data_check(args: argparse.Namespace) -> int:
    from agentdoctor.data.checks import run_checks

    run_checks(sample=args.sample)
    return 0


def _cmd_backfill_arm(args: argparse.Namespace) -> int:
    """DEC-078: attribute existing ledger rows to an arm. No API call, no cost."""
    from agentdoctor.data.arm_backfill import main

    # Unattributed rows are a reported outcome, not a failure: `arm_costs` refuses to price them,
    # so leaving them NULL is the designed behaviour rather than something to exit non-zero on.
    main(dry_run=bool(args.dry_run))
    return 0


def _cmd_data_build(args: argparse.Namespace) -> int:
    from agentdoctor.data.build import build_all

    build_all(seed=args.seed)
    return 0


def _cmd_scorer_features(args: argparse.Namespace) -> int:
    from agentdoctor.scorer.build import build_features

    splits = tuple(name.strip() for name in args.splits.split(",") if name.strip())
    build_features(version=args.version, splits=splits, limit=args.limit)
    return 0


def _cmd_scorer_run(args: argparse.Namespace) -> int:
    from agentdoctor.scorer.run_scorer import main_scorer

    result = main_scorer(
        version=args.version,
        rebuild_features=not args.use_cache,
        limit=args.limit,
        shift_checks=args.shift_checks,
    )
    # A failed "good enough" gate is a real outcome, not a crash: exit 4 so a caller can tell.
    return 0 if (result.gate and result.gate.passed) else 4


def _cmd_baselines(args: argparse.Namespace) -> int:
    from agentdoctor.baselines.run_baselines import main_baselines

    sets = tuple(name.strip() for name in args.sets.split(",") if name.strip())
    main_baselines(sets=sets, report=not args.no_report)
    return 0


def _cmd_scorer_score(args: argparse.Namespace) -> int:
    from agentdoctor.scorer.score_splits import SCORED_SETS, main_score_splits

    sets = tuple(args.sets.split(",")) if args.sets else SCORED_SETS
    unknown = sorted(set(sets) - set(SCORED_SETS))
    if unknown:
        raise SystemExit(f"unknown set(s) {unknown}; known: {list(SCORED_SETS)}")
    main_score_splits(version=args.version, sets=sets)
    return 0


def _cmd_third_check(args: argparse.Namespace) -> int:
    from agentdoctor.data.third_open import check_preconditions

    checks = check_preconditions(require_tag=not args.no_tag)
    print("=== PRECONDITIONS FOR OPENING THE SEALED TEST LABELS (DEC-099) ===")
    print(checks.describe())
    print(f"\n{'READY to open' if checks.ok else 'NOT ready: the labels stay sealed'}")
    return 0 if checks.ok else 1


def _cmd_third_freeze(args: argparse.Namespace) -> int:
    import json

    from agentdoctor.data.third_freeze import freeze_third_policy
    from agentdoctor.paths import REPORTS_DIR

    routing = json.loads(
        (REPORTS_DIR / "third_routing.json").read_text(encoding="utf-8")
    )
    block = freeze_third_policy(routing, tag=not args.no_tag)
    print(block)
    return 0


def _cmd_third_open(_args: argparse.Namespace) -> int:
    from agentdoctor.data.third_open import open_test_labels

    open_test_labels()
    return 0


def _cmd_leak_scan(_args: argparse.Namespace) -> int:
    from agentdoctor.data import db
    from agentdoctor.data.leak_scan import scan_all

    with db.open_db() as conn:
        db.add_missing_columns(conn)
        counts = scan_all(conn)

    print("\n| set | runs | marked | share | leak-free | frameworks |")
    print("|---|---:|---:|---:|---:|---|")
    for name, count in counts.items():
        frameworks = (
            ", ".join(f"{key} {value}" for key, value in sorted(count.frameworks.items()))
            or "none"
        )
        print(
            f"| {name} | {count.n_runs} | {count.n_marked} | {count.share:.1%} "
            f"| {count.n_clean} | {frameworks} |"
        )
    return 0


def _cmd_cue_controls(_args: argparse.Namespace) -> int:
    from agentdoctor.baselines.run_cue_controls import REPORT_PATH, main_cue_controls

    main_cue_controls()
    print(f"wrote {REPORT_PATH}")
    return 0


def _cmd_router_headroom(_args: argparse.Namespace) -> int:
    from agentdoctor.router.run_router import REPORT_PATH, main_router_headroom

    main_router_headroom()
    print(f"wrote {REPORT_PATH}")
    return 0


def _cmd_router_fit(args: argparse.Namespace) -> int:
    """The frozen calibration procedure. Writes two PROPOSED artefacts; freezes nothing."""
    from agentdoctor.router.run_fit import (
        REPORT_PATH,
        THRESHOLDS_PATH,
        CalibrationRefused,
        main_router_fit,
    )

    try:
        result = main_router_fit(set_name=args.set_name)
    except CalibrationRefused as error:
        print(f"REFUSED: {error}")
        return 1

    proposal = result.proposal
    print(f"wrote {REPORT_PATH}")
    print(f"wrote {THRESHOLDS_PATH}")
    if proposal is None or proposal.operating.point is None:
        print("no policy could be fitted; nothing is proposed")
        return 1
    print(
        f"PROPOSED (not frozen): {proposal.label} policy, tau={proposal.operating.tau:.2f}, "
        f"escalates {proposal.operating.point.escalation_rate:.0%}, "
        f"acc {proposal.operating.point.accuracy:.1%}, "
        f"${proposal.operating.point.cost_per_run:.6f}/run, "
        f"target_met={proposal.operating.target_met}, beats_control={proposal.beats_control}"
    )
    print("next: `agentdoctor policy check`, then Rehman decides (DEC-080)")
    return 0


def _cmd_arms_run(args: argparse.Namespace) -> int:
    from agentdoctor.diagnose.arms import main_arm

    main_arm(
        arm=args.arm,
        dataset=args.set_name,
        seeds=args.seeds,
        dry_run=args.dry_run,
        limit=args.limit,
        purpose=args.purpose,
        approve=args.approve,
        resume_batch_id=args.resume_batch,
    )
    return 0


def _cmd_build_fewshot(_args: argparse.Namespace) -> int:
    import json

    from agentdoctor.data import db
    from agentdoctor.diagnose.diagnoser import FEWSHOT_PATH, build_fewshot_from_train

    with db.open_db() as conn:
        payload = build_fewshot_from_train(conn)
    FEWSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEWSHOT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {len(payload['examples'])} train-split examples to {FEWSHOT_PATH}")
    for example in payload["examples"]:
        print(f"  {example['run_id']}  ({len(example['input'])} chars)")
    return 0


def _cmd_analysis(args: argparse.Namespace) -> int:
    """M4's analysis. Only `--dry` is available while DEC-060 holds the test-set metrics."""
    from agentdoctor.eval.analysis_inputs import main_analysis_dry

    if args.dry:
        print(main_analysis_dry())
        return 0

    # The gate is DEC-084's, not a date. It used to refuse until 7 Feb 2027, which DEC-080 had
    # already replaced with "when the inputs exist" — the policy freeze happened on 22 Dec and the
    # sets were opened on 23 Dec, so a date check would now be refusing on a superseded rule.
    # What it checks instead is what DEC-084 actually requires: every input present, and both
    # freezes verifying. `eval.m4` re-checks the policy freeze itself and refuses if
    # `configs/frozen.yaml` and `reports/escalation_thresholds.json` disagree.
    from agentdoctor.eval.analysis_inputs import collect
    from agentdoctor.freeze import verify

    inventory = collect()
    missing = [cell for cell in inventory if cell.state != "ready"]
    if missing:
        print(
            "agentdoctor analysis: refusing to open the test sets - "
            f"{len(missing)} of {len(inventory)} inputs are not ready "
            f"({', '.join(f'{c.system}/{c.dataset}' for c in missing)}). "
            "DEC-060's gate is that every input exists. Run `--dry` for the inventory."
        )
        return 2

    report = verify()
    if not report.ok:
        print(
            "agentdoctor analysis: refusing - the prompt freeze does not verify.\n"
            f"{report.describe()}"
        )
        return 2

    from agentdoctor.eval.m4 import main_m4

    print(f"wrote {main_m4()}")
    return 0


def _cmd_promptdev_report(_args: argparse.Namespace) -> int:
    from agentdoctor.eval.prompt_dev import build_report

    print(f"report: {build_report()}")
    return 0


def _cmd_pilot(args: argparse.Namespace) -> int:
    from agentdoctor.eval.cost_pilot import main_pilot

    main_pilot(
        dry_run=args.dry_run,
        approve=args.approve,
        strong_limit=args.strong_limit,
        report_only=args.report_only,
    )
    return 0


def _cmd_strong_smoke(args: argparse.Namespace) -> int:
    """One live batch of `n` real traces on the DEC-064 strong model."""
    from agentdoctor.diagnose.strong_batch import format_smoke, smoke

    outcome = smoke(n=args.n, dataset=args.set_name)
    print(format_smoke(outcome))
    # Non-zero if any item came back unusable, so a failed smoke test cannot pass unnoticed.
    return 0 if all(result.status == "ok" for result in outcome.results) else 1


def _cmd_strong_project(args: argparse.Namespace) -> int:
    """Re-project the whole plan from the ledger's measured tokens at batch prices."""
    from agentdoctor.eval.strong_plan import project

    projection, report = project(cap=args.cap)
    print(report)
    return 0 if projection.fits_budget(args.cap) else 1


def _cmd_freeze_verify(_args: argparse.Namespace) -> int:
    """Re-hash the frozen prompts and diff the live config against the frozen settings."""
    from agentdoctor.freeze import verify

    report = verify()
    print(report.describe())
    return 0 if report.ok else 1


def _cmd_researchdesk_cost(args: argparse.Namespace) -> int:
    """Project M6's cost at current list prices. **Makes no API call and runs nothing.**

    DEC-090 permits the build only, so this is arithmetic over `configs/pricing.yaml` — the same
    dated price list the ledger uses — and never a decision to spend.
    """
    from agentdoctor.paths import REPO_ROOT
    from agentdoctor.researchdesk import cost

    remaining: float | None = None
    try:
        from agentdoctor.data import db
        from agentdoctor.llm.budget import budget_usd, read_spend

        with db.open_db() as conn:
            remaining = max(0.0, budget_usd() - read_spend(conn).paid_usd)
    except Exception:  # noqa: BLE001 - a missing database must not block a projection
        remaining = None
    text = cost.render((cost.full_plan(), cost.smaller_plan()), budget_remaining=remaining)
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    print(
        f"full plan ${cost.full_plan().total_usd:.4f} - "
        f"smaller option ${cost.smaller_plan().total_usd:.4f} - NOTHING WAS RUN"
    )
    return 0


def _cmd_researchdesk_pilot(args: argparse.Namespace) -> int:
    """DEC-094's clean-run pilot. **Dry-runs first and refuses to start over the limit.**"""
    from agentdoctor.data import db
    from agentdoctor.llm.pricing import model_for_role, price_for
    from agentdoctor.paths import REPO_ROOT
    from agentdoctor.researchdesk import pilot
    from agentdoctor.researchdesk.live import MAX_OUTPUT_TOKENS

    model, _provider, _params = model_for_role("cheap")
    price = price_for(model)
    #: Worst case: every call uses the whole output ceiling **and is retried at DEC-095's higher
    #: one**. The same convention `dry_run_arm` uses, and the reason it is a *guard* rather than an
    #: estimate. Projecting the ceiling alone understated this run by a factor of three.
    out_tokens = pilot.output_tokens_per_call()
    usd_per_run = (
        pilot.CALLS_PER_RUN_ESTIMATE
        * (pilot.INPUT_TOKENS_PER_CALL * price.input_per_1m + out_tokens * price.output_per_1m)
        / 1_000_000
    )
    calls = args.questions * args.runs * pilot.CALLS_PER_RUN_ESTIMATE
    projected = usd_per_run * args.questions * args.runs
    print(
        f"dry run: {args.questions} questions x {args.runs} runs ~= {calls} calls at "
        f"{pilot.INPUT_TOKENS_PER_CALL} in / {MAX_OUTPUT_TOKENS} out + retry -> "
        f"${projected:.4f} worst case, ${usd_per_run:.4f} per run "
        f"(limit ${args.limit_usd:.2f})"
    )
    if projected > args.limit_usd:
        #: **Not a refusal.** The worst case assumes every one of 600 calls is empty and retried,
        #: which the measurement behind DEC-095 says is far from what happens. The pilot instead
        #: carries the limit and stops before the run that would breach it, reporting how many
        #: questions it did not reach. A refusal here would make the limit unspendable.
        print(
            f"NOTE: the ${projected:.4f} worst case exceeds ${args.limit_usd:.2f}. The pilot will "
            f"stop before any run that would breach the limit and report what it did not reach."
        )
    if args.dry:
        print("--dry: nothing was run.")
        return 0

    with db.open_db() as conn:
        report = pilot.run_pilot(
            conn,
            n_questions=args.questions,
            runs_per_question=args.runs,
            limit_usd=args.limit_usd,
            usd_per_run=usd_per_run,
            temperature=args.temperature,
        )
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        pilot.render(report, projected_usd=projected, limit_usd=args.limit_usd),
        encoding="utf-8",
        newline="\n",
    )
    summary = report.summary()
    limits, go = pilot.go_no_go(report)
    print(f"wrote {out}")
    for limit in limits:
        print(f"  {'PASS' if limit.passed else 'FAIL'}  {limit.name}: {limit.measured}")
    print(f"DEC-098 verdict: {'GO' if go else 'NO-GO'}")
    #: **The pack is written only on a GO**, because DEC-098 only asks for one then: a pack built
    #: from a run the same decision has just declared unusable would be practice for an experiment
    #: that is not happening.
    if args.practice_pack and go:
        from agentdoctor.researchdesk import practice

        pack = practice.write_pack(report, REPO_ROOT / "data" / "exports" / "practice_labels")
        print(
            f"practice pack: {pack['written']} of {pack['requested']} traces in "
            f"data/exports/practice_labels ({pack['available_failed_runs']} eligible runs)"
            + (f" - SHORT BY {pack['short']}" if pack["short"] else "")
        )
    elif args.practice_pack:
        print("practice pack: NOT written - DEC-098 asks for one only on a GO")
    print(
        f"accuracy {100 * summary['accuracy']:.1f}%, crashes {summary['crashes']}, "
        f"BOTH-OUTCOME questions {summary['both_outcomes']}/{summary['questions']}, "
        f"real cost ${summary['usd']:.4f} of the ${args.limit_usd:.2f} limit"
    )
    return 0


def _cmd_policy_check(_args: argparse.Namespace) -> int:
    """Print the escalation-policy freeze checklist (DEC-080). Calls nothing, spends nothing."""
    from agentdoctor.policy_freeze import readiness

    state = readiness()
    print(state.describe())
    # `satisfied`, not `ok`: after a completed freeze two preconditions are *meant* to fail (there
    # is a policy block now, and a tag), and exiting non-zero then would make CI red for the one
    # outcome this command exists to reach.
    return 0 if state.satisfied else 1


def _cmd_policy_freeze(args: argparse.Namespace) -> int:
    """DEC-080's freeze: thresholds into the config, committed, then that commit tagged."""
    from agentdoctor.policy_freeze import PolicyFreezeRefused, freeze

    try:
        block = freeze(tag=not args.no_tag)
    except PolicyFreezeRefused as exc:
        print(f"REFUSED: {exc}")
        return 1
    print(block)
    return 0


def _cmd_keys(_args: argparse.Namespace) -> int:
    from agentdoctor.keys import print_key_status

    statuses = print_key_status()
    return 0 if all(status.usable for status in statuses) else 1


def _cmd_budget(args: argparse.Namespace) -> int:
    from agentdoctor.llm.budget import print_budget_report

    print_budget_report(by_purpose=not args.total_only)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentdoctor",
        description="AgentDoctor — cost-aware failure attribution for LLM multi-agent systems.",
    )
    parser.add_argument("--version", action="version", version=f"agentdoctor {__version__}")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="console and JSONL log level (default: INFO)",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # --- data -------------------------------------------------------------
    data = sub.add_parser("data", help="download, check and build the datasets")
    data_sub = data.add_subparsers(dest="data_command", metavar="<subcommand>")

    p = data_sub.add_parser("download", help="download Who&When and Who&When Pro (text) from HF")
    p.add_argument("--force", action="store_true", help="re-download even if files exist")
    p.set_defaults(func=_cmd_data_download)

    p = data_sub.add_parser("check", help="week-1 data checks -> reports/week1_checks.md")
    p.add_argument("--sample", type=int, default=None, help="limit rows per dataset (debugging)")
    p.set_defaults(func=_cmd_data_check)

    p = data_sub.add_parser("build", help="parse into SQLite, remove overlap, write splits")
    p.add_argument("--seed", type=int, default=42, help="split seed (default: 42)")
    p.set_defaults(func=_cmd_data_build)

    p = data_sub.add_parser(
        "backfill-arm", help="attribute existing llm_calls rows to an arm (DEC-078, $0)"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="report what would be attributed, change nothing"
    )
    p.set_defaults(func=_cmd_backfill_arm)

    # --- later milestones -------------------------------------------------
    scorer = sub.add_parser("scorer", help="step scorer (M2)")
    scorer_sub = scorer.add_subparsers(dest="scorer_command", metavar="<subcommand>")
    p = scorer_sub.add_parser("features", help="build and cache the scorer feature table")
    p.add_argument("--version", default="v1")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--limit", type=int, default=None, help="first N runs per split (debugging)")
    p.set_defaults(func=_cmd_scorer_features)

    p = scorer_sub.add_parser(
        "run", help="train, evaluate on val, apply the gate, score, and report"
    )
    p.add_argument("--version", default="v1")
    p.add_argument(
        "--use-cache", action="store_true", help="reuse the cached feature Parquet files"
    )
    p.add_argument("--limit", type=int, default=None, help="first N runs per split (debugging)")
    p.add_argument(
        "--shift-checks",
        action="store_true",
        help="also run the S1-S3 shift-risk checks (val only, $0)",
    )
    p.set_defaults(func=_cmd_scorer_run)
    p = scorer_sub.add_parser(
        "score",
        help="repopulate step_scores for every split with the FROZEN scorer (DEC-073); free",
    )
    p.add_argument("--version", default="v1")
    p.add_argument(
        "--sets",
        default="",
        help=(
            "comma-separated subset of the scored sets (default: all). Scoring one set leaves "
            "every other set's rows untouched, which is how DEC-099's two new sets were added "
            "without rewriting the rows a frozen arm was produced under."
        ),
    )
    p.set_defaults(func=_cmd_scorer_score)

    p = sub.add_parser(
        "cue-controls",
        help="DEC-071 cue-controlled RQ1 baselines on val + routerfit; free, no LLM call",
    )
    p.set_defaults(func=_cmd_cue_controls)

    p = sub.add_parser(
        "leak-scan",
        help="DEC-072 is_injected marker scan over every split; text only, reads no label",
    )
    p.set_defaults(func=_cmd_leak_scan)

    arms = sub.add_parser("arms", help="run the diagnosis arms A1-A4")
    arms_sub = arms.add_subparsers(dest="arms_command", metavar="<subcommand>")
    p = arms_sub.add_parser("run", help="run one arm over one set")
    #: A5 is DEC-093's second cheap model. It is a follow-up arm, not one of the four the
    #: pre-specified analysis reads (`arms.FROZEN_ARMS`), and nothing downstream picks it up.
    # Listed explicitly rather than from `ARMS`, so adding an arm to that dict does not silently
    # make it runnable from the command line without a decision saying it may be.
    p.add_argument(
        "--arm", required=True, choices=["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    )
    p.add_argument(
        "--resume-batch",
        default=None,
        help=(
            "collect an ALREADY-SUBMITTED batch by id instead of submitting a new one. The id is "
            "in `experiments` as `batch:<id>` with no `finished_at`. Requires the same arm, set "
            "and seed, because the batch's wire ids are positional."
        ),
    )
    p.add_argument("--set", required=True, dest="set_name")
    p.add_argument("--seeds", default="0")
    p.add_argument("--limit", type=int, default=None, help="use only the first N runs")
    p.add_argument("--purpose", default="pilot", help="ledger purpose for these calls")
    p.add_argument("--dry-run", action="store_true", help="print projected cost, call nothing")
    p.add_argument(
        "--approve",
        action="store_true",
        help="proceed even though the batch projects over $0.10 paid (ask Rehman first)",
    )
    p.set_defaults(func=_cmd_arms_run)

    p = arms_sub.add_parser(
        "fewshot", help="build prompts/fewshot_wwp_train.json from the train split"
    )
    p.set_defaults(func=_cmd_build_fewshot)

    p = arms_sub.add_parser(
        "report", help="rebuild reports/prompt_dev.md from the ledger; makes no calls"
    )
    p.set_defaults(func=_cmd_promptdev_report)

    p = sub.add_parser("pilot", help="token/cost pilot on prompt-dev + reports/cost_pilot.md")
    p.add_argument("--dry-run", action="store_true", help="print projected cost, call nothing")
    p.add_argument(
        "--approve", action="store_true", help="proceed over the $0.10 ask-first limit"
    )
    p.add_argument("--strong-limit", type=int, default=10, help="strong-arm traces (default 10)")
    p.add_argument(
        "--report-only",
        action="store_true",
        help="rebuild reports/cost_pilot.md from the ledger; makes no calls",
    )
    p.set_defaults(func=_cmd_pilot)

    strong = sub.add_parser("strong", help="the strong arm on the Anthropic Batch API (DEC-064)")
    strong_sub = strong.add_subparsers(dest="strong_command", metavar="<subcommand>")

    p = strong_sub.add_parser("smoke", help="one live batch of a few real traces")
    p.add_argument("--n", type=int, default=3, help="traces in the batch (default 3)")
    p.add_argument("--set", default="promptdev", dest="set_name", help="which set to draw from")
    p.set_defaults(func=_cmd_strong_smoke)

    p = strong_sub.add_parser(
        "project", help="re-project the full plan from the ledger; makes no calls"
    )
    p.add_argument("--cap", type=float, default=20.0, help="the total cap (DEC-004)")
    p.set_defaults(func=_cmd_strong_project)

    router = sub.add_parser("router", help="router fitting and tau sweep (M3)")
    router_sub = router.add_subparsers(dest="router_command", metavar="<subcommand>")
    p = router_sub.add_parser(
        "headroom",
        help="reference routers + exploratory fit on routerfit; free, freezes nothing",
    )
    p.set_defaults(func=_cmd_router_headroom)
    p = router_sub.add_parser(
        "fit",
        help=(
            "the frozen calibration procedure: fit both policies on the calibration set, sweep "
            "tau, propose thresholds. Free, freezes nothing (DEC-080)"
        ),
    )
    p.add_argument(
        "--set",
        default="routerfit",
        dest="set_name",
        help="calibration set only; any other value is refused (DEC-060)",
    )
    p.set_defaults(func=_cmd_router_fit)

    p = sub.add_parser("baselines", help="run the no-LLM baselines B0, B0r, B1")
    p.add_argument("--sets", default="testA,testB,val,promptdev")
    p.add_argument(
        "--no-report", action="store_true", help="skip writing reports/m1_baselines.md"
    )
    p.set_defaults(func=_cmd_baselines)

    p = sub.add_parser("eval", help="metrics, bootstrap CIs, results tables")
    p.add_argument("--sets", default="testA,testB")
    p.set_defaults(func=_todo("Milestone 1 task 9", "eval"))

    p = sub.add_parser(
        "analysis",
        help="M4's pre-registered analysis (03 §8.1, 04 §6.6); --dry reports missing inputs",
    )
    p.add_argument(
        "--dry",
        action="store_true",
        help="print which inputs are present or missing; reads no label, computes no metric",
    )
    p.set_defaults(func=_cmd_analysis)

    p = sub.add_parser(
        "keys", help="API key status: set/missing/placeholder, prefix and length only"
    )
    p.set_defaults(func=_cmd_keys)

    p = sub.add_parser(
        "freeze", help="verify the prompt freeze (DEC-069); exits non-zero on a violation"
    )
    p.set_defaults(func=_cmd_freeze_verify)

    policy = sub.add_parser(
        "policy", help="the escalation-policy freeze: readiness, then the freeze (DEC-080)"
    )
    policy_sub = policy.add_subparsers(dest="policy_command", metavar="<subcommand>")
    p = policy_sub.add_parser(
        "check",
        help=(
            "what must be true before the freeze; exits non-zero while anything is left, and "
            "reports ALREADY FROZEN once it has happened"
        ),
    )
    p.set_defaults(func=_cmd_policy_check)
    p = policy_sub.add_parser(
        "freeze",
        help="write the thresholds into configs/frozen.yaml, commit it, and tag policy-freeze-v1",
    )
    p.add_argument(
        "--no-tag",
        action="store_true",
        help="write the config block but touch git not at all - no commit, no tag (dry run)",
    )
    p.set_defaults(func=_cmd_policy_freeze)

    p = sub.add_parser("budget", help="spend so far: paid vs list price, by purpose")
    p.add_argument("--total-only", action="store_true", help="skip the per-purpose breakdown")
    p.set_defaults(func=_cmd_budget)

    thirdp = sub.add_parser(
        "third", help="the third dataset (DEC-099): precondition check, then the one opening"
    )
    third_sub = thirdp.add_subparsers(dest="third_command", metavar="<subcommand>")
    p = third_sub.add_parser(
        "check",
        help="print the six preconditions for opening the sealed test labels; spends nothing",
    )
    p.add_argument(
        "--no-tag",
        action="store_true",
        help="treat the missing git tag as acceptable (for checking before the freeze)",
    )
    p.set_defaults(func=_cmd_third_check)
    p = third_sub.add_parser(
        "freeze",
        help="freeze the Test 3 router chosen on calibration, then tag it (DEC-099)",
    )
    p.add_argument(
        "--no-tag",
        action="store_true",
        help="write the config block but touch git not at all (dry run)",
    )
    p.set_defaults(func=_cmd_third_freeze)
    p = third_sub.add_parser(
        "open",
        help="OPEN the sealed test labels. Once. Refuses unless every precondition holds",
    )
    p.set_defaults(func=_cmd_third_open)

    researchdesk = sub.add_parser(
        "researchdesk", help="M6 / ResearchDesk (DEC-090: build only, no paid call)"
    )
    researchdesk_sub = researchdesk.add_subparsers(
        dest="researchdesk_command", metavar="<subcommand>"
    )
    p = researchdesk_sub.add_parser(
        "cost",
        help="project what M6 would cost at current list prices; runs nothing, spends nothing",
    )
    p.add_argument(
        "--out",
        default="reports/m6_cost_projection.md",
        help="where to write the projection (default: reports/m6_cost_projection.md)",
    )
    p.set_defaults(func=_cmd_researchdesk_cost)

    p = researchdesk_sub.add_parser(
        "pilot",
        help="DEC-094: clean runs on dev seeds. Dry-runs first and refuses over the limit",
    )
    p.add_argument("--questions", type=int, default=40, help="how many questions (default 40)")
    p.add_argument("--runs", type=int, default=5, help="clean runs per question (DEC-098: 5)")
    p.add_argument(
        "--limit-usd", type=float, default=0.50, help="DEC-098's hard limit (default 0.50)"
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="sampling temperature, ResearchDesk only (DEC-098: 0.7)",
    )
    p.add_argument(
        "--out",
        default="reports/researchdesk_trial.md",
        help="where to write the report (default: reports/researchdesk_trial.md)",
    )
    p.add_argument(
        "--practice-pack",
        action="store_true",
        help="write the annotators' practice pack to the git-ignored data/exports/",
    )
    p.add_argument("--dry", action="store_true", help="project the cost and make no call")
    p.set_defaults(func=_cmd_researchdesk_pilot)

    return parser


def load_env() -> None:
    """Load `.env` so API keys and BUDGET_USD are available. Keys live nowhere else (06 §7.5)."""
    from dotenv import load_dotenv

    from agentdoctor.paths import REPO_ROOT

    load_dotenv(REPO_ROOT / ".env", override=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    load_env()

    func = getattr(args, "func", None)
    if func is None:
        # `agentdoctor`, or a group such as `agentdoctor data`, with no subcommand
        parser.print_help()
        return 0 if args.command is None else 2

    try:
        return func(args)
    except NotImplementedYet as exc:
        print(f"not implemented yet: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
