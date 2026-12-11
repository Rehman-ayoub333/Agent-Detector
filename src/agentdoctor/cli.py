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


def _cmd_data_build(args: argparse.Namespace) -> int:
    from agentdoctor.data.build import build_all

    build_all(seed=args.seed)
    return 0


def _cmd_baselines(args: argparse.Namespace) -> int:
    from agentdoctor.baselines.run_baselines import main_baselines

    sets = tuple(name.strip() for name in args.sets.split(",") if name.strip())
    main_baselines(sets=sets, report=not args.no_report)
    return 0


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

    # --- later milestones -------------------------------------------------
    scorer = sub.add_parser("scorer", help="step scorer (M2)")
    scorer_sub = scorer.add_subparsers(dest="scorer_command", metavar="<subcommand>")
    p = scorer_sub.add_parser("train", help="train the LightGBM step scorer (M2)")
    p.add_argument("--config", default="configs/scorer.yaml")
    p.set_defaults(func=_todo("Milestone 2", "scorer train"))
    p = scorer_sub.add_parser("score", help="score every step (M2)")
    p.add_argument("--split", default="all")
    p.set_defaults(func=_todo("Milestone 2", "scorer score"))

    arms = sub.add_parser("arms", help="run the diagnosis arms A1-A4")
    arms_sub = arms.add_subparsers(dest="arms_command", metavar="<subcommand>")
    p = arms_sub.add_parser("run", help="run one arm over one set")
    p.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A4"])
    p.add_argument("--set", required=True, dest="set_name")
    p.add_argument("--seeds", default="0")
    p.add_argument("--dry-run", action="store_true", help="print projected cost, call nothing")
    p.set_defaults(func=_todo("Milestone 1 task 8 / Milestone 2", "arms run"))

    router = sub.add_parser("router", help="router fitting and tau sweep (M3)")
    router_sub = router.add_subparsers(dest="router_command", metavar="<subcommand>")
    p = router_sub.add_parser("fit", help="fit the escalation model, sweep tau (M3)")
    p.add_argument("--set", default="routerfit", dest="set_name")
    p.set_defaults(func=_todo("Milestone 3", "router fit"))

    p = sub.add_parser("baselines", help="run the no-LLM baselines B0, B0r, B1")
    p.add_argument("--sets", default="testA,testB,val,promptdev")
    p.add_argument(
        "--no-report", action="store_true", help="skip writing reports/m1_baselines.md"
    )
    p.set_defaults(func=_cmd_baselines)

    p = sub.add_parser("eval", help="metrics, bootstrap CIs, results tables")
    p.add_argument("--sets", default="testA,testB")
    p.set_defaults(func=_todo("Milestone 1 task 9", "eval"))

    p = sub.add_parser("budget", help="spend so far: paid vs list price, by purpose")
    p.add_argument("--total-only", action="store_true", help="skip the per-purpose breakdown")
    p.set_defaults(func=_cmd_budget)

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
