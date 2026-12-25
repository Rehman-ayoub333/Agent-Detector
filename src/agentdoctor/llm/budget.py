"""The $20 hard cap (DEC-004, 06 §7.1).

Before every call the guard projects `(input + max output) x list price` and refuses if
`ledger + projection > BUDGET_USD`. The ledger is `SUM(billed_usd) FROM llm_calls`, so it survives
restarts and counts only money actually spent — a free-tier call records its list price but adds
nothing to the ledger (DEC-014).

Per-experiment caps come from `configs/models.yaml`; the pilot cap is $0.50, which is also the
whole-of-M1 limit in docs/09 rule 5.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from agentdoctor.llm.pricing import Cost, cost_of, experiment_caps
from agentdoctor.logging_setup import get_logger

log = get_logger("llm.budget")

DEFAULT_BUDGET_USD = 20.0


class BudgetExceeded(RuntimeError):
    """Raised instead of making a call that would push spend past a cap."""


@dataclass
class Spend:
    """Spend so far, from the `llm_calls` ledger."""

    paid_usd: float = 0.0
    list_usd: float = 0.0
    n_calls: int = 0
    by_purpose: dict[str, tuple[float, float, int]] = field(default_factory=dict)
    by_model: dict[str, tuple[float, float, int]] = field(default_factory=dict)


def budget_usd() -> float:
    """The cap, from `BUDGET_USD` in `.env`, defaulting to $20 (DEC-004)."""
    raw = os.environ.get("BUDGET_USD")
    if raw is None or not str(raw).strip():
        return DEFAULT_BUDGET_USD
    try:
        value = float(raw)
    except ValueError:
        log.warning("BUDGET_USD=%r is not a number; using the $20 default", raw)
        return DEFAULT_BUDGET_USD
    # Never let a stray env var raise the cap above the decision.
    return min(value, DEFAULT_BUDGET_USD)


def read_spend(conn: sqlite3.Connection) -> Spend:
    """Total and per-purpose spend from the ledger."""
    row = conn.execute(
        "SELECT COALESCE(SUM(billed_usd), 0) AS paid, "
        "COALESCE(SUM(list_price_usd), 0) AS listed, COUNT(*) AS n FROM llm_calls"
    ).fetchone()
    spend = Spend(paid_usd=float(row["paid"]), list_usd=float(row["listed"]), n_calls=row["n"])

    for column, target in (("purpose", spend.by_purpose), ("model", spend.by_model)):
        rows = conn.execute(
            f"SELECT COALESCE({column}, '<none>') AS key, "
            "COALESCE(SUM(billed_usd), 0) AS paid, "
            "COALESCE(SUM(list_price_usd), 0) AS listed, COUNT(*) AS n "
            f"FROM llm_calls GROUP BY {column} ORDER BY paid DESC"
        )
        for item in rows:
            target[str(item["key"])] = (float(item["paid"]), float(item["listed"]), item["n"])
    return spend


def spend_for_purpose(conn: sqlite3.Connection, purpose: str) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(billed_usd), 0) AS paid FROM llm_calls WHERE purpose = ?",
        (purpose,),
    ).fetchone()
    return float(row["paid"])


@dataclass
class BudgetGuard:
    """Checks every call against the total cap and its experiment cap."""

    conn: sqlite3.Connection
    cap_usd: float | None = None
    caps: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cap_usd is None:
            self.cap_usd = budget_usd()
        if not self.caps:
            self.caps = experiment_caps()

    # ---------------------------------------------------------------- projections

    def project(
        self,
        model: str,
        *,
        input_tokens: int,
        max_output_tokens: int,
        thinking_tokens: int = 0,
        free_tier: bool = False,
        batch: bool = False,
        on: date | str | None = None,
    ) -> Cost:
        """Worst-case cost of one call: input plus the **maximum** output it may produce."""
        return cost_of(
            model,
            input_tokens=input_tokens,
            output_tokens=max_output_tokens,
            thinking_tokens=thinking_tokens,
            on=on,
            free_tier=free_tier,
            batch=batch,
        )

    def project_batch(
        self,
        model: str,
        *,
        n_calls: int,
        input_tokens_per_call: float,
        max_output_tokens: int,
        thinking_tokens_per_call: float = 0.0,
        free_tier: bool = False,
        batch: bool = False,
        on: date | str | None = None,
    ) -> Cost:
        # `prompt_tokens` is the PER-CALL figure, so a prompt-length-tiered model (DEC-099) is
        # costed on how long one request is rather than on how many tokens the whole group adds up
        # to. Without it a 400-call projection would read as a single 2.4M-token prompt.
        return cost_of(
            model,
            input_tokens=round(n_calls * input_tokens_per_call),
            output_tokens=n_calls * max_output_tokens,
            thinking_tokens=round(n_calls * thinking_tokens_per_call),
            on=on,
            free_tier=free_tier,
            batch=batch,
            prompt_tokens=round(input_tokens_per_call),
        )

    # ---------------------------------------------------------------- enforcement

    def remaining(self) -> float:
        return max(0.0, float(self.cap_usd) - read_spend(self.conn).paid_usd)

    def check(self, projection: Cost, *, purpose: str | None = None) -> None:
        """Raise `BudgetExceeded` if this projection would break the total or purpose cap."""
        spend = read_spend(self.conn)
        projected = projection.billed_usd

        if spend.paid_usd + projected > float(self.cap_usd) + 1e-12:
            raise BudgetExceeded(
                f"call refused: ledger ${spend.paid_usd:.4f} + projected ${projected:.4f} "
                f"would exceed the ${float(self.cap_usd):.2f} cap (DEC-004). "
                f"${self.remaining():.4f} left."
            )

        if purpose is not None and purpose in self.caps:
            used = spend_for_purpose(self.conn, purpose)
            cap = self.caps[purpose]
            if used + projected > cap + 1e-12:
                raise BudgetExceeded(
                    f"call refused: purpose {purpose!r} has used ${used:.4f} of its ${cap:.2f} "
                    f"cap, and this call projects ${projected:.4f}"
                )

    def guard(
        self,
        model: str,
        *,
        input_tokens: int,
        max_output_tokens: int,
        thinking_tokens: int = 0,
        free_tier: bool = False,
        batch: bool = False,
        purpose: str | None = None,
        on: date | str | None = None,
    ) -> Cost:
        """Project and check in one step. Returns the projection for logging."""
        projection = self.project(
            model,
            input_tokens=input_tokens,
            max_output_tokens=max_output_tokens,
            thinking_tokens=thinking_tokens,
            free_tier=free_tier,
            batch=batch,
            on=on,
        )
        self.check(projection, purpose=purpose)
        return projection


# --------------------------------------------------------------------------- CLI


def format_budget_report(spend: Spend, cap: float, *, by_purpose: bool = True) -> str:
    lines: list[str] = []
    lines.append("=== BUDGET ===")
    lines.append(f"paid       : ${spend.paid_usd:.4f} of ${cap:.2f} cap")
    lines.append(f"remaining  : ${max(0.0, cap - spend.paid_usd):.4f}")
    lines.append(f"list price : ${spend.list_usd:.4f}  (reported cost, DEC-014)")
    lines.append(f"calls      : {spend.n_calls}")

    if by_purpose and spend.by_purpose:
        lines.append("")
        lines.append(f"{'purpose':<22}{'paid $':>12}{'list $':>12}{'calls':>8}")
        lines.append("-" * 54)
        for purpose, (paid, listed, n) in spend.by_purpose.items():
            lines.append(f"{purpose:<22}{paid:>12.4f}{listed:>12.4f}{n:>8}")

    if by_purpose and spend.by_model:
        lines.append("")
        lines.append(f"{'model':<30}{'paid $':>12}{'list $':>12}{'calls':>8}")
        lines.append("-" * 62)
        for model, (paid, listed, n) in spend.by_model.items():
            lines.append(f"{model:<30}{paid:>12.4f}{listed:>12.4f}{n:>8}")

    if spend.n_calls == 0:
        lines.append("")
        lines.append("$0.00 - no API calls yet.")
    return "\n".join(lines)


def print_budget_report(*, db_path: Path | None = None, by_purpose: bool = True) -> Spend:
    """`agentdoctor budget`."""
    from agentdoctor.data import db

    with db.open_db(db_path) as conn:
        spend = read_spend(conn)
    print(format_budget_report(spend, budget_usd(), by_purpose=by_purpose))
    return spend
