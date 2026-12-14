"""List prices and cost arithmetic (DEC-014, DEC-047).

Prices live in `configs/pricing.yaml`, each with an **effective-from** date, so a call is costed at
the price in force on the date it ran. That matters here: Groq repriced `gpt-oss-20b` on
1 Dec 2026, and without dated prices a December re-run would silently re-cost November's calls.

Gemini thinking tokens are billed as output tokens (06 §1), so they are added to the output side.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from agentdoctor.paths import CONFIGS_DIR

PRICING_PATH = CONFIGS_DIR / "pricing.yaml"
MODELS_PATH = CONFIGS_DIR / "models.yaml"

PER_TOKENS = 1_000_000


class UnknownModel(KeyError):
    """Raised when a model has no price entry, rather than silently costing it at zero."""


class NoPriceForDate(KeyError):
    """Raised when a model has prices, but none effective on the requested date."""


class NoBatchPrice(KeyError):
    """Raised when a batch call is costed against a model that has no batch price on file.

    Deliberately loud: falling back to the standard price would *overstate* the cost, and falling
    back to half of it would be a guess. DEC-064 runs the strong arm on the Batch API, so the
    batch price is part of the headline cost-accuracy result and must be a quoted number.
    """


@dataclass(frozen=True)
class Price:
    """One dated list price, in USD per 1M tokens.

    `input_batch_per_1m` / `output_batch_per_1m` are the Message Batches API prices (DEC-064).
    They are `None` for providers that have no batch endpoint.
    """

    model: str
    effective_from: date
    input_per_1m: float
    output_per_1m: float
    input_batch_per_1m: float | None = None
    output_batch_per_1m: float | None = None
    source: str = ""
    checked: str = ""
    note: str = ""

    def per_1m(self, *, batch: bool) -> tuple[float, float]:
        """(input, output) price per 1M tokens for the transport actually used."""
        if not batch:
            return self.input_per_1m, self.output_per_1m
        if self.input_batch_per_1m is None or self.output_batch_per_1m is None:
            raise NoBatchPrice(
                f"{self.model!r} has no batch price effective {self.effective_from}; add "
                "`input_batch` / `output_batch` to configs/pricing.yaml rather than guessing"
            )
        return self.input_batch_per_1m, self.output_batch_per_1m


@dataclass(frozen=True)
class Cost:
    """The cost of one call. Both figures are kept, because DEC-014 reports list price always."""

    input_usd: float
    output_usd: float
    billed_usd: float
    free_tier: bool
    price: Price
    batch: bool = False

    @property
    def list_usd(self) -> float:
        return self.input_usd + self.output_usd


def _as_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value), "%Y-%m-%d").date()


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@lru_cache(maxsize=8)
def load_pricing(path: Path | None = None) -> dict[str, list[Price]]:
    """Parse `configs/pricing.yaml` into model -> prices, newest effective date last."""
    path = PRICING_PATH if path is None else path
    raw = load_yaml(path)
    table: dict[str, list[Price]] = {}
    for model, entry in (raw.get("models") or {}).items():
        prices = [
            Price(
                model=model,
                effective_from=_as_date(item["effective_from"]),
                input_per_1m=float(item["input"]),
                output_per_1m=float(item["output"]),
                input_batch_per_1m=(
                    None if item.get("input_batch") is None else float(item["input_batch"])
                ),
                output_batch_per_1m=(
                    None if item.get("output_batch") is None else float(item["output_batch"])
                ),
                source=str(item.get("source", "")),
                checked=str(item.get("checked", "")),
                note=str(item.get("note", "")),
            )
            for item in entry.get("prices", [])
        ]
        table[model] = sorted(prices, key=lambda price: price.effective_from)
    return table


@lru_cache(maxsize=8)
def load_models(path: Path | None = None) -> dict[str, Any]:
    """Parse `configs/models.yaml`. The only place model IDs come from (docs/09 rule 11)."""
    return load_yaml(MODELS_PATH if path is None else path)


def model_for_role(role: str, *, path: Path | None = None) -> tuple[str, str, dict[str, Any]]:
    """(model id, provider, params) for a role such as `cheap` or `strong`."""
    config = load_models(path)
    roles = config.get("roles") or {}
    if role not in roles:
        raise KeyError(f"unknown role {role!r}; configs/models.yaml defines {sorted(roles)}")
    entry = roles[role]
    model = str(entry["model"])
    if model in set(config.get("forbidden") or ()):
        raise ValueError(f"{model} is forbidden by DEC-046 (retired for new users)")
    return model, str(entry["provider"]), dict(entry.get("params") or {})


def is_free_tier(provider: str, *, path: Path | None = None) -> bool:
    return bool((load_models(path).get("free_tier") or {}).get(provider, False))


def experiment_caps(*, path: Path | None = None) -> dict[str, float]:
    return {k: float(v) for k, v in (load_models(path).get("caps") or {}).items()}


def pacing_seconds(*, path: Path | None = None) -> dict[str, float]:
    """Minimum seconds between consecutive calls to one provider (DEC-061)."""
    return {
        k: float(v) for k, v in (load_models(path).get("pacing_seconds") or {}).items()
    }


def daily_limits(*, path: Path | None = None) -> dict[str, Any]:
    """The provider's per-day ceilings (DEC-070), as measured in `configs/models.yaml`.

    Numeric values are returned as ints; the notes alongside them (`day_boundary`) are left as
    written. Returns `{}` when the config records none, so a caller can say "unknown" rather than
    invent a limit.
    """
    raw = load_models(path).get("daily_limits") or {}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        try:
            out[key] = int(value)
        except (TypeError, ValueError):
            out[key] = value
    return out


def price_for(model: str, on: date | str | None = None, *, path: Path | None = None) -> Price:
    """The list price in force for `model` on date `on` (default: today)."""
    table = load_pricing(path)
    if model not in table or not table[model]:
        raise UnknownModel(
            f"no price for {model!r} in configs/pricing.yaml; add it rather than costing it at 0"
        )
    when = date.today() if on is None else _as_date(on)
    applicable = [price for price in table[model] if price.effective_from <= when]
    if not applicable:
        earliest = table[model][0].effective_from
        raise NoPriceForDate(
            f"{model!r} has no price effective on {when}; earliest entry is {earliest}"
        )
    return applicable[-1]


def cost_of(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    on: date | str | None = None,
    free_tier: bool = False,
    batch: bool = False,
    path: Path | None = None,
) -> Cost:
    """Cost one call. Thinking tokens are billed as output tokens (06 §1).

    `batch=True` costs the call at the Message Batches API price (DEC-064), which is what the
    ledger reports for every item that came back through a batch.
    """
    price = price_for(model, on, path=path)
    input_per_1m, output_per_1m = price.per_1m(batch=batch)
    billable_output = max(0, output_tokens) + max(0, thinking_tokens)
    input_usd = max(0, input_tokens) / PER_TOKENS * input_per_1m
    output_usd = billable_output / PER_TOKENS * output_per_1m

    return Cost(
        input_usd=input_usd,
        output_usd=output_usd,
        billed_usd=0.0 if free_tier else input_usd + output_usd,
        free_tier=free_tier,
        price=price,
        batch=batch,
    )


def project_cost(
    model: str,
    *,
    n_calls: int,
    input_tokens_per_call: float,
    output_tokens_per_call: float,
    thinking_tokens_per_call: float = 0.0,
    on: date | str | None = None,
    free_tier: bool = False,
    batch: bool = False,
    path: Path | None = None,
) -> Cost:
    """Project a whole batch, for `--dry-run` and the task-8 plan projection."""
    return cost_of(
        model,
        input_tokens=round(n_calls * input_tokens_per_call),
        output_tokens=round(n_calls * output_tokens_per_call),
        thinking_tokens=round(n_calls * thinking_tokens_per_call),
        on=on,
        free_tier=free_tier,
        batch=batch,
        path=path,
    )
