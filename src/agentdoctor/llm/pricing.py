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


class MissingPromptLength(KeyError):
    """Raised when a prompt-length-tiered model is costed without a per-request prompt length.

    Loud on purpose (DEC-099): `claude-haiku-5-5` costs five times as much above 100,000 input
    tokens, so defaulting an unknown prompt to the cheap tier would hand a budget guard a figure
    that is wrong by a factor of five in the one direction that lets money be spent.
    """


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

    `long_context_threshold` and the four `*_long_per_1m` fields carry a **prompt-length tier**
    (DEC-099): `claude-haiku-5-5` charges five times as much, on the input *and* the output side,
    for a request whose prompt exceeds 100,000 input tokens. They are `None` for every other model
    in the file, in which case `per_1m` behaves exactly as it did before the field existed.
    """

    model: str
    effective_from: date
    input_per_1m: float
    output_per_1m: float
    input_batch_per_1m: float | None = None
    output_batch_per_1m: float | None = None
    long_context_threshold: int | None = None
    input_long_per_1m: float | None = None
    output_long_per_1m: float | None = None
    input_batch_long_per_1m: float | None = None
    output_batch_long_per_1m: float | None = None
    source: str = ""
    checked: str = ""
    note: str = ""

    @property
    def is_tiered(self) -> bool:
        """True when this price depends on how long the request's own prompt is."""
        return self.long_context_threshold is not None

    def is_long_prompt(self, prompt_tokens: int | None) -> bool:
        """Whether `prompt_tokens` puts one request in the long-context tier.

        `None` means the caller did not say, which for a tiered model is an error rather than a
        default: silently costing an unknown prompt at the cheap tier is how a five-fold
        underestimate reaches a budget guard.
        """
        if not self.is_tiered:
            return False
        if prompt_tokens is None:
            raise MissingPromptLength(
                f"{self.model!r} is priced by prompt length (threshold "
                f"{self.long_context_threshold} input tokens) but no per-request prompt length "
                "was supplied; pass `prompt_tokens=` rather than costing it at the cheap tier"
            )
        return prompt_tokens > int(self.long_context_threshold or 0)

    def per_1m(self, *, batch: bool, prompt_tokens: int | None = None) -> tuple[float, float]:
        """(input, output) price per 1M tokens for the transport and prompt length actually used.

        `prompt_tokens` is **one request's** input-token count, never a batch total. Passing the
        aggregate would push any multi-call projection over a 100,000-token threshold that no
        single call comes close to.
        """
        long = self.is_long_prompt(prompt_tokens)
        if not batch:
            if long:
                return self._require_long(self.input_long_per_1m, self.output_long_per_1m, "")
            return self.input_per_1m, self.output_per_1m
        if long:
            return self._require_long(
                self.input_batch_long_per_1m, self.output_batch_long_per_1m, "batch_"
            )
        if self.input_batch_per_1m is None or self.output_batch_per_1m is None:
            raise NoBatchPrice(
                f"{self.model!r} has no batch price effective {self.effective_from}; add "
                "`input_batch` / `output_batch` to configs/pricing.yaml rather than guessing"
            )
        return self.input_batch_per_1m, self.output_batch_per_1m

    def _require_long(
        self, input_price: float | None, output_price: float | None, infix: str
    ) -> tuple[float, float]:
        if input_price is None or output_price is None:
            raise NoBatchPrice(
                f"{self.model!r} declares a long-context threshold but no "
                f"`input_{infix}long` / `output_{infix}long` price effective "
                f"{self.effective_from}; add them to configs/pricing.yaml rather than guessing"
            )
        return input_price, output_price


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
                long_context_threshold=(
                    None
                    if item.get("long_context_threshold_input_tokens") is None
                    else int(item["long_context_threshold_input_tokens"])
                ),
                input_long_per_1m=(
                    None if item.get("input_long") is None else float(item["input_long"])
                ),
                output_long_per_1m=(
                    None if item.get("output_long") is None else float(item["output_long"])
                ),
                input_batch_long_per_1m=(
                    None
                    if item.get("input_batch_long") is None
                    else float(item["input_batch_long"])
                ),
                output_batch_long_per_1m=(
                    None
                    if item.get("output_batch_long") is None
                    else float(item["output_batch_long"])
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
    prompt_tokens: int | None = None,
) -> Cost:
    """Cost one call. Thinking tokens are billed as output tokens (06 §1).

    `batch=True` costs the call at the Message Batches API price (DEC-064), which is what the
    ledger reports for every item that came back through a batch.

    `prompt_tokens` is the length of **one request's** prompt, used only to pick a prompt-length
    tier (DEC-099). It defaults to `input_tokens`, which is correct for a single call and wrong for
    an aggregate - `project_cost` therefore passes the per-call figure explicitly.
    """
    price = price_for(model, on, path=path)
    input_per_1m, output_per_1m = price.per_1m(
        batch=batch,
        prompt_tokens=input_tokens if prompt_tokens is None else prompt_tokens,
    )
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
    """Project a whole batch, for `--dry-run` and the task-8 plan projection.

    The prompt-length tier is decided from `input_tokens_per_call`, not from the aggregate: a
    400-call projection at 6,000 tokens a call is 2.4M input tokens in total and **not** a
    long-context request, and costing it as one would overstate `claude-haiku-5-5` five-fold.
    """
    return cost_of(
        model,
        input_tokens=round(n_calls * input_tokens_per_call),
        output_tokens=round(n_calls * output_tokens_per_call),
        thinking_tokens=round(n_calls * thinking_tokens_per_call),
        on=on,
        free_tier=free_tier,
        batch=batch,
        path=path,
        prompt_tokens=round(input_tokens_per_call),
    )
