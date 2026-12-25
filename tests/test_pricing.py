"""Task 7 tests: dated list prices and cost arithmetic (DEC-014, DEC-047)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from agentdoctor.llm import budget, pricing


@pytest.fixture
def pricing_file(tmp_path: Path) -> Path:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        """
version: 1
models:
  demo-model:
    provider: demo
    prices:
      - effective_from: 2026-01-01
        input: 1.00
        output: 10.00
        source: https://example.test/old
        checked: 2026-01-02
      - effective_from: 2026-12-01
        input: 2.00
        output: 20.00
        source: https://example.test/new
        checked: 2026-12-11
  single-price:
    provider: demo
    prices:
      - effective_from: 2026-06-01
        input: 0.50
        output: 1.50
        source: https://example.test
        checked: 2026-06-01
""",
        encoding="utf-8",
    )
    pricing.load_pricing.cache_clear()
    return path


# --------------------------------------------------------------------------- dated lookup


def test_price_for_picks_the_entry_in_force(pricing_file: Path) -> None:
    before = pricing.price_for("demo-model", "2026-11-30", path=pricing_file)
    after = pricing.price_for("demo-model", "2026-12-01", path=pricing_file)
    later = pricing.price_for("demo-model", "2027-05-05", path=pricing_file)

    assert (before.input_per_1m, before.output_per_1m) == (1.00, 10.00)
    assert (after.input_per_1m, after.output_per_1m) == (2.00, 20.00)
    assert (later.input_per_1m, later.output_per_1m) == (2.00, 20.00)
    assert after.effective_from == date(2026, 12, 1)
    assert after.source == "https://example.test/new"


def test_price_for_accepts_a_date_object(pricing_file: Path) -> None:
    got = pricing.price_for("demo-model", date(2026, 12, 2), path=pricing_file)
    assert got.input_per_1m == 2.00


def test_unknown_model_raises_rather_than_costing_zero(pricing_file: Path) -> None:
    with pytest.raises(pricing.UnknownModel, match="no price for"):
        pricing.price_for("not-a-model", "2026-12-11", path=pricing_file)


def test_date_before_every_entry_raises(pricing_file: Path) -> None:
    with pytest.raises(pricing.NoPriceForDate, match="no price effective"):
        pricing.price_for("single-price", "2026-01-01", path=pricing_file)


# --------------------------------------------------------------------------- arithmetic


def test_cost_of_is_tokens_times_price_per_million(pricing_file: Path) -> None:
    cost = pricing.cost_of(
        "demo-model",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        on="2026-12-11",
        path=pricing_file,
    )
    assert cost.input_usd == pytest.approx(2.00)
    assert cost.output_usd == pytest.approx(20.00)
    assert cost.list_usd == pytest.approx(22.00)
    assert cost.billed_usd == pytest.approx(22.00)


def test_cost_of_scales_linearly(pricing_file: Path) -> None:
    cost = pricing.cost_of(
        "demo-model", input_tokens=2500, output_tokens=500, on="2026-12-11", path=pricing_file
    )
    # 2500/1e6 * 2.00 = 0.005 ; 500/1e6 * 20.00 = 0.010
    assert cost.input_usd == pytest.approx(0.005)
    assert cost.output_usd == pytest.approx(0.010)
    assert cost.list_usd == pytest.approx(0.015)


def test_thinking_tokens_are_billed_as_output(pricing_file: Path) -> None:
    """06 §1: Gemini thinking tokens are billed at the output rate."""
    without = pricing.cost_of(
        "demo-model", input_tokens=0, output_tokens=1000, on="2026-12-11", path=pricing_file
    )
    with_thinking = pricing.cost_of(
        "demo-model",
        input_tokens=0,
        output_tokens=1000,
        thinking_tokens=1000,
        on="2026-12-11",
        path=pricing_file,
    )
    assert with_thinking.list_usd == pytest.approx(2 * without.list_usd)


def test_free_tier_zeroes_billed_but_keeps_list_price(pricing_file: Path) -> None:
    """DEC-014: reported cost is list price whether or not the call was billed."""
    cost = pricing.cost_of(
        "demo-model",
        input_tokens=1_000_000,
        output_tokens=0,
        on="2026-12-11",
        free_tier=True,
        path=pricing_file,
    )
    assert cost.list_usd == pytest.approx(2.00)
    assert cost.billed_usd == 0.0
    assert cost.free_tier is True


def test_negative_token_counts_are_clamped(pricing_file: Path) -> None:
    cost = pricing.cost_of(
        "demo-model", input_tokens=-5, output_tokens=-5, on="2026-12-11", path=pricing_file
    )
    assert cost.list_usd == 0.0


def test_project_cost_multiplies_by_the_call_count(pricing_file: Path) -> None:
    one = pricing.cost_of(
        "demo-model", input_tokens=1000, output_tokens=100, on="2026-12-11", path=pricing_file
    )
    thirty = pricing.project_cost(
        "demo-model",
        n_calls=30,
        input_tokens_per_call=1000,
        output_tokens_per_call=100,
        on="2026-12-11",
        path=pricing_file,
    )
    assert thirty.list_usd == pytest.approx(30 * one.list_usd)


# --------------------------------------------------------------------------- the real configs


def test_real_pricing_matches_dec047_and_dec046() -> None:
    pricing.load_pricing.cache_clear()

    cheap = pricing.price_for("openai/gpt-oss-20b", "2026-12-11")
    assert (cheap.input_per_1m, cheap.output_per_1m) == (0.17, 0.36), "DEC-047"
    assert cheap.effective_from == date(2026, 12, 1)

    old = pricing.price_for("openai/gpt-oss-20b", "2026-11-30")
    assert (old.input_per_1m, old.output_per_1m) == (0.075, 0.30), "the pre-1-Dec price"

    strong = pricing.price_for("gemini-4-hydrogen", "2026-12-11")
    assert (strong.input_per_1m, strong.output_per_1m) == (1.50, 7.50), "DEC-046"

    fallback = pricing.price_for("gemini-3.5-flash-lite", "2026-12-11")
    assert (fallback.input_per_1m, fallback.output_per_1m) == (0.30, 2.50), "DEC-046"


def test_every_real_price_has_a_source_and_a_check_date() -> None:
    pricing.load_pricing.cache_clear()
    table = pricing.load_pricing()

    assert table, "configs/pricing.yaml must not be empty"
    for model, prices in table.items():
        for price in prices:
            assert price.source.startswith("http"), f"{model} price needs a source URL (DEC-047)"
            assert price.checked, f"{model} price needs a check date (DEC-047)"


def test_real_models_config_sets_the_dec064_models() -> None:
    """DEC-064 replaced DEC-046's Gemini strong arm with claude-sonnet-5-5 on the Batch API."""
    pricing.load_models.cache_clear()

    assert pricing.model_for_role("cheap")[:2] == ("openai/gpt-oss-20b", "groq")
    assert pricing.model_for_role("strong")[:2] == ("claude-sonnet-5-5", "anthropic")
    assert pricing.model_for_role("strong_fallback")[:2] == ("claude-sonnet-5-5", "anthropic")

    roles = pricing.load_models()["roles"]
    assert roles["strong"]["batch"] is True
    assert roles["strong_fallback"]["batch"] is False


def test_strong_model_requests_the_lowest_thinking_setting() -> None:
    """DEC-064, closest to DEC-013's `low`.

    `claude-sonnet-5-5` cannot have thinking turned off (the Models API reports
    `thinking.types.disabled.supported = false`), so adaptive thinking at `effort: low` is the
    lowest setting available. `temperature` is recorded but deliberately not sent; see
    `test_llm_anthropic.py::test_request_drops_temperature_and_lifts_the_system_prompt`.
    """
    pricing.load_models.cache_clear()
    _, _, params = pricing.model_for_role("strong")
    assert params["effort"] == "low"
    assert "thinking_level" not in params, "a Gemini-only parameter (DEC-064 dropped Gemini)"
    assert params["temperature"] == 0


def test_retired_models_are_listed_as_forbidden() -> None:
    pricing.load_models.cache_clear()
    forbidden = set(pricing.load_models().get("forbidden") or ())
    assert {"gemini-2.5-pro", "gemini-2.5-flash"} <= forbidden, "DEC-046"
    assert {"gemini-4-hydrogen", "gemini-3.5-flash-lite"} <= forbidden, "DEC-064"


def test_unknown_role_raises() -> None:
    pricing.load_models.cache_clear()
    with pytest.raises(KeyError, match="unknown role"):
        pricing.model_for_role("nope")


#: DEC-004's original six, which did and still do sum to $20.00 (06 §7.1).
DEC_004_CAPS = ("pilot", "promptdev", "routerfit_arms", "test_arms", "researchdesk", "reserve")

#: DEC-099's three, added on 25 Dec 2026 for the third dataset.
DEC_099_CAPS = {"third_main": 4.50, "third_haiku": 0.44, "third_opus": 2.25}


def test_the_original_six_caps_still_sum_to_the_twenty_dollar_total() -> None:
    """06 §7.1: DEC-004's six per-experiment caps add up to exactly $20.

    This used to assert the sum over ALL caps, and DEC-099 broke it by adding three more. The
    assertion is split rather than loosened: the original six keeping their $20 shape is a real
    invariant worth holding, and the new ones have their own exact total below. A single
    `sum(...) == 20` would now have to be either wrong or deleted, and deleting it would retire
    the only check that any of these numbers is what a decision says it is.
    """
    pricing.load_models.cache_clear()
    caps = pricing.experiment_caps()

    assert caps["pilot"] == 0.50, "docs/09 rule 5 caps all of M1 at $0.50"
    assert caps["promptdev"] == 1.00, "DEC-062"
    assert caps["reserve"] == 3.50, "DEC-062 took promptdev's $1.00 out of the reserve"
    assert sum(caps[name] for name in DEC_004_CAPS) == pytest.approx(20.00)


def test_the_third_dataset_caps_are_exactly_what_rehman_approved() -> None:
    """DEC-099: $4.50 for A3+A4 together, $0.44 for Haiku, $2.25 for Opus — $7.19 in all."""
    pricing.load_models.cache_clear()
    caps = pricing.experiment_caps()

    for name, value in DEC_099_CAPS.items():
        assert caps[name] == pytest.approx(value), f"{name} is not the figure DEC-099 approved"
    assert sum(DEC_099_CAPS.values()) == pytest.approx(7.19)


def test_the_cap_column_over_sums_and_the_global_cap_is_what_binds() -> None:
    """The documented consequence of DEC-099, asserted so nobody has to take it on trust.

    The per-purpose caps now total $27.19 against a $20 global cap. That cannot let money escape:
    a per-purpose cap only ever refuses a call *sooner* than the global one. What it can do is let
    two groups compete for the same dollar, and the global cap settles that. The test exists so
    that the over-sum is a recorded state rather than a surprise to the next reader.
    """
    pricing.load_models.cache_clear()
    caps = pricing.experiment_caps()

    assert sum(caps.values()) == pytest.approx(27.19)
    assert sum(caps.values()) > budget.DEFAULT_BUDGET_USD
    # The global cap is the one that is actually enforced on every call.
    assert budget.budget_usd() <= budget.DEFAULT_BUDGET_USD


def test_nothing_is_on_a_free_tier_any_more() -> None:
    """DEC-064 supersedes DEC-063: Gemini is dropped and the Anthropic API has no free tier.

    So every strong call is paid, at the batch list price. DEC-014 still reports list price either
    way, so only the $20 guard's input changes.
    """
    pricing.load_models.cache_clear()

    assert pricing.is_free_tier("anthropic") is False
    assert pricing.is_free_tier("groq") is False
    # An unlisted provider defaults to paid, which is the safe direction for the budget guard.
    assert pricing.is_free_tier("gemini") is False


def test_free_tier_means_zero_billed_but_list_price_still_reported() -> None:
    """DEC-014: the cost-accuracy curve uses list price whether or not we were charged."""
    pricing.load_pricing.cache_clear()
    cost = pricing.cost_of(
        "gemini-4-hydrogen",
        input_tokens=100_000,
        output_tokens=1_000,
        on="2026-12-12",
        free_tier=True,
    )

    assert cost.billed_usd == 0.0
    assert cost.list_usd > 0.0
