"""The two gates that stand between a router choice and a test label (DEC-099).

Mostly refusals. A gate is only worth what it refuses, and every one of these would otherwise be a
way for a test number to exist before the rule that produced it was fixed.
"""

from __future__ import annotations

import json

import pytest

from agentdoctor.data import third_open, third_split
from agentdoctor.data.third_freeze import ThirdFreezeRefused, freeze_third_policy


def _routing(winner: str = "a") -> dict:
    def candidate(name: str, delta: float, params: int, tau: float | None) -> dict:
        detail: dict = {"fitted_parameters": params}
        if tau is not None:
            detail = {
                "tau_prime": tau,
                "target": "cheap wrong AND strong right",
                "grouped_cv": True,
                "out_of_fold": True,
            }
        return {
            "name": name,
            "rate": 0.31,
            "accuracy": 0.44,
            "delta": delta,
            "delta_low": delta - 0.02,
            "delta_high": delta + 0.02,
            "cost_per_run": 0.0012,
            "detail": detail,
        }

    return {
        "test3_choice": {
            "winner": winner,
            "why": "candidate (a) has the larger point estimate, by 2.10 points",
            "candidate_a": candidate("disagreement", 0.051, 0, None),
            "candidate_b": candidate("refit", 0.030, 6, 0.35),
            "haiku_usd_per_run": 0.00021,
        }
    }


# --------------------------------------------------------------- the Test 3 freeze


def test_freeze_writes_a_block_naming_the_winner_and_BOTH_candidates(tmp_path):
    """DEC-099 has no second attempt, so the block records the loser too: a later reader must be
    able to see that the rule was applied rather than that the winner was picked."""
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("version: 1\n", encoding="utf-8")

    block = freeze_third_policy(_routing("a"), frozen_path=frozen, tag=False)

    assert "third_policy:" in block
    assert "chosen: candidate_a" in block
    assert "candidate_a:" in block and "candidate_b:" in block
    # The losing candidate's delta is in the file, not just the winner's.
    assert "0.030000" in block
    assert "second_model_usd_per_run: 0.00021000" in block
    assert frozen.read_text(encoding="utf-8").startswith("version: 1")


def test_freezing_candidate_b_records_the_tau_it_selected(tmp_path):
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("version: 1\n", encoding="utf-8")
    block = freeze_third_policy(_routing("b"), frozen_path=frozen, tag=False)
    assert "chosen: candidate_b" in block
    assert "tau_prime: 0.3500" in block
    assert "grouped_cv: True" in block
    assert "out_of_fold: True" in block


def test_a_router_is_frozen_once(tmp_path):
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("version: 1\n", encoding="utf-8")
    freeze_third_policy(_routing(), frozen_path=frozen, tag=False)
    with pytest.raises(ThirdFreezeRefused, match="already holds"):
        freeze_third_policy(_routing(), frozen_path=frozen, tag=False)


def test_freeze_refuses_without_a_choice_to_freeze(tmp_path):
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("version: 1\n", encoding="utf-8")
    with pytest.raises(ThirdFreezeRefused, match="no `test3_choice`"):
        freeze_third_policy({}, frozen_path=frozen, tag=False)
    # And nothing was written on the way to refusing.
    assert frozen.read_text(encoding="utf-8") == "version: 1\n"


def test_a_refused_freeze_leaves_the_config_byte_identical(tmp_path):
    frozen = tmp_path / "frozen.yaml"
    original = "version: 1\n# a hand-written explanation that a YAML dumper would destroy\n"
    frozen.write_text(original, encoding="utf-8")
    with pytest.raises(ThirdFreezeRefused):
        freeze_third_policy({}, frozen_path=frozen, tag=False)
    assert frozen.read_text(encoding="utf-8") == original


def test_the_block_is_appended_as_text_so_hand_written_comments_survive(tmp_path):
    """`configs/frozen.yaml` is mostly explanation. A dumper round-trip would throw all of it
    away, which is why `policy freeze` appends text and why this does too."""
    frozen = tmp_path / "frozen.yaml"
    comment = "# WHY THIS ONE VALUE MAY MOVE AND THE OTHERS MAY NOT: it is a client-side limiter.\n"
    frozen.write_text("version: 1\n" + comment, encoding="utf-8")
    freeze_third_policy(_routing(), frozen_path=frozen, tag=False)
    assert comment in frozen.read_text(encoding="utf-8")


def test_the_frozen_block_parses_as_yaml(tmp_path):
    import yaml

    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("version: 1\n", encoding="utf-8")
    freeze_third_policy(_routing("b"), frozen_path=frozen, tag=False)
    parsed = yaml.safe_load(frozen.read_text(encoding="utf-8"))
    block = parsed["third_policy"]
    assert block["chosen"] == "candidate_b"
    assert block["decision"] == "DEC-099"
    assert block["fitted_on"] == "third_cal"
    assert block["chosen_detail"]["tau_prime"] == pytest.approx(0.35)
    assert set(block["candidates"]) == {"candidate_a", "candidate_b"}


# --------------------------------------------------------------- the opening gate


def test_the_opening_gate_refuses_while_inputs_are_missing(tmp_path, monkeypatch):
    """The one case DEC-099 calls out by name: if inputs are missing, do not open them."""
    from agentdoctor.data import db

    db_path = tmp_path / "t.db"
    with db.open_db(db_path) as conn:
        conn.executemany(
            "INSERT INTO runs (run_id, source, n_steps, n_agents, is_multi_agent, agents_json, "
            "split) VALUES (?,?,?,?,?,?,?)",
            [
                (f"te_{i}", "trajerrbench", 10, 1, 0, '["assistant"]', third_split.TEST_SPLIT)
                for i in range(3)
            ],
        )
        conn.executemany(
            "INSERT INTO labels (run_id, step, step_valid) VALUES (?,?,?)",
            [(f"te_{i}", None, 0) for i in range(3)],
        )
        conn.commit()

    monkeypatch.setattr(
        third_split, "read_sealed_labels", lambda *a, **k: {f"te_{i}": 4 for i in range(3)}
    )
    checks = third_open.check_preconditions(db_path=db_path, require_tag=False)
    names = {name: ok for name, ok, _ in checks.checks}
    assert names["every test input present"] is False
    assert checks.ok is False

    with pytest.raises(third_open.OpeningRefused, match="if inputs are missing, do not open them"):
        third_open.open_test_labels(db_path=db_path, require_tag=False)

    # And nothing was written: the labels are still absent.
    with db.open_db(db_path) as conn:
        still_sealed = conn.execute(
            "SELECT COUNT(*) FROM labels WHERE step IS NOT NULL"
        ).fetchone()[0]
    assert still_sealed == 0


def test_the_opening_gate_notices_a_set_that_is_already_open(tmp_path, monkeypatch):
    from agentdoctor.data import db

    db_path = tmp_path / "t.db"
    with db.open_db(db_path) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, source, n_steps, n_agents, is_multi_agent, agents_json, "
            "split) VALUES (?,?,?,?,?,?,?)",
            ("te_0", "trajerrbench", 10, 1, 0, '["assistant"]', third_split.TEST_SPLIT),
        )
        conn.execute("INSERT INTO labels (run_id, step, step_valid) VALUES (?,?,?)", ("te_0", 7, 1))
        conn.commit()
    monkeypatch.setattr(third_split, "read_sealed_labels", lambda *a, **k: {"te_0": 7})

    checks = third_open.check_preconditions(db_path=db_path, require_tag=False)
    names = {name: ok for name, ok, _ in checks.checks}
    assert names["not already opened"] is False


def test_the_seal_itself_is_one_of_the_preconditions(tmp_path, monkeypatch):
    """A seal that does not verify must block the opening, not merely be noted."""
    from agentdoctor.data import db

    db_path = tmp_path / "t.db"
    with db.open_db(db_path):
        pass
    monkeypatch.setattr(third_split, "read_sealed_labels", lambda *a, **k: {})

    def broken(**_kwargs):
        raise third_split.SealBroken("the sealed file has changed since it was sealed")

    monkeypatch.setattr(third_split, "verify_seal", broken)
    checks = third_open.check_preconditions(db_path=db_path, require_tag=False)
    names = {name: ok for name, ok, _ in checks.checks}
    assert names["seal verifies"] is False
    assert checks.ok is False


def test_the_gate_reports_every_check_rather_than_stopping_at_the_first_failure(
    tmp_path, monkeypatch
):
    """A gate that short-circuits tells you one thing to fix at a time. This one lists them all,
    which is what makes `third check` usable before the freeze rather than only after it."""
    from agentdoctor.data import db

    db_path = tmp_path / "t.db"
    with db.open_db(db_path):
        pass
    monkeypatch.setattr(third_split, "read_sealed_labels", lambda *a, **k: {"te_0": 1})
    checks = third_open.check_preconditions(db_path=db_path, require_tag=False)
    assert len(checks.checks) == 6
    described = checks.describe()
    assert described.count("[OK ]") + described.count("[NO ]") == 6


def test_the_routing_payload_round_trips_through_json(tmp_path):
    """The freeze reads `third_routing.json` written by another process, so the shape it expects
    has to survive a JSON round trip — floats, nested detail and all."""
    payload = json.loads(json.dumps(_routing("b"), default=str))
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("version: 1\n", encoding="utf-8")
    block = freeze_third_policy(payload, frozen_path=frozen, tag=False)
    assert "tau_prime: 0.3500" in block
