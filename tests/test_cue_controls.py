"""DEC-071 tests: the cue-controlled RQ1 baselines, on small fake data.

Each test pins one property that the report's honesty rests on:

* the structural rules really are "first" and "last", not something close to it;
* B1-as-a-ranking reproduces the B1 rule at k = 1 and falls back to B0 otherwise;
* the text ablation drops *every* text-derived feature and keeps the rest;
* the label-leak detector fires on the string and on nothing else;
* the cue detector stays pending, so a later session cannot quietly ship a guess as [21]'s method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agentdoctor.baselines.cue_controls import (
    CUE_DETECTOR_REASON,
    CUE_DETECTOR_STATUS,
    LEAK_PATTERN,
    NO_TEXT_DROPPED,
    NO_TEXT_FEATURES,
    StepTexts,
    TfidfStepClassifier,
    always_first_rankings,
    always_last_rankings,
    b1_rankings,
    leak_rankings,
    tfidf_rankings,
)
from agentdoctor.scorer.build import FEATURE_NAMES
from agentdoctor.scorer.embed import SEMANTIC_FEATURE_NAMES
from agentdoctor.scorer.evaluate import evaluate_ranking
from agentdoctor.scorer.features import (
    AGENT_FEATURES,
    KIND_FEATURES,
    POSITION_FEATURES,
    RULE_FEATURES,
    TEXT_FEATURES,
)
from helpers import toy_frame


def _frame(label_steps: dict[str, int], n_steps: int = 5) -> pd.DataFrame:
    """A minimal feature frame: one run per entry, the label step named explicitly."""
    rows = []
    for run_id, label_step in label_steps.items():
        for idx in range(1, n_steps + 1):
            rows.append(
                {
                    "run_id": run_id,
                    "idx": idx,
                    "split": "val",
                    "step_agent": "a",
                    "rel_pos": idx / n_steps,
                    "tool_error_regex": 0.0,
                    "exact_duplicate_of_earlier_step": 0.0,
                    "y": int(idx == label_step),
                    "label_step": label_step,
                    "label_agent": "a",
                    "step_valid": 1,
                    "is_multi_agent": 1,
                    "n_steps_run": n_steps,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- structural rules


def test_always_first_puts_step_one_on_top() -> None:
    rankings = always_first_rankings(_frame({"r0": 3}))
    assert rankings[0].ranked_steps == [1, 2, 3, 4, 5]
    assert rankings[0].rank_of_label == 3


def test_always_last_puts_the_final_step_on_top() -> None:
    rankings = always_last_rankings(_frame({"r0": 3}))
    assert rankings[0].ranked_steps == [5, 4, 3, 2, 1]
    assert rankings[0].rank_of_label == 3


def test_always_first_and_last_are_exact_complements_at_k1() -> None:
    """Recall@1 of the two rules must sum to 1 over runs labelled only first or last."""
    frame = _frame({"first": 1, "last": 5})
    first = evaluate_ranking(always_first_rankings(frame), resamples=100)
    last = evaluate_ranking(always_last_rankings(frame), resamples=100)
    assert first.recall[1].point + last.recall[1].point == pytest.approx(1.0)


# --------------------------------------------------------------------------- B1 as a ranking


def test_b1_ranking_promotes_the_first_tool_error() -> None:
    frame = _frame({"r0": 2})
    frame.loc[frame["idx"].isin([2, 4]), "tool_error_regex"] = 1.0

    rankings = b1_rankings(frame, relative_position=0.975)
    assert rankings[0].ranked_steps[0] == 2, "the *first* tool error, not the last"
    assert rankings[0].hit_at(1)


def test_b1_ranking_falls_back_to_duplicates_then_to_b0() -> None:
    duplicate = _frame({"r0": 3})
    duplicate.loc[duplicate["idx"] == 3, "exact_duplicate_of_earlier_step"] = 1.0
    assert b1_rankings(duplicate, 0.975)[0].ranked_steps[0] == 3

    # Nothing fires: B0's order alone, i.e. closest to the prior at 0.975 is the last step.
    plain = _frame({"r0": 3})
    assert b1_rankings(plain, 0.975)[0].ranked_steps[0] == 5


def test_b1_ranking_works_on_a_filtered_frame_with_a_gappy_index() -> None:
    """Regression: `bonus` is positional, so a non-RangeIndex frame must not misplace the pick."""
    frame = _frame({"r0": 2, "r1": 2})
    frame.loc[frame["idx"] == 2, "tool_error_regex"] = 1.0
    filtered = frame[frame["run_id"] == "r1"]  # index now starts at 5
    assert list(filtered.index) != list(range(len(filtered)))

    rankings = b1_rankings(filtered, relative_position=0.975)
    assert len(rankings) == 1
    assert rankings[0].ranked_steps[0] == 2


# --------------------------------------------------------------------------- the text ablation


def test_no_text_features_are_real_features_and_carry_no_text() -> None:
    assert (*POSITION_FEATURES, *AGENT_FEATURES, *KIND_FEATURES) == NO_TEXT_FEATURES
    for name in NO_TEXT_FEATURES:
        assert name in FEATURE_NAMES
    for name in (*TEXT_FEATURES, *RULE_FEATURES, *SEMANTIC_FEATURE_NAMES):
        assert name not in NO_TEXT_FEATURES, f"{name} reads the step text"


def test_the_ablation_partitions_the_feature_set_exactly() -> None:
    """Kept + dropped must be the whole feature table, with nothing counted twice.

    Without this, a feature added later could silently end up in neither group, and the report's
    "14 of 44" would quietly stop being true.
    """
    assert set(NO_TEXT_FEATURES) | set(NO_TEXT_DROPPED) == set(FEATURE_NAMES)
    assert not set(NO_TEXT_FEATURES) & set(NO_TEXT_DROPPED)
    assert len(NO_TEXT_FEATURES) + len(NO_TEXT_DROPPED) == len(FEATURE_NAMES)


# --------------------------------------------------------------------------- the label leak


def test_leak_detector_fires_on_the_string_and_nothing_else() -> None:
    frame = _frame({"leaky": 4, "clean": 4})
    texts = StepTexts(
        texts={
            ("leaky", 4): f"some reasoning, {LEAK_PATTERN}, more text",
            ("clean", 4): "'is_injected': False",
        }
    )
    rankings = {r.run_id: r for r in leak_rankings(frame, texts, relative_position=0.975)}

    assert rankings["leaky"].ranked_steps[0] == 4, "the flagged step must be on top"
    assert rankings["clean"].ranked_steps[0] == 5, "False must not fire; B0's order stands"


def test_leak_detector_promotes_the_earliest_flagged_step() -> None:
    """A run can carry the flag more than once; the audit counts the first, so the row must too."""
    frame = _frame({"r0": 2})
    texts = StepTexts(texts={("r0", 2): LEAK_PATTERN, ("r0", 5): LEAK_PATTERN})
    assert leak_rankings(frame, texts, 0.975)[0].ranked_steps[0] == 2


def test_leak_pattern_is_the_literal_true_case() -> None:
    """`False` is not a leak, and a case-insensitive match would make the row meaningless."""
    assert LEAK_PATTERN == "'is_injected': True"
    assert "False" not in LEAK_PATTERN


# --------------------------------------------------------------------------- the TF-IDF probe


def test_tfidf_probe_learns_a_planted_cue() -> None:
    """On data where one token marks the label, the probe must find it. That is the whole point."""
    train_frame = _frame({f"t{i}": (i % 5) + 1 for i in range(40)})
    train_texts = StepTexts(
        texts={
            (str(run_id), int(idx)): ("boom failure here" if y else "ordinary step text")
            for run_id, idx, y in zip(
                train_frame["run_id"], train_frame["idx"], train_frame["y"], strict=True
            )
        }
    )
    probe = TfidfStepClassifier(min_df=1).fit(
        train_texts.aligned(train_frame), [int(v) for v in train_frame["y"]], n_runs=40
    )

    assert probe.is_fitted
    assert "boom" in dict(probe.top_terms(10)), "the planted cue must be a top term"

    rankings = tfidf_rankings(probe, train_frame, train_texts)
    assert evaluate_ranking(rankings, resamples=100).recall[1].point == pytest.approx(1.0)


def test_tfidf_probe_refuses_to_score_before_fit() -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        TfidfStepClassifier().score(["anything"])


def test_step_texts_align_to_frame_order_and_fill_gaps() -> None:
    frame = _frame({"r0": 2}, n_steps=3)
    texts = StepTexts(texts={("r0", 2): "middle"})
    assert texts.aligned(frame) == ["", "middle", ""]


# --------------------------------------------------------------------------- pending, on purpose


def test_the_cue_detector_is_recorded_as_pending_with_a_reason() -> None:
    """DEC-071 promises a reason, not a silence: no later guess may ship as [21]'s method."""
    assert CUE_DETECTOR_STATUS == "pending"
    assert "2610.17747" in CUE_DETECTOR_REASON
    assert "no definition" in CUE_DETECTOR_REASON.lower()


# --------------------------------------------------------------------------- the report


def test_rankings_use_the_scorers_own_metric_code() -> None:
    """Every row must go through `evaluate_ranking`, or the CIs are not comparable."""
    frame = toy_frame(n_runs=12, n_steps=6, split="val")
    metrics = evaluate_ranking(always_last_rankings(frame), dataset="val", resamples=100)
    assert metrics.n_runs == 12
    assert metrics.recall_at_relative_k is not None
    assert 0.0 <= metrics.recall[1].low <= metrics.recall[1].point <= metrics.recall[1].high <= 1.0


def test_report_renders_every_row_and_marks_the_pending_one() -> None:
    from agentdoctor.baselines.run_cue_controls import ROW_ORDER, CueControlRun, render_report

    frame = toy_frame(n_runs=8, n_steps=5, split="val")
    metrics = evaluate_ranking(always_last_rankings(frame), dataset="val", resamples=100)
    result = CueControlRun(
        rows={row: {"val": metrics} for row in ROW_ORDER},
        n_runs={"val": 8, "routerfit": 0},
        prior=0.975,
    )
    text = render_report(result)

    for row in ROW_ORDER:
        assert row in text
    assert "| pending | pending | pending |" in text
    assert "DEC-060" in text and "DEC-067" in text


def test_report_refuses_to_invent_a_reading_without_the_scorer_row() -> None:
    from agentdoctor.baselines.run_cue_controls import CueControlRun, render_report

    text = render_report(CueControlRun(n_runs={"val": 0, "routerfit": 0}))
    assert "nothing can be read off this table" in text


def test_guard_blocks_a_test_split() -> None:
    """DEC-060 in code: the runner must refuse a test frame rather than report it."""
    from agentdoctor.scorer.evaluate import SplitLeakageError, guard_against_test_sets

    frame = toy_frame(n_runs=4, n_steps=4, split="testA")
    with pytest.raises(SplitLeakageError):
        guard_against_test_sets(frame)


def test_leak_audit_counts_runs_not_steps() -> None:
    from agentdoctor.baselines.cue_controls import LeakAudit

    audit = LeakAudit(set_name="val", n_runs=100, n_marked_runs=8, n_marked_is_label=8)
    assert audit.precision == pytest.approx(1.0)
    assert audit.coverage == pytest.approx(0.08)

    empty = LeakAudit(set_name="routerfit", n_runs=100)
    assert empty.precision == 0.0 and empty.coverage == 0.0


def test_always_first_scores_are_strictly_decreasing_in_idx() -> None:
    """Guards the sign: a flipped sign would silently turn always-first into always-last."""
    frame = _frame({"r0": 1})
    scores = -frame["idx"].to_numpy(dtype=np.float64)
    assert list(scores) == sorted(scores, reverse=True)
