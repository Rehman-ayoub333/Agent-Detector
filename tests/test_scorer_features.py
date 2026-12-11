"""E1 tests: feature values on a toy trace, and that PCA/scaler see train rows only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentdoctor.schema import Label, Meta, Run, Step, Task
from agentdoctor.scorer import embed as embed_mod
from agentdoctor.scorer.build import (
    FEATURE_NAMES,
    FeatureBuilder,
    read_features,
    trainable,
    write_features,
)
from agentdoctor.scorer.embed import (
    COSINE_FEATURES,
    PCA_FEATURES,
    SemanticFeaturiser,
    cosine_features,
)
from agentdoctor.scorer.features import (
    BASE_FEATURE_NAMES,
    RunContext,
    run_features,
    step_features,
)

# Long enough to pass B1's MIN_DUPLICATE_CHARS threshold, so the duplicate rule can actually fire.
# A shorter string is ignored on purpose: "ok" twice is noise, not a loop.
DUPLICATED_TEXT = "Find the 2 pencils in the drawer and then put them away carefully."

# A 4-step trace with known properties:
#   step 1  Planner   plain message, 1 number
#   step 2  Solver    tool call whose text carries an error marker
#   step 3  Solver    same agent again, hedging words, a question mark
#   step 4  Checker   final step, exact duplicate of step 1's text
TOY = Run(
    run_id="toy",
    source="who_when_pro",
    task=Task(question="How many pencils are in the drawer?"),
    agents=["Planner", "Solver", "Checker"],
    steps=[
        Step(idx=1, agent="Planner", kind="message", content=DUPLICATED_TEXT),
        Step(
            idx=2,
            agent="Solver",
            kind="tool_call",
            content="Traceback: the search tool failed to return results.",
            tool_name="search",
        ),
        Step(
            idx=3,
            agent="Solver",
            kind="message",
            content="Maybe we should assume there are three? I am unsure about this.",
        ),
        Step(idx=4, agent="Checker", kind="message", content=DUPLICATED_TEXT),
    ],
    label=Label(agent="Solver", step=2, mode="A.1", family="action"),
    meta=Meta(framework="toy", benchmark="toybench", group_id="g", split="train"),
)


def features_of(step_idx: int) -> dict[str, float]:
    context = RunContext.of(TOY)
    return step_features(TOY, TOY.steps[step_idx - 1], context)


# --------------------------------------------------------------------------- shape


def test_the_feature_set_matches_the_spec_counts() -> None:
    """04 §2.2: about 45 features in total."""
    assert len(BASE_FEATURE_NAMES) == 24
    assert len(COSINE_FEATURES) == 4
    assert len(PCA_FEATURES) == 16
    assert len(FEATURE_NAMES) == 44
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES), "no duplicate feature names"


def test_every_base_feature_is_produced_and_numeric() -> None:
    row = features_of(1)
    assert set(row) == set(BASE_FEATURE_NAMES)
    assert all(isinstance(value, float) for value in row.values())


# --------------------------------------------------------------------------- position


def test_position_features_on_the_toy_trace() -> None:
    first, second, last = features_of(1), features_of(2), features_of(4)

    assert (first["step_idx"], first["is_first"], first["is_last"]) == (1.0, 1.0, 0.0)
    assert first["rel_pos"] == pytest.approx(0.25)
    assert first["steps_remaining"] == 3.0
    assert second["rel_pos"] == pytest.approx(0.5)
    assert (last["is_first"], last["is_last"]) == (0.0, 1.0)
    assert last["steps_remaining"] == 0.0
    assert all(row["n_steps"] == 4.0 for row in (first, second, last))


# --------------------------------------------------------------------------- agent


def test_agent_features_on_the_toy_trace() -> None:
    step1, step2, step3, step4 = (features_of(i) for i in (1, 2, 3, 4))

    # step 2 switches Planner -> Solver; step 3 stays Solver
    assert step1["agent_changed"] == 0.0, "the first step has no predecessor"
    assert step2["agent_changed"] == 1.0
    assert step3["agent_changed"] == 0.0
    assert step4["agent_changed"] == 1.0

    # Solver speaks twice of four steps
    assert step2["agent_step_share"] == pytest.approx(0.5)
    assert step1["agent_step_share"] == pytest.approx(0.25)

    assert step2["agent_first_appearance"] == 1.0
    assert step3["agent_first_appearance"] == 0.0, "Solver already appeared at step 2"

    # Checker owns the last step
    assert step4["is_final_answer_agent"] == 1.0
    assert step1["is_final_answer_agent"] == 0.0
    assert all(row["n_agents"] == 3.0 for row in (step1, step2, step3, step4))


# --------------------------------------------------------------------------- kind


def test_kind_features_are_one_hot() -> None:
    message, tool_call = features_of(1), features_of(2)

    assert (message["is_message"], message["is_tool_call"], message["is_tool_result"]) == (
        1.0,
        0.0,
        0.0,
    )
    assert (tool_call["is_tool_call"], tool_call["is_message"]) == (1.0, 0.0)
    for idx in (1, 2, 3, 4):
        row = features_of(idx)
        assert row["is_message"] + row["is_tool_call"] + row["is_tool_result"] == 1.0


# --------------------------------------------------------------------------- text stats


def test_text_stats_on_the_toy_trace() -> None:
    step1, step3 = features_of(1), features_of(3)

    assert step1["n_chars"] == float(len(DUPLICATED_TEXT))
    assert step1["n_numbers"] == 1.0, "the '2'"
    assert step1["has_question_mark"] == 0.0
    assert step3["has_question_mark"] == 1.0
    # "Maybe", "assume", "unsure" are all in HEDGING_WORDS
    assert step3["n_hedging"] == 3.0
    assert step1["n_hedging"] == 0.0
    assert step1["n_lines"] == 1.0


def test_chars_over_run_median_is_relative_to_the_run() -> None:
    rows = run_features(TOY)
    ratios = [row["chars_over_run_median"] for row in rows]

    assert all(ratio > 0 for ratio in ratios)
    # the median step has a ratio of exactly 1 by construction
    assert any(ratio == pytest.approx(1.0) for ratio in ratios)


def test_negation_counts_whole_words_only() -> None:
    from agentdoctor.scorer.features import _count_words

    assert _count_words("it did not work", ("not",)) == 1
    assert _count_words("another notation", ("not",)) == 0, "'notation' is not 'not'"
    assert _count_words("I am not sure", ("not sure",)) == 1


# --------------------------------------------------------------------------- rule flags


def test_rule_flags_reuse_the_b1_signals() -> None:
    step1, step2, step4 = features_of(1), features_of(2), features_of(4)

    assert step2["tool_error_regex"] == 1.0, "'Traceback' and 'failed'"
    assert step1["tool_error_regex"] == 0.0
    # step 4 repeats step 1's text exactly
    assert step4["exact_duplicate_of_earlier_step"] == 1.0
    assert step1["exact_duplicate_of_earlier_step"] == 0.0
    assert step1["empty_output"] == 0.0


def test_the_duplicate_flag_ignores_short_repeats() -> None:
    """Short repeats are deliberately not flagged: "ok" twice is noise, not a loop."""
    run = TOY.model_copy(deep=True)
    run.steps[0].content = "ok"
    run.steps[3].content = "ok"

    rows = run_features(run)
    assert all(row["exact_duplicate_of_earlier_step"] == 0.0 for row in rows)


def test_empty_output_flag_fires_on_a_blank_step() -> None:
    run = TOY.model_copy(deep=True)
    run.steps[0].content = "   "
    assert step_features(run, run.steps[0])["empty_output"] == 1.0


# --------------------------------------------------------------------------- semantic


class FakeEmbedder:
    """Deterministic 8-dim vectors keyed by text, so no model download is needed.

    The hash seeds a generator rather than being reinterpreted as float bytes: raw sha256 bytes
    viewed as float32 give values around 1e38, which overflow when PCA squares them and make
    every cosine meaningless.
    """

    model_name = "fake"

    def encode(self, texts: list[str]) -> np.ndarray:
        import hashlib

        out = np.zeros((len(texts), 8), dtype=np.float32)
        for row, text in enumerate(texts):
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)
            out[row] = np.random.default_rng(seed).normal(size=8)
        return out


def test_cosine_features_have_the_expected_structure() -> None:
    vectors = FakeEmbedder().encode(
        [TOY.task.question] + [step.content for step in TOY.steps]
    )
    rows = cosine_features(TOY, vectors)

    assert len(rows) == 4
    assert set(rows[0]) == set(COSINE_FEATURES)
    assert rows[0]["cos_prev"] == 0.0, "the first step has no previous step"
    assert rows[0]["novelty"] == 1.0, "the first step is maximally novel"
    for row in rows:
        assert -1.01 <= row["cos_task"] <= 1.01


def test_a_repeated_step_has_low_novelty() -> None:
    """Step 4 repeats step 1 exactly, so nothing about it is new."""
    vectors = FakeEmbedder().encode(
        [TOY.task.question] + [step.content for step in TOY.steps]
    )
    rows = cosine_features(TOY, vectors)

    assert rows[3]["novelty"] == pytest.approx(0.0, abs=1e-5)
    assert rows[3]["novelty"] < rows[2]["novelty"]


def test_a_too_short_step_gets_zeroed_cosines() -> None:
    run = TOY.model_copy(deep=True)
    run.steps[0].content = "ok"
    vectors = FakeEmbedder().encode([run.task.question] + [s.content for s in run.steps])

    rows = cosine_features(run, vectors)
    assert all(rows[0][name] == 0.0 for name in COSINE_FEATURES)


def test_cosine_features_survive_an_empty_embedding_matrix() -> None:
    rows = cosine_features(TOY, np.zeros((0, 8), dtype=np.float32))
    assert len(rows) == 4
    assert all(value == 0.0 for row in rows for value in row.values())


# --------------------------------------------------------------------------- train-only fitting


def make_run(run_id: str, split: str, n_steps: int = 4, label_step: int = 2) -> Run:
    run = TOY.model_copy(deep=True)
    run.run_id = run_id
    run.meta.split = split
    run.steps = run.steps[:n_steps]
    run.label = Label(agent="Solver", step=min(label_step, n_steps), mode="A.1", family="action")
    return run


def builder_with_fake_embedder() -> FeatureBuilder:
    semantic = SemanticFeaturiser(n_components=4)
    semantic.embedder = FakeEmbedder()  # type: ignore[assignment]
    return FeatureBuilder(semantic=semantic)


def test_pca_is_fitted_on_train_rows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """04 §2.2 / DEC-002: letting val or test geometry into the PCA would be leakage."""
    seen: list[list[str]] = []
    real_embed_run = embed_mod.embed_run

    def spy(run: Run, embedder):
        seen.append([run.run_id])
        return real_embed_run(run, embedder)

    monkeypatch.setattr(embed_mod, "embed_run", spy)

    train = [make_run("train_1", "train"), make_run("train_2", "train")]
    builder = builder_with_fake_embedder()
    builder.semantic.fit(train, split_name="train")

    fitted_on = {run_id for batch in seen for run_id in batch}
    assert fitted_on == {"train_1", "train_2"}, f"PCA saw non-train runs: {fitted_on}"
    assert builder.semantic.fitted_on == "train"
    assert builder.semantic.n_fit_rows == 8, "2 runs x 4 steps"


def test_transforming_val_does_not_refit_the_pca() -> None:
    train = [make_run("train_1", "train"), make_run("train_2", "train")]
    builder = builder_with_fake_embedder().fit(train)

    components_before = np.array(builder.semantic.pca.components_, copy=True)
    rows_before = builder.semantic.n_fit_rows

    builder.transform([make_run("val_1", "val")], split="val")

    assert builder.semantic.n_fit_rows == rows_before, "fit row count must not change"
    assert np.array_equal(builder.semantic.pca.components_, components_before)


def test_transform_before_fit_is_refused() -> None:
    builder = builder_with_fake_embedder()
    with pytest.raises(RuntimeError, match="before transform"):
        builder.transform([make_run("x", "train")])


def test_scale_before_fit_is_refused() -> None:
    import pandas as pd

    builder = builder_with_fake_embedder()
    builder.semantic.fit([make_run("t", "train")], split_name="train")
    builder.scaler = None
    with pytest.raises(RuntimeError, match="before scale"):
        builder.scale(pd.DataFrame({name: [0.0] for name in FEATURE_NAMES}))


def test_scaler_is_fitted_on_train_and_standardises_it() -> None:
    train = [make_run(f"train_{i}", "train", label_step=(i % 3) + 1) for i in range(6)]
    builder = builder_with_fake_embedder().fit(train)

    frame = builder.transform(train, split="train")
    scaled = builder.scale(frame)

    # a standardised train matrix has near-zero mean on non-constant columns
    varying = scaled[:, scaled.std(axis=0) > 1e-9]
    assert np.abs(varying.mean(axis=0)).max() < 1e-6


# --------------------------------------------------------------------------- the table


def test_feature_table_has_one_row_per_step_and_one_positive_per_run() -> None:
    train = [make_run("train_1", "train"), make_run("train_2", "train")]
    builder = builder_with_fake_embedder().fit(train)

    frame = builder.transform(train, split="train")

    assert len(frame) == 8
    assert list(frame.columns)[:2] == ["run_id", "idx"]
    # 04 §2.1: exactly one positive per run
    assert frame.groupby("run_id")["y"].sum().tolist() == [1, 1]
    assert frame["idx"].tolist() == [1, 2, 3, 4, 1, 2, 3, 4]


def test_the_table_has_no_duplicate_column_names() -> None:
    """`idx` was once both an identifier and a feature, which broke Parquet entirely."""
    train = [make_run("train_1", "train")]
    builder = builder_with_fake_embedder().fit(train)
    frame = builder.transform(train, split="train")

    assert len(set(frame.columns)) == len(frame.columns)
    assert "step_idx" in frame.columns, "the position feature"
    assert "idx" in frame.columns, "the identifier column"


def test_table_contains_every_declared_feature() -> None:
    train = [make_run("train_1", "train")]
    builder = builder_with_fake_embedder().fit(train)
    frame = builder.transform(train, split="train")

    for name in FEATURE_NAMES:
        assert name in frame.columns, name
    assert not frame[list(FEATURE_NAMES)].isna().any().any(), "no NaNs in the feature matrix"


def test_trainable_drops_unscoreable_and_positive_free_runs() -> None:
    good = make_run("good", "train")
    unscoreable = make_run("unscoreable", "train")
    unscoreable.label = Label(agent="Solver", step=None, step_valid=False, raw_step="99")

    builder = builder_with_fake_embedder().fit([good])
    frame = builder.transform([good, unscoreable], split="train")

    assert set(frame["run_id"]) == {"good", "unscoreable"}, "both are kept in the table"
    kept = trainable(frame)
    assert set(kept["run_id"]) == {"good"}, "only the scoreable run is trainable"


def test_features_round_trip_through_parquet(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("agentdoctor.scorer.build.FEATURES_DIR", tmp_path)
    train = [make_run("train_1", "train")]
    builder = builder_with_fake_embedder().fit(train)
    frame = builder.transform(train, split="train")

    write_features(frame, "vtest", "train")
    reloaded = read_features("vtest", "train")

    assert reloaded is not None
    assert len(reloaded) == len(frame)
    assert list(reloaded.columns) == list(frame.columns)
    assert read_features("vtest", "absent") is None
