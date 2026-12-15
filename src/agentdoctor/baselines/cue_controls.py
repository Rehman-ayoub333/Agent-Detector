"""Cue-controlled baselines for RQ1 (DEC-071).

Two published audits say the same thing about this benchmark family, from different directions:

* **Structural Baselines Matter** (arXiv:2610.16661, ref [20]) — simple position rules
  ("always first", "always last") score close to several published methods, and many methods do
  not clearly beat them. So a ranker has to be shown to beat *position*, not just chance.
* **Auditing Failure Attribution** (arXiv:2610.17747, ref [21]) — on Who&When Pro a TF-IDF
  classifier finds the injected step 95-100% of the time in some systems, because injection
  leaves a "reasoning stops here" cue, and fine-tuned judges drop 31-99 points when it is
  removed. So a ranker that reads step text has to be shown to beat *bag-of-words on that text*.

Everything here is free and offline: no LLM call, no network, no test set. DEC-060 still holds —
these run on **val** and **routerfit** only, and `guard_against_test_sets` enforces it.

Each baseline is expressed as a *ranking* over a run's steps and then measured with
`scorer.evaluate.evaluate_ranking`, i.e. the same recall@k and the same bootstrap CI as the
scorer itself. Rows produced any other way would not be comparable, which is the whole point of
putting them in one table.

The "reasoning stops here" detector of [21] is **not** implemented: see `CUE_DETECTOR_STATUS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from agentdoctor.baselines.rules import step_text
from agentdoctor.logging_setup import get_logger
from agentdoctor.scorer.embed import SEMANTIC_FEATURE_NAMES
from agentdoctor.scorer.evaluate import RunRanking, rank_runs
from agentdoctor.scorer.features import (
    AGENT_FEATURES,
    KIND_FEATURES,
    POSITION_FEATURES,
    RULE_FEATURES,
    TEXT_FEATURES,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agentdoctor.schema import Run

log = get_logger("baselines.cue_controls")

SEED = 42

# --------------------------------------------------------------------------- the text ablation

# What the scorer keeps when every feature computed from the step's own text is taken away:
# position in the trace, which agent spoke, and what kind of step it is. Nothing that reads the
# reasoning. This is the row that says how much of recall@1 is cue reading.
NO_TEXT_FEATURES: tuple[str, ...] = (*POSITION_FEATURES, *AGENT_FEATURES, *KIND_FEATURES)

# Dropped, and why each group counts as reading the text:
#   TEXT_FEATURES    - lengths, hedging and negation counts, taken from the step's text
#   RULE_FEATURES    - regex over the text (tool error, empty output, exact duplicate)
#   SEMANTIC_*       - potion-base-8M embeddings of the text, as cosines and 16 PCA components
NO_TEXT_DROPPED: tuple[str, ...] = (*TEXT_FEATURES, *RULE_FEATURES, *SEMANTIC_FEATURE_NAMES)

# --------------------------------------------------------------------------- [21]'s cue detector

CUE_DETECTOR_STATUS = "pending"
CUE_DETECTOR_REASON = (
    "The publication file (docs/paper/AgentDoctor_publication_file.pdf, checked 14 Dec 2026) "
    "states only *that* a 'reasoning stops here' cue exists and that a TF-IDF classifier exploits "
    "it (Part 2 section 1, 'Papers that question the benchmarks'; and G4). It gives no definition "
    "of the detector: not the cue's surface form, not the window it is measured over, not the "
    "decision rule, not whether it is a rule or a trained model. Implementing it from that "
    "description would mean inventing a method and attributing it to arXiv:2610.17747. Deferred "
    "until the paper itself is read."
)


# --------------------------------------------------------------------------- structural rules


def always_first_rankings(frame: pd.DataFrame) -> list[RunRanking]:
    """[20]'s "always first": rank the steps in trace order, step 0 on top."""
    return rank_runs(frame, -frame["idx"].to_numpy(dtype=np.float64))


def always_last_rankings(frame: pd.DataFrame) -> list[RunRanking]:
    """[20]'s "always last": rank the steps in reverse trace order, the final step on top.

    On Who&When Pro this is the stronger of the two rules: M1 measured the label prior at
    relative position 0.975, i.e. essentially the last step.
    """
    return rank_runs(frame, frame["idx"].to_numpy(dtype=np.float64))


def b1_rankings(frame: pd.DataFrame, relative_position: float) -> list[RunRanking]:
    """B1 as a *ranking*: its predicted step on top, then B0's order underneath.

    B1 only ever names one step ("first tool error, else first duplicate, else B0"), and recall@k
    needs a full order. Putting the rule's pick first and falling back to B0's
    closest-to-the-prior order is the faithful extension, and it reproduces B1 exactly at k = 1.

    The rule is reconstructed from the feature table rather than from `Run` objects:
    `tool_error_regex` is `has_tool_error(step)` and `exact_duplicate_of_earlier_step` is
    `first_duplicate_step(run) == step.idx`, which are the same two predicates `b1_predict` uses.
    """
    base = -(frame["rel_pos"] - relative_position).abs().to_numpy(dtype=np.float64)
    bonus = np.zeros(len(frame), dtype=np.float64)

    # Positional, not label-based: a feature frame read back from Parquet has a RangeIndex, but a
    # filtered one does not, and `bonus` is indexed by row position.
    working = frame.reset_index(drop=True)
    for _, group in working.groupby("run_id", sort=False):
        ordered = group.sort_values("idx")
        hit = ordered[ordered["tool_error_regex"] > 0]
        if hit.empty:
            hit = ordered[ordered["exact_duplicate_of_earlier_step"] > 0]
        if hit.empty:
            continue  # b0_fallback: `base` alone already is B0's order
        bonus[int(hit.index[0])] = 10.0

    return rank_runs(frame, base + bonus)


# --------------------------------------------------------------------------- the label leak

# Found on 15 Dec 2026 while reading the TF-IDF probe's strongest terms, which included the
# bigrams "is_injected true" and "true is_replayed". In the `debate` and `dylan` frameworks a
# step's `content` is a serialised per-agent turn list that carries the injection harness's own
# flags, so the literal string below appears **inside the model's input** on the decisive step.
# That is not a stylistic cue of the kind arXiv:2610.17747 describes; it is the ground-truth label.
LEAK_PATTERN = "'is_injected': True"


@dataclass
class LeakAudit:
    """How often the harness flag appears in step text, and whether it marks the label."""

    set_name: str = ""
    n_runs: int = 0
    n_marked_runs: int = 0
    n_marked_is_label: int = 0
    frameworks: dict[str, int] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """Share of the set whose decisive step is marked by the flag."""
        return self.n_marked_is_label / self.n_runs if self.n_runs else 0.0

    @property
    def precision(self) -> float:
        """Share of marked runs where the first marked step *is* the decisive step."""
        return self.n_marked_is_label / self.n_marked_runs if self.n_marked_runs else 0.0


def audit_label_leak(runs: list[Run], set_name: str) -> LeakAudit:
    """Count runs whose step text contains `LEAK_PATTERN`, and whether it marks the label."""
    audit = LeakAudit(set_name=set_name, n_runs=len(runs))
    for run in runs:
        marked = [step.idx for step in run.steps if LEAK_PATTERN in step_text(step)]
        if not marked:
            continue
        audit.n_marked_runs += 1
        framework = run.meta.framework or "<unknown>"
        audit.frameworks[framework] = audit.frameworks.get(framework, 0) + 1
        if marked[0] == run.label.step:
            audit.n_marked_is_label += 1
    return audit


def leak_rankings(
    frame: pd.DataFrame, step_texts: StepTexts, relative_position: float
) -> list[RunRanking]:
    """A two-line "detector": the step whose text contains the harness flag, on top of B0.

    Same shape as `b1_rankings` so the row is comparable: the rule's pick first, B0's order
    underneath for every run the rule says nothing about. Its recall@1 is therefore B0's recall
    plus whatever the flag adds, and the difference is the leak measured in points.
    """
    base = -(frame["rel_pos"] - relative_position).abs().to_numpy(dtype=np.float64)
    marked = np.array(
        [LEAK_PATTERN in text for text in step_texts.aligned(frame)], dtype=bool
    )
    bonus = np.zeros(len(frame), dtype=np.float64)

    # Only the *earliest* marked step is promoted, which is what `audit_label_leak` counts. A run
    # can carry the flag on several steps, and boosting them all would let the position prior,
    # not the flag, decide which of them ends up on top.
    working = frame.reset_index(drop=True)
    for _, group in working.groupby("run_id", sort=False):
        hits = group.index[marked[group.index.to_numpy()]]
        if len(hits):
            bonus[int(group.loc[hits, "idx"].idxmin())] = 10.0

    return rank_runs(frame, base + bonus)


# --------------------------------------------------------------------------- [21]'s TF-IDF probe


@dataclass
class TfidfStepClassifier:
    """[21]'s probe: TF-IDF over a step's text + logistic regression, one row per step.

    Fit on the Who&When Pro **train** split only. If this reaches the scorer's recall, then the
    benchmark's label is predictable from surface word statistics and the scorer's semantic
    features are not earning their keep — which is exactly what [21] reports.

    `class_weight="balanced"` for the same reason as the scorer's LogReg: one positive step per
    run against six or more negatives.
    """

    max_features: int = 50_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 3
    seed: int = SEED
    vectoriser: Any = None
    model: Any = None
    n_train_rows: int = 0
    n_train_runs: int = 0
    n_vocabulary: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def fit(self, texts: list[str], labels: list[int], *, n_runs: int = 0) -> TfidfStepClassifier:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.vectoriser = TfidfVectorizer(
            lowercase=True,
            sublinear_tf=True,
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
        )
        matrix = self.vectoriser.fit_transform(texts)
        self.model = LogisticRegression(
            max_iter=2000, random_state=self.seed, class_weight="balanced"
        ).fit(matrix, np.asarray(labels, dtype=np.int64))

        self.n_train_rows = len(texts)
        self.n_train_runs = n_runs
        self.n_vocabulary = len(self.vectoriser.vocabulary_)
        log.info(
            "tf-idf probe fitted on %d step rows (%d runs), %d features",
            self.n_train_rows,
            self.n_train_runs,
            self.n_vocabulary,
            extra={"event": "tfidf_fit"},
        )
        return self

    def score(self, texts: list[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("TfidfStepClassifier.score before fit")
        return np.asarray(
            self.model.predict_proba(self.vectoriser.transform(texts))[:, 1], dtype=np.float64
        )

    def top_terms(self, top: int = 20) -> list[tuple[str, float]]:
        """The terms that most raise P(decisive step). The cue, if there is one, shows up here."""
        if not self.is_fitted:
            return []
        names = np.asarray(self.vectoriser.get_feature_names_out())
        weights = np.asarray(self.model.coef_, dtype=np.float64).ravel()
        order = np.argsort(weights)[::-1][:top]
        return [(str(names[i]), float(weights[i])) for i in order]


@dataclass
class StepTexts:
    """Step texts for one set, aligned to a feature frame by (run_id, idx)."""

    texts: dict[tuple[str, int], str] = field(default_factory=dict)

    @classmethod
    def of(cls, runs: list[Run]) -> StepTexts:
        return cls(
            texts={
                (run.run_id, step.idx): step_text(step) for run in runs for step in run.steps
            }
        )

    def aligned(self, frame: pd.DataFrame) -> list[str]:
        """One text per frame row, in frame order. Missing rows become the empty string.

        Empty rather than an error: a step with no text is a real case (`empty_output` is a
        feature), and a silent misalignment would be far worse than a zero-signal row.
        """
        return [
            self.texts.get((str(run_id), int(idx)), "")
            for run_id, idx in zip(frame["run_id"], frame["idx"], strict=True)
        ]


def tfidf_rankings(
    probe: TfidfStepClassifier, frame: pd.DataFrame, step_texts: StepTexts
) -> list[RunRanking]:
    """Rank a set's steps by the TF-IDF probe's P(decisive step)."""
    return rank_runs(frame, probe.score(step_texts.aligned(frame)))


def fit_tfidf_probe(
    train_frame: pd.DataFrame, train_texts: StepTexts, **kwargs: Any
) -> TfidfStepClassifier:
    """Fit the probe on the train feature table, dropping unscoreable rows as the scorer does."""
    from agentdoctor.scorer.build import trainable

    usable = trainable(train_frame)
    return TfidfStepClassifier(**kwargs).fit(
        train_texts.aligned(usable),
        [int(value) for value in usable["y"]],
        n_runs=int(usable["run_id"].nunique()),
    )
