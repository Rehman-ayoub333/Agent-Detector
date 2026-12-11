"""Semantic features from model2vec `potion-base-8M` (DEC-032, 04 §2.2).

Four cosine features plus 16 PCA components of the step embedding:

* `cos_task` — step against the task question
* `cos_final` — step against the run's last step
* `cos_prev` — step against the previous step
* `novelty` — 1 − max cosine to any earlier step in the same run
* `pca_00 … pca_15` — the step embedding, reduced

**The PCA is fit on the train split only** (04 §2.2 is explicit). Fitting it on all runs would let
the geometry of the test set influence the features the model trains on, which is a subtle form of
the leakage DEC-002 exists to prevent — subtle enough that it needs its own test, which
`tests/test_scorer_features.py` has.

model2vec is a static embedder: no torch, CPU only, fine on 8 GB RAM (DEC-043).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from agentdoctor.baselines.rules import step_text
from agentdoctor.logging_setup import get_logger
from agentdoctor.schema import Run

log = get_logger("scorer.embed")

EMBED_MODEL = "minishlab/potion-base-8M"  # DEC-032
N_PCA = 16  # 04 §2.2

COSINE_FEATURES = ("cos_task", "cos_final", "cos_prev", "novelty")
PCA_FEATURES = tuple(f"pca_{i:02d}" for i in range(N_PCA))
SEMANTIC_FEATURE_NAMES: tuple[str, ...] = (*COSINE_FEATURES, *PCA_FEATURES)

# A short step carries no usable signal and makes the cosines noisy.
MIN_CHARS_FOR_EMBEDDING = 8
MAX_CHARS_FOR_EMBEDDING = 4000


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


@dataclass
class Embedder:
    """Lazy wrapper around model2vec, so importing this module needs no model files."""

    model_name: str = EMBED_MODEL
    _model: object | None = field(default=None, repr=False)

    def model(self):
        if self._model is None:
            from model2vec import StaticModel

            log.info("loading %s", self.model_name, extra={"event": "embedder_load"})
            self._model = StaticModel.from_pretrained(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        clipped = [text[:MAX_CHARS_FOR_EMBEDDING] for text in texts]
        return np.asarray(self.model().encode(clipped), dtype=np.float32)


def embed_run(run: Run, embedder: Embedder) -> np.ndarray:
    """Embeddings for a run's steps plus its task question, as one matrix.

    Row 0 is the task; rows 1..n are the steps, so a single encode call covers the whole run.
    """
    texts = [run.task.question or ""]
    texts += [step_text(step) for step in run.steps]
    return embedder.encode(texts)


def cosine_features(run: Run, vectors: np.ndarray) -> list[dict[str, float]]:
    """The four cosine features for every step, from one run's embedding matrix."""
    if vectors.shape[0] < 2:
        return [dict.fromkeys(COSINE_FEATURES, 0.0) for _ in run.steps]

    unit = _normalise(vectors)
    task = unit[0]
    steps = unit[1:]
    final = steps[-1]

    out: list[dict[str, float]] = []
    for position, step in enumerate(run.steps):
        # A step too short to carry meaning would only add noise to the cosines.
        if len(step_text(step)) < MIN_CHARS_FOR_EMBEDDING:
            out.append(dict.fromkeys(COSINE_FEATURES, 0.0))
            continue

        vector = steps[position]
        earlier = steps[:position]
        # novelty = 1 - the closest any earlier step comes to this one; the first step is
        # maximally novel by definition.
        novelty = 1.0 - float(np.max(earlier @ vector)) if position else 1.0

        out.append(
            {
                "cos_task": float(vector @ task),
                "cos_final": float(vector @ final),
                "cos_prev": float(vector @ steps[position - 1]) if position else 0.0,
                "novelty": novelty,
            }
        )
    return out


@dataclass
class SemanticFeaturiser:
    """Cosines plus a PCA of the step embeddings. **The PCA is fit on train rows only.**"""

    model_name: str = EMBED_MODEL
    n_components: int = N_PCA
    embedder: Embedder = field(default_factory=Embedder)
    pca: object | None = None
    n_fit_rows: int = 0
    fitted_on: str = ""

    def __post_init__(self) -> None:
        if self.embedder.model_name != self.model_name:
            self.embedder = Embedder(self.model_name)

    @property
    def is_fitted(self) -> bool:
        return self.pca is not None

    def fit(self, runs: list[Run], *, split_name: str = "train") -> SemanticFeaturiser:
        """Fit the PCA on these runs' step embeddings. Pass **train runs only**."""
        from sklearn.decomposition import PCA

        matrices = [embed_run(run, self.embedder)[1:] for run in runs if run.steps]
        if not matrices:
            raise ValueError("cannot fit the PCA: no steps in the given runs")
        stacked = np.vstack(matrices)

        components = min(self.n_components, stacked.shape[0], stacked.shape[1])
        self.pca = PCA(n_components=components, random_state=42).fit(stacked)
        self.n_fit_rows = int(stacked.shape[0])
        self.fitted_on = split_name
        log.info(
            "PCA fitted on %d step embeddings from the %s split",
            self.n_fit_rows,
            split_name,
            extra={"event": "pca_fit"},
        )
        return self

    def transform(self, run: Run) -> list[dict[str, float]]:
        """Semantic features for one run's steps."""
        if not run.steps:
            return []
        vectors = embed_run(run, self.embedder)
        rows = cosine_features(run, vectors)

        if self.pca is None:
            raise RuntimeError("fit the PCA on the train split before transforming")

        reduced = self.pca.transform(vectors[1:])
        for position, row in enumerate(rows):
            for component in range(len(PCA_FEATURES)):
                row[PCA_FEATURES[component]] = (
                    float(reduced[position, component])
                    if component < reduced.shape[1]
                    else 0.0
                )
        return rows
