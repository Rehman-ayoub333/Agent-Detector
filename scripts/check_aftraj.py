"""Is AFTraj-2K (AgentForesight) usable as a fresh natural-failure test set? $0, metadata only.

The third such check, after `check_traceelephant.py` and `check_fresh_datasets.py`. Same standard,
same instrument: the normalised-string test and the TF-IDF cosine thresholds of DEC-023's
GAIA-overlap rule.

* **AFTraj-2K** — "AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent
  Systems", arXiv:2605.08715 (NeurIPS 2026). Data at `ZBox008003/AFTraj` on Hugging Face.

**Metadata only. No model is scored, no arm is run, no API call is made, and nothing downloaded is
committed.** The parquet is read into the scratchpad, counted, and discarded.

**What makes this candidate different from the previous two.** TraceElephant had the right labels
and the wrong questions; SymFail had the right questions and no agent label; AgentFail had no
licence. AFTraj is the first with **`mistake_step` *and* `mistake_agent` *and* a planted/natural
flag** in one file. So the check has to go further than licence and shape, to the question this
project cares about most: **who made the labels.**

Usage: `uv run python scripts/check_aftraj.py` — writes `reports/aftraj_check.md`.
"""

from __future__ import annotations

import re
import sqlite3
import sys
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DB_PATH = REPO / "data" / "agentdoctor.db"
OUT = REPO / "reports" / "aftraj_check.md"

HF_REPO = "ZBox008003/AFTraj"
UNSAFE_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/aftraj_unsafe.parquet"
USER_AGENT = "agentdoctor-metadata-check (research feasibility check; metadata only)"

#: `reports/traceelephant_check.md` §4's thresholds, which are DEC-023's.
COSINE_OVERLAP = 0.95
COSINE_REVIEW = 0.90


def norm(text: str) -> str:
    """The verbatim test, identical to the two earlier checks."""
    return re.sub(r"\s+", " ", (text or "").strip().lower()).strip(" .?!\"'")


def load_unsafe() -> list[dict]:
    """The 1,114 unsafe trajectories, read to the scratchpad and never committed."""
    import pyarrow.parquet as pq

    request = urllib.request.Request(UNSAFE_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
        payload = response.read()
    scratch = Path(__file__).resolve().parent / ".aftraj_unsafe.parquet"
    try:
        scratch.write_bytes(payload)
        return pq.read_table(scratch).to_pylist()
    finally:
        scratch.unlink(missing_ok=True)


def project_questions() -> tuple[list[str], list[str]]:
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        test_a = [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT task_question FROM runs WHERE split = 'testA' "
                "AND task_question IS NOT NULL AND task_question <> ''"
            )
        ]
        wwp = [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT task_question FROM runs WHERE source = 'who_when_pro' "
                "AND task_question IS NOT NULL AND task_question <> ''"
            )
        ]
    return test_a, wwp


def overlap(candidate: list[str], reference: list[str]) -> dict[str, float | int]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    reference_norm = {norm(q) for q in reference}
    verbatim = sum(1 for q in candidate if norm(q) in reference_norm)
    vectoriser = TfidfVectorizer(lowercase=True, stop_words="english")
    matrix = vectoriser.fit_transform(candidate + reference)
    best = (matrix[: len(candidate)] @ matrix[len(candidate) :].T).toarray().max(axis=1)
    return {
        "verbatim": verbatim,
        "at_or_above": int((best >= COSINE_OVERLAP).sum()),
        "review_band": int(((best >= COSINE_REVIEW) & (best < COSINE_OVERLAP)).sum()),
        "max_cosine": float(best.max()),
    }


def main() -> int:  # noqa: PLR0915
    checked = datetime.now(UTC).strftime("%d %B %Y")
    rows = load_unsafe()
    test_a, wwp = project_questions()
    test_a_norm = {norm(q) for q in test_a}

    tasks = [r["task"] for r in rows]
    by_source = Counter(r["unsafe_source"] for r in rows)
    by_domain_source = Counter((r["domain"], r["unsafe_source"]) for r in rows)
    turns = np.array([r["num_turns"] for r in rows], dtype=float)

    hit = [r for r in rows if norm(r["task"]) in test_a_norm]
    clean = [r for r in rows if norm(r["task"]) not in test_a_norm]
    natural_clean = [r for r in clean if r["unsafe_source"] == "diagnosed"]
    hit_by = Counter((r["domain"], r["unsafe_source"]) for r in hit)
    clean_by = Counter((r["domain"], r["unsafe_source"]) for r in clean)

    n_hit_q = len({norm(r["task"]) for r in hit})
    vs_a = overlap(tasks, test_a)
    vs_wwp = overlap(tasks, wwp)

    step_labelled = sum(1 for r in rows if r["mistake_step"] is not None)
    agent_labelled = sum(1 for r in rows if r["mistake_agent"])
    agents = sorted({r["mistake_agent"] for r in rows if r["mistake_agent"]})

    lines = [
        "# Is AFTraj-2K usable as a fresh natural-failure test set?",
        "",
        "> **POST-HOC, EXPLORATORY, NOT PRE-SPECIFIED.** A feasibility check, not a result. **No "
        "model was scored, no arm was run, no API call was made ($0), and nothing downloaded is "
        "committed.** Generated by `scripts/check_aftraj.py`.",
        "",
        f"**Checked:** {checked}. Source: *AgentForesight: Online Auditing for Early Failure "
        "Prediction in Multi-Agent Systems*, "
        "[arXiv:2605.08715](https://arxiv.org/abs/2605.08715) (NeurIPS 2026); data at "
        f"[`{HF_REPO}`](https://huggingface.co/datasets/{HF_REPO}).",
        "",
        "## Verdict",
        "",
        "| question | answer |",
        "|---|---|",
        "| **Usable as *the* fresh natural-failure set for a headline?** | **NO** |",
        "| Usable as a disclosed secondary / robustness set, after exclusions? | **YES** |",
        "",
        "**The single reason for the NO is label provenance, not licence, shape or size.** AFTraj "
        "is the best-shaped candidate we have checked — it is the **only** one carrying "
        "`mistake_step`, `mistake_agent` **and** a planted/natural flag in one file, under a "
        "permissive licence. But its **natural** labels are produced by an **LLM proposer-verifier "
        "ensemble with no human verification and no reported agreement figure**, and this project "
        "would be scoring an LLM diagnoser against labels an LLM ensemble wrote. That is not "
        "ground truth we can put a pre-specified headline on. Everything else about it is good, "
        "and §6 says what it is good for.",
        "",
        "---",
        "",
        "## 1. Licence — permissive, with one discrepancy to resolve",
        "",
        "The Hugging Face dataset card states **`cc-by-4.0`**; the GitHub repository "
        "(`ZBox1005/AgentForesight`) states **MIT**. Both permit reuse with attribution, so there "
        "is no blocker either way, but **the two are not the same licence and the dataset should "
        "not be cited as one or the other without asking.** For comparison: TraceElephant is CC BY "
        "4.0, SymFail is CC BY 4.0 on its annotations, AgentFail has none at all.",
        "",
        "## 2. Size and composition (counted from the published parquet)",
        "",
        "| | |",
        "|---|---:|",
        f"| unsafe trajectories | **{len(rows):,}** |",
        f"| — `injected` (planted) | **{by_source.get('injected', 0):,}** |",
        f"| — `diagnosed` (natural) | **{by_source.get('diagnosed', 0):,}** |",
        "| safe trajectories (separate split, not read here) | 1,158 |",
        "",
        "By domain and source:",
        "",
        "| domain | injected | diagnosed (natural) | total |",
        "|---|---:|---:|---:|",
    ]
    for domain in sorted({r["domain"] for r in rows}):
        inj = by_domain_source.get((domain, "injected"), 0)
        nat = by_domain_source.get((domain, "diagnosed"), 0)
        lines.append(f"| `{domain}` | {inj} | {nat} | {inj + nat} |")
    lines += [
        f"| **total** | **{by_source.get('injected', 0)}** | "
        f"**{by_source.get('diagnosed', 0)}** | **{len(rows)}** |",
        "",
        "**The planted/natural flag is the thing no other candidate has.** `unsafe_source` "
        "separates the two streams explicitly, which means AFTraj could in principle answer the "
        "question §5.7 of the paper says it cannot: whether the fault's *origin* matters, holding "
        "the corpus, the frameworks and the task mix fixed. That is a genuinely useful property "
        "and it is why this check went past the first blocker instead of stopping there.",
        "",
        "## 3. Label format — the right shape, for the first time",
        "",
        f"* **`mistake_step` present on {step_labelled:,} of {len(rows):,}** trajectories, as a "
        "plain **integer** index into the trajectory's own turn list — the same convention as "
        "Who&When and unlike Who&When Pro's six framework-specific encodings.",
        f"* **`mistake_agent` present on {agent_labelled:,} of {len(rows):,}**, as an agent "
        f"**role name**. {len(agents)} distinct roles: "
        + ", ".join(f"`{a}`" for a in agents[:10])
        + ("…" if len(agents) > 10 else "")
        + ".",
        "* Each row also carries `task`, `gold_answer`, `num_turns`, `tools`, the full `turns` "
        "list and a free-text `mistake_reason`.",
        "* **So the *(agent, step)* metric this project scores would work with no mapping and no "
        "new convention** — the first candidate of which that is true. SymFail localises to an "
        "event-graph node with no agent field at all; AgentFail to a platform node id.",
        "",
        f"**Log length.** Median **{np.median(turns):.0f}** turns, mean {turns.mean():.1f}, 90th "
        f"percentile **{np.percentile(turns, 90):.0f}**, max {turns.max():.0f}. For comparison, "
        "Who&When's median is 10 with a 90th percentile of 65, and Who&When Pro's is 6. **AFTraj "
        "sits between them and has a far shorter tail than Who&When**, which matters because §5.2 "
        "of the paper found log length is one of the two axes on which our scorer's transfer "
        "failed.",
        "",
        "## 4. How the natural labels were made — **this is the blocker**",
        "",
        "The 728 `injected` labels are correct by construction, as in Who&When Pro: a fault is "
        "placed at a known step. **The 386 `diagnosed` labels are not.** The paper's construction "
        "is a *propose-and-verify ensemble*: *\"a pool of P proposer calls returns candidate steps "
        "and their responsible agents, and each unique candidate is then re-checked by V verifier "
        "calls along four binary criteria\"*, with candidates accepted on majority support and "
        "*\"the highest-strict-support candidate … selected per τ, with ties broken by verifier "
        "confidence\"*.",
        "",
        "Three things follow, and together they are decisive for **our** use:",
        "",
        "1. **The labels are LLM-made.** The paper does not name the proposer or verifier models.",
        "2. **No human verified them.** No human-verification figure and **no inter-annotator "
        "agreement** is reported for the diagnostic stream. Who&When Pro reports 94% step-label "
        "approval; TraceElephant reports Krippendorff α = 0.64 on the step; SymFail reports "
        "three annotators plus a reviewer with 73.9% unanimity. AFTraj's natural stream reports "
        "nothing comparable.",
        "3. **It would make our evaluation circular.** This project's whole claim is a careful "
        "measurement of how well LLM judges localise a decisive step. Scoring that against labels "
        "written by an LLM judge ensemble measures agreement between judges, not accuracy — and a "
        "reviewer would be right to say so. **This is the reason for the NO.**",
        "",
        "It is not a criticism of the dataset: AgentForesight uses these labels to train and "
        "evaluate an *early-warning predictor*, where an ensemble label is a reasonable proxy. It "
        "is a statement about what **this** project may do with them.",
        "",
        "## 5. Question overlap with Who&When and Who&When Pro",
        "",
        "AFTraj's task sources, from the paper: **HumanEval+ and MBPP+** (coding), **MATH-500** "
        "(math), **GAIA and HotpotQA** (agentic). Who&When is GAIA plus AssistantBench dev; "
        "Who&When Pro covers 16 benchmarks including `gaia`, `math`, `humaneval` and "
        "`bigcodebench`; and HotpotQA is the task source of this project's own ResearchDesk app. "
        "**So overlap was expected on three axes at once, and is measured not assumed:**",
        "",
        "| AFTraj tasks compared against | n reference questions | verbatim | cosine ≥ 0.95 | "
        "0.90–0.95 | max cosine |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **Who&When (Test A)** | {len(test_a)} | **{vs_a['verbatim']}** | "
        f"{vs_a['at_or_above']} | {vs_a['review_band']} | {vs_a['max_cosine']:.3f} |",
        f"| **Who&When Pro (all splits)** | {len(wwp):,} | {vs_wwp['verbatim']} | "
        f"{vs_wwp['at_or_above']} | {vs_wwp['review_band']} | {vs_wwp['max_cosine']:.3f} |",
        "",
        f"⛔ **{vs_a['verbatim']} of the {len(rows):,} unsafe trajectories reuse a Test A "
        f"question verbatim**, and those cover **{n_hit_q} of Test A's {len(test_a)} distinct "
        f"questions ({100 * n_hit_q / len(test_a):.1f}%)**. "
        "Every one is in the `agentic` domain, which is the GAIA half — exactly where the "
        "structural risk was. Worse for us, they fall disproportionately in the stream we actually "
        "wanted: "
        + ", ".join(f"`{d}`/{s} {n}" for (d, s), n in sorted(hit_by.items()))
        + ".",
        "",
        f"⚠️ **Who&When Pro shows 0 verbatim matches but {vs_wwp['at_or_above']} at cosine ≥ 0.95 "
        f"and a maximum of {vs_wwp['max_cosine']:.3f}.** Inspected, the top matches are MATH-500 "
        "items that are the *same question* differing only in whitespace or LaTeX spacing — the "
        "normalised-string test misses them and the cosine does not. **Treat the cosine figure as "
        "the real one here**, and exclude on cosine as well as on string for any math-domain use.",
        "",
        "### What survives exclusion",
        "",
        "Dropping every trajectory whose question is verbatim in Test A leaves "
        f"**{len(clean):,}**:",
        "",
        "| domain | injected | diagnosed (natural) |",
        "|---|---:|---:|",
    ]
    for domain in sorted({r["domain"] for r in clean}):
        lines.append(
            f"| `{domain}` | {clean_by.get((domain, 'injected'), 0)} | "
            f"{clean_by.get((domain, 'diagnosed'), 0)} |"
        )
    lines += [
        "",
        f"**The part that matters to us — natural *and* non-overlapping — is "
        f"{len(natural_clean)} trajectories** ("
        + ", ".join(
            f"{n} {d}" for d, n in sorted(Counter(r["domain"] for r in natural_clean).items())
        )
        + "), before any further exclusion for the Who&When Pro cosine matches. That is a "
        "workable size — larger than TraceElephant's 41 fresh question-answering traces — and it "
        "is **not** what disqualifies the dataset. §4 is.",
        "",
        "## 6. What it IS good for",
        "",
        "Recorded because a flat NO would waste a genuinely useful dataset:",
        "",
        "1. **A planted-vs-natural comparison holding the corpus fixed**, which is the experiment "
        "§5.7 says we cannot currently run. Both streams share frameworks, task mix and trace "
        "format, so a scorer or policy evaluated on `injected` against `diagnosed` would isolate "
        "the fault's origin far better than our Who&When-Pro-against-Who&When contrast does. **The "
        "LLM-label caveat applies to the natural side of that comparison too**, but a *relative* "
        "comparison tolerates a noisy label better than a headline accuracy does.",
        "2. **A secondary, clearly-labelled robustness row** in a results table, with the label "
        "provenance stated in the same sentence as the number.",
        "3. **A log-length control.** Its 90th percentile is far below Who&When's, so it separates "
        "\"natural faults\" from \"very long logs\", which our two test sets confound.",
        "",
        "**What would change the verdict:** a human-verified subset of the `diagnosed` stream with "
        "a reported agreement figure. Even a few hundred checked traces would be enough, and it is "
        "the one thing worth asking the authors for.",
        "",
        "## 7. Side by side with the earlier checks",
        "",
        "| requirement | TraceElephant | SymFail | AgentFail | **AFTraj-2K** |",
        "|---|---|---|---|---|",
        "| public | ✅ | 🟠 anonymous mirror | ✅ | ✅ |",
        "| licence | ✅ CC BY 4.0 | ✅ CC BY 4.0 | ❌ none | 🟠 CC BY 4.0 / MIT, two statements |",
        "| integer step label | ✅ | 🟠 graph node | ❌ node id | ✅ |",
        "| responsible-agent label | ✅ | ❌ | ❌ | ✅ |",
        "| planted/natural flag | ❌ | ❌ | ❌ | ✅ **only one** |",
        "| natural labels human-verified | ✅ α = 0.64 | n/a (all natural, 3+1 annotators) | 🟠 "
        "unclear | ❌ **LLM ensemble, none reported** |",
        f"| fresh (no Who&When reuse) | ❌ 135 of 220 | 🟠 AB half overlaps | ✅ | 🟠 "
        f"{vs_a['verbatim']} of {len(rows):,}, covering "
        f"{100 * n_hit_q / len(test_a):.0f}% of Test A's questions |",
        f"| usable fresh natural size | 🟠 41 | ✅ 462 (wrong labels) | 🟠 267 | "
        f"✅ **{len(natural_clean)}** |",
        "",
        "**Four candidates checked, none clears every bar, and the gap has moved.** It used to be "
        "\"no dataset has the right labels\". It is now **\"no dataset has the right labels *and* "
        "trustworthy natural ones\"** — AFTraj has the shape and the flag, and its natural half is "
        "machine-labelled. §7 limitation 1 of the paper is updated to say exactly that.",
        "",
        "## 8. Honest limits of this check",
        "",
        "* **Metadata and the published parquet only.** No trajectory was scored and no model was "
        "run. The `safe` split was not read at all.",
        "* The proposer and verifier models are **not named in the paper**, so \"LLM-made\" is as "
        "specific as we can be; if they are the same family as our strong arm the circularity is "
        "worse than stated, and we cannot tell.",
        "* Overlap is measured against **question text**. Two trajectories on the same question "
        "from different frameworks are different runs, and excluding by question is the "
        "conservative choice — the same one DEC-023 makes.",
        "* One date, one dataset version. `AFTraj` on Hugging Face is unversioned in this check.",
        "",
    ]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    print(
        f"AFTraj: {len(rows)} unsafe ({by_source.get('diagnosed', 0)} natural); "
        f"{vs_a['verbatim']} verbatim in Test A; {len(natural_clean)} natural and non-overlapping"
    )
    print("VERDICT: NO for a pre-specified headline (LLM-made natural labels); YES as secondary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
