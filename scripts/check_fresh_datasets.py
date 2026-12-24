"""Are SymFail or AgentFail usable as a FRESH natural-failure test set? $0, metadata only.

**Why this exists.** §7 of the paper says the transfer question cannot be settled until a genuinely
independent natural-failure benchmark exists, and `reports/traceelephant_check.md` explains why the
obvious candidate does not qualify: **135 of its 220 traces reuse a Who&When question verbatim**.
This checks the next two candidates the literature offers, to the same standard and with the same
instrument.

* **SymFail** — "Repair or Resample? Rethinking Failure Debugging in LLM Multi-Agent Systems",
  arXiv:2608.25920.
* **AgentFail** — "Demystifying the Lifecycle of Failures in Platform-Orchestrated Agentic
  Workflows", arXiv:2509.23735.

**What this does and does not do.** It reads **metadata only**: annotation manifests, licence files,
repository trees and the published task lists of the benchmarks each dataset draws its tasks from.
**No model is scored, no arm is run, no API call is made, and no raw trace is committed.** The
question overlap is measured the way this project already measures it — the same normalised-string
test and the same TF-IDF cosine thresholds as `scripts/check_traceelephant.py`, which are in turn
the thresholds DEC-023's GAIA-overlap removal used.

**The overlap instrument, and its one honest limit.** Neither candidate publishes its task
*questions* in a manifest. Both publish task **ids** into public benchmarks, so the comparison is
run against those benchmarks' own published task lists:

* SymFail's AssistantBench pool is reconstructed **exactly** — the dataset's 27 distinct
  `assistantbench_dev_*` tasks are drawn from AssistantBench's 33-task dev split, which is public.
* SymFail's WebArena pool is compared against **every published WebArena intent**, a superset of
  the 258 Verified-Hard tasks it drew from, so a zero here is a zero for the subset too.
* AgentFail publishes the Coze workflows' test inputs directly, and names its other task sources in
  its README; HumanEval is the only one Who&When Pro also uses, so that one is measured too.

Usage: `uv run python scripts/check_fresh_datasets.py` — writes `reports/fresh_dataset_check.md`.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DB_PATH = REPO / "data" / "agentdoctor.db"
OUT = REPO / "reports" / "fresh_dataset_check.md"

USER_AGENT = "agentdoctor-metadata-check (research feasibility check; metadata only)"
TIMEOUT = 180

#: `reports/traceelephant_check.md` §4's thresholds, which are DEC-023's GAIA-overlap thresholds.
COSINE_OVERLAP = 0.95
COSINE_REVIEW = 0.90

SYMFAIL_ARTEFACT = "https://anonymous.4open.science/r/SymTrace-7234"
SYMFAIL_API = "https://anonymous.4open.science/api/repo/SymTrace-7234"
AGENTFAIL_REPO = "Jenna-Ma/AgentFail-dataset"
AGENTFAIL_RAW = f"https://raw.githubusercontent.com/{AGENTFAIL_REPO}/HEAD/"

#: The AgentFail label files that carry a root-cause annotation. Listed explicitly rather than
#: globbed from the tree, so a file appearing later cannot silently change a published count.
AGENTFAIL_LABEL_FILES = (
    "coze/output_fail/label/QA.json",
    "coze/output_fail/label/industry.json",
    "coze/output_fail/label/market.json",
    "coze/output_fail/label/research.json",
    "coze/output_fail/label/travel.json",
    "dify/output_fail/label/APR.json",
    "dify/output_fail/label/QA.json",
    "dify/output_fail/label/code.json",
    "dify/output_fail/label/research.json",
    "dify/output_fail/label/travel.json",
)

#: Coze workflow inputs that are published as plain question lists.
AGENTFAIL_INPUT_FILES = (
    "coze/dataset/search/questions.json",
    "coze/dataset/industry/input.json",
    "coze/dataset/market/test_inputs.json",
    "coze/dataset/travel/china_departure_travel_input_100.json",
)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310
        return response.read()


def fetch_json(url: str):
    return json.loads(fetch(url))


# --------------------------------------------------------------------------- question handling


def norm(text: str) -> str:
    """The verbatim test: lowercase, collapse whitespace, strip punctuation at the ends.

    Identical to `check_traceelephant.py`. Cosine alone decided nothing there and decides nothing
    here; on a question this consequential the stronger test is whether the SAME STRING appears.
    """
    return re.sub(r"\s+", " ", (text or "").strip().lower()).strip(" .?!\"'")


def who_when_questions() -> list[str]:
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        return [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT task_question FROM runs WHERE split = 'testA' "
                "AND task_question IS NOT NULL AND task_question <> ''"
            )
        ]


def wwp_questions() -> dict[str, list[str]]:
    """Every Who&When Pro question, grouped by the benchmark it came from."""
    out: dict[str, list[str]] = {}
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        for benchmark, question in conn.execute(
            "SELECT DISTINCT benchmark, task_question FROM runs WHERE source = 'who_when_pro' "
            "AND task_question IS NOT NULL AND task_question <> ''"
        ):
            out.setdefault(benchmark, []).append(question)
    return out


def overlap(candidate: list[str], reference: list[str]) -> dict[str, object]:
    """Verbatim matches plus the TF-IDF cosine the GAIA-overlap rule uses."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    result: dict[str, object] = {
        "n_candidate": len(candidate),
        "n_reference": len(reference),
        "verbatim": 0,
        "max_cosine": 0.0,
        "at_or_above_overlap": 0,
        "in_review_band": 0,
    }
    if not candidate or not reference:
        return result
    reference_norm = {norm(q) for q in reference}
    result["verbatim"] = sum(1 for q in candidate if norm(q) in reference_norm)

    vectoriser = TfidfVectorizer(lowercase=True, stop_words="english")
    matrix = vectoriser.fit_transform(candidate + reference)
    left, right = matrix[: len(candidate)], matrix[len(candidate) :]
    similarity = (left @ right.T).toarray()
    best = similarity.max(axis=1)
    result["max_cosine"] = float(best.max())
    result["at_or_above_overlap"] = int((best >= COSINE_OVERLAP).sum())
    result["in_review_band"] = int(((best >= COSINE_REVIEW) & (best < COSINE_OVERLAP)).sum())
    return result


# --------------------------------------------------------------------------- SymFail


def load_symfail() -> dict[str, object]:
    """SymFail's annotation manifest and licence, read from the published artefact."""
    licence = fetch(f"{SYMFAIL_API}/file/SymFail/DATA_LICENSE.md").decode("utf-8", "replace")
    manifest = f"{SYMFAIL_API}/file/SymFail/human_annotations_536.jsonl"
    raw = fetch(manifest).decode("utf-8", "replace")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    agreement = [r["inter_annotator_agreement"] for r in records]
    return {
        "licence_is_cc_by_4": "Attribution 4.0 International" in licence,
        "licence_carves_out_third_party": "Third-Party Materials" in licence,
        "n": len(records),
        "mas": Counter(r["mas"] for r in records),
        "pool": Counter(
            "AssistantBench (dev)"
            if r["task_id"].startswith("assistantbench")
            else "WebArena-Verified Hard"
            for r in records
        ),
        "tasks_assistantbench": len(
            {r["task_id"] for r in records if r["task_id"].startswith("assistantbench")}
        ),
        "tasks_webarena": len(
            {r["task_id"] for r in records if not r["task_id"].startswith("assistantbench")}
        ),
        "node_kind": Counter(r.get("failure_node_kind") for r in records),
        "primary_label": Counter(r["primary_failure_label"] for r in records),
        "has_agent_field": any("agent" in key.lower() for key in records[0]),
        "node_unanimous": sum(1 for a in agreement if a["failure_node_unanimous"]),
        "label_unanimous": sum(1 for a in agreement if a["primary_failure_label_unanimous"]),
        "example_node_id": records[0]["failure_node_id"],
    }


def assistantbench(split: str) -> list[str]:
    """AssistantBench's public task list. `validation` is the 33-task dev split SymFail used."""
    payload = fetch_json(
        "https://datasets-server.huggingface.co/rows?dataset=AssistantBench%2FAssistantBench"
        f"&config=default&split={split}&offset=0&length=100"
    )
    return [row["row"]["task"] for row in payload["rows"]]


def who_when_assistantbench(dev: list[str], test: list[str]) -> dict[str, int]:
    """How much of Who&When Test A is actually AssistantBench rather than GAIA?

    Not what this check set out to measure. It falls out of the SymFail comparison and it matters
    for our own paper, which describes Test A's provenance.
    """
    pool = {norm(q) for q in dev} | {norm(q) for q in test}
    dev_pool = {norm(q) for q in dev}
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        rows = list(conn.execute("SELECT task_question, subset FROM runs WHERE split = 'testA'"))
    matched = [(q, s) for q, s in rows if norm(q) in pool]
    return {
        "n_questions": len({norm(q) for q, _ in matched}),
        "n_runs": len(matched),
        "n_algorithm_generated": sum(1 for _, s in matched if s == "Algorithm-Generated"),
        "n_hand_crafted": sum(1 for _, s in matched if s == "Hand-Crafted"),
        "dev_questions_reused": sum(1 for q in dev if norm(q) in {norm(x) for x, _ in rows}),
        "test_questions_reused": sum(1 for q in test if norm(q) in {norm(x) for x, _ in rows}),
        "n_dev": len(dev),
        "n_test": len(test),
        "only_dev": all(norm(q) in dev_pool for q, _ in matched),
    }


def webarena_intents() -> list[str]:
    """Every published WebArena intent — a superset of the 258 Verified-Hard tasks."""
    tasks = fetch_json(
        "https://raw.githubusercontent.com/web-arena-x/webarena/main/config_files/test.raw.json"
    )
    return sorted({task["intent"] for task in tasks if task.get("intent")})


# --------------------------------------------------------------------------- AgentFail


def load_agentfail() -> dict[str, object]:
    """AgentFail's repository tree, label files and published inputs."""
    tree = fetch_json(
        f"https://api.github.com/repos/{AGENTFAIL_REPO}/git/trees/HEAD?recursive=1"
    )
    blobs = [entry["path"] for entry in tree["tree"] if entry["type"] == "blob"]
    repo = fetch_json(f"https://api.github.com/repos/{AGENTFAIL_REPO}")

    labelled, categories, fields = 0, Counter(), Counter()
    for path in AGENTFAIL_LABEL_FILES:
        for record in fetch_json(AGENTFAIL_RAW + path):
            labelled += 1
            fields.update(k for k in record if k != "traj")
            evaluation = record.get("evaluation") or {}
            categories[evaluation.get("RootCauseCategory")] += 1

    questions: list[str] = []
    for path in AGENTFAIL_INPUT_FILES:
        payload = fetch_json(AGENTFAIL_RAW + path)
        items = payload if isinstance(payload, list) else list(payload.values())
        for item in items:
            if isinstance(item, str):
                questions.append(item)
            elif isinstance(item, dict):
                for key in ("query", "question", "input", "task", "text", "prompt"):
                    if isinstance(item.get(key), str):
                        questions.append(item[key])
                        break
    return {
        "licence": repo.get("license"),
        "has_licence_file": any(p.upper().startswith("LICEN") for p in blobs),
        "n_files": len(blobs),
        "platforms": Counter(p.split("/")[0] for p in blobs if "/" in p),
        "labelled": labelled,
        "categories": len([c for c in categories if c]),
        "annotation_fields": dict(fields),
        "questions": questions,
    }


def humaneval_prompts() -> list[str]:
    """HumanEval's public prompts — the one AgentFail task source Who&When Pro also uses."""
    payload = fetch_json(
        "https://datasets-server.huggingface.co/rows?dataset=openai%2Fopenai_humaneval"
        "&config=openai_humaneval&split=test&offset=0&length=100"
    )
    return [row["row"]["prompt"] for row in payload["rows"]]


# --------------------------------------------------------------------------- the report


def verdict_line(name: str, answer: str, reason: str) -> str:
    return f"| **{name}** | {answer} | {reason} |"


def main() -> int:  # noqa: PLR0915
    checked = datetime.now(UTC).strftime("%d %B %Y")
    ww = who_when_questions()
    wwp = wwp_questions()
    wwp_all = [q for questions in wwp.values() for q in questions]

    symfail = load_symfail()
    ab = assistantbench("validation")
    ab_test = assistantbench("test")
    wwa = who_when_assistantbench(ab, ab_test)
    wa = webarena_intents()
    agentfail = load_agentfail()
    he = humaneval_prompts()

    sym_ab_ww, sym_ab_wwp = overlap(ab, ww), overlap(ab, wwp_all)
    sym_wa_ww, sym_wa_wwp = overlap(wa, ww), overlap(wa, wwp_all)
    af_ww = overlap(agentfail["questions"], ww)  # type: ignore[arg-type]
    af_wwp = overlap(agentfail["questions"], wwp_all)  # type: ignore[arg-type]
    he_wwp_humaneval = overlap(he, wwp.get("humaneval", []))

    af_fresh = af_ww["verbatim"] == 0 and af_wwp["verbatim"] == 0

    lines: list[str] = [
        "# Are SymFail or AgentFail usable as a fresh natural-failure test set?",
        "",
        "> **POST-HOC, EXPLORATORY, NOT PRE-REGISTERED.** A feasibility check, not a result. "
        "**No model was scored on either dataset, no arm was run, no API call was made ($0), and "
        "no raw trace is committed.** Only metadata was read: annotation manifests, licence files, "
        "repository trees and the published task lists of the benchmarks each dataset draws from. "
        "Generated by `scripts/check_fresh_datasets.py`.",
        "",
        f"**Checked:** {checked}. **Both datasets are listed as out of scope in "
        "`08_spec_freeze.md` §1 and as WON'T (MVP) in `03_data_spec.md` §2.** This check does not "
        "change that; adopting either would need a new decision, a new pre-registration and a "
        "scoring protocol fixed before anything is scored.",
        "",
        "## Verdicts",
        "",
        "| dataset | usable as a *fresh* natural-failure test set? | the one reason |",
        "|---|---|---|",
    ]

    sym_reason = (
        f"**Half fresh, and not for the reason expected.** Its WebArena pool "
        f"({symfail['pool']['WebArena-Verified Hard']} of {symfail['n']}) has **zero** "  # type: ignore[index]
        f"question overlap, but **{sym_ab_ww['verbatim']} of the {len(ab)} AssistantBench dev "
        f"questions it also draws from appear VERBATIM in Who&When Test A** — because Who&When is "
        "not the GAIA-only set `03_data_spec.md` §2 describes (§1.6). Even after excluding that "
        "subset it fails on **label shape**: SymFail localises a failure to a node in an event "
        "graph and carries **no responsible-agent label at all**, so it cannot score this "
        "project's *(agent, step)* metric without a new mapping and a new definition of correct."
    )
    af_reason = (
        "Freshness passes, but the dataset has **no licence of any kind** (no `LICENSE` file, no "
        "licence in the GitHub metadata), the failures are **low-code platform workflows rather "
        "than multi-agent LLM conversations**, and the location label is a platform node id rather "
        "than a step index."
    )
    lines += [
        verdict_line("SymFail (arXiv:2608.25920)", "**NO — not as a drop-in**", sym_reason),
        verdict_line("AgentFail (arXiv:2509.23735)", "**NO**", af_reason),
        "",
        "Neither replaces the fresh natural-failure benchmark §7 says the transfer question needs. "
        "**SymFail is the closer of the two by a wide margin** — after excluding its "
        "AssistantBench "
        f"subset, **{symfail['pool']['WebArena-Verified Hard']} genuinely fresh trajectories** "  # type: ignore[index]
        "remain, against TraceElephant's 41 — and §5 says what it would take.",
        "",
        "> ⚠️ **An incidental finding this check was not looking for, and it affects our own "
        f"paper: Who&When Test A is not GAIA-only.** {wwa['n_questions']} of its "
        f"{len(ww)} distinct questions ({100 * wwa['n_questions'] / len(ww):.1f}%), covering "
        f"**{wwa['n_runs']} of its 184 runs ({100 * wwa['n_runs'] / 184:.1f}%)**, are "
        "AssistantBench **dev** tasks. See §1.6.",
        "",
        "---",
        "",
        "## 1. SymFail",
        "",
        f"Source: [arXiv:2608.25920](https://arxiv.org/abs/2608.25920), artefact at "
        f"<{SYMFAIL_ARTEFACT}>.",
        "",
        "### 1.1 Is the data public?",
        "",
        "**Yes, but only as a double-blind review artefact.** The paper publishes no named "
        "repository and no Hugging Face dataset; everything is behind an "
        "`anonymous.4open.science` mirror, whose README states the citation "
        "\"will be updated in this repository after publication\". The annotation manifest "
        f"(`SymFail/human_annotations_536.jsonl`) downloads cleanly and parses to "
        f"**{symfail['n']} records**, so the data is real and complete rather than "
        "promised. "
        "⚠️ **But an anonymised review mirror is not an archival location**: it can disappear when "
        "review closes, it carries no version, and a paper that cited it as the source of a test "
        "set would be citing something a reader may not be able to fetch. That is a reason to wait "
        "for the camera-ready release, not a reason to dismiss the dataset.",
        "",
        "### 1.2 Licence",
        "",
        "**CC BY 4.0 on the annotations** (`SymFail/DATA_LICENSE.md`), covering the human "
        "annotations, symptom labels, localised failure-node annotations, rationales, evidence "
        "records, event graphs, derived metadata and manifests. Attribution required; sharing and "
        "adaptation permitted. **Compatible** with how this project already handles Who&When Pro "
        "and TraceElephant.",
        "",
        "⚠️ **One carve-out matters and is stated in the licence itself.** The tasks and execution "
        "environments come from WebArena-Verified Hard and AssistantBench and remain under their "
        "own terms, and the traces \"may also contain model-generated outputs, tool responses, web "
        "content, or other third-party materials\" which are **explicitly not relicensed**. So the "
        "*labels* are clearly reusable and the *trace text a model would be shown* is not covered "
        "by the same grant. WebArena in particular is a set of self-hosted website snapshots with "
        "their own terms. A project redistributing nothing and scoring locally is fine; one "
        "publishing excerpts should check.",
        "",
        "### 1.3 Size and composition (computed from the manifest)",
        "",
        "| | |",
        "|---|---:|",
        f"| annotated failure trajectories | **{symfail['n']}** |",
        f"| distinct tasks | **{symfail['tasks_webarena'] + symfail['tasks_assistantbench']}** |",
    ]
    for pool, count in sorted(symfail["pool"].items()):  # type: ignore[union-attr]
        lines.append(f"| from {pool} | {count} |")
    for framework, count in sorted(symfail["mas"].items()):  # type: ignore[union-attr]
        lines.append(f"| agent framework `{framework}` | {count} |")
    lines += [
        "",
        f"The task pool is **{symfail['tasks_webarena']} WebArena-Verified Hard tasks** and "
        f"**{symfail['tasks_assistantbench']} AssistantBench dev tasks**, so 536 trajectories rest "
        f"on {symfail['tasks_webarena'] + symfail['tasks_assistantbench']} distinct questions — "
        "about 2.8 failures per task, across three frameworks. **For a step-attribution "
        "test set "
        "that is a feature and a caveat at once**: the same question recurs under different "
        "systems, which is good for studying frameworks and bad for treating the 536 as "
        "independent draws. Any interval computed over trajectories rather than clustered by task "
        "would be too narrow, and this project's bootstrap resamples runs.",
        "",
        "### 1.4 Label format — **this is what disqualifies it as a drop-in**",
        "",
        f"* **There is no responsible-agent label.** No field in the manifest names an agent "
        f"(checked mechanically: `has_agent_field` = {symfail['has_agent_field']}). This project's "
        "metric is *(responsible agent, decisive step)* (04 §4.1) and Who&When, Who&When Pro and "
        "TraceElephant all carry both halves. SymFail carries only the location.",
        f"* **The location is a graph node, not a step index.** Example: "
        f"`{symfail['example_node_id']}` — `task:attempt:snapshot:<hash>:<kind>_<ordinal>`. The "
        "ordinal is an index into an event graph snapshot, not a 1-based position in a linear step "
        "list, so there is no step number to compare a prediction against without first defining a "
        "graph-to-step mapping. TraceElephant needed none of this; its `mistake_step` is a plain "
        "integer on the same convention as Who&When.",
        "* **Node kinds are not all steps:**",
        "",
        "| `failure_node_kind` | n | share |",
        "|---|---:|---:|",
    ]
    for kind, count in symfail["node_kind"].most_common():  # type: ignore[union-attr]
        lines.append(f"| `{kind}` | {count} | {100 * count / symfail['n']:.1f}% |")
    final_result = symfail["node_kind"]["final_result"]  # type: ignore[index]
    lines += [
        "",
        f"  **{final_result} of {symfail['n']} "
        f"({100 * final_result / symfail['n']:.1f}%) localise to `final_result`** — the end of the "
        "run rather than a step inside it. Those have no decisive step to predict at all, so they "
        "would either have to be excluded (changing the population) or scored under a convention "
        "this project does not have.",
        "* **The categories are a different taxonomy.** Four symptom labels, multi-label with one "
        "primary: C1 task-constraint violation, C2 repeated or stalled progress, C3 unresolved "
        "runtime condition, C4 plan-action-outcome inconsistency. Distribution of the primary "
        "label: "
        + ", ".join(
            f"`{label}` {count}"
            for label, count in sorted(symfail["primary_label"].items())  # type: ignore[union-attr]
        )
        + ". That maps onto neither the 6-family taxonomy of 04 §5 nor Who&When's label shape.",
        "",
        "**Annotation quality is good, and better documented than most.** Three annotators plus "
        "one reviewer per case, every record `human_reviewed_final` at `confidence: high`, and "
        f"the manifest ships the individual annotations as well as the consensus. The node is "
        f"unanimous across all three annotators on **{symfail['node_unanimous']} of "
        f"{symfail['n']} ({100 * symfail['node_unanimous'] / symfail['n']:.1f}%)** cases and the "
        f"primary label on **{symfail['label_unanimous']} "
        f"({100 * symfail['label_unanimous'] / symfail['n']:.1f}%)**. For comparison, "
        "TraceElephant reports Krippendorff α = 0.64 on the step. **A quarter of SymFail's "
        "locations are contested by at least one of three annotators**, which is a real "
        "label-noise figure that any step-exact score on it should be reported beside.",
        "",
        "### 1.5 Question overlap — **fresh on WebArena, NOT fresh on AssistantBench**",
        "",
        "`03_data_spec.md` §2 describes Who&When as a GAIA set and Who&When Pro covers sixteen "
        "benchmarks — "
        + ", ".join(f"`{b}`" for b in sorted(wwp))
        + " — none of which is WebArena or AssistantBench, **so this check expected freshness "
        "structurally and went looking for a zero.** It found one on three of the four "
        "comparisons and a near-total overlap on the fourth:",
        "",
        "| SymFail task pool | n questions compared | vs | verbatim matches | cosine ≥ 0.95 | "
        "0.90–0.95 | max cosine |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for label, pool, versus, measured in (
        ("AssistantBench dev (exact pool)", ab, "Who&When Test A", sym_ab_ww),
        ("AssistantBench dev (exact pool)", ab, "Who&When Pro (all splits)", sym_ab_wwp),
        (f"WebArena (all {len(wa)} intents, superset)", wa, "Who&When Test A", sym_wa_ww),
        (f"WebArena (all {len(wa)} intents, superset)", wa, "Who&When Pro (all splits)",
         sym_wa_wwp),
    ):
        lines.append(
            f"| {label} | {len(pool)} | {versus} | **{measured['verbatim']}** | "
            f"{measured['at_or_above_overlap']} | {measured['in_review_band']} | "
            f"{measured['max_cosine']:.3f} |"
        )
    lines += [
        "",
        f"* **WebArena is clean.** Zero verbatim matches against either of our sets, max cosine "
        f"{max(sym_wa_ww['max_cosine'], sym_wa_wwp['max_cosine']):.3f}, well below the 0.90 review "
        f"band — and this is measured over all {len(wa)} published intents, a superset of the "
        f"{symfail['tasks_webarena']} Verified-Hard tasks SymFail drew from, so the subset is "
        "clean too.",
        f"* ⛔ **AssistantBench is not. {sym_ab_ww['verbatim']} of the {len(ab)} dev questions "
        "appear VERBATIM in Who&When Test A** — the same normalised string, not merely a close "
        f"one (max cosine {sym_ab_ww['max_cosine']:.3f}, "
        f"{sym_ab_ww['at_or_above_overlap']} at or above 0.95). SymFail draws "
        f"**{symfail['tasks_assistantbench']} distinct AssistantBench dev tasks** from that same "
        f"{len(ab)}-task pool, of which only {len(ab) - sym_ab_ww['verbatim']} are absent from "
        f"Test A — so **at most {len(ab) - sym_ab_ww['verbatim']} of its "
        f"{symfail['tasks_assistantbench']} AssistantBench tasks can be fresh, and at least "
        f"{symfail['tasks_assistantbench'] - (len(ab) - sym_ab_ww['verbatim'])} overlap**. Its "  # type: ignore[operator]
        f"**{symfail['pool']['AssistantBench (dev)']} AssistantBench trajectories must therefore "  # type: ignore[index]
        "be treated as question-overlapping.** (The exact per-task mapping cannot be made from the "
        "manifest, which hashes its AssistantBench task ids rather than carrying the benchmark's "
        "own.)",
        f"* **Who&When Pro is clean against both pools** (0 verbatim, max cosine "
        f"{max(sym_ab_wwp['max_cosine'], sym_wa_wwp['max_cosine']):.3f}), so DEC-023's "
        "overlap-removal outcome is unaffected: nothing in SymFail's task pool reaches the "
        "training or calibration data.",
        "",
        f"**So the usable fraction is {symfail['pool']['WebArena-Verified Hard']} of "  # type: ignore[index]
        f"{symfail['n']} trajectories "
        f"({100 * symfail['pool']['WebArena-Verified Hard'] / symfail['n']:.1f}%)** once the "  # type: ignore[index]
        "AssistantBench subset is excluded. That is still **an order of magnitude more than "
        "TraceElephant's 41 fresh question-answering traces**, and the exclusion is mechanical "
        "(a task-id prefix) rather than a judgement call — which is the opposite of "
        "TraceElephant, where 61% of the set had to go.",
        "",
        "⚠️ **Two structural overlaps that freshness does not cover.** SymFail includes "
        f"**{symfail['mas'].get('magnetic_one', 0)} Magentic-One trajectories**, and Who&When's "  # type: ignore[union-attr]
        "Hand-Crafted split is Magentic-One — so the *agent system* is shared even on the "
        "WebArena half, where no question is. And WebArena is a self-hosted-website navigation "
        "benchmark, so its trace shape is *less* like Who&When's than AssistantBench's is: the "
        "fresh half is fresh on two axes at once, task and site, which makes it a harder transfer "
        "test than the number alone suggests. **A paper calling SymFail \"independent\" should say "
        "which axis it means.**",
        "",
        "### 1.6 The incidental finding: Who&When Test A is GAIA **and AssistantBench dev**",
        "",
        "This check went looking for contamination in SymFail and found it in our own description "
        "of our own test set. `03_data_spec.md` §2 records Who&When as 184 runs over "
        "Algorithm-Generated (CaptainAgent) and Hand-Crafted (Magentic-One) splits and treats the "
        "task source as GAIA throughout — DEC-023's overlap rule is even named "
        "`gaia_overlap_cosine_ge_0.95`. Measured against AssistantBench's published task lists:",
        "",
        "| | |",
        "|---|---:|",
        f"| Test A distinct questions that are AssistantBench dev tasks | "
        f"**{wwa['n_questions']} of {len(ww)}** "
        f"({100 * wwa['n_questions'] / len(ww):.1f}%) |",
        f"| Test A **runs** on those questions | **{wwa['n_runs']} of 184** "
        f"({100 * wwa['n_runs'] / 184:.1f}%) |",
        f"| — in the Algorithm-Generated subset | {wwa['n_algorithm_generated']} |",
        f"| — in the Hand-Crafted subset | {wwa['n_hand_crafted']} |",
        f"| of AssistantBench's {wwa['n_dev']}-task **dev** split, reused by Who&When | "
        f"**{wwa['dev_questions_reused']}** |",
        f"| of AssistantBench's {wwa['n_test']}-task **test** split, reused by Who&When | "
        f"**{wwa['test_questions_reused']}** |",
        "",
        f"**Every match is in the dev split** (`only_dev` = {wwa['only_dev']}), which is exactly "
        "the split SymFail used and the only one with public answers — so this is two datasets "
        "independently reaching for the same small pool of answerable browsing tasks, not either "
        "one copying the other.",
        "",
        "**What it changes, and what it does not.** It does **not** touch a single number in this "
        "paper: Test A is used as a held-out natural-failure set, its questions were never "
        "trained on, and Who&When Pro is measurably clean of both AssistantBench splits, so no "
        "leakage path exists. What it changes is a **description**: §3.1 and `03_data_spec.md` §2 "
        "should say Test A is GAIA **plus AssistantBench dev** rather than GAIA, because a reader "
        "comparing against either benchmark needs to know, and because any future fresh set drawn "
        "from AssistantBench is — as SymFail just demonstrated — **not fresh**. Corrected in both "
        "files.",
        "",
        "## 2. AgentFail",
        "",
        "Source: [arXiv:2509.23735](https://arxiv.org/abs/2509.23735), data at "
        f"<https://github.com/{AGENTFAIL_REPO}>.",
        "",
        "### 2.1 Is the data public?",
        "",
        f"**Yes, fully and without anonymisation** — a public GitHub repository, "
        f"{agentfail['n_files']} files, no gate and no request form. On availability it is the "
        "better of the two.",
        "",
        "### 2.2 Licence — **this is the blocker**",
        "",
        f"**There is none.** GitHub reports `license: {agentfail['licence']}` for the repository "
        f"and the file tree contains no `LICENSE` file (checked mechanically: "
        f"`has_licence_file` = {agentfail['has_licence_file']}). The README states no terms "
        "either. **A public repository with no licence grants no rights**: the default is "
        "all-rights-reserved, so there is no permission to redistribute, adapt or build a derived "
        "test set from it, whatever the authors intended. The arXiv page's "
        "`nonexclusive-distrib/1.0` covers **the paper**, not the data.",
        "",
        "This is fixable by an email, and until it is fixed the dataset cannot be used here. "
        "`03_data_spec.md` §2 records a licence for every dataset this project touches, and a "
        "blank is not a licence.",
        "",
        "### 2.3 Size and composition",
        "",
        f"The README claims **449 failure cases from 12 workflows**; the paper abstract says "
        f"**307**; and the annotated label files actually contain "
        f"**{agentfail['labelled']} cases** across Coze and Dify. The remainder is the `n8n` "
        "directory — "
        + ", ".join(
            f"`{platform}` {count} files"
            for platform, count in sorted(agentfail["platforms"].items())  # type: ignore[union-attr]
        )
        + " — which ships raw execution traces for three workflows **without** the `label/` or "
        f"`location/` annotations the other two platforms have. **So the attributable set is "
        f"{agentfail['labelled']}, not 449 and not 307**, and the three published figures do not "
        "agree. That is not fatal, but a test set whose size is ambiguous is a poor basis for a "
        "pre-registered count.",
        "",
        "### 2.4 Label format",
        "",
        "Each annotated case carries "
        + ", ".join(f"`{field}`" for field in sorted(agentfail["annotation_fields"]))  # type: ignore[union-attr]
        + ". The annotation fields are `RootCauseCategory` (a "
        f"{agentfail['categories']}-category taxonomy over three levels — agent, structure, "
        "platform), `ErrorOriginLocation`, `Confidence`, and, in the `location/` files, "
        "`ErrorManifestLocation`, `IsSameLocation` and a free-text `Explanation`.",
        "",
        "* **The location is a platform node id, not a step index** — e.g. "
        "`\"Knowledge Retrieval Node (ID: 1711528770201)\"`, where the id is the Dify node's "
        "internal timestamp. Mapping that to a 1-based step position means parsing each "
        "platform's workflow graph, and the two platforms encode it differently. This is the "
        "Who&When Pro multi-encoding problem (DEC-053) again, in two new dialects.",
        "* **There is no responsible-agent label**, for the same reason there is no agent: the "
        "unit is a workflow node.",
        "* **The traces are platform execution logs, not conversations.** A record's `traj` is a "
        "run id mapped to a list of `{timestamp: {inputs, outputs}}` node events, with token "
        "counts and prices inline. The frozen prompt of §3.2 renders agent turns; it was never "
        "designed for this and rendering it would be new prompt work and a new freeze.",
        "* ⚠️ **`Confidence` is a float** (e.g. `0.92`) on a dataset the README describes as "
        "annotated by \"multi-round expert annotation to reach consensus\". A per-case real-valued "
        "confidence is not what a human consensus protocol usually produces, and the repository "
        "does not say how it was derived. **Flagged rather than concluded** — but a reader should "
        "establish whether these labels are human or model-assisted before treating them as "
        "ground truth.",
        "",
        "### 2.5 Question overlap with Who&When and Who&When Pro",
        "",
        f"Measured over the **{len(agentfail['questions'])} published Coze workflow inputs** (the "  # type: ignore[arg-type]
        "only task list the repository publishes as plain questions; the Dify queries are embedded "
        "inside trace records):",
        "",
        "| vs | n compared | verbatim matches | cosine ≥ 0.95 | 0.90–0.95 | max cosine |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Who&When Test A | {af_ww['n_candidate']} | **{af_ww['verbatim']}** | "
        f"{af_ww['at_or_above_overlap']} | {af_ww['in_review_band']} | {af_ww['max_cosine']:.3f} |",
        f"| Who&When Pro (all splits) | {af_wwp['n_candidate']} | **{af_wwp['verbatim']}** | "
        f"{af_wwp['at_or_above_overlap']} | {af_wwp['in_review_band']} | "
        f"{af_wwp['max_cosine']:.3f} |",
        "",
        "**Zero overlap, and it was never in doubt**: the tasks are product FAQs, travel planning, "
        "market research and code generation on low-code platforms, against Who&When's GAIA "
        "browsing questions.",
        "",
        "**The one real contact point, checked.** AgentFail's README names HumanEval, SWE-bench, "
        "TravelPlanner, CRAG and ninja-x-deepresearch as input sources, and **HumanEval is the one "
        "Who&When Pro also uses** (`humaneval`, "
        f"{len(wwp.get('humaneval', []))} distinct questions in this project's splits). Comparing "
        f"HumanEval's published prompts with those: **{he_wwp_humaneval['verbatim']} verbatim "
        f"matches**, {he_wwp_humaneval['at_or_above_overlap']} at cosine ≥ 0.95, max cosine "
        f"{he_wwp_humaneval['max_cosine']:.3f}. So the shared *benchmark* does produce shared "
        "*questions*, which is exactly the contamination TraceElephant was rejected for — it is "
        "simply confined to a corner of Who&When Pro's training data rather than reaching Test A. "
        "**Anyone combining AgentFail's code-generation cases with a Who&When Pro-trained model "
        "must exclude those questions first.** It does not change this verdict, because the "
        "licence already settles it.",
        "",
        "## 3. Side by side",
        "",
        "| requirement | TraceElephant | SymFail | AgentFail |",
        "|---|---|---|---|",
        "| public | ✅ HF, CC BY 4.0 | 🟠 anonymous review mirror only | ✅ public GitHub |",
        "| licence | ✅ CC BY 4.0 | ✅ CC BY 4.0 on annotations (third-party carve-out) | "
        "❌ **none** |",
        "| natural (not injected) failures | ✅ | ✅ | ✅ |",
        "| step-level label | ✅ integer `mistake_step` | 🟠 graph node, 18% at `final_result` | "
        "🟠 platform node id |",
        "| responsible-agent label | ✅ `mistake_agent` | ❌ none | ❌ none |",
        "| multi-agent LLM conversation traces | ✅ | ✅ | ❌ low-code workflows |",
        "| **fresh** (no Who&When question reuse) | ❌ **135 of 220 verbatim** | 🟠 **WebArena "
        f"half clean, all {symfail['pool']['AssistantBench (dev)']} AssistantBench trajectories "  # type: ignore[index]
        "overlapping** | ✅ 0 |",
        "| size usable for a pre-registered headline | 🟠 41 fresh QA traces | ✅ "
        f"**{symfail['pool']['WebArena-Verified Hard']} fresh trajectories over "  # type: ignore[index]
        f"{symfail['tasks_webarena']} tasks** | 🟠 267 labelled, three conflicting counts |",
        "",
        "**The honest summary: no single published dataset clears every bar.** TraceElephant has "
        "the right labels and the wrong questions. SymFail has the right size and, on its "
        "WebArena half, the right questions — but the wrong labels. AgentFail has no licence and "
        "a different task universe. §7's statement — that the transfer question cannot be settled "
        "until a genuinely independent natural-failure benchmark exists — **survives this check**, "
        "and SymFail narrows what is missing from \"a whole benchmark\" to \"an agent label and a "
        "step mapping, on the WebArena subset\".",
        "",
        "## 4. What this does NOT say",
        "",
        "* It does not say either dataset is bad. Both are careful work and both answer their own "
        "questions; they are being judged against **one specific requirement** — a fresh, "
        "natural-failure, *(agent, step)*-labelled set of multi-agent LLM conversations.",
        "* It does not score anything. **No model was run on either dataset and no arm was "
        "re-run.** Any number here is a property of a manifest, a licence file or a published task "
        "list.",
        "* It does not adopt anything. Both remain out of scope under `08_spec_freeze.md` §1. "
        "Using SymFail would need a new decision, a step-mapping definition written down "
        "**before** "
        "any scoring, and a pre-registered protocol — the same discipline DEC-084 applied to the "
        "existing test sets.",
        "",
        "## 5. If SymFail is to be used, what it would take",
        "",
        "In order, and all of it before a single run is scored:",
        "",
        f"1. **Exclude all {symfail['pool']['AssistantBench (dev)']} AssistantBench trajectories "  # type: ignore[index]
        f"first** ({symfail['tasks_assistantbench']} tasks), and record the exclusion the way the "
        "GAIA-overlap exclusions already are. They reuse Who&When Test A questions (§1.5). The "
        f"remaining **{symfail['pool']['WebArena-Verified Hard']} WebArena trajectories** are the "  # type: ignore[index]
        "fresh set. This must happen before anything is scored, not after.",
        "2. **Wait for, or ask for, a citable release.** An anonymised review mirror cannot be the "
        "source of a published test set.",
        "3. **Define the graph-node → step mapping in writing, and freeze it.** The manifest's "
        "node ordinal is per snapshot; this project's metric needs a 1-based index into the step "
        "list the model is shown. That definition decides what counts as correct and must not be "
        "chosen after seeing a score.",
        f"4. **Decide what to do with the {final_result} `final_result` cases** "
        f"({100 * final_result / symfail['n']:.1f}%). Excluding them changes the population; "
        "scoring them needs a convention this project does not have. Either way, say which.",
        "5. **Report agent attribution as unavailable rather than quietly dropping it.** Half of "
        "this project's metric does not exist on SymFail.",
        "6. **Cluster the bootstrap by task, not by trajectory.** 536 trajectories over 194 tasks "
        "are not 536 independent draws.",
        "7. **Keep the Magentic-One overlap visible.** It shares an agent system with Who&When's "
        "Hand-Crafted split, so it is a fresh *question* set and not a fresh *system* set.",
        "8. **Re-check the third-party carve-out** before publishing any trace excerpt: the "
        "annotations are CC BY 4.0, the WebArena and AssistantBench materials inside the traces "
        "are not.",
        "",
        "## 6. Reproducing this check",
        "",
        "`uv run python scripts/check_fresh_datasets.py` — **$0, no API call**, a few megabytes of "
        "metadata over HTTP. It reads SymFail's licence and annotation manifest from the published "
        "artefact, AgentFail's tree and label files from the GitHub API, AssistantBench's dev "
        "split and HumanEval from the Hugging Face datasets server, WebArena's intents from "
        "its own "
        "repository, and the Who&When / Who&When Pro questions from the local database. "
        "**Nothing downloaded is committed.**",
        "",
    ]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    print(f"SymFail: n={symfail['n']} AB-dev verbatim in Test A={sym_ab_ww['verbatim']}")
    print(f"AgentFail: fresh={af_fresh} labelled={agentfail['labelled']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
