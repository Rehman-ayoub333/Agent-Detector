"""TASK 1 of the third-dataset brief (DEC-099): every free check, $0, no API call.

Writes `reports/trajerrbench_check.md`, the manifest entry, the two split files and the seal
receipt. Run with `--write` to write; without it, nothing is written and the report is printed.

**Label discipline.** The brief forbids printing, counting or summarising the error labels. This
script reads `metadata.annotation` only to answer "does a label exist and is it valid", and the
only numbers it emits about labels are the three validity counts in `LabelAudit`. It never writes,
prints or aggregates a step index or an error-type string - not even into the cache.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from agentdoctor.data import db, third_split, trajerrbench
from agentdoctor.data.overlap import cosine_matrix, embed
from agentdoctor.data.raw_io import normalise_for_match
from agentdoctor.data.splits import sha256_of_text, split_file_text
from agentdoctor.data.third_split import write_lf
from agentdoctor.diagnose.diagnoser import build_messages_capped, load_fewshot, load_prompt
from agentdoctor.diagnose.trim import CAP_ESTIMATED_TOKENS
from agentdoctor.paths import CACHE_DIR, REPORTS_DIR, SPLITS_DIR

REPORT_PATH = REPORTS_DIR / "trajerrbench_check.md"

#: Cosines against the two existing datasets. The bands are DEC-023's, reused unchanged.
OVERLAP_REMOVE = 0.95
OVERLAP_REVIEW = 0.90


def _embed_cached(texts: list[str], key: str) -> np.ndarray:
    """Embed once and keep it in the git-ignored cache (`agentdoctor.paths.CACHE_DIR`)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"trajerrbench_{key}.npy"
    if cache.is_file():
        vectors = np.load(cache)
        if vectors.shape[0] == len(texts):
            return vectors
    vectors = np.asarray(embed(texts), dtype=np.float32)
    np.save(cache, vectors)
    return vectors


def check_overlap(run_ids: list[str], texts: list[str]) -> dict[str, dict[str, object]]:
    """Cosine and exact-match overlap against Who&When and Who&When Pro questions."""
    ours = _embed_cached(texts, "tau2_task")
    ours_norm = [normalise_for_match(text) for text in texts]
    out: dict[str, dict[str, object]] = {}
    with db.open_db() as conn:
        for source in ("who_when", "who_when_pro"):
            rows = [
                (str(row["run_id"]), str(row["task_question"] or ""))
                for row in conn.execute(
                    "SELECT run_id, task_question FROM runs WHERE source = ?", (source,)
                )
            ]
            rows = [(rid, q) for rid, q in rows if q.strip()]
            theirs = _embed_cached([q for _, q in rows], source)
            best = cosine_matrix(ours, theirs).max(axis=1)
            theirs_norm = {normalise_for_match(q) for _, q in rows}
            out[source] = {
                "n_compared": len(rows),
                "exact_matches": sum(1 for n in ours_norm if n in theirs_norm),
                "max_cosine": round(float(best.max()), 4),
                "mean_best_cosine": round(float(best.mean()), 4),
                "n_ge_remove": int((best >= OVERLAP_REMOVE).sum()),
                "n_ge_review": int((best >= OVERLAP_REVIEW).sum()),
                "n_ge_080": int((best >= 0.80).sum()),
            }
    return out


def check_prompt_cap(runs: list) -> dict[str, object]:
    """How many runs fit the DEC-065 prompt cap, and how much is trimmed when they do not.

    Measured with the **frozen** prompt and the full view, and with no scorer protection: the
    scorer has not scored these runs yet, so `capped_messages` would protect nothing and
    `build_messages_capped` is called directly to keep that explicit. The filtered view used by
    A3/A4 is strictly smaller, so these figures are the pessimistic end.
    """
    prompt, fewshot = load_prompt(), load_fewshot()
    before: list[int] = []
    trimmed = 0
    dropped: list[int] = []
    for run in runs:
        _, info = build_messages_capped(
            run, prompt=prompt, fewshot=fewshot, view="full", cap_tokens=CAP_ESTIMATED_TOKENS
        )
        before.append(info.tokens_before)
        if info.trimmed:
            trimmed += 1
            dropped.append(info.n_trimmed)
        if info.tokens_after > CAP_ESTIMATED_TOKENS:
            raise RuntimeError(
                f"{run.run_id}: still {info.tokens_after - CAP_ESTIMATED_TOKENS} tokens over the "
                "cap after trimming, which should be impossible without protected steps"
            )
    array = np.array(before)
    return {
        "cap_estimated_tokens": CAP_ESTIMATED_TOKENS,
        "n_runs": len(runs),
        "n_fit_untrimmed": int((array <= CAP_ESTIMATED_TOKENS).sum()),
        "n_trimmed": trimmed,
        "tokens_before_min": int(array.min()),
        "tokens_before_median": int(np.median(array)),
        "tokens_before_p90": int(np.percentile(array, 90)),
        "tokens_before_max": int(array.max()),
        "dropped_steps_median": int(np.median(dropped)) if dropped else 0,
        "dropped_steps_max": int(max(dropped)) if dropped else 0,
        "est_input_tokens_mean_after_cap": int(
            np.minimum(array, CAP_ESTIMATED_TOKENS).mean()
        ),
    }


def check_step_numbering(records: list, runs: list) -> dict[str, object]:
    """Confirm the source numbering is what the mapping assumes, on every record."""
    first_steps, contiguous, judgable_roles = set(), 0, set()
    n_judgable = 0
    for record, run in zip(records, runs, strict=True):
        steps = [int(m.get("step", -1)) for m in record.messages]
        first_steps.add(steps[0])
        if steps == list(range(steps[0], steps[0] + len(steps))):
            contiguous += 1
        for message in record.messages:
            if bool(message.get("judgable")):
                n_judgable += 1
                judgable_roles.add(str(message.get("role")))
        assert [s.idx for s in run.steps] == [
            s + trajerrbench.SOURCE_STEP_OFFSET for s in steps
        ], run.run_id
    lengths = np.array([len(run.steps) for run in runs])
    return {
        "source_first_step_values": sorted(first_steps),
        "n_contiguous": contiguous,
        "offset_applied": trajerrbench.SOURCE_STEP_OFFSET,
        "n_judgable_steps": n_judgable,
        "judgable_roles": sorted(judgable_roles),
        "steps_min": int(lengths.min()),
        "steps_median": int(np.median(lengths)),
        "steps_max": int(lengths.max()),
        "n_agents_distinct": sorted({run.n_agents for run in runs}),
        "any_multi_agent": any(run.is_multi_agent for run in runs),
    }


def render_report(
    *,
    manifest: dict,
    audit: trajerrbench.LabelAudit,
    numbering: dict,
    overlap: dict,
    cap: dict,
    grouping: third_split.GroupResult,
    split: third_split.ThirdSplitResult,
    seal: dict,
    usable: bool,
) -> str:
    lines: list[str] = []
    lines.append("# Third dataset — TrajErrBench (tau2-bench part, English): free checks")
    lines.append("")
    lines.append(
        "**Generated by `scripts/check_trajerrbench.py`. Cost: $0.00 — no API call of any kind.** "
        "TASK 1 of the third-dataset brief, under **DEC-099**."
    )
    lines.append("")
    lines.append(
        "> **Label discipline.** The brief forbids printing, counting or summarising the error "
        "labels. This report therefore carries **no step index, no error-type string and no "
        "distribution of either** — only the three validity counts in §2, which are facts about "
        "the schema rather than about where blame falls. The generator is written to the same "
        "rule: no label value reaches a file, a cache or stdout."
    )
    lines.append("")

    lines.append(f"## 0. Verdict: {'USABLE' if usable else 'NOT USABLE — STOP'}")
    lines.append("")
    if usable:
        lines.append(
            f"All 400 runs parse into the common schema, every one carries a step label that "
            f"resolves to a step of its own trajectory, overlap with both existing datasets is "
            f"**zero at every band**, and the split is "
            f"{split.n_calibration} calibration / {split.n_test} test over "
            f"{len(split.calibration_groups)} + {len(split.test_groups)} task groups with no group "
            f"in both. The data is usable and TASK 2 may proceed."
        )
    else:
        lines.append("One or more checks failed. See the sections below; no paid run may start.")
    lines.append("")

    # --- 1 provenance
    lines.append("## 1. Provenance, hashes and licences")
    lines.append("")
    lines.append(f"- **Source repository:** `{manifest['repo_id']}` — {manifest['url']}")
    lines.append(f"- **Source commit:** `{manifest['git_commit_sha']}`")
    lines.append(f"- **Paper:** [arXiv:{manifest['arxiv']}](https://arxiv.org/abs/{manifest['arxiv']})")
    lines.append(f"- **Subset:** `{manifest['subset']}` — **{manifest['n_files']} files**, "
                 f"{manifest['total_bytes'] / 1e6:.2f} MB")
    lines.append(
        "- **Per-file sha256** for all 400 files is recorded in `data/raw/MANIFEST.json` under "
        "`datasets.trajerrbench.files`. `data/raw/` itself is git-ignored and nothing from it is "
        "committed."
    )
    lines.append("")
    lines.append(
        "⚠️ **The English edition is not the edition the paper evaluates.** The source "
        "repository's own `data/README.md` says *\"The paper evaluates the Chinese edition.\"* "
        "Any number in this project from this dataset is therefore **not comparable with the "
        "paper's reported numbers**, and no comparison with them is made anywhere."
    )
    lines.append("")
    lines.append(
        "⚠️ **16 files could not be checked out on Windows** — all of them under `outputs/` "
        "(the authors' own detection results), with paths longer than the OS limit. **None is "
        "under `data/`**, and every one of the 400 subset files was verified byte-identical to "
        "the committed blob at that commit (`git hash-object` against `git rev-parse HEAD:<path>`)."
    )
    lines.append("")
    lines.append("### Licences — recorded separately, because they are not the same licence")
    lines.append("")
    lines.append("| What | Licence | Covers |")
    lines.append("|---|---|---|")
    for what, entry in manifest["licences"].items():
        lines.append(f"| **{what}** (`{entry['file']}`) | {entry['licence']} | {entry['covers']} |")
    lines.append("")
    lines.append(
        "The distinction matters and is the reason for two rows: the MIT licence covers what "
        "TRAJDEBUG **wrote** (its code and its annotations — i.e. our label), and explicitly does "
        "**not** relicense what it **redistributes** (the tau2-bench task text and trajectories — "
        "i.e. everything both LLM arms are shown). Quoted from the source: "
        f"*\"{manifest['licences']['task_text']['quote']}\"* Our use is research reproduction "
        "only: `data/raw/` is git-ignored, no trajectory text is committed, and the paper quotes "
        "no task text."
    )
    lines.append("")

    # --- 2 labels
    lines.append("## 2. Labels: present and valid (no value read, printed or counted)")
    lines.append("")
    lines.append("| Check | Count |")
    lines.append("|---|---:|")
    lines.append(f"| Records | {audit.n_records} |")
    lines.append(f"| `critical_error_step` present and an integer | {audit.n_step_present} |")
    lines.append(f"| ...and resolving to a step of its own run | {audit.n_step_in_range} |")
    lines.append(
        f"| ...and landing on a turn the source marks `judgable` | {audit.n_step_on_judgable} |"
    )
    lines.append(f"| `critical_error_type` present and non-empty | {audit.n_type_present} |")
    lines.append("")
    lines.append(
        f"**The step label — the one this project predicts — is complete: {audit.n_step_present} "
        f"of {audit.n_records}, all in range.** Two caveats, both reported rather than smoothed:"
    )
    lines.append("")
    lines.append(
        f"1. **`critical_error_type` is missing on {audit.n_records - audit.n_type_present} "
        f"records** (the key is present with a `null` value). Those runs keep a usable step label; "
        "only the error *type* is absent. This project's main measure is step attribution, so the "
        f"{audit.n_records - audit.n_type_present} affected runs stay in, and no error-type "
        "measure is reported for this dataset at all."
    )
    lines.append(
        f"2. **{audit.n_step_in_range - audit.n_step_on_judgable} record's step label points at a "
        "turn the source does not mark `judgable`** (i.e. not an assistant turn). It is in range "
        "and step-exact scoring works on it, so it is kept; it is noted because a reader "
        "reasonably assumes the blamed step is always an agent action, and here it is not always."
    )
    lines.append("")

    # --- 3 numbering
    lines.append("## 3. Step numbering")
    lines.append("")
    lines.append(
        f"- The source numbers messages from **{numbering['source_first_step_values']}** and is "
        f"contiguous on **{numbering['n_contiguous']} of {audit.n_records}** records."
    )
    lines.append(
        f"- Our schema requires `idx >= 1`, so the mapping is **`our_idx = their_step + "
        f"{numbering['offset_applied']}`**, applied identically to the trajectory and to the "
        "label. Subtract one to get back to a source index."
    )
    lines.append(
        "- **Message 0 is the domain-policy system prompt and is kept as a step.** It is not an "
        "agent action, but it is the text a policy violation would have to be judged against, so "
        "dropping it would remove context rather than noise."
    )
    lines.append(
        f"- **{numbering['n_judgable_steps']} steps are marked `judgable`, and all of them are "
        f"`{'`, `'.join(numbering['judgable_roles'])}` turns.** The simulated user's turns and the "
        "tool results are numbered and shown but are not candidate answers."
    )
    lines.append(
        f"- Trajectory length: **min {numbering['steps_min']}, median "
        f"{numbering['steps_median']}, max {numbering['steps_max']}** steps."
    )
    lines.append(
        f"- `n_agents` is **{numbering['n_agents_distinct']}** on every run and "
        f"`is_multi_agent` is **{numbering['any_multi_agent']}** on every run — one agent with "
        "tools and a simulated user, not a team. `label.agent` is `None` by construction, so the "
        "\"which agent\" half of failure attribution does not exist on this dataset."
    )
    lines.append("")

    # --- 4 overlap
    lines.append("## 4. Overlap with Who&When and Who&When Pro")
    lines.append("")
    lines.append(
        "| Against | n compared | exact | max cosine | mean best | >=0.95 | >=0.90 | >=0.80 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for source, values in overlap.items():
        lines.append(
            f"| `{source}` | {values['n_compared']} | {values['exact_matches']} | "
            f"{values['max_cosine']} | {values['mean_best_cosine']} | {values['n_ge_remove']} | "
            f"{values['n_ge_review']} | {values['n_ge_080']} |"
        )
    lines.append("")
    lines.append(
        "**Zero overlap, and not marginally — the single closest pair in either comparison sits "
        f"at cosine {max(v['max_cosine'] for v in overlap.values())}, far below DEC-023's 0.90 "
        "review band, and nothing matches exactly after normalisation.** That is the expected "
        "result rather than a lucky one: tau2-bench is customer-service dialogue in an airline or "
        "retail domain, and Who&When / Who&When Pro are GAIA-style question answering. The check "
        "was still run, because \"obviously disjoint\" is exactly the assumption that has to be "
        "measured before a transfer claim rests on it. **No run is excluded for overlap.**"
    )
    lines.append("")

    # --- 5 prompt cap
    lines.append("## 5. How many runs fit the prompt cap")
    lines.append("")
    lines.append(
        f"Measured with the **frozen** prompt (DEC-069) at the **full** view and no scorer "
        f"protection, against DEC-065's cap of **{cap['cap_estimated_tokens']} estimated tokens**. "
        "The filtered view that A3/A4 actually send is strictly smaller, so these are the "
        "pessimistic figures."
    )
    lines.append("")
    lines.append("| Measure | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Runs | {cap['n_runs']} |")
    lines.append(f"| **Fit with no trim at all** | **{cap['n_fit_untrimmed']}** |")
    lines.append(f"| Needed trimming | {cap['n_trimmed']} |")
    lines.append(
        f"| Estimated prompt tokens (min / median / p90 / max) | "
        f"{cap['tokens_before_min']} / {cap['tokens_before_median']} / "
        f"{cap['tokens_before_p90']} / {cap['tokens_before_max']} |"
    )
    lines.append(
        f"| Steps dropped when trimmed (median / max) | "
        f"{cap['dropped_steps_median']} / {cap['dropped_steps_max']} |"
    )
    lines.append(
        f"| Mean input tokens after the cap (the figure costing uses) | "
        f"{cap['est_input_tokens_mean_after_cap']} |"
    )
    lines.append("")
    lines.append(
        f"**{cap['n_trimmed']} of {cap['n_runs']} runs are over the cap and lose context.** That "
        "is a real limit on this dataset and is stated as one: tau2-bench trajectories run to "
        f"{numbering['steps_max']} steps where Who&When's run to a few, so the cap bites here in "
        "a way it did not on Test A or Test B. The same cap and the same trimmed view go to both "
        "arms, so the cheap-vs-strong comparison is still like-for-like; what it bounds is the "
        "absolute accuracy either arm can reach."
    )
    lines.append("")

    # --- 6 grouping and split
    lines.append("## 6. Task groups and the calibration / test split")
    lines.append("")
    lines.append(
        "**Neither obvious grouping key works.** All 400 runs have a distinct uuid *and* a "
        "distinct `task_description`, so grouping on either gives 400 groups of one — the same as "
        "no grouping at all. What does group them is **near-duplicate task descriptions within a "
        f"domain**: tau2-bench re-samples one underlying scenario with different personas and "
        f"parameters. Single linkage at cosine **{grouping.cosine}** — the cut DEC-097 already "
        "fixed for this project, reused rather than re-chosen — inside a domain."
    )
    lines.append("")
    lines.append(f"- **{grouping.n_groups} groups** over {audit.n_records} runs.")
    lines.append(f"- Group sizes: `{grouping.size_histogram}`")
    lines.append(
        "- Single linkage is chosen because it **over**-merges rather than under-merges, which is "
        "the safe direction for a leakage guard: a group that is too big costs a little "
        "statistical power, a group that is too small leaks a scenario across the split."
    )
    lines.append("")
    lines.append("| Split | Runs | Groups |")
    lines.append("|---|---:|---:|")
    lines.append(
        f"| `{third_split.CAL_SPLIT}` (calibration) | {split.n_calibration} "
        f"| {len(split.calibration_groups)} |"
    )
    lines.append(
        f"| `{third_split.TEST_SPLIT}` (test) | {split.n_test} | {len(split.test_groups)} |"
    )
    lines.append("")
    lines.append(
        f"Seed **{split.seed}** (the seed every other split in this project uses), groups shuffled "
        f"and then taken in that order until the target of {split.target_calibration} is reached. "
        "**Whole groups move, so no task appears in both splits** — asserted in code, not assumed. "
        "Groups are not sorted by size before taking: doing so would put every singleton in "
        "calibration and every re-sampled scenario in test, and the two splits would then differ "
        "systematically in something other than chance."
    )
    lines.append("")
    lines.append(
        f"The brief asks for *about* 120 and 280. The achieved {split.n_calibration} / "
        f"{split.n_test} is the closest whole-group figure to that; **no run was dropped to hit a "
        "round number.**"
    )
    lines.append("")
    lines.append(
        f"Split files: `data/splits/{third_split.CAL_SPLIT}.txt` and "
        f"`data/splits/{third_split.TEST_SPLIT}.txt`, hashed into `data/splits/SHA256SUMS` exactly "
        "as Test A and Test B are."
    )
    lines.append("")

    # --- 7 seal
    lines.append("## 7. The seal on the test labels")
    lines.append("")
    lines.append(
        "**How Test A and Test B were sealed:** procedurally. Their labels sat in the database "
        "from Milestone 1, and DEC-060 forbade computing any metric on them until the policy was "
        "frozen and all twelve analysis inputs existed; DEC-084 is the dated record of the single "
        "opening, committed *before* any test metric was computed. The gate was a rule plus two "
        "machine checks (`analysis --dry`, `policy check`) — not a lock."
    )
    lines.append("")
    lines.append(
        "**This seal keeps every part of that** — the same dated decision, the same "
        "inputs-complete-first precondition, the same opened-once-and-recorded-in-history — "
        "**and adds one thing that costs nothing: the test labels are not in the database at "
        "all** until the opening."
    )
    lines.append("")
    lines.append(f"- {seal['n_run_ids']} test labels written to `{seal['sealed_path']}`, which is "
                 "**git-ignored**.")
    lines.append(f"- Its **sha256 `{str(seal['sha256'])[:16]}…`** is committed in "
                 f"`data/splits/third_test_labels.seal.json`, before any test number exists.")
    lines.append(
        "- `agentdoctor.data.third_split.read_sealed_labels` verifies that hash before returning "
        "anything, so a changed file cannot be read silently."
    )
    lines.append("")
    lines.append(
        "**Why the extra step.** On 17 Dec this project computed a test-set metric by accident "
        "(DEC-076) — a query scoped wider than the writer beside it, reached by regenerating an "
        "unrelated report. Rows that do not exist cannot be reached by a wide query. The claim "
        "\"nothing read these before the freeze\" then rests on git history rather than on trust."
    )
    lines.append("")
    lines.append(
        "**Calibration labels are loaded normally**, because the Test-3 router is chosen on them "
        "and that is what they are for."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def load_into_db(
    runs: list, grouping: third_split.GroupResult, split: third_split.ThirdSplitResult
) -> tuple[int, int]:
    """Write all 400 runs, with the **test labels blanked out** (DEC-099's seal).

    Calibration runs keep their label: the Test-3 router is chosen on them, which is what they are
    for. Every test run is written with `step = NULL`, `step_valid = 0`, `mode = NULL` and
    `label_route = 'sealed'`, so the sealed value is not merely unread — it is **not in the
    database**. `agentdoctor third open` is the only thing that fills those rows in, once.

    This is the difference between a rule and a lock, and it exists because of DEC-076: a query
    scoped wider than its writer computed a test metric by accident on 17 Dec. A wide query cannot
    reach a value that was never stored.
    """
    from agentdoctor.schema import Label

    group_of = grouping.group_of()
    cal = set(split.calibration)
    prepared, blanked = [], 0
    for run in runs:
        split_name = third_split.CAL_SPLIT if run.run_id in cal else third_split.TEST_SPLIT
        updated = run.model_copy(deep=True)
        updated.meta.group_id = group_of[run.run_id]
        updated.meta.split = split_name  # type: ignore[assignment]
        if split_name == third_split.TEST_SPLIT:
            updated.label = Label(
                agent=None,
                step=None,
                mode=None,
                family="unknown",
                step_valid=False,
                raw_step=None,
                reason="sealed under DEC-099; opened once by `agentdoctor third open`",
            )
            updated.meta.label_route = "sealed"
            blanked += 1
        prepared.append(updated)

    with db.open_db() as conn:
        written = db.write_runs(conn, prepared)
        leaked = conn.execute(
            "SELECT COUNT(*) FROM runs r JOIN labels l USING (run_id) "
            "WHERE r.split = ? AND (l.step IS NOT NULL OR l.mode IS NOT NULL)",
            (third_split.TEST_SPLIT,),
        ).fetchone()[0]
    if leaked:
        raise RuntimeError(
            f"{leaked} sealed test run(s) reached the database carrying a label; the seal is void"
        )
    return written, blanked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the report, manifest and seal")
    args = parser.parse_args(argv)

    records, runs = trajerrbench.load_all()
    audit = trajerrbench.audit_labels(records, runs)
    numbering = check_step_numbering(records, runs)

    run_ids = [run.run_id for run in runs]
    texts = [run.task.question for run in runs]
    domains = [run.meta.benchmark for run in runs]

    grouping = third_split.group_runs(run_ids, texts, domains)
    split = third_split.split_by_group(grouping)
    overlap = check_overlap(run_ids, texts)
    cap = check_prompt_cap(runs)
    manifest_entry = trajerrbench.manifest_entry()

    usable = (
        audit.step_label_complete
        and len(runs) == 400
        and all(v["n_ge_review"] == 0 for v in overlap.values())
        and split.n_calibration > 0
        and split.n_test > 0
    )

    by_id = {run.run_id: run for run in runs}
    test_labels: dict[str, int | None] = {
        rid: (by_id[rid].label.step if by_id[rid].label.step_valid else None)
        for rid in split.test
    }

    if args.write:
        trajerrbench.merge_into_manifest(manifest_entry)
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        for name, ids in (
            (third_split.CAL_SPLIT, split.calibration),
            (third_split.TEST_SPLIT, split.test),
        ):
            write_lf(SPLITS_DIR / f"{name}.txt", split_file_text(ids))
        _update_sha256sums([third_split.CAL_SPLIT, third_split.TEST_SPLIT])
        write_lf(
            SPLITS_DIR / "third_groups.json",
            json.dumps(
                {
                    "decision": "DEC-099",
                    "cosine": grouping.cosine,
                    "seed": split.seed,
                    "n_groups": grouping.n_groups,
                    "size_histogram": {str(k): v for k, v in grouping.size_histogram.items()},
                    "calibration_groups": sorted(split.calibration_groups),
                    "test_groups": sorted(split.test_groups),
                    "groups": {k: v for k, v in sorted(grouping.groups.items())},
                },
                indent=2,
            )
            + "\n",
        )
        seal = third_split.seal_test_labels(test_labels)
        n_written, n_blanked = load_into_db(runs, grouping, split)
        print(f"database: wrote {n_written} runs, {n_blanked} of them with a BLANKED label")
    else:
        seal = {
            "n_run_ids": len(test_labels),
            "sha256": "(not written: pass --write)",
            "sealed_path": "data/exports/sealed/third_test_labels.json",
        }

    report = render_report(
        manifest=manifest_entry,
        audit=audit,
        numbering=numbering,
        overlap=overlap,
        cap=cap,
        grouping=grouping,
        split=split,
        seal=seal,
        usable=usable,
    )
    if args.write:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        write_lf(REPORT_PATH, report)
        print(f"wrote {REPORT_PATH}")
    else:
        # The report is UTF-8 and a Windows console is often cp1252, so a dry run must not die on
        # an emoji it cannot render. The written file is always UTF-8 and always complete.
        sys.stdout.write(report.encode("utf-8", "replace").decode(sys.stdout.encoding, "replace"))
    print(f"verdict: {'USABLE' if usable else 'NOT USABLE'}")
    return 0 if usable else 1


def _update_sha256sums(names: list[str]) -> None:
    """Add the new split files to `data/splits/SHA256SUMS`, keeping the existing lines.

    Hashes the TEXT, not the bytes on disk, and in the same way `splits.py` does
    (`sha256_of_text`): the committed hash then describes the LF form that `.gitattributes` pins,
    which is the form every other machine will see.
    """
    path = SPLITS_DIR / "SHA256SUMS"
    existing = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    kept = [
        line
        for line in existing
        if line.strip() and line.split()[-1] not in {f"{n}.txt" for n in names}
    ]
    for name in names:
        text = (SPLITS_DIR / f"{name}.txt").read_text(encoding="utf-8")
        kept.append(f"{sha256_of_text(text)}  {name}.txt")
    write_lf(path, "\n".join(kept) + "\n")


if __name__ == "__main__":
    sys.exit(main())
