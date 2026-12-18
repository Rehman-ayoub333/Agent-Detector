"""The Diagnoser: one LLM call per run (DEC-008, 04 §4.1).

Prompt files are versioned and **hashed**, and the hash goes into `configs/frozen.yaml` at the
freeze gate (06 §7.6), so a result can always be traced to the exact prompt text that produced it.

Few-shot examples come **only from the Who&When Pro train split** (03 §4, 04 §4.1). That is a
leakage rule, not a style choice: an example drawn from val would contaminate the router-fit and
prompt-dev samples, and one from test would contaminate the headline result.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from agentdoctor.diagnose.trim import CAP_ESTIMATED_TOKENS, TrimInfo, plan_trim
from agentdoctor.diagnose.view import build_diagnoser_input
from agentdoctor.llm.client import CallRecord, LlmClient
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import PROMPTS_DIR
from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA, Diagnosis, Run

log = get_logger("diagnose")

PROMPT_V0 = PROMPTS_DIR / "diagnoser_v0.md"
FEWSHOT_PATH = PROMPTS_DIR / "fewshot_wwp_train.json"

SYSTEM_MARKER = "## SYSTEM"
USER_MARKER = "## USER"


@dataclass(frozen=True)
class PromptTemplate:
    """A loaded, hashed prompt file."""

    name: str
    system: str
    user: str
    sha256: str
    text: str

    @property
    def short_hash(self) -> str:
        return self.sha256[:12]


def load_prompt(path: Path | None = None) -> PromptTemplate:
    """Split the prompt file into its system and user halves and hash the whole file."""
    path = PROMPT_V0 if path is None else path
    text = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    if SYSTEM_MARKER not in text or USER_MARKER not in text:
        raise ValueError(f"{path.name} must contain '{SYSTEM_MARKER}' and '{USER_MARKER}'")
    _, rest = text.split(SYSTEM_MARKER, 1)
    system, user = rest.split(USER_MARKER, 1)
    return PromptTemplate(
        name=path.stem,
        system=system.strip(),
        user=user.strip(),
        sha256=digest,
        text=text,
    )


def load_fewshot(path: Path | None = None) -> list[dict[str, str]]:
    """Few-shot examples, or an empty list when none have been built yet."""
    path = FEWSHOT_PATH if path is None else path
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    examples = payload.get("examples", [])
    for example in examples:
        if example.get("split") != "train":
            raise ValueError(
                f"few-shot example {example.get('run_id')!r} is from "
                f"{example.get('split')!r}; only the train split is allowed (03 §4)"
            )
    return examples


def render_fewshot(examples: list[dict[str, str]]) -> str:
    if not examples:
        return ""
    blocks = ["## EXAMPLES", ""]
    for i, example in enumerate(examples, start=1):
        blocks.append(f"### Example {i}")
        blocks.append("")
        blocks.append(example["input"])
        blocks.append("")
        blocks.append("Answer:")
        blocks.append(example["output"])
        blocks.append("")
    return "\n".join(blocks)


def build_messages(
    run: Run,
    *,
    prompt: PromptTemplate | None = None,
    fewshot: list[dict[str, str]] | None = None,
    view: str = "full",
    drop: Collection[int] = (),
) -> list[dict[str, str]]:
    """Assemble the chat messages for one run. `drop` applies a DEC-065 trim."""
    prompt = load_prompt() if prompt is None else prompt
    fewshot = load_fewshot() if fewshot is None else fewshot
    fields = build_diagnoser_input(run, view=view, drop=drop)

    def fill(template: str) -> str:
        return (
            template.replace("{task}", str(fields["task"]))
            .replace("{agents}", ", ".join(fields["agents"]) or "unknown")
            .replace("{n_steps}", str(fields["n_steps"]))
            .replace("{view}", str(fields["view"]))
            .replace("{steps_text}", str(fields["steps_text"]))
            .replace("{fewshot}", render_fewshot(fewshot))
        )

    return [
        {"role": "system", "content": fill(prompt.system)},
        {"role": "user", "content": fill(prompt.user)},
    ]


def build_messages_capped(
    run: Run,
    *,
    prompt: PromptTemplate | None = None,
    fewshot: list[dict[str, str]] | None = None,
    view: str = "full",
    cap_tokens: int = CAP_ESTIMATED_TOKENS,
    protected: Collection[int] = (),
    filter_drop: Collection[int] = (),
) -> tuple[list[dict[str, str]], TrimInfo]:
    """Build the prompt and trim it to `cap_tokens` if it is over (DEC-065).

    The cap is measured in the same unit as the pacer and the size survey — our local `o200k`
    estimate of the messages — so the three cannot disagree about whether a prompt fits.

    The planner works from per-step token costs measured **once**, then the result is verified by
    one exact measurement of the assembled prompt; tokenization is not quite additive, so if the
    estimate was optimistic the loop drops further steps until the real figure fits. That keeps
    the common case (no trim) at one measurement and the worst case still exact.
    """
    prompt = load_prompt() if prompt is None else prompt
    fewshot = load_fewshot() if fewshot is None else fewshot

    # Steps the **view** hides (DEC-011's filtered view). They are not a DEC-065 trim and must not
    # be counted as one: `info.dropped` stays the cap's doing, so the trimmed-vs-untrimmed split
    # keeps meaning "context was removed to fit the cap" for A3/A4 exactly as it does for A1/A2.
    hidden = set(filter_drop)

    messages = build_messages(run, prompt=prompt, fewshot=fewshot, view=view, drop=hidden)
    before = LlmClient.estimate_input_tokens(messages)
    info = TrimInfo(tokens_before=before, tokens_after=before, cap=cap_tokens)
    info.kept_protected = sorted(set(protected))
    if before <= cap_tokens:
        return messages, info

    from agentdoctor.diagnose.view import render_step

    # Everything that is not a step: the template, the few-shot block, the task, the agents.
    every_step = [step.idx for step in run.steps]
    empty = build_messages(run, prompt=prompt, fewshot=fewshot, view=view, drop=every_step)
    overhead = LlmClient.estimate_input_tokens(empty)
    visible = [step for step in run.steps if step.idx not in hidden]
    step_tokens = {
        step.idx: LlmClient.estimate_input_tokens(
            [{"role": "user", "content": render_step(step)}]
        )
        for step in visible
    }
    indices = [step.idx for step in visible]

    dropped = plan_trim(
        step_indices=indices,
        step_tokens=step_tokens,
        protected=set(info.kept_protected),
        overhead_tokens=overhead,
        cap_tokens=cap_tokens,
    )
    messages = build_messages(
        run, prompt=prompt, fewshot=fewshot, view=view, drop=hidden | set(dropped)
    )
    after = LlmClient.estimate_input_tokens(messages)

    # Exact check: keep dropping, farthest-first, until the real measurement fits.
    remaining = [
        idx
        for idx in sorted(
            (i for i in indices if i not in set(dropped) and i not in set(info.kept_protected)),
            key=lambda i: (
                -min((abs(i - a) for a in info.kept_protected), default=0),
                -i,
            ),
        )
    ]
    while after > cap_tokens and remaining:
        dropped.append(remaining.pop(0))
        dropped.sort()
        messages = build_messages(
            run, prompt=prompt, fewshot=fewshot, view=view, drop=hidden | set(dropped)
        )
        after = LlmClient.estimate_input_tokens(messages)

    info.dropped = sorted(dropped)
    info.n_trimmed = len(info.dropped)
    info.trimmed = info.n_trimmed > 0
    info.tokens_after = after

    if after > cap_tokens:
        # Only reachable when the protected steps alone exceed the cap. Said out loud rather
        # than silently sending a prompt that will 413.
        log.warning(
            "run %s is still %d tokens over the %d cap with only its protected steps left",
            run.run_id,
            after - cap_tokens,
            cap_tokens,
            extra={"event": "trim_insufficient", "run_id": run.run_id},
        )
    else:
        log.info(
            "trimmed %s: %d -> %d tokens, %d step(s) dropped",
            run.run_id,
            before,
            after,
            info.n_trimmed,
            extra={"event": "trimmed", "run_id": run.run_id},
        )
    return messages, info


def capped_messages(
    conn: sqlite3.Connection | None,
    run: Run,
    *,
    prompt: PromptTemplate | None = None,
    fewshot: list[dict[str, str]] | None = None,
    view: str = "full",
    cap_tokens: int = CAP_ESTIMATED_TOKENS,
    scorer_version: str = "v1",
) -> tuple[list[dict[str, str]], TrimInfo]:
    """The prompt every arm sends: built, then trimmed to the cap if it is over (DEC-065).

    **One function for both arms on purpose.** The cap exists because of Groq's 8,000 TPM limit,
    but applying it to the cheap arm only would mean A1 and A2 were answering different questions,
    and RQ2's cheap-vs-strong comparison would measure the prompt difference instead of the models.

    The steps protected from trimming are the scorer's top-k, with `k` relative to the trace
    length (DEC-067). Without a database connection, or for a run the scorer has not scored, there
    are no protected steps and `plan_trim` falls back to anchoring on the end of the trace.
    """
    from agentdoctor.diagnose.trim import relative_k_for, top_k_steps
    from agentdoctor.diagnose.view import filtered_drop

    protected: list[int] = []
    if conn is not None:
        protected = top_k_steps(
            conn, run.run_id, relative_k_for(run), scorer_version=scorer_version
        )
    # DEC-011: the filtered view keeps step 1, the top-k steps with their ±1 neighbours, and the
    # last step. The same `protected` ranking drives both the view and the cap's trim, so A3/A4
    # cannot end up protecting steps the view has already hidden.
    hidden = filtered_drop(run, protected) if view == "filtered" else []
    return build_messages_capped(
        run,
        prompt=prompt,
        fewshot=fewshot,
        view=view,
        cap_tokens=cap_tokens,
        protected=protected,
        filter_drop=hidden,
    )


@dataclass
class DiagnosisResult:
    """One run's diagnosis, with the call that produced it."""

    run_id: str
    diagnosis: Diagnosis
    record: CallRecord
    prompt_hash: str

    @property
    def abstained(self) -> bool:
        return self.diagnosis.abstain


def diagnose_run(
    client: LlmClient,
    run: Run,
    *,
    role: str,
    seed: int = 0,
    purpose: str = "arm",
    prompt: PromptTemplate | None = None,
    fewshot: list[dict[str, str]] | None = None,
    view: str = "full",
    conn: sqlite3.Connection | None = None,
    arm: str | None = None,
) -> DiagnosisResult:
    """One Diagnoser call. An unusable answer becomes an abstain, which scores as wrong.

    `conn` lets the prompt be capped and trimmed per DEC-065, using the scorer's top-k steps as
    the protected set. It defaults to the client's own connection, so every arm is capped
    identically without the caller having to remember to ask for it.
    """
    prompt = load_prompt() if prompt is None else prompt
    messages, trim = capped_messages(
        conn if conn is not None else getattr(client, "conn", None),
        run,
        prompt=prompt,
        fewshot=fewshot,
        view=view,
    )

    parsed, record = client.complete(
        role=role,
        messages=messages,
        schema=DIAGNOSER_JSON_SCHEMA,
        seed=seed,
        purpose=purpose,
        run_id=run.run_id,
        trim=trim,
        # DEC-078: the ledger records which arm asked, because the model no longer identifies it.
        arm=arm,
    )

    diagnosis = Diagnosis(abstain=True)
    if parsed is not None:
        try:
            candidate = Diagnosis.model_validate(parsed)
        except Exception as exc:
            # Valid JSON that does not satisfy the schema is an invalid answer (DEC-034).
            log.warning(
                "schema validation failed: %s",
                exc,
                extra={"event": "schema_invalid", "run_id": run.run_id},
            )
        else:
            if candidate.is_valid_for(run.n_steps):
                diagnosis = candidate
            else:
                log.warning(
                    "step %s outside 1..%d, counted invalid",
                    candidate.step,
                    run.n_steps,
                    extra={"event": "step_out_of_range", "run_id": run.run_id},
                )

    return DiagnosisResult(
        run_id=run.run_id,
        diagnosis=diagnosis,
        record=record,
        prompt_hash=prompt.short_hash,
    )


def build_fewshot_from_train(
    conn: sqlite3.Connection, *, n_examples: int = 2, max_steps: int = 8
) -> dict:
    """Pick short, clearly-labelled **train** traces as few-shot examples (04 §4.1).

    Short ones on purpose: the examples are paid for on every single call, so a long example is a
    permanent tax on the whole budget. One multi-agent and one single-agent example, so the model
    sees both the `"agent": "..."` and `"agent": null` answer shapes.
    """
    from agentdoctor.data import db
    from agentdoctor.data.raw_io import family_of_mode

    chosen: list[dict[str, str]] = []
    for want_multi in (1, 0):
        # Order by total text length, not step count: a 4-step smolagents trace carrying code and
        # observations can be longer than an 8-step chat trace, and these characters are paid for
        # on every single call for the rest of the project.
        rows = conn.execute(
            """
            SELECT r.run_id, SUM(LENGTH(COALESCE(s.content, ''))) AS chars
            FROM runs r
            JOIN labels l ON l.run_id = r.run_id
            JOIN steps s ON s.run_id = r.run_id
            WHERE r.split = 'train' AND r.is_multi_agent = ? AND l.step_valid = 1
              AND l.step IS NOT NULL AND r.n_steps BETWEEN 3 AND ?
            GROUP BY r.run_id
            ORDER BY chars, r.run_id LIMIT 1
            """,
            (want_multi, max_steps),
        ).fetchall()
        if not rows:
            continue
        run = db.read_run(conn, rows[0]["run_id"])
        fields = build_diagnoser_input(run)
        answer = {
            "agent": run.label.agent,
            "step": run.label.step,
            "failure_type": family_of_mode(run.label.mode),
            "confidence": 0.8,
            "evidence_steps": [run.label.step],
            "explanation": "The decisive error is at this step.",
            "abstain": False,
        }
        chosen.append(
            {
                "run_id": run.run_id,
                "split": "train",
                "input": (
                    f"Task: {fields['task']}\n\n"
                    f"Agents: {', '.join(fields['agents']) or 'unknown'}\n\n"
                    f"Steps ({fields['n_steps']} total, full view):\n\n{fields['steps_text']}"
                ),
                "output": json.dumps(answer, ensure_ascii=False),
            }
        )
        if len(chosen) >= n_examples:
            break

    return {
        "note": (
            "Few-shot examples for the Diagnoser prompt. Drawn ONLY from the Who&When Pro train "
            "split (03 §4): an example from val would contaminate router-fit and prompt-dev, and "
            "one from test would contaminate the headline result."
        ),
        "generated_at_split_hash": "see data/splits/SHA256SUMS",
        "examples": chosen,
    }
