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
from dataclasses import dataclass
from pathlib import Path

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
) -> list[dict[str, str]]:
    """Assemble the chat messages for one run."""
    prompt = load_prompt() if prompt is None else prompt
    fewshot = load_fewshot() if fewshot is None else fewshot
    fields = build_diagnoser_input(run, view=view)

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
) -> DiagnosisResult:
    """One Diagnoser call. An unusable answer becomes an abstain, which scores as wrong."""
    prompt = load_prompt() if prompt is None else prompt
    messages = build_messages(run, prompt=prompt, fewshot=fewshot, view=view)

    parsed, record = client.complete(
        role=role,
        messages=messages,
        schema=DIAGNOSER_JSON_SCHEMA,
        seed=seed,
        purpose=purpose,
        run_id=run.run_id,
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
