"""Is TraceElephant usable as a FRESH natural-error test set? Metadata only, $0, no model call.

03 §2 lists TraceElephant as the one optional extra dataset ("COULD — extra test set if time
allows in Feb"). Test A turned out to be a different distribution from everything the scorer was
fitted on (§5.7), so a second natural-error benchmark is the obvious way to find out whether that
result generalises. Before any of that is worth planning, four things have to be true: the licence
has to permit it, the labels have to be the right shape, the step numbering has to be comparable,
and **it has to be genuinely fresh** — a benchmark that reuses Who&When's questions would answer
nothing.

**What this script reads, and what it deliberately does not.** It fetches only the 220
`trace_metadata.json` files, by HTTP range request against the published zip's central directory —
about 1.5 MB in total instead of the 596 MB archive. **No raw data is written into the repository**
(everything lands in a scratch directory), **no model is scored on it**, and no API call of any
kind is made. The output is `reports/traceelephant_check.md` with a yes or no.

Overlap is measured the way this project already measures it: **TF-IDF cosine between question
texts**, the same instrument that excluded 23 WWP runs for GAIA overlap
(`excluded_reason = 'gaia_overlap_cosine_ge_0.95'`).
"""

from __future__ import annotations

import json
import struct
import sys
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

URL = "https://huggingface.co/datasets/TraceElephant/TraceElephant/resolve/main/data.zip"
CD_OFFSET = 596_176_212
CD_SIZE = 434_415
CACHE = Path(
    "C:/Users/RIZWAN~1/AppData/Local/Temp/claude/F--PIAIC-6-PROJECTS-Agent-Detector/"
    "315ec0d8-138c-4559-838e-17e71138789e/scratchpad/traceelephant_metadata.json"
)
OUT = REPO / "reports" / "traceelephant_check.md"
HIGH, REVIEW = 0.95, 0.90


def central_directory() -> list[tuple[str, int, int, int, int]]:
    request = urllib.request.Request(
        URL, headers={"Range": f"bytes={CD_OFFSET}-{CD_OFFSET + CD_SIZE - 1}"}
    )
    blob = urllib.request.urlopen(request, timeout=120).read()
    entries, pos = [], 0
    while pos < len(blob) - 4 and blob[pos : pos + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", blob[pos + 10 : pos + 12])[0]
        csize = struct.unpack("<I", blob[pos + 20 : pos + 24])[0]
        usize = struct.unpack("<I", blob[pos + 24 : pos + 28])[0]
        nlen = struct.unpack("<H", blob[pos + 28 : pos + 30])[0]
        elen = struct.unpack("<H", blob[pos + 30 : pos + 32])[0]
        clen = struct.unpack("<H", blob[pos + 32 : pos + 34])[0]
        lho = struct.unpack("<I", blob[pos + 42 : pos + 46])[0]
        name = blob[pos + 46 : pos + 46 + nlen].decode("utf-8", "replace")
        entries.append((name, method, csize, usize, lho))
        pos += 46 + nlen + elen + clen
    return entries


def fetch_member(method: int, csize: int, lho: int) -> bytes:
    request = urllib.request.Request(URL, headers={"Range": f"bytes={lho}-{lho + csize + 256}"})
    raw = urllib.request.urlopen(request, timeout=60).read()
    nlen = struct.unpack("<H", raw[26:28])[0]
    elen = struct.unpack("<H", raw[28:30])[0]
    start = 30 + nlen + elen
    blob = raw[start : start + csize]
    return zlib.decompress(blob, -15) if method == 8 else blob


def load_metadata() -> list[dict]:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    entries = [e for e in central_directory() if e[0].endswith("trace_metadata.json")]
    out = []
    for i, (name, method, csize, _usize, lho) in enumerate(entries, 1):
        record = json.loads(fetch_member(method, csize, lho).decode("utf-8", "replace"))
        record["_path"] = name
        out.append(record)
        if i % 40 == 0:
            print(f"  {i}/{len(entries)} metadata files")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out), encoding="utf-8")
    return out


def who_when_questions() -> list[str]:
    import sqlite3

    conn = sqlite3.connect(f"file:{REPO / 'data' / 'agentdoctor.db'}?mode=ro", uri=True)
    with conn:
        rows = conn.execute(
            "SELECT DISTINCT task_question FROM runs WHERE split = 'testA' "
            "AND task_question IS NOT NULL AND task_question <> ''"
        ).fetchall()
    return [str(r[0]) for r in rows]


def main() -> int:
    records = load_metadata()
    print(f"{len(records)} TraceElephant traces")

    systems = Counter(str(r.get("system_name") or "?") for r in records)
    families = Counter(str(r.get("_path", "")).split("/")[1] for r in records)
    has_step = sum(1 for r in records if str(r.get("mistake_step") or "").strip() not in ("", "-1"))
    has_agent = sum(1 for r in records if str(r.get("mistake_agent") or "").strip())
    steps_numeric = sum(1 for r in records if str(r.get("mistake_step") or "").strip().isdigit())

    wq = who_when_questions()
    te_q = [str(r.get("task_instruction") or "") for r in records]

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vec.fit_transform(wq + te_q)
    sim = cosine_similarity(matrix[len(wq) :], matrix[: len(wq)])
    best = sim.max(axis=1)

    gaia_idx = [
        i for i, r in enumerate(records) if "gaia" in str(r.get("_path", "")).lower()
    ]
    gaia_best = best[gaia_idx] if gaia_idx else best[:0]

    # Exact normalised matching as well as cosine: cosine alone could be a short-text artefact,
    # and on a question this consequential the stronger test is whether the SAME STRING appears.
    import re

    def norm(text: str) -> str:
        return re.sub(r"\s+", " ", text or "").strip().lower()

    wq_norm = {norm(q) for q in wq}
    exact_hits = [i for i, q in enumerate(te_q) if norm(q) and norm(q) in wq_norm]
    exact_set = set(exact_hits)
    fresh_by_family: Counter = Counter()
    for i, record in enumerate(records):
        if i not in exact_set:
            fresh_by_family[str(record.get("_path", "")).split("/")[1]] += 1
    n_exact = len(exact_hits)
    n_fresh = len(records) - n_exact
    fresh_qa = sum(v for k, v in fresh_by_family.items() if "swe" not in k)
    ww_reused = len({norm(te_q[i]) for i in exact_hits})

    n_high = int((best >= HIGH).sum())
    n_review = int(((best >= REVIEW) & (best < HIGH)).sum())
    gaia_high = int((gaia_best >= HIGH).sum()) if len(gaia_best) else 0
    gaia_review = int(((gaia_best >= REVIEW) & (gaia_best < HIGH)).sum()) if len(gaia_best) else 0

    verdict_yes = n_high == 0 and gaia_high == 0 and n_exact == 0
    lines = [
        "# Is TraceElephant usable as a fresh natural-error test set?",
        "",
        "> **POST-HOC, EXPLORATORY, NOT PRE-REGISTERED.** A feasibility check, not a result. No "
        "model was scored on TraceElephant, no raw data was committed, and no API call was made "
        "($0). Only the 220 `trace_metadata.json` files were read, by HTTP range request against "
        "the published archive's central directory (~1.5 MB instead of 596 MB).",
        "",
        f"## Verdict: **{'YES' if verdict_yes else 'NO — not as a *fresh* test set'}**",
        "",
        f"**{n_exact} of {len(records)} TraceElephant traces "
        f"({100 * n_exact / len(records):.0f}%) ask a question that appears VERBATIM in Who&When "
        "Test A** — not merely similar, the same normalised string. Conversely "
        f"**{ww_reused} of the {len(wq)} distinct Who&When Test A questions reappear in "
        "TraceElephant.** It is largely a *re-annotation of the same tasks by different runs*, "
        "not an independent benchmark. The detail is in §4; §5 says what is still usable.",
        "",
    ]

    lines += [
        "## 1. Licence",
        "",
        "**CC BY 4.0**, confirmed from the Hugging Face dataset card metadata "
        "(`TraceElephant/TraceElephant`, `license: cc-by-4.0`, public). Attribution is required; "
        "redistribution and derivative use are permitted. **Compatible** with this project's use "
        "(03 §2 already records it as CC BY 4.0) and with how Who&When Pro is already handled.",
        "",
        "## 2. Size and composition",
        "",
        f"**{len(records)} annotated failed traces**, which matches the 220 that 03 §2 records.",
        "",
        "| family (archive directory) | traces |",
        "|---|---:|",
    ]
    for name, count in families.most_common():
        lines.append(f"| `{name}` | {count} |")
    lines += [
        "",
        "| `system_name` | traces |",
        "|---|---:|",
    ]
    for name, count in systems.most_common():
        lines.append(f"| {name} | {count} |")

    lines += [
        "",
        "## 3. Label format and step numbering",
        "",
        f"* **`mistake_agent` present on {has_agent} of {len(records)}** traces and "
        f"**`mistake_step` present on {has_step}**, of which **{steps_numeric} are plain "
        "integers**. The label shape is therefore *(responsible agent, decisive step)* — the same "
        "shape this project scores (04 §4.1), not a span or a category.",
        "* Each trace also carries `step_records.json` (the trace itself), `task_id`, "
        "`task_instruction` and a free-text `mistake_reason`.",
        "* **Step numbering is a 1-based integer into that trace's own step list**, which is the "
        "same convention as Who&When and unlike Who&When Pro's six framework-specific encodings "
        "(DEC-053). **No new label-parsing work would be needed.**",
        "* ⚠️ The annotation agreement reported by the authors is **α = 0.72 (agent) / 0.64 "
        "(step)** (03 §2). That is moderate: a step-exact score on this set carries real label "
        "noise, and it should be reported with that caveat rather than as a clean ceiling.",
        "",
        "## 4. Overlap with Who&When — the question that decides it",
        "",
        "Measured as **TF-IDF cosine between question texts** against the "
        f"**{len(wq)} distinct Who&When (Test A) questions**, the same instrument that excluded 23 "
        "WWP runs for GAIA overlap (`gaia_overlap_cosine_ge_0.95`). Thresholds kept identical: "
        f"**≥ {HIGH:.2f} = overlap**, **{REVIEW:.2f}–{HIGH:.2f} = review**.",
        "",
        "| group | traces | cosine ≥ 0.95 | 0.90–0.95 | median best match | max |",
        "|---|---:|---:|---:|---:|---:|",
        f"| all TraceElephant | {len(records)} | {n_high} | {n_review} | "
        f"{float(sorted(best)[len(best) // 2]):.3f} | {float(best.max()):.3f} |",
    ]
    if len(gaia_best):
        lines.append(
            f"| GAIA families only | {len(gaia_idx)} | {gaia_high} | {gaia_review} | "
            f"{float(sorted(gaia_best)[len(gaia_best) // 2]):.3f} | "
            f"{float(gaia_best.max()):.3f} |"
        )
    lines += [
        "",
        "**The structural risk, stated plainly even where the numbers are reassuring.** "
        "TraceElephant and Who&When share **two agent systems** (Captain-Agent, Magentic-One) "
        "**and one benchmark** (GAIA). Who&When's Algorithm-Generated split is Captain-Agent and "
        "its Hand-Crafted split is Magentic-One, and TraceElephant has "
        f"`captain-runs-gaia` ({families.get('captain-runs-gaia', 0)}) and `magentic-runs-gaia` "
        f"({families.get('magentic-runs-gaia', 0)}). So the two datasets are **not independent "
        "draws**: same task source, same agent frameworks, different runs and different "
        "annotation. That makes TraceElephant a good *second natural-error set* and a poor test "
        "of whether the finding generalises to a different **kind** of agent system.",
        "",
        "## 5. Answer",
        "",
    ]

    if verdict_yes:
        lines += ["**Yes - usable as an additional natural-error test set.**"]
    else:
        lines += [
            f"**No - TraceElephant cannot serve as a fresh natural-error test set, because "
            f"{n_exact} of its {len(records)} traces ({100 * n_exact / len(records):.0f}%) ask a "
            "question that is already in Who&When Test A, word for word.** Scoring on it as-is "
            "would re-measure tasks this project has already opened and report the result as "
            "independent confirmation, which it would not be. The licence, the label shape and "
            "the step numbering are all fine - freshness is the one requirement it fails, and it "
            "is the requirement that mattered.",
            "",
            "**What is actually left, and it is not nothing.**",
            "",
            f"* **{n_fresh} traces carry a question that does NOT appear in Who&When Test A.** "
            "By family: "
            + ", ".join(f"`{k}` {v}" for k, v in sorted(fresh_by_family.items()))
            + ".",
            f"* Of those, **{fresh_qa} are question-answering traces** (GAIA / AssistantBench); "
            "the rest are SWE-Bench code-repair traces, a different task shape that the frozen "
            "prompt was never designed for and that would need its own condition.",
            f"* **A {fresh_qa}-trace fresh subset is small** - narrower than Test B's 120 - so it "
            "could detect only large differences. Worth running as a *confirmatory* check of "
            "section 5.7's transfer finding; not worth presenting as a second independent "
            "benchmark.",
            "",
            "**Three conditions if the fresh subset is ever used.**",
            "",
            "1. **Exclude the overlapping traces by question before anything is scored**, using "
            "the normalised-string test above rather than cosine alone, and record the excluded "
            "list in the repository the way the GAIA overlap exclusions already are.",
            "2. **Pre-register it in a DEC before a single label is read** - splits, metrics and "
            "success criterion fixed in advance, exactly as Test A and Test B were. An extra set "
            "scored casually after the fact would undo the thing that makes these results "
            "checkable.",
            "3. **Report the label noise.** The authors' agreement is **alpha = 0.72 (agent) / "
            "0.64 (step)**, so step-exact accuracy carries real annotation noise; the agent label "
            "is the firmer of the two.",
            "",
            "**Worth flagging beyond this project:** the overlap is not documented on either "
            "dataset card. A study that evaluated on Who&When and then 'validated' on "
            "TraceElephant would be reusing most of the same questions without knowing it.",
            "",
            "**Cost:** nothing was run and nothing is proposed to run. Scoring both arms over the "
            f"{fresh_qa} fresh question-answering traces would be roughly a third of Test A, well "
            "inside the **$12.18** left of the $20 cap - but it needs a DEC first.",
        ]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}  (verdict: {'YES' if verdict_yes else 'NO - not fresh'})")
    print(f"verbatim question matches: {n_exact}/{len(records)}; fresh QA traces: {fresh_qa}")
    print(f"overlap >= {HIGH}: {n_high} | {REVIEW}-{HIGH}: {n_review} | max {best.max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
