# Reference check: every arXiv ID in `docs/paper/references.bib`

Checked 2026-12-17 15:07 UTC against the **arXiv export API** (`export.arxiv.org/api/query`).
**No LLM call, no cost.** The only network traffic is to arXiv.

**Result: all 26 arXiv IDs exist, and 24 of 26 titles match the API exactly. Two were flagged for
the advisor; both were decided on 17 December 2026 and are now applied (see §2).** No typo in an
ID was found.

| | count |
|---|---:|
| Entries in `references.bib` | 28 |
| Entries carrying an `eprint` field | 26 |
| arXiv IDs that resolve | **26 of 26** |
| Titles matching the API (similarity ≥ 0.95) | **24** |
| Titles flagged below | 2 |
| Wrong `year` fields | **0** (see §3) |

## 1. Method

For every entry with an `eprint`, the ID was sent to the arXiv export API and the returned title
compared with the title in the `.bib`. Comparison is on a normalised form — lower-cased, BibTeX
braces and backslashes removed, punctuation collapsed — so `{LLM}` and `LLM`, and BibTeX's `\&`
against the API's `&amp;`, do not count as differences. Similarity is `difflib`'s ratio; anything
below 0.95 is reported by hand below rather than judged by the number.

Requests were spaced 3.1 s apart, which is the rate arXiv's API terms ask for.

⚠️ **One methodological note, because it nearly produced a false report.** The first run used
`urllib` and every single ID came back "NOT FOUND" — all 26 — because this machine cannot verify
arXiv's TLS certificate with the system trust store (`CERTIFICATE_VERIFY_FAILED`). A network
failure and a missing paper look identical in the output. The check was re-run through `httpx`,
which uses `certifi`'s bundle, and all 26 resolved. **A "not found" from this script means
nothing unless the other IDs in the same batch resolved.**

## 2. The two flagged entries

Both were title differences, not wrong IDs. **Both have since been decided and applied (Q-R, 17
December 2026); the rows below record what was found and what was done.**

### 2.1 `zhang2026duotrace` — arXiv 2608.29646 — the subtitle was dropped in v2

| | title |
|---|---|
| `references.bib` | Detect Before You Attribute: Cascade Failure Attribution for Multi-Agent Systems |
| arXiv **v1** | Detect Before You Attribute: Cascade Failure Attribution for Multi-Agent Systems |
| arXiv **v2** (current) | Cascade Failure Attribution for Multi-Agent Systems |

**The bib is not wrong; it cites the v1 title.** The authors removed the "Detect Before You
Attribute:" subtitle when they posted v2. This matters more than a cosmetic difference, because
DuoTrace is the closest prior work to our A4 arm and is cited as [17] throughout the draft.

**DECIDED AND APPLIED (17 Dec 2026):** `references.bib` now carries the **v2** title, *Cascade
Failure Attribution for Multi-Agent Systems*, with the v1 title and the reason recorded in `note`.
The ID is unchanged.

### 2.2 `zhu2026agentdebug` — arXiv 2509.25370 — a system name prefixed to the title

| | title |
|---|---|
| `references.bib` | `{AgentDebug}`: Where `{LLM}` Agents Fail and How They Can Learn From Failures |
| arXiv (v1, only version) | Where LLM Agents Fail and How They can Learn From Failures |

The arXiv title has **no** `AgentDebug:` prefix, in either this or any other version. Our bib adds
it, presumably to name the system the draft refers to as AgentDebug. The same entry also
capitalises "Can", where arXiv writes "can".

This differs from the project's other prefixed titles, which are genuine: `AgenTracer:`,
`RouteLLM:`, `FrugalGPT:` and `Who&When Pro:` all appear in those papers' own arXiv titles. This
one does not.

**DECIDED AND APPLIED (17 Dec 2026):** the prefix is gone from `title`, which now reads *Where LLM
Agents Fail and How They can Learn From Failures* verbatim as arXiv has it, and the system name
moved to `note`. The draft still refers to the system as AgentDebug in prose, which is correct.

## 3. The year fields are right, and the reason is worth recording

Four entries have a `year` that differs from the arXiv submission year:

| key | bib `year` | arXiv posted | why the bib is correct |
|---|---:|---:|---|
| `zhang2026agentracer` | 2026 | 2025 | ICLR **2026** — `booktitle` is the venue |
| `zhu2026agentdebug` | 2026 | 2025 | ICML **2026** workshop |
| `ong2025routellm` | 2025 | 2024 | ICLR **2025** |
| `chen2023frugalgpt` | 2024 | 2023 | TMLR **2024**; the entry's own `note` says so |

All four follow the convention that `year` is the **venue** year and `eprint` the preprint, which
is what a reader needs. **No correction is required.** Checking this was worthwhile anyway: a
bibliography where `year` silently mixed the two conventions would be wrong in a way no ID check
would catch. Note that three of the four cite keys embed the venue year while a fourth
(`chen2023frugalgpt`) embeds the arXiv year; cite keys are internal labels and nothing reads them,
so this is cosmetic.

## 4. Entries with no `eprint` (out of scope, listed so the gap is visible)

Two of the 28 entries carry no arXiv ID and so were **not** checked here:

- `chen2026traceelephant` (ACL 2026) — cited as [3]
- `wang2026triage` — cited as [19]

They are not necessarily missing an ID; they may simply not be on arXiv. Verifying them needs the
venue's own record rather than the arXiv API, which this check does not cover.

## 5. Full table

`sim` is the normalised title similarity; 1.000 is an exact match after normalisation.

| key | arXiv ID | resolves | sim | title matches |
|---|---|---|---:|---|
| `zhang2025whowhen` | 2505.00212 | yes | 1.000 | yes |
| `liu2026whowhenpro` | 2607.09996 | yes | 0.968 | yes (BibTeX `\&` vs `&amp;` only) |
| `cemri2025mast` | 2503.13657 | yes | 1.000 | yes |
| `deshpande2025trail` | 2505.08638 | yes | 1.000 | yes |
| `zhang2026longrca` | 2608.15242 | yes | 1.000 | yes |
| `in2026mpbench` | 2603.25001 | yes | 1.000 | yes |
| `wang2026chief` | 2602.23701 | yes | 1.000 | yes |
| `bakish2026influence` | 2608.24361 | yes | 1.000 | yes |
| `rafi2026falat` | 2606.00765 | yes | 1.000 | yes |
| `ge2025famas` | 2509.13782 | yes | 1.000 | yes |
| `zhang2026agentracer` | 2509.03312 | yes | 1.000 | yes |
| `zhu2026stepfinder` | 2606.03467 | yes | 1.000 | yes |
| `li2026afanet` | 2608.18575 | yes | 1.000 | yes |
| `jin2026recast` | 2610.11334 | yes | 1.000 | yes |
| `liu2026masprism` | 2605.07509 | yes | 1.000 | yes |
| `zhang2026duotrace` | 2608.29646 | yes | 0.785 | ✅ §2.1 — was the v1 title; now cites v2 |
| `luo2026colfa` | 2611.14980 | yes | 1.000 | yes |
| `naagarajan2026structural` | 2610.16661 | yes | 1.000 | yes |
| `xu2026auditing` | 2610.17747 | yes | 1.000 | yes |
| `zhu2026agentdebug` | 2509.25370 | yes | 0.913 | ✅ §2.2 — prefix removed, moved to `note` |
| `zhu2026agentdebugx` | 2607.18754 | yes | 1.000 | yes |
| `luan2026repair` | 2608.25920 | yes | 1.000 | yes |
| `ong2025routellm` | 2406.18665 | yes | 1.000 | yes |
| `chen2023frugalgpt` | 2305.05176 | yes | 1.000 | yes |
| `lei2026tacitswitch` | 2608.27911 | yes | 1.000 | yes |
| `pishehvar2026escalation` | 2610.07354 | yes | 1.000 | yes |

## 6. What this check does and does not establish

**Establishes:** every arXiv ID the draft cites resolves to a real paper, and 24 of 26 resolve to a
paper whose title is the one we print.

**Does not establish:** that each paper says what the draft says it says. The numbers quoted in
§2 and §6 of the draft come from the publication file's literature review of 14 December 2026 and
were **not** re-verified against the papers here. That is a separate check, and the draft's own
reading notes already say that none of those results was re-run.
