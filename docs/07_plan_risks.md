# 07 — Plan, Risks and Definition of Done (Phase 7)

**Date:** 6 Nov 2026 · **Re-dated:** 11 Dec 2026 (DEC-045) · **Status:** Decided
**Why re-dated:** coding had not started by 11 Dec, about 3 weeks behind the original plan (M1 was 9–22 Nov). The paper-draft gate stays fixed; everything before it is compressed. Scope, stack and RQs are unchanged. The plan works for either strong model, so the open strong-model question (DEC-046) does not change the dates.

**Hard gates (🔒):**
- 8 Jan all-at-once prompt freeze (was 11 Dec)
- 1 Feb novelty re-check (unchanged)
- 7 Feb freeze: router, τ, filtered prompt, prices (was 31 Jan)
- 21 Feb last final run (window 8–21 Feb, was 1–14 Feb)
- 28 Feb results frozen (was 26 Feb)
- **26 Mar paper draft (unchanged, fixed)**
- June final submission (unchanged)
- *Optional, not a gate:* 5 Jan thin early-results note (DEC-041 as changed by DEC-045)

**Capacity assumption:** ~~15–20 h/week~~ → **full time from 11 Dec (DEC-049); planned at about 10–12 focused hours a day**, lighter in exam weeks (mid/late Jan). **Honest warning:** the re-dated plan has **no spare week before 26 Mar**. The old April buffer week was used to absorb the 3-week slip. The only slack is 25–27 Dec. Any slip after that eats paper-writing time. Use the cut order in R8 early, not late.

**Ramadan** is expected around early February to early March 2027, with **Eid ul-Fitr around 9–10 March** (approximate, depends on moon sighting). It now overlaps the final runs, stats and the first paper draft. The final runs are mostly waiting on rate limits, so they suit a lighter schedule. Eid falls in the week v1 goes to the supervisor, so send v1 **before** Eid if possible.

> **⚡ Fast-track mode (DEC-049, 11 Dec 2026).** The dates below are **deadlines** (latest allowed). Work aims at these earlier **targets**:
>
> | Step | Target | Deadline |
> |---|---|---|
> | M1 done (Tasks 1–9) | Wed 16 Dec | 24 Dec |
> | Prompt iteration on prompt-dev + scorer v1 | 17–27 Dec | — |
> | 🔒 All-at-once prompt freeze | Mon 28 Dec | 8 Jan |
> | A1 (3 seeds) + A2 on Tests A+B | 28 Dec–3 Jan (A2 limited by free quota) | 17 Jan |
> | Scorer v2, k, filtered view, A3/A4 on router-fit, routers | 4–17 Jan | 7 Feb |
> | 🔒 Router / τ / filtered-prompt / price freeze | Sun 17 Jan | 7 Feb |
> | Final runs A3 + A4 on Tests A+B (mostly unattended — fits exam weeks) | 18–31 Jan | 21 Feb |
> | 🔒 Novelty re-check | 1 Feb | 1 Feb |
> | 🔒 Results frozen (stats, T1–T6, F1–F2) | Sun 7 Feb | 28 Feb |
> | Paper v1 to supervisor | Sun 28 Feb (before Ramadan peak / Eid) | 14 Mar |
> | 🔒 Paper draft gate | — | **26 Mar (fixed)** |
>
> The 5 Jan early-results note is **skipped**. Semester exams (mid/late Jan) fall on the final runs, which are mostly waiting on rate limits. Hitting these targets rebuilds about 4 weeks of buffer before 26 Mar.

---

## 1. Week-by-week plan

### Milestone 1 — Data foundation and first baseline (11–24 Dec)
| Week | Dates | Work | Done when |
|---|---|---|---|
| W1 | Fri 11–Thu 17 Dec | Create Groq + ~~Gemini~~ **Anthropic** keys (DEC-064 replaced the Gemini key); Rehman decides DEC-046 (strong model) — **superseded 12 Dec by DEC-064**. Repo + uv env + pinned deps; `.env` setup; download Who&When + WWP; **week-1 checks (multi-agent count first)**; parsers → step schema; SQLite tables (Tasks 1–4) | `reports/week1_checks.md` exists; DEC-021 case decided; parsers pass tests |
| W2 | Fri 18–Thu 24 Dec | GAIA-overlap removal; grouped splits + SHA-256; LLM client with cache, pricing, ledger, $20 guard, `--dry-run`; token pilot; B0/B0r/B1; **A1 on the 30 prompt-dev traces**; ~~Gemini free-quota check~~ — **DEC-064: there is no strong-model free tier to check**; the free tier that matters is Groq's, measured by DEC-070 (Tasks 5–9) | Splits committed with hash; `budget` command works; pilot cost table; baseline table. **Submit proposal v2 to your supervisor this week if not done** |
| — | 25–27 Dec | **Slack** (Quaid-e-Azam Day / catch-up). The only spare days before 26 Mar | — |

### Milestone 2 — Scorer v1 and frozen all-at-once baselines (28 Dec – 17 Jan)
| Week | Dates | Work | Done when |
|---|---|---|---|
| W3 | 28 Dec–3 Jan | ✅ **All three done early (11–14 Dec).** ~~Close DEC-012 using the pilot + quota (strong model as set by DEC-046)~~ — **DEC-012 and ADR-4's model rule are closed by DEC-064**, not by a quota check: there is no strong-model free quota to check. Prompt iteration on prompt-dev done (both arms at **0%** invalid against DEC-034's 5% ceiling) and the prompt **frozen** (DEC-069). Feature code done and unit-tested | Prompt v1 candidate; features unit-tested |
| W4 | 4–10 Jan | *Optional* thin note (5 Jan); Scorer v1: LogReg + LGBMRanker, val recall@k; "good-enough" check (04 §2.6). 🔒 ~~**Freeze all-at-once prompt Fri 8 Jan**~~ — **done early, 13 Dec (DEC-069)**, tagged `prompt-freeze-v1`; start **A1 (3 seeds)** on Test A (184) + Test B (120) — now a **daily** job on Groq's free tier, not one sitting (DEC-070) | Val T2 rows; prompt hash committed; A1 running |
| W5 | 11–17 Jan | Finish A1; run **A2 (strong, full log)** on Tests A+B over ~4 days of free quota; CIs for A1/A2/B0/B1 | A1, A2, B0, B1 test results complete. **These are final baseline results; they are never re-run with a changed prompt** |

**Optional early-results note (by 5 Jan):** thin version only (DEC-045). It can contain B0/B0r/B1 on Who&When and Test B with CIs, A1 on prompt-dev (clearly labelled as a 30-trace dev number, not a test result), cost per run from the pilot, and scorer val recall if ready. **No A1/A2 test numbers** (the prompt freezes on 8 Jan, DEC-024) and no router results. Only write it if a scholarship deadline still needs it.

### Milestone 3 — Router (18 Jan – 7 Feb)
| Week | Dates | Work | Done when |
|---|---|---|---|
| W6 | 18–24 Jan | Scorer v2 (feature ablations on val only); choose k by the rule; filtered-view builder | Scorer + k frozen candidate |
| W7 | 25–31 Jan | Run **A3 (3 seeds) + A4** on the 100-trace router-fit set; k ablation (cheap only) | Router-fit predictions stored |
| W8 | 1–7 Feb | 🔒 **1 Feb novelty re-check** (repeat the 02/02a searches, update 02a). Fit pre-router + cascade (5-fold cross-fit); val curves; oracle/random references; re-check prices; write `configs/frozen.yaml` (model IDs, prompt hashes, scorer version, k, τ) | 🔒 **Freeze gate Sun 7 Feb** |

### Milestone 4 — Final runs and results (8–28 Feb)
| Week | Dates | Work | Done when |
|---|---|---|---|
| W9 | 8–14 Feb | Final runs: **A3 (3 seeds) + A4** on Tests A+B | Runs ≥ 50% done |
| W10 | 15–21 Feb | Finish final runs (**must end by 21 Feb**, DEC-037 as changed by DEC-045); apply frozen routers offline; start stats | All predictions stored |
| W11 | 22–28 Feb | Stats (bootstrap, McNemar + Holm); T1–T6, F1–F2; offline ablations; shift analysis (5-fold Who&When reference scorer) | 🔒 **Results frozen 28 Feb**; all tables generated by `eval` |

### Milestone 5 — Paper draft (1–26 Mar)
| Week | Dates | Work | Done when |
|---|---|---|---|
| W12 | 1–7 Mar | Paper outline; method + setup; intro, related work, results | Half of v0 |
| W13 | 8–14 Mar | Finish v0 (discussion, limitations); **v1 to supervisor by Mon 8 Mar if possible (before Eid)**, at the latest 14 Mar | v1 sent |
| W14 | 15–21 Mar | Revise from feedback; polish figures; repo README + reproducibility instructions | v2 |
| W15 | 22–26 Mar | Final checks (numbers match `results/`; references) | 🔒 **Paper draft gate Fri 26 Mar** (for the MAECI call; check the official deadline) |
| — | 27 Mar–4 Apr | **Not a buffer any more.** Spill-over only; MAECI application; decide on arXiv posting with your supervisor | — |

### Milestone 6 — RQ3 on ResearchDesk (5 Apr – 2 May) · *nothing here blocks the paper*
| Week | Dates | Work | Done when |
|---|---|---|---|
| W22 | 5–11 Apr | ResearchDesk app (3 agents, BM25 tools, cache); 300 seeds × 3 clean runs → stable seeds | ≥ 80 stable seeds or plan B (04 / 03 §8.4) |
| W23 | 12–18 Apr | Injector F1–F7 + admissibility checks; run injections | ≥ 15 kept per type (target 25) |
| W24 | 19–25 Apr | Hardness audit (B0/B1 per type); human spot check (35 traces); Test C arms (cheap on Groq's free tier, DEC-070; **strong is paid on the Batch API** — there is no strong free tier, DEC-064) | Audit table; Test C results |
| W25 | 26 Apr–2 May | Fixer + re-run verifier; RQ3 runs (fix vs control vs regression) | T8 data |

### Milestone 7 — Dashboard and hardening (3–30 May)
| Week | Dates | Work | Done when |
|---|---|---|---|
| W26 | 3–9 May | RQ3 analysis (T8); Streamlit Overview / Runs / Run detail | 3 pages working locally |
| W27 | 10–16 May | Upload, Fix & verify, Results (τ slider) pages | 6 pages working locally |
| W28 | 17–23 May | Deploy to Streamlit Community Cloud; tests to ≥ 70% coverage; README | Live link works on a phone |
| W29 | 24–30 May | Final report chapters 1–3 (reuse proposal + paper) | Ch 1–3 drafted |

### Milestone 8 — Final submission (31 May – 27 Jun)
| Week | Dates | Work | Done when |
|---|---|---|---|
| W30 | 31 May–6 Jun | Report chapters 4–6 (system, RQ3, evaluation, conclusion) | Full draft |
| W31 | 7–13 Jun | Report to supervisor; 5-minute demo video | Video recorded |
| W32 | 14–20 Jun | Revisions; GitHub release `v1.0` (tag) + ResearchDesk trace release | Release published |
| W33 | 21–27 Jun | Defence slides + rehearsal | 🔒 **Final submission** (exact GCUF date to be confirmed) |

---

## 2. Top risks and fallbacks

| # | Risk | Likelihood | Impact | Early warning | Fallback |
|---|---|---|---|---|---|
| R1 | **Too few multi-agent traces in WWP** | Medium | Medium | W1 count | Decision table in 03 §8.2 (incl. the "LLM Agent Systems" title change) |
| R2 | **Strong-model free tier too small** (✅ **happened, twice, and is now closed.** Gemini 2.5 Pro/Flash were deprecated 2 Nov 2026; then `gemini-4-hydrogen`'s free tier turned out to be **20 requests/day**) | High | High (budget) | — | **Closed by DEC-064:** there is no strong-model free tier at all, so the risk is retired rather than mitigated. The strong arm is paid on the **Batch API at half price** and is **complete** on all three sets for **$2.8737**. The free-tier risk moved to the *cheap* arm, where **DEC-070** answers it with a daily runner and a 1 Jan 2027 checkpoint |
| R3 | **Model deprecated mid-project** (✅ *happened twice:* Gemini 2.5 Pro Nov 2026, then all of Gemini dropped by DEC-064) | Medium | High | Anthropic deprecation notices at each gate. `claude-sonnet-5-5`'s retirement is committed to no sooner than **28 Sep 2027**, after every gate in this plan | All frozen runs in 8–21 Feb. If the chosen model is deprecated before then, re-freeze to the successor and re-run A2 (budget reserve $3.50) |
| R4 | **Router gives little saving** (cheap and strong agree, or the cheap model is very weak) | Medium | Medium | W11 val curves | Report it honestly as a negative result. The stacking + baseline cost–accuracy map is still a contribution |
| R5 | **Scorer doesn't reach "good enough"** | Medium | Medium | W4 val | DEC-031: BiLSTM on Colab (1 week max); else "first 40% + last step" filter; RQ1 negative result |
| R6 | **Someone publishes routing for attribution before March** | Medium | Medium | 1 Feb re-check | Re-position as replication + stacking study; cite them; post the arXiv preprint quickly |
| R7 | **Big train/test shift** (injected vs natural) | High | Medium | W4 / W15 shift analysis | It's a measured limitation (03 §8.3). The router is still evaluated on Who&When directly |
| R8 | **Time slips** (exams, Ramadan, freelance work) — ✅ *already happened once* (3 weeks, Nov–Dec); no buffer left | High | High | Any gate missed by > 3 days | Cut order: (1) RQ3 fault types → F1, F2, F5; (2) Test C; (3) dashboard pages 4–5; (4) k ablation. **Never cut** A1–A4 on Tests A+B, or the stats |
| R9 | **Budget overrun** | Low (guard) | High | `budget` command weekly | The hard guard stops calls; shrink Test B; switch strong to Flash |
| R10 | **Who&When labels are noisy** (TraceElephant: ≥ 21% hard to attribute) | High | Low–Medium | — | Report ±1 / ±3 accuracy too; state the limitation |
| R11 | **Supervisor asks for different scope** | Low–Medium | High | W2–W4 | Proposal v2 already justifies the scope; offer FastAPI (C3) if a "web app" is required |
| R12 | **Laptop limits (8 GB RAM, no GPU)** | Low | Low | — | The design needs no GPU; Colab only for the DEC-031 fallback |
| R13 | **Free-tier data policy** | Low | Low | — | Only public benchmark data is sent on a free tier (06 §7.5). The free tier in use is now **Groq's**, for the cheap arm (DEC-064 dropped Gemini; DEC-070 keeps Groq free) |
| R14 | **Price rises** (✅ *happened:* Groq `gpt-oss-20b` went from $0.075/$0.30 to $0.17/$0.36 per 1M tokens on 1 Dec 2026, DEC-047; ~~`gemini-3.8-flash` doubles on 1 Jan 2027~~ — no longer relevant, DEC-064 dropped Gemini) | Medium | Medium | Price check at M1 Task 7 and at the 7 Feb freeze | The cost pilot (M1 Task 8) re-projects the full plan. If it projects > $20: use the Batch API (50% off, and already how the strong arm runs, DEC-064), cut Test B to 80, or drop the 3rd cheap seed on router-fit — though the cheap arm's constraint turned out to be **free-tier tokens per day, not dollars** (DEC-070). Reported cost always uses the list price on the run date |

---

## 3. Definition of done

### 3.1 MVP (research system), due 28 Feb
- [ ] Who&When + WWP parsed into the step schema; parser tests pass
- [ ] Week-1 checks documented; DEC-021 closed
- [ ] GAIA overlap removed; splits committed with SHA-256
- [ ] LLM client: cache, ledger, $20 guard, dry-run; tests pass (mocked)
- [ ] B0, B0r, B1, A1, A2, A3, A4 predictions stored for Tests A and B, and A3/A4 for the router-fit set
- [ ] Scorer trained; val + test recall@k reported
- [ ] Pre-router + cascade fitted; τ frozen in `configs/frozen.yaml` before the test runs
- [ ] `eval` regenerates T1–T6 and F1–F2 from stored data with one command
- [ ] Total paid spend ≤ $20 (from the `budget` command), and the list-price cost is reported
- [ ] Test coverage ≥ 70% (excl. researchdesk/app); `ruff` clean
- [ ] Every frozen run is linked to a git commit

### 3.2 Paper draft, due 26 Mar
- [ ] 4–6 pages: intro, related work (incl. DuoTrace, Who&When Pro, AgentDebugX, CatchBench), method, setup, results, limitations (incl. shift and contamination), conclusion
- [ ] T3, T4 and F1 included; every number traceable to `results/`
- [ ] CIs and McNemar + Holm reported; non-inferiority judged with the −5 point rule
- [ ] Novelty re-check (1 Feb) reflected in related work
- [ ] Supervisor has read v1; feedback addressed
- [ ] Reproducibility statement: code link, split hashes, model IDs, prompt hashes, total spend

### 3.3 Final FYP submission, June
- [ ] Everything in 3.1 and 3.2
- [ ] RQ3 done: ResearchDesk traces, hardness audit, human check, T8 with paired tests (or the documented reduced version)
- [ ] Streamlit dashboard: 6 pages, deployed, link in the README, works without the strong key
- [ ] Final report in GCUF format; demo video (≤ 5 min)
- [ ] GitHub repo public: README, licence (MIT for code), `v1.0` tag, ResearchDesk trace release (CC BY-SA 4.0, inherited from HotpotQA)
- [ ] Defence slides rehearsed
- [ ] Daily commit history intact (no squash/rebase)
