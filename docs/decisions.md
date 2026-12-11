# Decision Log

All locked decisions for AgentDoctor. Each one has an ID, the decision, the reason, the alternatives rejected, and when to revisit it. **ADR** marks the big ones, which get a full write-up.

**Status key:** 🔒 locked · ⏳ closes during Milestone 1 (rule already fixed) · ✅ done

**Changing a locked decision:** it needs a new entry that cites the old ID. Only you (Rehman) can approve it, and Claude Code must ask before acting on it.

---

## Big decisions (ADR)

### ADR-1 / DEC-001 — Routing is the main research question 🔒
- **Context:** the trained step scorer, cheap-filter-then-LLM, fault-injected data and fix-and-rerun have all been published (AgenTracer, StepFinder, DuoTrace, Who&When Pro, AgentDebugX). No paper we found routes between a cheap and a strong LLM for failure attribution or plots cost vs accuracy (02, 02a).
- **Decision:** RQ2 (confidence-based escalation, cost–accuracy curve) is the main RQ. The scorer (RQ1) is the routing signal. Fix verification (RQ3) is a secondary result, in the June report only.
- **Consequences:** the title is *"AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems"* (wording may change under DEC-021). Success is a cost–accuracy trade-off, not "more accurate than a strong LLM".
- **Alternatives rejected:** the original "beat strong LLM accuracy" claim (risky and crowded); a new-dataset contribution (Who&When Pro has 12k traces); fix-and-rerun as the main claim (AgentDebugX, AgentDebug).
- **Revisit if:** the 1 Feb re-check finds a paper doing model routing for attribution → see R6.

### ADR-2 / DEC-002 — Data: Who&When = test only; Who&When Pro = train/val/test-sample 🔒
- **Decision:** Who&When (184 runs, MIT) is a pure test set (main setting: without ground truth). WWP text split (CC BY 4.0) is split by group into train / val / router-fit / prompt-dev / test-sample, with GAIA overlap removed. ResearchDesk is June-only.
- **Reason:** it is the only large step-labelled data with a usable licence; it keeps the headline benchmark untouched.
- **Alternatives rejected:** a big own dataset; TRAIL (evaluation-only licence, gated); Aegis (no step labels, not released); training on Who&When (too small and it is the headline test).
- **Revisit if:** the WWP licence can't be confirmed, or WWP turns out unusable → fall back to 5-fold cross-validation on Who&When for the scorer and router, and say so.

### ADR-3 / DEC-016 — Python-only stack, Streamlit UI, no backend server 🔒
- **Decision:** one Python package + CLI + Streamlit dashboard on Streamlit Community Cloud. No TypeScript, Next.js, FastAPI (Could only), Supabase, Render or Vercel.
- **Reason:** a simple UI is enough (GCUF). It saves about 2–3 weeks and a second deployment, and leaves fewer moving parts before March.
- **Alternatives rejected:** Next.js + FastAPI (more work, no RQ value); Gradio (Streamlit fits a multipage dashboard better).
- **Revisit if:** the supervisor requires a web-framework UI → add C3 FastAPI + a minimal frontend in May.

### ADR-4 / DEC-004 + DEC-012 — Budget and models 🔒/⏳
- **Decision:**
  - **$20 total hard cap** on paid API spend. You stated both $20 and $40; the stricter one wins. It is enforced in code.
  - **Cheap model:** Groq `openai/gpt-oss-20b`.
  - **Strong model:** `gemini-2.5-pro` with thinking level `low`, run on the free tier.
  - **Fallback rule (closed in W2–W3):** if the AI Studio free quota for 2.5 Pro is under 50 requests per day or not available → strong = `gemini-2.5-flash` (paid, about $4 projected for all strong arms). If the 2.5 Pro quota is fine → keep Pro.
- **Reason:** the gap between cheap and strong must be big enough to make routing meaningful. 2.5 Pro has a free tier; 3.1 Pro doesn't ($2/$12). Reported cost is always list price (DEC-014), so free usage doesn't distort results.
- **Alternatives rejected:** gpt-oss-120b as strong (too close to cheap); Gemini 3.1 Pro (no free tier, cost); 3.5 Flash (paid only, $1.50/$9).
- **⚠️ Update 11 Dec 2026:** the first revisit trigger has fired. `gemini-2.5-pro` and `gemini-2.5-flash` were deprecated on 2 Nov 2026, are blocked for new users, and are routed to other models since 1 Dec. See **DEC-046** (replacement, approved 11 Dec 2026). The cheap model stays, but its price rose (DEC-047).
- **Revisit if:** 2.5 Pro is deprecated before 14 Feb, or the pilot shows the cheap and strong models are within 3 points on prompt-dev (then the router question is weak → consider Flash-Lite as "cheap").

### ADR-5 / DEC-010 — Router design: run-level, 4 stored arms, offline τ 🔒
- **Decision:**
  - Route per **run**.
  - Store 4 arms (A1 cheap-full, A2 strong-full, A3 cheap-filtered, A4 strong-filtered).
  - Two routers (pre-router, cascade), each with a logistic escalation model fitted with 5-fold cross-fitting on 100 router-fit traces.
  - τ is swept offline; the operating point is the cheapest τ with ≥ 90% of A4 val accuracy; frozen on 31 Jan (moved to 7 Feb by DEC-045).
- **Reason:** one round of API calls gives every curve point; this is the cheapest design that answers RQ2. A4 doubles as the DuoTrace-style B3 baseline.
- **Alternatives rejected:** per-step routing (the diagnosis needs the whole run); a trained neural router (too little data); online τ tuning on test (leakage).
- **Revisit if:** the router-fit set gives unstable escalation models (val CI width > 20 points) → grow it to 150 traces using the reserve budget.

### ADR-6 / DEC-030 — Scorer = LightGBM LambdaRank on ~45 cheap features + model2vec 🔒
- **Decision:** `LGBMRanker` (query = run) with position, agent, kind, text stats, rule flags, and model2vec `potion-base-8M` similarity features + 16 PCA components. LogReg as the simple baseline.
- **Reason:** CPU-only, trains in minutes on 8 GB RAM, no torch. A ranking objective fits "which step in this run".
- **Alternatives rejected:** sentence-transformers (torch, heavier, not needed); fine-tuned DeBERTa (GPU, time); a StepFinder-style BiLSTM (fallback only, DEC-031).
- **Revisit if:** the "good enough" bar in 04 §2.6 fails → DEC-031.

### ADR-7 / DEC-025 — Statistics protocol, fixed before results 🔒
- **Decision:** bootstrap 95% CIs (10k resamples, stratified); exact McNemar + Holm over the pre-declared family; non-inferiority only if the lower CI bound of Δ (router − strong) > −5 points on the pooled test set; cheap model 3 seeds, strong model 1.
- **Reason:** n = 184 can only detect about 6–11 point differences (03 §8.1). Fixing the rules in advance prevents p-hacking.
- **Revisit if:** never after the 7 Feb freeze (was 31 Jan; DEC-045).

### ADR-8 / DEC-026 — RQ3 protocol: fix vs plain re-run, fault stays active 🔒
- **Decision:** replay the prefix to the diagnosed step; keep the fault active; 3 fix runs vs 3 control runs; 2 regression checks; paired tests; the Fixer can only append prompt text or switch on a guard from a fixed menu.
- **Reason:** handles the circular-fix problem and the "lucky re-run" effect (Repair-or-Resample).
- **Revisit if:** fewer than 15 kept traces per type → reduce the fault types as in 03 §8.4.

---

## All decisions

| ID | Decision | Reason | Alternatives rejected | Revisit if… |
|---|---|---|---|---|
| DEC-001 | Routing is the main RQ (ADR-1) | See ADR-1 | See ADR-1 | New overlapping paper (1 Feb) |
| DEC-002 | Data roles (ADR-2) | See ADR-2 | See ADR-2 | WWP licence/usability issue |
| DEC-003 | RQ3 only in the June report; ResearchDesk starts ≥ 1 Apr | Protects Dec–Mar (03 §8.4) | Building ResearchDesk in Jan | Never before the paper gate |
| DEC-004 | $20 hard cap, enforced in code (ADR-4) | Your hard limit | $40 | You raise the cap in writing |
| DEC-005 | Main Who&When setting = without ground truth | Realistic for developers | With GT as main | Supervisor asks for the GT-setting comparison → secondary row |
| DEC-006 | Test B = 120 traces; router-fit = 100; prompt-dev = 30 | Fits $20 | 200 / 150 | Pilot shows spare budget → grow Test B to 200 |
| DEC-007 | Drop B3 step-by-step as a run baseline; quote published numbers | ~60% of the original cost; all-at-once usually wins (WWP) | Running it | Never |
| DEC-008 | Merge Investigator + Diagnoser into one Diagnoser call | No tested benefit; adds cost | Separate agents | Never (MVP) |
| DEC-009 | Add a DuoTrace-style baseline = A4 (scorer filter + strong judge) | Closest prior work | Re-implementing the VAE | Never |
| DEC-010 | Router design (ADR-5) | See ADR-5 | See ADR-5 | Unstable escalation model |
| DEC-011 | Filtered view = task + agents + step 1 + top-k ±1 + last step; original indices kept | Simple and transparent | LLM-written summaries | — |
| DEC-012 | Strong model rule (ADR-4) ⏳ — models set by DEC-046 (approved): strong `gemini-4-hydrogen`, fallback `gemini-3.5-flash-lite` | See ADR-4 | See ADR-4 | Closed in W2–W3 |
| DEC-013 | Gemini thinking level `low`; no chain-of-thought text requested in the output | Bounds output-token cost | Default thinking | Pilot shows accuracy collapse (> 10 points vs default on prompt-dev) |
| DEC-014 | Reported cost = token counts × list price; billed $ tracked separately | Free tier would show $0 | Billed only | — |
| DEC-015 | No LangGraph | Diagnoser is one call; ResearchDesk is a fixed loop | LangGraph | Never (MVP) |
| DEC-016 | Python-only + Streamlit (ADR-3) | See ADR-3 | Next.js + FastAPI | Supervisor requires a web framework |
| DEC-017 | No FastAPI in the MVP (Could C3) | No consumer needs it | FastAPI | DEC-016 revisited |
| DEC-018 | No Langfuse; own JSONL + SQLite logging | No Docker; no RQ need | Langfuse self-host / cloud | Need to import live Langfuse traces (C4) |
| DEC-019 | No MLflow; YAML config + git hash + Parquet results | Simpler | MLflow | Never |
| DEC-020 | SQLite as the single database | Zero ops | Supabase Postgres | Multi-user hosting needed |
| DEC-021 | Multi-agent rule for WWP (03 §8.2) — ✅ **CLOSED 11 Dec 2026 by M1 task 3: M = 2073 of 6257 text traces, so the "M ≥ 1000 (enough)" case applies.** Title keeps "Multi-Agent Systems"; Test B = 120 multi-agent traces from the test split. To be re-confirmed after task 5's overlap removal | Fixed in advance | Deciding after seeing results | Closed in W1 |
| DEC-022 | Split by group_id (benchmark + seed task); 70/15/15; seed 42; SHA-256 committed | Leakage | Row split | — |
| DEC-023 | Remove WWP traces matching a Who&When question (exact or cosine ≥ 0.90 + manual review) | GAIA in both | Ignore | — |
| DEC-024 | Prompts frozen per arm before that arm sees a test set; all-at-once prompt frozen 11 Dec; filtered prompt frozen 31 Jan (→ **8 Jan / 7 Feb**, DEC-045) | No test tuning | Iterating on test | Never |
| DEC-025 | Statistics protocol (ADR-7) | See ADR-7 | — | Never after freeze |
| DEC-026 | RQ3 protocol (ADR-8) | See ADR-8 | Fixer sees the fault; no control | < 15 traces/type |
| DEC-027 | Fixer never sees fault type or injection metadata | Avoids circular fixes | — | Never |
| DEC-028 | Failure types = 6 WWP families + "unknown"; MAST mapped onto them; type accuracy on WWP only | Labels exist only in WWP | MAST 14 modes as output | WWP mode codes don't map cleanly → keep "unknown" for unmapped codes |
| DEC-029 | Diagnoser output JSON schema (04 §4.1) with confidence + abstain | Signals for the cascade | Free text | — |
| DEC-030 | Scorer design (ADR-6) | See ADR-6 | See ADR-6 | DEC-031 trigger |
| DEC-031 | Scorer fallback: BiLSTM on Colab (≤ 1 week), else "first 40% + last" filter | Bounded effort | Open-ended tuning | — |
| DEC-032 | Embeddings: model2vec `minishlab/potion-base-8M` (MIT) | No torch; small | sentence-transformers | Recall@k far below a quick MiniLM check on Colab (> 10 points) |
| DEC-033 | Cheap arms: 3 seeds; strong: 1 run at temperature 0 / default | Budget | 3 seeds strong | Spare budget after Feb |
| DEC-034 | Invalid JSON → 1 retry → abstain (counted wrong; cascade escalates) | Honest accounting | Dropping traces | Invalid rate > 5% → fix the prompt before freeze |
| DEC-035 | Hosted dashboard: cheap path only unless `ALLOW_STRONG=1` | Protect budget | Open strong access | — |
| DEC-036 | Who&When + WWP strong-arm calls on the Gemini free tier; only public data on the free tier | Budget; data policy | Paid everything | Free tier unavailable → DEC-012 fallback |
| DEC-037 | All final frozen runs within 1–14 Feb 2027 (→ **8–21 Feb**, DEC-045) | Model deprecation risk | Spread out | — |
| DEC-038 | uv + pyproject + uv.lock; Python 3.12; pins in 06 §1 | Reproducible, no Docker | pip + requirements.txt; conda | A pin conflicts → newest compatible, logged |
| DEC-039 | Repo = the existing folder `F:\PIAIC_6_PROJECTS\Agent_Detector`; code MIT licence | — | — | — |
| DEC-040 | Git: commit per task/logical unit, real timestamps, no squash/rebase, author `Rehman Ayoub <ranarehman333x@gmail.com>` | Your rule; contribution graph | — | Never |
| DEC-041 | Early-results note (5 Jan): A1/A2/B0/B1 on Who&When + WWP test with CIs and $; scorer val only; no router (→ **optional and thin**, DEC-045) | Realistic, no extra work | Router results by Jan | — |
| DEC-042 | 1 Feb novelty re-check: repeat the 02/02a searches and update 02a | Fast-moving field | — | — |
| DEC-043 | No GPU needed anywhere in the MVP | 8 GB RAM, no GPU | Colab-dependent pipeline | DEC-031 fallback |
| DEC-044 | (→ superseded by DEC-050 once Claude Code owns the repo) Planning repo history is synced to your PC by a git bundle (`_git_sync/`), because the device shell is unavailable (virtualization off; on 11 Dec the cause was low free disk space — the shell needs up to 17 GB) | Tooling limit | — | Once Claude Code works locally, commit directly there |
| DEC-045 | **Re-date the plan from 11 Dec 2026.** M1 11–24 Dec; slack 25–27 Dec; M2 28 Dec–17 Jan with the all-at-once prompt freeze on **8 Jan** (replaces 11 Dec in DEC-024); M3 18 Jan–7 Feb with the router/τ/filtered-prompt/price freeze on **7 Feb** (replaces 31 Jan in DEC-024 and ADR-5); final runs **8–21 Feb** (replaces 1–14 Feb in DEC-037); results frozen **28 Feb** (was 26 Feb); **26 Mar paper gate unchanged**; the 29 Mar–4 Apr buffer week is used up; 1 Feb novelty re-check unchanged; the 5 Jan note becomes **optional and thin** (baselines, dev/pilot numbers, scorer val; no A1/A2 test numbers, because the prompt freezes on 8 Jan) — changes DEC-041. Scope, stack and RQs unchanged | Coding had not started by 11 Dec (about 3 weeks behind); the paper gate drives the MAECI application | Moving the paper gate to April; cutting scope now | Any gate missed by > 3 days → use the R8 cut order |
| DEC-046 | ✅ **APPROVED by Rehman, 11 Dec 2026.** Replace the strong model in ADR-4/DEC-012: `gemini-2.5-pro` → **`gemini-4-hydrogen`**, thinking level `low` (keeps DEC-013), on the free tier. Fallback (replaces `gemini-2.5-flash`): **`gemini-3.5-flash-lite`** paid ($0.30 / $2.50). DEC-012's quota rule stays the same with the new names: Hydrogen free quota < 50 requests/day or unavailable → use the fallback. | `gemini-2.5-pro` and `-flash` were deprecated on 2 Nov 2026 and return "no longer available to new users" for new keys; since 1 Dec, existing users' calls are routed to `gemini-3.8-flash` / `gemini-3.5-flash-lite`. Rehman has no Gemini key yet, so 2.5 Pro cannot be used. Hydrogen is a stable Gemini 4 model with a free tier, list price $1.50 / $7.50, and supports thinking levels; Google recommends it as the upgrade from 2.5 models | `gemini-3.8-flash` (same list price as Hydrogen from 1 Jan 2027 but a weaker model); `gemini-3.1-pro-preview` (no free tier, preview, $2 / $12); Gemini 4 Carbon/Neon/Argon (no free tier, $3–4 / $15–20) | Hydrogen free quota too small (fallback rule); Hydrogen deprecated before 21 Feb (R3); pilot shows cheap and strong within 3 points (ADR-4 rule) |
| DEC-047 | Update the cheap-model list price: Groq `openai/gpt-oss-20b` = **$0.17 / $0.36** per 1M tokens from 1 Dec 2026 (was $0.075 / $0.30). Model unchanged. `configs/pricing.yaml` stores prices **with an effective date**, and each call is costed at the price on its run date | Groq repriced on 1 Dec 2026 (input +127%). Cheap-arm cost roughly doubles; the M1 cost pilot re-projects the full plan against $20 | Keeping old prices (would under-report cost) | Cost pilot projects > $20 → R14 fallbacks (Groq Batch API 50% off, smaller Test B) |
| DEC-048 | The default branch is **`main`** (as in the bundle). If the local repo is on `master`, Claude Code renames it with `git branch -m master main` before the first M1 commit. Small decision, made by Claude in the planning chat | The bundle and the docs use `main`; one name avoids push mistakes later | Keeping `master` | Never |
| DEC-049 | **Fast-track mode.** Rehman works full time on the FYP (semester ends mid/late Jan). Every DEC-045 date stays as the **latest allowed date** ("deadline"); work aims at earlier **targets**: M1 by 16 Dec; all-at-once prompt freeze by 28 Dec; A1/A2 test runs done by 3 Jan; router freeze by 17 Jan; final runs 18–31 Jan; results frozen by 7 Feb; paper v1 to supervisor by 28 Feb. The 5 Jan note is **skipped**. Order rules never change for speed: prompts freeze before any test run (DEC-024), no tuning on test labels (DEC-002), tests and the budget guard stay mandatory. The plan assumes about 10–12 focused hours a day, not 20 | About 1 month late; full-time from now; earlier targets rebuild a buffer before the 26 Mar gate | Re-dating all gates again; skipping tests to go faster | A target missed by > 3 days → fall back to the DEC-045 deadline and tell Rehman; exam weeks in Jan → shift that week's targets, not the deadlines |
| DEC-050 | **One writer for the repo + advisor loop.** From the M1 start, **Claude Code is the only one that commits** to the repo. The planning chat (advisor) no longer writes into the folder or the bundle; it sends doc changes as instructions that Claude Code applies and commits. Loop: Claude Code works → ends with a HANDOFF block → Rehman pastes it to the advisor → advisor updates specs via instructions and gives the next prompt. Supersedes DEC-044 | Two writers on one working tree cause conflicts; the device shell is unavailable to the advisor anyway | Keeping the bundle sync | Never |
| DEC-051 | **Who&When Pro ships JSONL, not Parquet** (M1 task 3 finding, changes `03 §2` and `06 §1`'s "read the HF Parquet files directly"). The text split is one file, `data/text.jsonl`, 75.6 MB, read **streamed line by line** so memory stays flat on 8 GB RAM. The other modality splits are `data/image.jsonl` (6.8 GB), `data/image_gui.jsonl` (11.2 GB) and `data/video.jsonl` (21 MB), so `allow_patterns` is mandatory at download. Who&When **is** Parquet, as documented. Same entry records two smaller factual fixes: the repo ships **17** mode codes in `taxonomy.yaml`, not the 18 that `03 §2` states (14 of them occur in the text split; `P.1`, `P.2`, `PL.2` are image-only), and the card confirms the licence is **cc-by-4.0** | The documented format was inferred from the HF dataset viewer, which shows JSONL as a table | Converting to Parquet first (a pointless 75 MB copy) | Never |
| DEC-052 | **Who&When `mistake_step` is 0-based, in both subsets** — it indexes `history` directly. This closes the week-1 open question in `03 §1` and `03 §6` item 2. Evidence (`reports/week1_checks.md` §3.4): `mistake_agent` must own the message the label points at, and the 0-based reading wins 103–2 on Algorithm-Generated and 40–0 on Hand-Crafted, with 20 AG rows at `mistake_step == 0` that the 1-based reading cannot express. The parser therefore stores `label.step = mistake_step + 1`. Same entry records the subset field differences: AG history messages carry `name` (the agent) while **Hand-Crafted has no `name`** — its `role` is the speaker, sometimes parenthesised (`Orchestrator (thought)`), so the agent is the leading word of `role`; HC also renames `ground_truth`→`groundtruth` and `is_correct`→`is_corrected` and adds `mistake_type` (populated on 4 of 58 rows). Agent comparison is case-insensitive, because HC contains both `WebSurfer` and `Websurfer` | Measured on the real files, not assumed | Taking the published convention on trust | Never |
| DEC-055 | **Push after every commit.** Remote = `https://github.com/Rehman-ayoub333/Agent-Detector` (public, branch `main`). Replaces "don't push unless I ask" in DEC-040. Every other git rule in DEC-040 stands: real timestamps, never squash, rebase, amend or force-push. If a push fails, keep working and committing locally, retry later, and report it in the HANDOFF block | A public repo is part of the CV value of the project, and daily pushes make the contribution history visible | Pushing only at milestones | Never |
| DEC-056 | **WWP mode codes map to families by their code prefix** (so `V.1 Context/memory loss` → **verification**, not coordination). The type labels being scored come from Who&When Pro, so WWP's own grouping wins; the table in `04 §5` was a mapping of **MAST's** modes, not of WWP's | Scoring a WWP label against a non-WWP grouping would measure our re-grouping, not the model | Moving V.1 to coordination to match 04 §5 | WWP publishes a family grouping that contradicts its own prefixes |
| DEC-057 | **The 11 borderline GAIA-overlap pairs stay excluded** (cosine 0.9345 and 0.9456, the 0.90–0.95 review band of DEC-023). 11 of 6,257 runs, so excluding them costs almost nothing and removes any leakage doubt. `reports/overlap_review.csv` is kept as the evidence trail. Closes the manual-review step of DEC-023 | The asymmetry is stark: keeping them risks contaminating the headline benchmark, dropping them costs 0.18% of the data | Reviewing each pair by hand and keeping the false positives | A future dataset version makes the review band large enough to matter |
| DEC-058 | **Gemini tier rule: try the key's free tier first.** If `gemini-4-hydrogen` is refused on the free tier — an error saying not available, a limit of 0, or billing required — **Claude Code stops and asks Rehman**, and must **not** switch to the `gemini-3.5-flash-lite` fallback on its own, because Rehman may link billing instead. Narrows DEC-012's and DEC-046's automatic fallback rule to a stop-and-ask | The two official Google pages disagree about whether Hydrogen has a free tier (see DEC-046 and `reports/cost_pilot.md` §3), and switching models silently would change the headline strong model without Rehman's decision | Switching to the fallback automatically on the first refusal | Rehman delegates the choice in writing |
| DEC-054 | ✅ **Approved by Rehman, 11 Dec 2026: the M1 task-8 A2 pilot batch may spend its projected $0.127.** docs/09 rule 5 requires asking before any batch projecting over $0.10 paid; the strong-arm pilot (`gemini-4-hydrogen`, 10 prompt-dev traces) projects **$0.1270**, so it was put to Rehman with three options and option (a), approve as projected, was chosen. The projection is deliberately pessimistic — it prices every call at the full 800-token output cap, where a valid Diagnosis JSON is about 150 tokens — so the real spend should be nearer $0.08. Pilot total then is ~$0.16 of the $0.50 M1 limit, and the full plan projects **$10.62 paid of the $20 cap**, so nothing else is at risk. The alternative of cutting `max_output_tokens` to 400 was rejected for now because Gemini may count thinking tokens against the output budget, which with thinking `low` could truncate the answer entirely | Needed to unblock task 8; the cap-reduction option carries a truncation risk that would cost more time than the $0.03 saved | (b) cap A2 output at 400 tokens (~$0.097, truncation risk); (c) run 8 traces instead of 10 (~$0.102, still over the limit and a noisier token profile) | Actual pilot spend exceeds the $0.127 projection, or M1 total passes $0.50 |
| DEC-053 | **Who&When Pro addresses the failing step in six framework-specific ways, not one integer index** (changes the implicit assumption in `03 §3.7`). `ground_truth.step` is an int for smolagents/alfagent, the string `"round.position"` for magentic-one, and absent for debate, dylan, macnet, mathchat and metagpt, which address the step through `round`/`position`, `stage`, or an `is_injected` marker; nested values are serialised as strings (`'True'`, `'0'`), so comparisons are done as text. `resolve_label_step` tries the routes in a fixed order and accepts only a **unique** match, resolving **6253/6257 = 99.94%**. Handling of the rest: a run whose step label does not resolve is kept in the database with `label_step_valid = 0`, and is **excluded from scorer training and from Test B sampling**; the counts are reported. The same flag covers the **3 Who&When Hand-Crafted rows** whose `mistake_step` points past the end of their own history (out of range under *both* conventions) — those runs stay in Test A, because Who&When must not be filtered (DEC-002/005), and count as wrong for step accuracy for every system, with the count stated next to every result. Note `debate` and `dylan` labels are **round-level**, so their resolved step is a whole round entry, which is a coarser unit than a step. Those two frameworks also carry `ground_truth.agents` (a *list*) instead of `ground_truth.agent`; the parser **does not** use it as the agent label, because DEC-021 and `03 §2` both define M and agent-level accuracy by `agent` being non-null — falling back to the list would have reported M = 2464 instead of 2073. The list is kept available as `WwpRow.responsible_agents`. DB columns added for all of this: `labels.step_valid`, `labels.raw_step`, `labels.reason`, `runs.label_route` | Dropping 7 traces silently would hide a data-quality fact; clamping a test label would invent ground truth | Dropping the unresolved traces; clamping out-of-range labels; one parser per framework | Unresolved share exceeds 1% on any future dataset version |
