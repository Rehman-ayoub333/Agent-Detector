# CallForge Interview: AgentDoctor Demo Guide

*Written 15 Dec 2026 from the real code in this repo. Simple words, step by step.*

---

## 0. First, the honest truth (read this twice)

**What AgentDoctor does:** a team of AI agents tried a task and failed. AgentDoctor reads the
log and points at **which agent** made the mistake and **at which step**.

**What works today**
- Data loading, the step scorer, the baselines, the cost ledger.
- The **cheap model** (Groq `openai/gpt-oss-20b`) and the **strong model** (Claude Sonnet 5.5)
  both diagnose traces. Their answers are stored in `data/agentdoctor.db`.
- 669 automated tests (last full run, 14 Dec: 669 passed, 6 skipped).

**What does NOT exist yet (never claim it)**
- **The router does not exist yet.** The router will decide "is the cheap answer good enough,
  or do we pay for the strong model?" The folder `src/agentdoctor/router/` has only an empty
  `__init__.py`. `uv run agentdoctor router fit` prints *"not implemented yet"*. It's
  Milestone 3, planned for January 2027.
- There is **no "diagnose this one trace" command**. Arms run over whole sets.

**So in the interview say:** "Today the cheap and strong diagnosers work and are tested. The
router that chooses between them is my next milestone."

---

## 1. Before the interview (10 minutes)

1. Charge the laptop. Close other programs.
2. Open **PowerShell** (Start menu, type `PowerShell`, Enter).
3. Go to the project:
   ```powershell
   cd F:\PIAIC_6_PROJECTS\Agent_Detector
   ```
4. **No need to activate a virtual environment.** `uv run ...` uses the project's `.venv` by
   itself.
5. Make sure the packages are installed (safe to run any time):
   ```powershell
   uv sync
   ```
6. **Never open `.env` on screen.** It holds your API keys.
7. Do one full practice run of Section 2 now, so nothing surprises you later.

---

## 2. The live demo: commands in order

All commands below are **free**. None of them spends API money.

### Step 1: Show the tool exists
```powershell
uv run agentdoctor --help
```
**You see:** a list of commands (`data`, `scorer`, `arms`, `strong`, `router`, `baselines`,
`keys`, `freeze`, `budget` ...).
**Say:** "This is my command-line tool. Each command is one part of the research pipeline."

### Step 2: Check the API keys safely
```powershell
uv run agentdoctor keys
```
**You see:** each key as set / missing, with only its first few characters and its length.
The full key is never printed.
**Normal:** `GEMINI_API_KEY` shows as missing, because Gemini was retired on purpose
(DEC-064). That's why this command may end with "not usable yet: GEMINI_API_KEY".
**Say:** "Keys live only in `.env`, which is never committed. This command checks them
without showing them."

### Step 3: Show the cost control
```powershell
uv run agentdoctor budget
```
**You see:** money spent so far, split by purpose and model.
**Say:** "Every API call is logged with its tokens and price. The whole project has a hard
$20 cap, enforced in code. I've spent about $3.32."

### Step 4: THE MAIN DEMO, one real diagnosis
```powershell
uv run python scripts/callforge_show_diagnosis.py
```
It shows the trace **gaia_magentic-one_0257** and what both models said about it. It only
reads the database: no API call, $0, nothing changed.

**What you will see (tested on a copy of your database):**
```
TRACE  gaia_magentic-one_0257   (8 steps, framework magentic-one, benchmark gaia)
TASK: My family reunion is this week, and I was assigned the mashed potatoes ...
  step  2  [orchestrator]  Please count the total number of adults attending, making sure
                           to include both the grandpa and the grandma's sister-in-law ...
  step  5  [coder]  num_adults = 13  # Including grandpa and grandma's sister-in-law ...
  step  7  [computerterminal]  FINAL ANSWER: 3
TRUE ANSWER (dataset label): agent = orchestrator, step = 2, type = reasoning

--- A1  cheap model: Groq openai/gpt-oss-20b
    diagnosis : agent = orchestrator, step = 2, confidence = 0.9
    result    : CORRECT step
    tokens    : 3144 in / 402 out, list price $0.0007
--- A2  strong model: Claude Sonnet 5.5 (Batch API)
    diagnosis : agent = orchestrator, step = 2, confidence = 0.85
    result    : CORRECT step
    tokens    : 4802 in / 137 out, list price $0.0055
Read-only: no API call was made, nothing was changed.
```

**How to explain it like a story:**
1. "A user asked a team of agents how many potatoes to bring to a family reunion."
2. "At **step 2** the orchestrator agent told the coder to count the grandpa and the
   sister-in-law, but the task says they **passed away**."
3. "Everything after that was built on a wrong number, so the final answer was wrong."
4. "Both my cheap model and my strong model found the guilty agent and the exact step."
5. "The cheap model cost about **8 times less** ($0.0007 against $0.0055). That's my
   research question: **when is the cheap model enough?**"

**Why this trace is a good demo:** only 8 short steps, a human story anyone understands,
GAIA is a famous benchmark, Magentic-One is a known Microsoft agent framework, both models
are correct, and the price difference is easy to see.

**Bonus (if they ask "when do you need the strong model?"):**
```powershell
uv run python scripts/callforge_show_diagnosis.py bigcodebench_macnet_0005
```
Here the **cheap model is wrong** (it says node_0, step 2), even with 0.9 confidence. The
**strong model is right** (node_1, step 3). Say: "This is exactly why I need a router. The
cheap model is sometimes confidently wrong."

### Step 5: Show a cost projection (calls nothing)
```powershell
uv run agentdoctor arms run --arm A1 --set promptdev --dry-run
```
**You see:** the model, number of runs, "calls to make" and "already cached", token sizes,
and the projected list and paid dollars.
**Say:** "Before any paid run, the tool must print a dry run. Anything over $0.10 stops
and asks me first. Answers are cached, so I never pay twice for the same call."

### Step 6: Run the tests for the diagnosis code
```powershell
uv run pytest tests/test_diagnose.py -q
```
**Success looks like:** a line of green dots and then `... passed in ...s`. No API key is
needed and it costs nothing.
Optional, the whole suite (takes longer):
```powershell
uv run pytest -q
```
Last known result (14 Dec): 669 passed, 6 skipped. **Say only the number you see today.**

### Step 7 (optional): Show the cheap model's daily job
```powershell
uv run python -m agentdoctor.run_a1_daily --status
```
**You see:** a done/remaining table per seed and set, plus an estimated finish date. Calls
nothing.

---

## 3. If something goes wrong

| Problem you see | What it means | Fix |
|---|---|---|
| `uv : The term 'uv' is not recognized` | uv isn't on PATH in this window | Close and reopen PowerShell. If that fails: `py -m uv sync` / `py -m uv run ...` |
| `ModuleNotFoundError` | Packages missing | `uv sync`, then try again |
| `database not found` | Wrong folder | `cd F:\PIAIC_6_PROJECTS\Agent_Detector` and try again |
| `no run called ...` | Typo in the trace name | Copy the name exactly: `gaia_magentic-one_0257` |
| `not implemented yet: router fit ...` | The router isn't built (Milestone 3) | Normal. Say so honestly |
| `keys` says GEMINI missing | Gemini retired (DEC-064) | Normal |
| A test fails | Something changed locally | Show the demo script instead; say "the last full run passed 669" |
| Screen freezes / slow | Low disk space or RAM | Close Chrome tabs. The demo script needs almost nothing |
| Any API error (401, 429, 413) | Only happens on paid/live runs | **Don't run live arms in the interview.** All demo commands above are offline |

**If the first try fails:** stay calm, say "let me rerun that", then:
`cd F:\PIAIC_6_PROJECTS\Agent_Detector` → `uv sync` → run the command again.
**Last-resort demo:** open the trace and both diagnoses in this guide (Section 2, Step 4)
and walk through them.

---

## 4. Code file 1: `src/agentdoctor/diagnose/diagnoser.py`

**Honest framing:** there's no router file yet, so this is the file that **produces the
diagnosis**. Which model is used comes from a small table in
`src/agentdoctor/diagnose/arms.py`:
```python
ARMS = {"A1": ("cheap", "full"), "A2": ("strong", "full"),
        "A3": ("cheap", "filtered"), "A4": ("strong", "filtered")}
```
A1 = cheap model, A2 = strong model. A3/A4 use a filtered view and are Milestone 3 work.

### What it does, like telling a child
"I give the doctor (an AI model) the story of what the agents did. I ask it: who made the
first big mistake, and at which step? It must answer in a fixed form. If the answer is
broken, or points at a step that doesn't exist, I treat it as 'I don't know'."

### The flow, step by step (function `diagnose_run`)
1. **Load the prompt** with `load_prompt()`. The prompt file `prompts/diagnoser_v0.md` is
   split into a SYSTEM part and a USER part and **hashed with SHA-256**, so every result can be
   traced to the exact prompt text.
2. **Build the messages** with `capped_messages(...)`. This fills in the task, the agents and the
   steps. If the prompt is too long (over the 7,500-token cap, DEC-065), it **trims** steps
   that are far from the most suspicious ones, which the step scorer picked. The **same**
   prompt goes to the cheap and strong model, so the comparison is fair.
3. **Call the model** with `client.complete(role=..., schema=DIAGNOSER_JSON_SCHEMA, ...)`.
   `role` is `"cheap"` or `"strong"`; the real model name comes from `configs/models.yaml`.
   The client first checks the **cache**: a repeated call costs $0.
4. **Check the answer.** It's validated with the Pydantic model `Diagnosis` (agent, step,
   failure_type, confidence 0–1, evidence_steps, explanation, abstain).
   - not valid JSON, or breaks the schema → **abstain**
   - step outside 1..n_steps → **abstain**, with a log warning
5. **Return** a `DiagnosisResult`: the diagnosis, the call record (tokens, price), and the
   prompt hash.

**Important rule in `load_fewshot`:** example answers may only come from the **train** split.
If any example comes from val or test, it raises an error. This prevents data leakage.

### How escalation will work (planned, not built)
The router (Milestone 3) will look at the cheap model's answer and the step scorer's
confidence. It decides: keep the cheap answer, or pay for the strong model. Today the
project only has both arms' answers stored, which is the data the router will learn from.

### 30–60 second answer
"This file is the diagnosis engine. It turns a failed multi-agent log into a prompt, sends it
to either the cheap or the strong model, and forces the answer into a strict JSON schema:
agent, step, failure type, confidence. Any bad answer, like broken JSON or a step that doesn't
exist, becomes an abstain, which counts as wrong. So the model can never cheat the metrics.
The prompt file is hashed, so every result is traceable, and long prompts are trimmed the same
way for both models, so the comparison is fair."

### Deeper technical version
"`diagnose_run` takes an `LlmClient`, a `Run` and a role. `capped_messages` builds the
messages and, over 7,500 estimated tokens, calls `plan_trim` to drop steps farthest from the
scorer's top-k. k is relative to trace length: max(2, ceil(0.10 × n)). `client.complete`
computes a cache key from the model, messages, schema, params and seed. It returns a cached
answer at $0, or makes the call through the budget guard and logs tokens and list price to
SQLite. The parsed JSON is validated with Pydantic `model_validate`, then `is_valid_for`
checks the step range."

### 5 likely questions
1. **Why force JSON?** So answers can be scored automatically. Free text can't be graded
   reliably.
2. **What happens if the model returns garbage?** It becomes an abstain, which is scored as
   wrong. The client also retries once with a repair (DEC-034).
3. **Why hash the prompt?** Reproducibility. If the prompt changes, the hash changes, and
   paid runs refuse to start on a changed prompt (prompt freeze, DEC-069).
4. **Why trim the prompt?** Groq's free tier allows 8,000 tokens per minute. Long logs went over
   that, so I cap at 7,500 and drop the least relevant steps, the same way for both models.
5. **How does caching save money?** The cache key is a hash of model + messages + schema +
   params + seed. The same request is answered from SQLite for $0.

### One decision you can defend
**"Same capped prompt for both models."** The cap was only needed for Groq. But if only the
cheap model got trimmed prompts, I'd be comparing prompts, not models, and my main research
question would be measuring the wrong thing.

---

## 5. Code file 2: `tests/test_diagnose.py`

### What it tests, like telling a child
"I built a **pretend AI** that gives whatever answer I tell it to. Then I check that my
diagnosis code reacts correctly to good answers, broken answers and silly answers, without
spending one cent."

### How pytest works here
- Every function named `test_...` is a test. `pytest` finds and runs them.
- `assert` checks a fact. If it's false, the test fails.
- `@pytest.fixture def conn(tmp_path)` creates a **fresh temporary SQLite database** for each
  test, so tests never touch the real `data/agentdoctor.db`.
- `monkeypatch` changes a value only during one test (for example `ASK_FIRST_USD = 0.0` to
  check that the approval stop works).

### How the LLM is mocked
```python
@dataclass
class FakeProvider:
    replies: list = ...
    def complete(self, **kwargs):
        self.calls.append(kwargs)      # remembers every call
        return self.replies.pop(0)     # gives back the answer we prepared
```
It's plugged in like this:
`LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)`.
So the real client code runs (cache, ledger, validation), but **no network call** happens, and
`sleep` does nothing, so retries don't wait.

### Important tests to point at
- `test_diagnose_run_parses_and_validates`: a good answer gives step 2, agent node_0.
- `test_diagnose_run_abstains_on_an_out_of_range_step`: step 99 on a 3-step run gives an abstain.
- `test_diagnose_run_abstains_on_unparseable_output`: `"not json"` gives an abstain, with status
  `invalid_json`.
- `test_diagnose_run_abstains_when_the_schema_is_violated`: confidence 5.0 gives an abstain.
- `test_arm_table_matches_the_spec`: A1 = cheap/full, A2 = strong/full.
- `test_run_arm_second_pass_is_served_from_the_cache`: running twice makes **no new calls** and
  costs $0 the second time.

### Why mocking matters
- **Free:** 669 tests with real APIs would cost money and use up the free quota.
- **Fast:** no network waits.
- **Repeatable:** a real model gives different answers each time; a fake gives the same answer.
- **Edge cases:** you can force broken JSON, which a real model rarely gives on demand.

### What passing tests prove, and what they don't
- **Prove:** the code handles good, broken and out-of-range answers correctly; caching and cost
  limits work; the arm table matches the spec.
- **Don't prove:** that the real models are accurate. Accuracy is measured separately, on real
  data (prompt-dev, and later the test sets). Live API tests exist (`tests/test_llm_live.py`)
  but are skipped by default.

### 30–60 second answer
"This test file checks the diagnosis code without calling any real AI. I replace the provider
with a fake class that returns prepared answers, and give each test a temporary database. Then
I check the edge cases: a good answer is accepted, a step number that doesn't exist becomes an
abstain, broken JSON becomes an abstain, and a second identical run is served from the cache
for free. So the tests are free, fast and repeatable."

### 5 likely questions
1. **What's a fixture?** A helper pytest runs before a test. Here it makes a temporary database.
2. **What's mocking?** Replacing a real dependency (the API) with a fake that you control.
3. **Why inject `sleep=lambda _s: None`?** So retry back-off doesn't really wait. Tests stay fast.
4. **Do tests prove the model is good?** No. They prove the code is correct. Accuracy is a
   separate experiment.
5. **How do you avoid writing test data into real files?** Everything goes to `tmp_path`. One
   test even comments "never the committed results/arm_runs.md". That was a real bug I found
   and fixed.

### One decision you can defend
**"Inject dependencies instead of patching globals."** `LlmClient` takes `providers`, `sleep`
and `clock` as arguments. That makes it easy to swap in fakes, and it's why 669 tests run
offline in seconds.

---

## 6. Numbers you can honestly say

| Say this | Label it as |
|---|---|
| **669 tests passing** | "last full run, 14 Dec." Run `uv run pytest -q` before the interview and say today's number |
| **$3.32 spent of a $20 cap** | Check with `uv run agentdoctor budget` |
| **Cheap model: 66.7% exact step** | "on **30 practice traces**, not final results" |
| **Strong model: 80.0% exact step** | "on the same **30 practice traces**" |
| **Simple baselines: 23–27%** | "same 30 practice traces" |
| Cheap call ≈ $0.0007 vs strong ≈ $0.0055 | "on the demo trace" |

**Never say:** "the router works", "final results", "published", or "state of the art".

---

## 7. Python backend questions they may ask

- **Project structure?** `src/agentdoctor/` package: `data/` (load + SQLite), `scorer/`
  (LightGBM step ranker), `diagnose/` (prompts + arms), `llm/` (client, cache, pricing,
  budget), `eval/` (metrics), `cli.py` (argparse commands).
- **Dependency management?** `uv` with pinned versions in `pyproject.toml` and `uv.lock`.
- **Database?** SQLite (`data/agentdoctor.db`): tables `runs`, `steps`, `labels`, `llm_calls`,
  `predictions`, `experiments`, `step_scores`.
- **Validation?** Pydantic models (`Diagnosis`, `Run`) plus a matching JSON schema.
- **Config?** YAML files in `configs/` (models, prices, frozen settings); secrets in `.env`
  loaded with python-dotenv.
- **Error handling?** Retries with back-off for 429/timeouts, one repair try for bad JSON, and
  any unusable answer becomes an abstain.
- **Linting?** `ruff`.

---

## 8. Files to open in VS Code

1. `src/agentdoctor/diagnose/diagnoser.py`: scroll to `def diagnose_run` (around line 278).
2. `tests/test_diagnose.py`: `class FakeProvider` (line 38) and the tests around lines 240–290.
3. (Backup) `src/agentdoctor/diagnose/arms.py`: the `ARMS` table (line 36).

`scripts/callforge_show_diagnosis.py` is a small read-only helper added for this interview.
It uses only the Python standard library, and you can delete it any time.

**Good luck. Speak slowly, be honest about what is planned, and show the potato story.**
