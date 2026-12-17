# Umair's tasks — AgentDoctor

**For:** Umair Saddiqui (research assistant)
**From:** Rehman Ayoub · written 16 December 2026
**You do not need to write any code for any of this.** You need to read carefully, organise, and
explain. One command is given below, and you only have to copy and paste it.

---

## 1. What AgentDoctor is, in plain words

Sometimes people give a hard job to a **team of AI agents** instead of one AI. One agent plans,
one searches the web, one writes code, one checks the answer. They talk to each other in turns.
Each turn is called a **step**. The whole conversation, from the first step to the last, is called
a **trace**.

Often the team **fails**. The final answer is wrong. Now somebody has to answer two questions:

1. **Which agent** made the mistake?
2. **Which step** was the mistake?

Doing this by hand is slow. Doing it with an expensive AI model costs more than the job itself.
**AgentDoctor does it automatically, and it tries to do it cheaply.**

### The potato example (use this one when you explain the project to anybody)

A real trace from our data, `gaia_magentic-one_0257`:

- A user asks a team of agents: *"My family reunion is this week and I was assigned the mashed
  potatoes — how much do I need?"*
- At **step 2**, the **orchestrator** agent tells the coder: *count the adults attending, and
  include the grandpa and the grandma's sister-in-law.*
- But the task text says those two people **passed away**. They are not coming.
- At step 5 the coder writes `num_adults = 13`. That number is wrong, because step 2 was wrong.
- At step 7 the team gives a final answer. It is wrong.

So the guilty agent is the **orchestrator** and the guilty step is **step 2**. Everything after
step 2 is just the mistake being carried forward. **The job of AgentDoctor is to point at step 2.**

### The research question

We ask the same question to two AI models:

| name we use | which model | price for this trace |
|---|---|---|
| **cheap arm** | Groq `openai/gpt-oss-20b` (free tier) | $0.0007 |
| **strong arm** | Claude Sonnet (Batch API) | $0.0055 |

The strong one costs about **8 times more**. On the potato trace **both of them are correct**, so
paying 8× bought nothing. On other traces only the strong one is correct.

> **The whole project is one question: when is the cheap model enough?**
> If we can tell in advance which traces are easy, we send those to the cheap model and only pay
> for the strong model on the hard ones. That decision-maker is called the
> **escalation policy**. (ML papers call this a *router* [RouteLLM]; it is a software decision
> rule, not a network device. Our code and commands still use the short name `router`.)

Two more words you will see:

- **Step scorer** — a small, free program (no AI call) that guesses which steps are worth looking
  at, so the AI only reads a few steps instead of all of them.
- **Who&When / Who&When Pro** — the two public datasets of failed traces we use. Who&When Pro's
  failures were made on purpose by breaking a working run; Who&When's failures are natural.

---

## 2. Your six tasks (from the proposal, §10)

These are exactly the six deliverables written in `reports/proposal/AgentDoctor_Proposal.pdf`
§10 *Team and division of work*. Each one produces a **document you can present and explain in the
defence** — that is the point of them.

| # | Task | What you hand in |
|---|---|---|
| **1** | **Literature map** | One-page summary of **8 key papers**, plus one comparison table: what each method does, its accuracy, and its cost. |
| **2** | **Dataset guide** | An explanation of **what a multi-agent trace is**, using real examples (the potato trace is the best one), plus the **dataset counts** (how many runs, which frameworks, which benchmarks). |
| **3** | **Manual error analysis** | Read about **40 traces where the cheap model failed**, and sort the **reasons** into categories in a spreadsheet. This goes into the discussion section of the paper. **Start here — the spreadsheet is ready for you (§3).** |
| **4** | **Cost report** | A monthly summary of spending per method, taken from the project's budget tool. Rehman gives you the numbers; you write the summary. |
| **5** | **Dashboard user testing + user guide** | Test the Streamlit dashboard when it exists, and write a short user guide. **Not yet — the dashboard is not built.** |
| **6** | **Slides, poster and demo-video script** | Present the problem, the motivation and the live demo in the defence. |

**Order I suggest:** task 3 first (the data is ready today), then task 2 (you will understand
traces properly after task 3), then task 1. Tasks 4, 5 and 6 come later in the year.

---

## 3. Task 3 in detail — the error-analysis spreadsheet

Rehman will send you one file: **`umair_error_analysis.csv`**. Open it in Excel or Google Sheets.

> It is **not** in GitHub on purpose. It contains the raw text of the traces, which is big and
> messy, so it stays out of the repository. Ask Rehman for the latest copy.

### What is in it

**34 rows.** Each row is one trace where the **cheap model got the step wrong**. Of those 34:

- **22** — the **strong model got it right**. These are the most valuable rows: they show exactly
  what you have to pay extra for. (`strong_correct = yes`)
- **12** — **both models were wrong**. Still useful: these may be traces where even the dataset's
  own answer is arguable. (`strong_correct = no`)

They come from two small sets: the **calibration set (router-fit)** (100 traces) and **prompt-dev**
(30 traces).
**No trace from the test sets is in the file**, and the program that writes it refuses to run if
one ever gets in. That is a rule of the project: nobody, including us, looks at test answers
before the final evaluation.

### The columns

| column | what it means |
|---|---|
| `run_id` | the trace's name — paste this into the command in §4 |
| `set` | `routerfit` or `promptdev` |
| `framework`, `benchmark` | which agent system and which task collection it came from |
| `n_steps` | how many steps the trace has |
| `task` | what the user originally asked (first 300 characters) |
| `true_agent`, `true_step` | **the right answer**, from the dataset |
| `true_failure_type` | the kind of mistake, per the dataset |
| `guilty_step_text` | the text of the step that was really the mistake (first 400 characters) |
| `cheap_agent`, `cheap_step` | what the **cheap** model answered |
| `cheap_confidence` | how sure the cheap model said it was, 0 to 1 |
| `cheap_abstained` | `yes` if the cheap model refused to answer |
| `cheap_explanation` | the cheap model's own reason, in its own words |
| `strong_agent`, `strong_step`, `strong_confidence`, `strong_explanation` | the same four things for the **strong** model |
| `strong_correct` | `yes` or `no` — did the strong model get the step right |
| **`reason_category`** | **empty. This is your column. You fill it in.** |

### What to do, row by row

1. Read `task` — what was the user asking for?
2. Read `guilty_step_text` — what actually went wrong, according to the dataset.
3. Read `cheap_explanation` — what the cheap model thought went wrong.
4. Ask yourself: **why did the cheap model miss it?**
5. Write one category into `reason_category`.
6. If you are unsure, open the full trace with the command in §4 and read all the steps.

### Suggested categories for `reason_category`

Use these five. If a row does not fit any of them, write `other` **and add a short note in a new
column next to it** saying why — a new category that appears five or six times is a real finding
and we will add it.

| category | use it when |
|---|---|
| `misread task` | The cheap model did not understand what the user actually asked, so it blamed a step that was fine. |
| `wrong agent blamed` | It found roughly the right moment, but named the wrong agent — e.g. it blamed the coder when the orchestrator gave the bad instruction. |
| `off-by-one step` | It picked a step right next to the correct one (one before or one after) — usually it blamed the step that *shows* the error instead of the step that *caused* it. This is the potato case: blaming step 5 (`num_adults = 13`) instead of step 2. |
| `truncated log` | The trace was too long for the cheap model, so part of it was cut before the model saw it, and the guilty step may not even have been shown. |
| `other` | Anything else. Add your note. |

**Two things that help the paper a lot**, if you have time:

- Mark rows where the **cheap model was confident and wrong** (`cheap_confidence` of 0.8 or more
  and the answer is wrong). The escalation policy has to catch exactly these, and they are the
  hardest.
- Mark rows where you think **the dataset's own answer is questionable**. Say so plainly. An
  honest "I think the label is wrong here" is worth more than a forced category.

---

## 4. How to look at one full trace

Ask Rehman to set the project up on your machine once. After that, open **PowerShell**, go to the
project folder, and run this, replacing `<run_id>` with the `run_id` from the spreadsheet:

```powershell
uv run python scripts/callforge_show_diagnosis.py <run_id>
```

For example:

```powershell
uv run python scripts/callforge_show_diagnosis.py gaia_magentic-one_0257
```

It prints: the task, every step in short, **the true answer**, and then what each model answered
with its reason and its price.

**This command is safe.** It only reads the local database. It makes **no internet call**, it costs
**$0**, and it changes **nothing**. You can run it as many times as you like.

If it says `no stored prediction for this arm`, that trace has not been answered by that model
yet — skip it and tell Rehman.

---

## 5. Rules that apply to all your tasks

1. **Never guess a number.** If you need a count, a price or an accuracy, ask Rehman for the file
   it comes from, and write down which file you took it from. Every number in this project can be
   traced back to a source, and yours must be too.
2. **Never open or share the test-set answers.** If a file or a trace looks like it is from
   `testA` or `testB`, stop and ask. This is the most important rule in the project.
3. **Do not change the spreadsheet's other columns** — only `reason_category` and any note column
   you add. If a value in another column looks wrong, tell Rehman instead of correcting it.
4. **Say "I don't know".** If a trace confuses you, say so and move on. Guessed categories are
   worse than blank ones, because the paper will quote your counts.
5. **Keep a short log.** One line per working session: the date, what you did, how many rows you
   finished. You will need it for the defence.

---

## 6. Who to ask

Rehman Ayoub — ranarehman333x@gmail.com. Ask early; a question costs nothing and a wrong
assumption costs a week.
