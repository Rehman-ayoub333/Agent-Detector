# 05b: Front-end specification

**Date:** 25 December 2026. **Status:** proposed by the advisor; needs a DEC when the build starts.
**Replaces:** the look and wireframes in `05_dashboard_design.md`. **Keeps:** its six pages, user flows and safety rules (DEC-016, DEC-035).
**Visual reference:** the working prototype in `data/exports/frontend_prototype/` (`index.html`, `runs.json`, `desk.json`, git-ignored). When this text and the prototype differ on looks, follow the prototype. When they differ on data or safety, follow this text.

## 1. What it must do

A person who has never seen the project should understand one failed run in ten seconds: which step broke it, why, and what the diagnosis cost. An examiner should also see, without asking, that the router works on planted errors and fails on real ones.

## 2. The idea behind the look

A precise instrument, not a poster. Thin type, hairlines, small ticks, dense real data, and **one** striking object per page. On Diagnosis that object is the run drawn as a fibre orb: a ring of all steps, with every fibre running to the blamed one. **Rose means the blamed step or a wrong diagnosis, and nothing else.**

## 3. Technology

- Streamlit stays the host and Python stays the only server language (DEC-016). Python reads SQLite and passes JSON to the page.
- The visible pages are plain HTML, CSS and JavaScript files loaded as a Streamlit component. No React, no build step, no chart library for the main visuals: they are canvas, as in the prototype.
- Suggested layout: `src/agentdoctor/dashboard/app.py` (host), `data.py` (read-only queries), `web/index.html`, `web/app.css`, `web/map.js`, `web/flow.js`, `web/fonts/`.
- Remove Streamlit's menu, footer, padding and colours. The page must fill the window.
- Check the current Streamlit component API and pin the version in an optional `dashboard` dependency group.
- **If Streamlit cannot show the prototype at full window size without a visible frame or double scroll bars, stop and report it.** The fallback, which needs Rehman's OK, is a small Python web server using the same files.

## 4. Design tokens

| Token | Value | Use |
|---|---|---|
| bg | `#0F0B0D` | page |
| panel | `#1A1216` to `#130D10`; hero ends in `#26121A` | framed panels |
| line | `#F5E9E2` at 12% | all hairlines |
| ink | `#F5ECE7` | text, active tab, selected step, first agent |
| soft | `#A3969C` | secondary text, suspicion bars |
| rose | `#FF4F7B` | blamed step, wrong diagnoses |
| sage | `#A9CFA4` | cheap model, "Found", third agent |
| sand | `#E8C79A` | strong model, second agent |
| mauve | `#C4A0BE` | fourth agent |

- **Type:** Geist 200 to 400 for text, Geist Mono 400 for step numbers, prices and counts. Both are bundled with their licences.
- **Sizes:** page title 32px weight 300; section title 21px weight 300; main numbers 50px weight 200; text 15px weight 300; labels 13 to 14px. **Nothing bold. No text above 50px.**
- **Frame:** a 1px line with a 4px square at each corner, no rounded corners, no shadow. Use it for main panels only; other sections are split by hairlines.
- **Gauge:** a ring of fine ticks. The same gauge is used everywhere. **Bars** are rows of 1.5px ticks with the empty part still visible.
- **Motion:** motion always shows work being done. The orb grows once in 0.75 seconds; the replay lights the agent at work and sends a pulse at each hand-off; on Overview small lights travel along the threads. With `prefers-reduced-motion` nothing moves by itself and the replay goes one step per click.

**Never use:** blue, cyan, purple gradients, rose for navigation, bold headings, giant text, large empty areas, rounded cards, 3D images, robots, brains, emoji, "Welcome back", "System online", made-up trends, or a chart that shows no real data.

## 5. Pages

Menu order: Overview, Runs, Diagnosis, ResearchDesk, Upload, Repair, Results.

### 5.1 Diagnosis (built first)
Left column, with a 372px right column split off by a hairline.

| Area | Content | Rules |
|---|---|---|
| Watch the run | the agents as lit spheres, what each is doing, its words, play, step and speed | comes first; see 6.4 |
| What went wrong | fibre orb; task; reason; blamed step; router value | tag "Found" or "Missed" only when an opened true label exists, otherwise "Blamed" |
| Human label | true step and reason, with a dashed line | only for opened data |
| Hand-offs and suspicion | stepped line of the agent at work; suspicion bars below | one shared step scale |
| List-price cost | this diagnosis against the other model | say when routing cost more |
| Trace | every step in order, scrolls to the selected one | rose = blamed, dashed = true |
| Step reader | full text of the selected step | escaped text |
| View switch | "Full log" and "What the model saw" | hidden steps become hollow |

The prototype shows the strong model's own confidence, because its data copy has no cheap answers. The real page shows the router: "0.62 is below 0.80, so this run went to the strong model", with 0.80 marked.

### 5.2 Overview
- Finding as the title: "The same router wins on planted errors and fails on real ones".
- Two equal thread flows. Counts come from the database: planted 120 runs (90 kept, 30 sent, 108 right), real 184 runs (19 kept, 165 sent, 62 right).
- Under each: the accuracy gauge, then router, strong, random and cheap accuracy, the 95% range and the cost.
- Threads show counts. Never say that one thread is a named run.
- A third dataset gets a third equal flow after its test labels are opened.

### 5.3 Runs
- Title states the finding and updates with the filters.
- Each row: confidence gauge, task, step track, result, number of steps. Rose square = blamed step. Dashed square = true step.
- Filters: dataset, found or missed, kept or sent, agent. Search. 24 rows, then "Show more runs".

### 5.4 Upload
- Drop or choose a JSON file. Show the reading result before any cost: steps, agents, problems found.
- Show the estimated list price beside the button. Button text: "Diagnose with the cheap model".
- Live calls are off by default. Strong calls need `ALLOW_STRONG=1`.
- The result opens in the Diagnosis page. Uploaded text is always shown as text, never as HTML.

### 5.5 Repair (RQ3)
- Before results exist: "The repair test has not been run yet" and one line on what it will measure.
- Later: the fix on the left, then two rows of three runs, "With the fix" and "Plain re-run", and the verdict.

### 5.6 Results
- Cost and accuracy curve with a threshold slider, computed from stored answers.
- The frozen 0.80 is marked. Any other value shows "Exploratory: not the value we tested".
- Matched random line always visible. Tables with CSV download.

### 5.7 ResearchDesk
- Our own three-agent app: Planner, Researcher, Verifier-Writer. Pick a question and watch the three work.
- Below the agents: the ten paragraphs as a shelf. A paragraph rises in sage when the app opens it. At the end, unopened paragraphs that contain the correct answer get a dashed edge. This is a text match; label it as such in the help text.
- Then the app's answer beside the correct one, and one plain sentence on what happened, worked out from the stored steps.
- Always state the run date. The prototype's ten runs are all wrong answers from 24 December, before the search fix. The real page should also offer correct runs from the 25 December trial.
- Never present the trial's temperature 0.7 failure rate as the app's normal rate.

## 6. Main components

### 6.1 Fibre orb
- **Ring:** steps run clockwise in order, with a gap at the bottom. A step with more text gets a wider part of the ring and more fibres.
- **Fibres** join each step to the blamed step. They are a drawing of the run, not measured attention: say so in the help text.
- **Brightness** follows the scorer's suspicion within this run. Steps after the blamed one turn rose.
- **Outer scale:** thin arcs coloured by agent, fine ticks, step numbers. The blamed arc is thick and rose; the selected arc is thick and ivory; the true step has a dashed square.
- **Input:** click or tap a part of the ring; left and right arrows move. The choice links orb, timeline, trace and reader.
- **Size:** 5 to 130 steps; numbers thin out. The same run always gives the same drawing (seed from the run id).

### 6.2 Hand-off timeline
A stepped line shows which agent worked at each step. Suspicion bars sit below on the same scale. The blamed step has a rose column from its agent row down to the axis.

### 6.3 Thread flow
Runs enter left, pass the router, are kept or sent, and end right or wrong. Heights are proportional to counts. Wrong runs fray into rose dust.

### 6.4 Agent replay
- One dotted sphere per agent, in order of first appearance. The one at work is lit in its colour; the others say "Waiting", "Listening" or "Finished".
- Under each name, a short plain phrase for the action ("Searching the web", "Checking progress"). It comes from fixed text rules on the step, never from a model. If no rule fits: "Writing a message".
- A pulse travels along the line at each hand-off. The blamed step turns its agent rose; the message that leaves it is rose.
- Orb, trace, timeline and reader follow the replay. Clicking any of them moves the replay.
- Controls: play or pause, step back, step on, speed 1x, 2x, 4x. Runs over 24 steps play faster.

## 7. Data

Read-only connection to `data/agentdoctor.db`.

| Shown | Source |
|---|---|
| task, steps, agents | `runs`, `steps` |
| suspicion | `step_scores`, version v1 |
| true step, reason | `labels` |
| cheap and strong answers | `predictions`, A3 and A4 (frozen pipeline); A1 and A2 only when marked "full log" |
| reason text, tokens, price | `llm_calls` |
| router value | frozen signals and coefficients, via existing code in `router/`; never re-implemented in JavaScript |

- Send one run at a time. The run list carries only what the rows need.
- Headline numbers come from the same functions as `reports/m4_results.md`. A test fails if they differ.
- A dataset that is not opened never sends its labels to the browser, not even hidden.
- Missing data is named: "No cheap answer is stored for this run."

## 8. Words on screen

Plain words. "Real errors", not "natural faults". "Blamed step", not "predicted decisive step". "List-price cost" with the note "tokens times public price". Sentence case. A button says what it does. Never say the tool works on all failures.

## 9. Quality bar

- Works at 390, 768, 1080, 1440 and 1920px with no sideways scroll. The right column moves under the main one below 1160px.
- Text contrast at least 4.5:1. Nothing relies on colour alone. Every control works by keyboard with a visible focus ring. The orb has a text equivalent in the trace and the step reader.
- First view under 3 seconds and opening a run under 0.5 seconds on an 8 GB laptop.
- Tests: every page opens; headline numbers match the reports; HTML in an uploaded file does not run; the app cannot write to the database; unopened labels are never sent.
- Do not deploy publicly until each dataset's licence allows its text to be shown online.

## 10. Build order

1. Host, tokens, fonts and the Diagnosis page with real frozen-pipeline data. **Stop for Rehman's review.**
2. Overview and Runs.
3. Results.
4. Upload with mocked answers, then Repair.
5. Phone sizes, keyboard, tests and speed.

A page is done when its screenshots at 1440 and 390px have been compared with the prototype and the differences fixed or listed.
