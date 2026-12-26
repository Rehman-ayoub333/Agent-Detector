# 05b: Front-end specification

**Date:** 25 December 2026, evening (fourth version). **Status:** proposed by the advisor; needs a DEC when the build starts.
**Replaces:** the look and wireframes in `05_dashboard_design.md`. **Keeps:** its six pages, user flows and safety rules (DEC-016, DEC-035).
**Visual reference:** the working prototype in `data/exports/frontend_prototype/` (`index.html`, `runs.json`, `desk.json`, `hanken.woff2`, git-ignored). When this text and the prototype differ on looks, follow the prototype. When they differ on data or safety, follow this text.

## 1. What it must do

A person who has never seen the project should understand one failed run in ten seconds: which step broke it, why, and what the diagnosis cost. An examiner should also see, without asking, that the router works on planted errors and fails on real ones.

## 2. The idea behind the look

A living system, not a picture of one. Everything on screen can be touched: agents can be dragged, runs can be pushed, the time line can be pulled. Soft light, thin warm type, round shapes. No tick marks, no monospace, no square frames: Rehman found those robotic. **Rose means the blamed step or a wrong result, and nothing else.**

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
| bg | `#100B0E` with two very soft glows | page |
| stage | `#181115`, 26px corners | the live area of each page |
| ink | `#F7EEE9` | text, selected button, first agent |
| soft | `#B0A2A8` | secondary text |
| rose | `#FF5C85` | blamed step, wrong results |
| sage | `#A9CFA4` | cheap model, found, third agent |
| sand | `#EBC894` | strong model, second agent, played part of the time line |
| mauve | `#C8A4C4` | fourth agent |

- **Type:** Hanken Grotesk (variable, bundled with its licence), weights 250 to 450. Page title 29 to 46px, text 16px, the agent's words 19px.
- **Buttons:** pills at least 44px high; the selected one is filled ivory.
- **Motion:** on by default, one clock for all of it, only the visible drawing is updated. A "Pause motion" button is always in the header. In the final app, start paused when the system asks for reduced motion, but show a clear "Turn motion on" button. (The third version switched all motion off in that case without saying so, and the page looked like a picture.)

**Never use:** blue, cyan, purple gradients, rose for navigation, bold headings, giant text, large empty areas, tick marks or barcode-like bars, monospace numbers, 3D images, robots, brains, emoji, "Welcome back", "System online", made-up trends, or a chart that shows no real data.

## 5. Pages

Menu order: Overview, Runs, Diagnosis, ResearchDesk, Upload, Repair, Results.

### 5.1 Diagnosis (built first)
1. The task as the title, with previous and next run.
2. **Stage** (6.1): the agents at work, the words of the current step, and the time line. It starts to play when the page opens and returns to the blamed step at the end.
3. **Verdict:** "It broke at step 13", the reason, what people marked, how sure the model was, the prices. Beside it the live thread drawing (6.2).
4. **Every step** as a list that follows the time line. A click moves the stage.

The final page adds the router value ("0.62 is below 0.80, so this run went to the strong model") and a switch between "Full log" and "What the model saw".
Unopened data never shows a true label; the mark then reads "Blamed", not "Blamed, correctly".

### 5.2 Overview
- The finding is the title. Two choices: kind of errors (planted, real, new real) and who gives the answer (router, always cheap, always strong).
- Every run is a dot that travels through the router and settles under right or wrong. Counts rise as dots arrive. The pointer pushes dots; "Run again" replays.
- Counts come from the database. The prototype knows the totals, not which single run went where, so its dots are not named runs. The real page must use the real per-run results, and then each dot shows its run on hover.
- Beside it: four smooth bars (router, strong, cheap, random), one plain sentence for the chosen case, and the average list price.

### 5.3 Runs
- All runs as dots. Size = number of steps, sage = found, rose = missed. Buttons regroup them by result, length or blamed agent.
- Hover shows the task; a click opens Diagnosis. Search dims what does not match. The same runs are listed below for keyboard users.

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
- Our own three-agent app. Ten questions as round buttons; the same stage as Diagnosis, in a row.
- The ten paragraphs are cards. A card lifts and turns green when the app opens it. At the end, unopened cards that contain the correct answer get an outline (a text match; say so in the help text). A click reads a card.
- Then the app's answer beside the correct one, with one plain sentence on what happened.
- "Before our fix" and "After our fix" show how often the app read a paragraph. Always state the run dates. The real page should also offer correct runs from 25 December.

## 6. Main components

### 6.1 Stage
- **Agents** are silk spheres. The one at work ripples, glows and shows a drawn sign for its action (search, open, write, code, plan). The others say "Waiting", "Listening" or "Finished".
- Drag an agent and it springs back. Click it and the run jumps to its next step.
- **Messages** fly between agents as a comet. The blamed step sends rose rings; agents that work after it pick up some rose.
- **Actions** come from fixed text rules on the step, never from a model.
- **Time line:** a smooth hill of the scorer's suspicion, agent colours below it, a handle to pull, marks for the blamed step and the real mistake. Arrow keys work. Long runs play faster.

### 6.2 Thread drawing
One group of threads per step, all joining at the blamed step, moving gently, with small lights travelling in. Hover names a step; a click goes to it. It is a drawing of the run, not measured attention.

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
- Text contrast at least 4.5:1. Nothing relies on colour alone. Every control works by keyboard with a visible focus ring. Every drawing has a text equivalent on the same page.
- 60 frames per second on an 8 GB laptop without a graphics card; if not, draw fewer threads.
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
