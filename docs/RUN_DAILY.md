# Running the cheap arm one day at a time (DEC-070)

**For Rehman.** This is the whole of the cheap arm's remaining work. It costs nothing — it stays
on the Groq **free tier** — and it needs about two minutes of your attention a day, or none at all
if you let Task Scheduler do it.

---

## 1. The command

```powershell
uv run python -m agentdoctor.run_a1_daily
```

Run it from the repository root (`F:\PIAIC_6_PROJECTS\Agent_Detector`). It:

1. works through **seed 0 → seed 1 → seed 2** (DEC-033's three seeds), and inside each seed through
   **`routerfit` → `testB` → `testA`**;
2. **skips anything already done.** A call that was already answered is never sent again, and a set
   whose predictions are all stored for that seed is skipped outright;
3. **stops the moment the day's free quota will not cover the next call**, rather than running into
   a 429;
4. prints a table of done/remaining per seed and set, and the date it expects to finish.

Nothing else is needed. Run it again tomorrow and it picks up exactly where it stopped.

### Just looking

```powershell
uv run python -m agentdoctor.run_a1_daily --status
```

Prints the same table and finish date and **calls nothing**. Use this whenever you want to know
where the run has got to.

### What the output means

```
=== A1 daily run (DEC-070) — 2026-12-14 UTC ===
free-tier quota : 200,000 tokens/day (reserve 8,000, usable 192,000)
used today      : 191,402  ->  0 left
calls this run  : 42

| seed | set       | answered | stored | remaining | state |
|---|---|---:|---:|---:|---|
| 0 | routerfit | 100/100 | 100 | 0 | done |
| 0 | testB     |  15/120 |  15 | 105 | part |
...

stopped: today's quota covered 15 of seed 0 testB's 120 remaining calls (191,402 of 192,000 usable tokens spent)
remaining: 4,618,000 tokens = about 25 more day(s) at 192,000 usable tokens/day
estimated finish: 2027-01-08
```

* **answered** — calls that have a stored answer (so they will never be paid for again).
* **stored** — predictions written to the database for that seed.
* **done** needs both: every call answered *and* every prediction stored.
* **estimated finish** is arithmetic, not a promise: remaining tokens ÷ one day's usable quota.
  A day you forget to run pushes it back by a day.

---

## 2. Scheduling it once a day

`scripts\run_a1_daily.bat` is the thing to schedule. It changes into the repository, runs the
command, and appends everything to `logs\a1_daily.log` (git-ignored) so a failed night leaves
evidence.

### The quickest way (PowerShell, one command)

Open PowerShell **as Administrator**, in the repository, and run:

```powershell
schtasks /Create /TN "AgentDoctor A1 daily" /TR "F:\PIAIC_6_PROJECTS\Agent_Detector\scripts\run_a1_daily.bat" /SC DAILY /ST 09:00 /RL LIMITED /F
```

* `/ST 09:00` — the time of day. Pick one where the laptop is usually on.
* `/F` — replace the task if it already exists, so re-running this is safe.

Check it, run it once by hand, or remove it:

```powershell
schtasks /Query  /TN "AgentDoctor A1 daily"
schtasks /Run    /TN "AgentDoctor A1 daily"
schtasks /Delete /TN "AgentDoctor A1 daily" /F
```

### The clicking way (Task Scheduler window)

1. Press `Win+R`, type `taskschd.msc`, press Enter.
2. Right-hand panel → **Create Basic Task…**
3. **Name:** `AgentDoctor A1 daily` → Next.
4. **Trigger:** Daily → Next → pick a start time → **Recur every 1 days** → Next.
5. **Action:** Start a program → Next.
6. **Program/script:** browse to
   `F:\PIAIC_6_PROJECTS\Agent_Detector\scripts\run_a1_daily.bat`
   **Start in (optional):** `F:\PIAIC_6_PROJECTS\Agent_Detector` → Next → Finish.
7. Open the task's **Properties** and tick:
   * **Run whether user is logged on or not** — only if you want it to run on the lock screen.
   * **Conditions → Start the task only if the computer is on AC power** — untick it if the laptop
     usually runs on battery, or the task will be skipped.
   * **Settings → Run task as soon as possible after a scheduled start is missed** — tick it, so a
     day the machine was off is caught up rather than lost.

### If a run does nothing

* `logs\a1_daily.log` is the first place to look.
* `uv` has to be on the `PATH` of the account the task runs as. If the log says `'uv' is not
  recognized`, put the full path to `uv.exe` in the `.bat` instead of `uv`.
* `.env` must be present in the repository root. The runner loads it itself; neither the script nor
  the log ever prints a key (DEC-059).

---

## 3. What to watch for

**🔒 The checkpoint (DEC-070).** If the **second** seed — seed value `1` — is not complete by
**1 Jan 2027**, stop and ask the advisor about Groq's Developer tier. One seed is ~9.5 days and
three are ~28, so by 1 Jan the second seed should be finished or close to it. The `--status` output
tells you this at a glance.

**The quota numbers it runs inside** are in `configs/models.yaml` under `daily_limits`:
200,000 tokens/day, 1,000 requests/day, 8,000 tokens/minute. The requests and minute figures come
from Groq's own `x-ratelimit-*` response headers. The **tokens-per-day** figure does not — Groq
does not put it in a header, only in the body of the 429 it sends when you hit it — so it is the
one number that would have to be re-measured the hard way if Groq ever changed it.

**It assumes the day resets at UTC midnight**, because nothing Groq returns says otherwise. If the
real reset is later, the first calls of the new day get a 429 and the runner stops on it cleanly,
which costs a day's slice at worst.

**It is safe to run twice.** The second run finds the quota spent and stops without calling.

**It never computes an accuracy number.** DEC-060 holds every test metric until after the router
freeze; this command stores predictions and nothing else.
