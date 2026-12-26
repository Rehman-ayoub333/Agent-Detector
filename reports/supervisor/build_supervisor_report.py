"""Builds the AgentDoctor supervisor progress report (PDF).
Update the CONTENT section after each Claude Code session, then run:
    python build_supervisor_report.py <output.pdf>
"""
import sys
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, KeepTogether)

# ---------------------------------------------------------------- CONTENT
REPORT_NO = 14
REPORT_DATE = "24 December 2026"
TITLE = ("AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation "
         "for Failure Attribution in LLM Multi-Agent Systems")
AUTHOR = "Rehman Ayoub - BS Computer Science (Final Year), GCU Faisalabad"
REPO = "github.com/Rehman-ayoub333/Agent-Doctor   |   Supervisor: Sir Tahir Abdullah"

SUMMARY = (
    "When a team of LLM agents fails a task, AgentDoctor finds which agent and "
    "which step caused the failure. A small LightGBM step scorer first ranks "
    "the steps, a cheap LLM (Groq gpt-oss-20b) judges the shortlisted steps, "
    "and an escalation policy (a software decision rule) sends only uncertain cases to a strong LLM (Claude "
    "Sonnet 5.5). The main question is how much accuracy is lost or gained "
    "for each dollar saved. The whole study runs on a hard API budget of "
    "USD 20, on a laptop with 8 GB RAM and no GPU.")

RQS = [
    ("RQ1", "How well can a cheap learned scorer shortlist the failing step (recall@k)?"),
    ("RQ2 (main)", "What is the cost-accuracy trade-off of cheap-first routing with escalation?"),
    ("RQ3", "Does applying the diagnosed fix beat a plain re-run? (final June report)"),
]

PROGRESS = [  # milestone, weight, % done, note
    ("M1 Data, ledger, baselines", 10, 100, "Done 12 Dec (target 16 Dec)"),
    ("M2 Scorer + LLM arms", 15, 95, "Cheap arm: calibration 100/100, Test B 120/120, Test A 116/184"),
    ("M3 Escalation policy", 15, 85, "Escalation policy FROZEN 22 Dec: cascade, threshold 0.80"), ("M4 Final runs + results", 15, 5, "Analysis built; 4 of its 12 inputs ready, 4 missing"), ("M5 Paper draft", 15, 10, "Results section started; both deviations disclosed in full"),
    ("M6 RQ3 on ResearchDesk", 10, 0, "Moved forward to February 2027"), ("M7", 10, 0, ""), ("M8", 10, 0, ""),
]
OVERALL = "64.0%"
PAPER_TRACK = "91.4%"

DONE = [
    "Data pipeline, cost ledger and baselines built and tested (Milestone 1, four days early).",
    "LightGBM step scorer trained: passed its quality gate on the validation set.",
    "Both LLM arms reach 0% invalid answers (from 20% and 50%) after fixing output budgets, pacing and retries.",
    "Diagnosed provider limits exactly from error messages instead of guessing (Groq token limits, Gemini daily quota).",
    "Robustness checks on the scorer (length-only model, relative shortlist size, long-trace shift).",
    "Prompt frozen on 13 Dec 2026 (26 days before the deadline). Frozen files are hash-locked: any change stops the paid runs.",
    "Strong arm run on all calibration and test traces: 404 of 404 calls valid. Only predictions stored - no test scores computed yet, to avoid tuning on test data.",
    "Cheap arm moved to a free-tier daily runner: resume-safe, stops at the daily quota, schedulable with Windows Task Scheduler. Day 1: 40 calls, 0 errors; router-fit 89/100 done, 1.1% abstain (limit 5%).",
    "Cost ledger audited: USD 3.10 strong-arm spend matches tokens x batch price to the cent.",
    "All design specs synchronised with decisions DEC-064 to DEC-070.",
    "Escalation-policy module built to the frozen design, with a headroom analysis: ideal escalation reaches 91% at 34% of strong-model cost.",
    "Reviewer-proof baselines added for RQ1 (position, length, TF-IDF text probe, ablations).",
    "Paper draft started: 6 of 9 sections written; 28-reference bibliography.",
    "Leak audit completed: both test sets are clean; every affected metric now reported on all runs and leak-free runs.",
    "Step scorer frozen by file hash; scores rebuilt for all splits without retraining.",
    "Surface-cue analysis written: which words let a simple text model find injected faults.",
    "Team brief and error-analysis sheet prepared for Umair Saddiqui (34 traces to categorise).",
    "M4 statistics (non-inferiority test, bootstrap, cost-accuracy curves) implemented and tested on synthetic data.",
    "Terminology: the 'router' is now called the escalation policy (a software decision rule, not a network device).",
    "All 26 arXiv reference numbers verified to exist (reports/reference_check.md).",
    "GitHub repository upgraded to professional standard: automatic tests on Windows and Linux (CI passing), citation file, changelog, contribution and security guides.",
    "Strong model on the filtered view (A4) complete on the calibration set: 100/100, 1.0% abstentions, USD 0.57.",
    "Protocol deviations recorded openly in the decision log and disclosed in the paper draft (DEC-076).",
    "Cost ledger now records which experiment arm made every call, so costs can never be mixed up; daily runner protected against running twice.",
    "Run order changed so the escalation policy can be fitted around 21 December instead of mid-January (no change to the research).",
    "Freeze safeguards built: one command checks ten preconditions and refuses to freeze the escalation policy until all hold.",
    "A3 complete on the calibration set: 100/100, 1.0% abstentions.",
    "ESCALATION POLICY FROZEN (22 December, seven weeks before the deadline): the post-call (cascade) policy at threshold 0.80, written into the frozen config with a checksum of both calibration files and tagged in git, so the threshold cannot be changed quietly afterwards.",
    "Where two of the project's own frozen documents disagreed on how to choose that threshold, the conflict was settled in favour of the master specification BEFORE any test answer was looked at, nothing was refitted, and both rules are reported side by side in the paper.",
    "First real calibration of the escalation policy (calibration set only, no test labels): the post-call (cascade) policy reaches 87% accuracy, 5 points above always using the strong model (82%), at 43% of its cost.",
    "Calibration procedure for the escalation policy built exactly to the pre-registered specification (two policies, cross-fitting, random control); it correctly refuses to run until A3 is complete.",
    "927 automated tests pass; every paid call logged; code pushed to GitHub with daily commits.",
]

RESULT_TABLES = [
    ("Step scorer (validation set, in-domain)",
     ["Metric", "Value"],
     [["recall@1", "84.6%"], ["recall@3", "97.0%"], ["MRR", "0.909"],
      ["recall@k, relative k = max(2, 10% of steps)", "94.7% [93.2, 96.2]"],
      ["Length-only baseline", "62.8%"],
      ["TF-IDF text probe", "90.5% [88.5, 92.3]"],
      ["Step scorer, leak-free runs only", "86.4% [84.0, 88.7]"],
      ["TF-IDF text probe, leak-free runs only", "90.1% [88.1, 92.1]"]]),
    ("First escalation-policy calibration (100 calibration traces; not test results)",
     ["Strategy", "Step accuracy", "Strong-model use", "Cost vs always-strong"],
     [["Always cheap (A3)", "75.0% [66.0, 83.0]", "0%", "13%"],
      ["Always strong (A4)", "82.0% [74.0, 89.0]", "100%", "100%"],
      ["Cascade policy, threshold 0.80", "87.0%", "30%", "43%"],
      ["Oracle (ceiling)", "89.0% [83.0, 95.0]", "25%", "35%"],
      ["Random escalation (control)", "76.8% [69.3, 83.8]", "25%", "35%"]]),
    ("Escalation headroom (100 clean calibration traces)",
     ["Strategy", "Step accuracy", "Strong-model use", "Cost vs always-strong"],
     [["Always cheap", "76.0% [67.0, 84.0]", "0%", "12.7%"],
      ["Always strong", "85.0% [78.0, 92.0]", "100%", "100%"],
      ["Ideal (oracle) escalation", "91.0% [85.0, 96.0]", "24%", "33.7%"],
      ["Random escalation (control)", "78.0% [70.7, 85.1]", "24%", "33.7%"]]),
    ("LLM arms on prompt-development set (30 traces; not test results)",
     ["Arm", "Step exact", "Agent correct", "Invalid"],
     [["B0 baseline", "23.3%", "-", "-"],
      ["B1 baseline", "26.7%", "-", "-"],
      ["A1 cheap (gpt-oss-20b)", "66.7% [50.0, 83.3]", "73.3% [56.7, 90.0]", "0%"],
      ["A2 strong (Sonnet 5.5)", "80.0% [63.3, 93.3]", "86.7% [73.3, 96.7]", "0%"]]),
]
RESULT_NOTE = (
    "Reading: both LLM arms are far above the baselines. The strong model looks "
    "better, but with 30 traces the intervals overlap, so this is a promising "
    "signal, not a finding. Real results come from the held-out test sets after "
    "the escalation policy is frozen.")

BUDGET = [["Spent so far", "USD 4.18 of 20.00"],
          ["Test arms", "USD 2.44 of 8.00 cap"],
          ["Calibration-set runs", "USD 0.67 of 3.00 cap"],
          ["Projected full plan", "about USD 6-12 (well inside the cap)"]]

PROBLEMS = [  # problem, solution, status
    ("Gemini free tier allowed only 20 requests/day; paid access needed a USD 30 prepayment (above budget).",
     "Switched the strong model to Claude Sonnet 5.5 on the Batch API (half price). Decision logged (DEC-064).", "Solved"),
    ("Groq free tier: 8,000 tokens per minute; 18% of long test prompts were refused.",
     "Prompt size capped at 7,500 tokens with a fair trimming rule applied identically to both arms; token-aware pacing.", "Solved"),
    ("Scorer may rely on step length (an artefact of how errors were injected).",
     "Length-only model added as a mandatory baseline; headline claim will come from the real Who&When test set.", "Managed"),
    ("A fixed shortlist of 2 steps was far too small for long real logs (median 32 steps).",
     "Shortlist now scales with log length: max(2, 10% of steps).", "Solved"),
    ("Trimming may hide evidence from the strong model on long traces.",
     "All metrics are reported separately for trimmed and untrimmed traces.", "Managed"),
    ("Strong model cannot be made deterministic (no temperature setting).",
     "Every answer is stored once in the ledger and never re-run; stated in the paper.", "Managed"),
    ("Groq free tier: 200,000 tokens/day. Cheap arm needs about 28 days for three seeds.",
     "Kept free: daily-quota runner finishes about 12 Jan (deadline 17 Jan). Checkpoint 1 Jan: if behind, upgrade (about USD 1).", "In progress"),
    ("Ground-truth marker 'is_injected: True' found inside step text of 8-10% of Who&When Pro train/val runs (a dataset leak).",
     "Every affected metric reported twice. Both test sets are clean; the scorer improves without the marked runs (84.6% to 86.4%).", "Solved"),
    ("A simple TF-IDF text model beats the step scorer on validation (90.1% vs 86.4%, leak-free).",
     "Reported as a benchmark finding: injected faults leave surface word cues. Headline RQ1 claim will come from Who&When (natural faults).", "Managed"),
    ("Anthropic credit (USD 0.14) is below the next strong-model run (about USD 1.46).",
     "One USD 5 top-up planned for mid-January, before Milestone 3 starts.", "Planned"),
    ("Scorer scores for earlier splits were being overwritten.",
     "Fixed with tests; scores to be regenerated at no cost.", "Solved"),
    ("Two pre-registered documents disagreed on how to pick the escalation threshold; one rule chose 'never escalate'.",
     "Resolved in favour of the master specification before any test label was seen; disclosed as a deviation in the paper.", "Solved"),
    ("A run ending mid-set discarded answers already paid for.",
     "Fixed: cached answers are always saved before the daily stop.", "Solved"),
    ("Hidden bugs: retries on dropped connections, tests writing fake rows into results.",
     "Found and fixed; regression tests added.", "Solved"),
]

NEXT = [
    "Finish the cheap arm (three seeds) on calibration and test sets - estimated 12 Jan 2027 (M2 deadline 17 Jan).",
    "Finish the remaining model runs on the test sets (cheap and strong), then open the test sets once and run the pre-registered analysis (target January 2027).",
    "Paper draft gate: 26 March 2027. Final FYP submission: June 2027.",
]

CHANGELOG = [
    ("13 Dec 2026", "Report 1 created: M1 done, M2 at 80%, prompt frozen, strong arm complete."),
    ("14 Dec 2026", "Report 2: free-tier daily runner for cheap arm, cost audit, specs synced, M2 85%."),
    ("15 Dec 2026", "Report 3: router headroom, RQ1 baselines, paper draft started, dataset leak found and handled."),
    ("16 Dec 2026", "Report 4: leak audit closed (tests clean), scorer frozen by hash, M2 95%."),
    ("16 Dec 2026", "Report 5: surface-cue analysis, team brief for Umair, paper results section started."),
    ("17 Dec 2026", "Report 6: M3/M4 preparation built, router renamed escalation policy, 812 tests."),
    ("17 Dec 2026", "Report 7: Test B complete, references verified, professional repo with CI, 828 tests."),
    ("18 Dec 2026", "Report 8: A4 calibration complete, Test A started, M3 30%."),
    ("18 Dec 2026", "Report 9: per-arm cost ledger, runner lock, faster run order; escalation-policy freeze moved earlier."),
    ("19 Dec 2026", "Report 10: freeze checks built, A3 46/100, daily scheduled run confirmed working."),
    ("20 Dec 2026", "Report 11: calibration procedure built, A3 92/100, M3 45%."),
    ("22 Dec 2026", "Report 13: supervisor and new repository name added; RQ3 moved to February; next step is the test-set runs."),
    ("22 Dec 2026", "Report 12: escalation policy FROZEN at threshold 0.80 (cascade, 87% at 43% of always-strong cost); selection-rule conflict resolved by the master specification before any test answer was seen; M3 85%."),
]
# ---- Report 14 updates (24 Dec 2026)
PROGRESS = [
    ("M1 Data, ledger, baselines", 10, 100, "Complete"),
    ("M2 Step scorer and LLM arms", 15, 100, "Complete"),
    ("M3 Escalation policy", 15, 100, "Frozen 22 December"),
    ("M4 Test evaluation", 15, 90, "Test sets opened 23 December; headline checked independently"),
    ("M5 Paper draft", 15, 70, "All sections drafted; now being corrected and shortened"),
    ("M6 Repair experiment (RQ3)", 10, 0, "Planned for February 2027"),
    ("M7 Dashboard", 10, 0, "Planned"),
    ("M8 Final report", 10, 0, "Planned"),
]
DONE = DONE[:-1] + [
    "All model runs finished. Test sets opened once on 23 December, after every model and threshold was frozen.",
    "Headline results recomputed by a separate script that shares no analysis code; they match.",
    "Exploratory diagnosis of the Test A failure, and an exploratory second scorer trained on natural errors.",
    "All nine sections of the paper drafted; 52 of 52 checked numbers trace to a source file.",
    "961 automated tests pass; every paid call logged.",
]
RESULT_TABLES = [
    ("Held-out test results (frozen policy; pre-registered)",
     ["Test set", "Policy", "Always strong", "Random", "Cost", "Target"],
     [["Test B, planted errors (120)", "90.0% [84.2, 95.0]", "79.2% [71.7, 85.8]", "76.7%", "38.1%", "Met"],
      ["Test A, natural errors (184)", "33.7% [27.2, 40.8]", "35.9% [28.8, 42.9]", "34.6%", "103.1%", "Missed"]]),
    ("Ranking the guilty step on natural errors (Test A)",
     ["Method", "First choice", "Top 3"],
     [["Frozen step scorer", "5.5%", "35.4%"], ["Random ranking", "9.5%", "28.6%"],
      ["Always the first step", "11.0%", "36.5%"], ["Length only (exploratory)", "20.8%", "48.8%"],
      ["Second scorer, natural errors (exploratory)", "30.7%", "63.8%"]]),
    ("Full log against shortened log, strong model (exploratory)",
     ["Test set", "Full log", "Shortened log", "Difference"],
     [["Test A", "38.0%", "35.9%", "-2.2 [-7.6, +3.3]"], ["Test B", "79.2%", "79.2%", "0.0 [-6.7, +6.7]"]]),
] + RESULT_TABLES[:2]
RESULT_NOTE = (
    "Reading: the method works on planted errors and fails on natural errors. The step scorer learned patterns of "
    "planted errors that do not carry over. The shortened log hides the guilty step in about 34% of Test A runs, "
    "but showing the full log changes accuracy by only about 2 points, so this is not the main cause. The second "
    "scorer was tested by cross-validation on data already opened, so it is a lead and not a result.")
BUDGET = [["Spent so far", "USD 7.82 of 20.00 (3,755 calls)"], ["Remaining", "USD 12.18"],
          ["Paid runs still needed for the paper", "None"]]
_drop = ("Groq free tier: 200,000", "Anthropic credit")
PROBLEMS = [p for p in PROBLEMS if not p[0].startswith(_drop)] + [
    ("The frozen policy fails on natural errors (Test A).",
     "Reported as the main limitation. Nothing was refitted. Causes studied in clearly labelled exploratory work.", "Open"),
    ("The planned fresh test set (TraceElephant) repeats Who&amp;When questions in 135 of 220 traces.",
     "Not used as independent evidence. Two other published datasets will be checked.", "Open"),
]
NEXT = [
    "Correct and shorten the paper, then move it to the TMLR template.",
    "Check whether another published dataset of natural failures can serve as a fresh test.",
    "Repeat the search for competing papers on 1 February 2027.",
    "Repair experiment (RQ3) in February. Paper draft gate: 26 March 2027. Final submission: June 2027.",
]
CHANGELOG = CHANGELOG + [("24 Dec 2026", "Report 14: test sets opened; planted errors met the target, natural errors missed it; paper drafted.")]
# ---- Report 15 updates (25 Dec 2026)
REPORT_NO = 15
REPORT_DATE = "25 December 2026"
OVERALL = "67.0%"
PROGRESS = [r for r in PROGRESS if not r[0].startswith("M6")]
PROGRESS.insert(5, ("M6 Repair experiment (RQ3)", 10, 30, "Test application built; second trial found that it often skips its search step"))
DONE = [d for d in DONE if "automated tests pass" not in d] + [
    "Second cheap model (gpt-oss-120b) tested: planted errors 90.0%, natural errors 34.2%. The policy still fails on natural errors.",
    "Closest related paper found (arXiv 2612.08485); novelty claims in the paper narrowed to match.",
    "Three exploratory studies at no cost: a simpler escalation rule, a scorer trained on an outside dataset, and a learning curve.",
    "ResearchDesk trial repeated after fixing empty replies and answer matching: 120 runs, no technical failures.",
    "1,092 automated tests pass; every paid call logged.",
]
RESULT_TABLES = RESULT_TABLES[:1] + [
    ("Simpler rule: escalate when the cheap model and the scorer disagree (exploratory)",
     ["Test set", "Rule", "Always strong", "Random", "Cost"],
     [["Test B, planted errors (120)", "88.3% [82.5, 94.2]", "79.2%", "77.3%", "39%"],
      ["Test A, natural errors (181)", "38.7% [31.5, 45.9]", "38.7%", "35.7%", "88%"]]),
    ("Finding the guilty step on natural errors (Test A, first choice)",
     ["Scorer", "Trained on", "Result"],
     [["Version 1 (frozen)", "Planted errors, another dataset", "5.5%"],
      ["Version 3 (exploratory)", "Natural and planted errors, another dataset", "9.9%"],
      ["Version 2 (exploratory)", "Natural errors, the same dataset (cross-validated)", "30.7%"],
      ["Random ranking", "-", "9.5%"]]),
] + RESULT_TABLES[2:]
RESULT_NOTE = (
    "Reading: the main result has not changed. The method works on planted errors and does not transfer to natural "
    "errors. In the simpler rule, the scorer was cross-validated inside each test set, so it used labels from that "
    "set; these figures are leads, not results. On natural errors the rule matched the strong model at 88% of its "
    "cost, but its advantage over random escalation is not established. Training on an outside dataset did not help.")
BUDGET = [["Spent so far", "USD 8.54 of 20.00"], ["Remaining", "USD 11.46"],
          ["Paid runs still needed for the main result", "None"]]
PROBLEMS = PROBLEMS + [
    ("ResearchDesk agents often answer without searching the documents (at least 68 of 120 runs).",
     "Search will be made compulsory and the trial repeated before any person labels a run.", "Open"),
]
NEXT = [
    "Make the search step compulsory in ResearchDesk and repeat the trial once.",
    "Correct two statements in the paper about the outside-dataset scorer, and shorten the main text.",
    "Move the paper to the TMLR template. Repeat the search for competing papers on 1 February 2027.",
    "Repair experiment (RQ3) in February. Paper draft gate: 26 March 2027. Final submission: June 2027.",
]
CHANGELOG = CHANGELOG + [("25 Dec 2026", "Report 15: second cheap model, three exploratory studies, ResearchDesk trial repeated.")]
# ---- Report 16 updates (25 Dec 2026, evening)
REPORT_NO = 16
PROGRESS = [r for r in PROGRESS if not r[0].startswith("M6")]
PROGRESS.insert(5, ("M6 Repair experiment (RQ3)", 10, 30, "Test application built and its search step fixed; paid runs start after 11 January 2027"))
DONE = [d for d in DONE if "automated tests pass" not in d and "ResearchDesk trial repeated" not in d] + [
    "Third dataset tested: TrajErrBench, 400 natural failures labelled by people (120 for calibration, 280 for testing). The plan was fixed in writing before any paid call.",
    "Two statements in the paper about the outside-dataset scorer corrected; the paper now includes the third dataset.",
    "ResearchDesk search step fixed: 174 of 178 usable runs now read a document before answering (before: 41 of 120 searched).",
    "Interactive front-end design and specification prepared.",
    "1,207 automated tests pass; every paid call logged.",
]
RESULT_TABLES = RESULT_TABLES[:1] + [
    ("Third dataset: 280 held-out natural failures (plan fixed before the runs)",
     ["Method", "Correct", "Gain over random, points", "Cost per run", "Verdict"],
     [["Frozen policy, unchanged", "33.9%", "+0.29 [-1.44, +2.06]", "USD 0.0067", "Does not transfer"],
      ["New rule: two cheap models disagree", "32.1%", "+2.81 [+0.01, +5.59]", "USD 0.0049", "Not established"],
      ["Always strong", "35.0%", "-", "USD 0.0073", "-"],
      ["Always cheap", "21.4%", "-", "USD 0.0009", "-"]]),
] + RESULT_TABLES[1:]
RESULT_NOTE = (
    "Reading: the method works on planted errors and has now failed on two separate sets of natural errors. "
    "The new rule looks better than random, but its gain is smaller than the 3.4 points this test could reliably "
    "detect, so it is not claimed. In 85 of 280 runs both models blamed the same wrong step, which no rule that "
    "compares two models can repair. As decided in advance, no further routers will be tried.")
BUDGET = [["Spent so far", "USD 11.81 of 20.00"], ["Remaining", "USD 8.19"],
          ["Paid runs still needed for the paper", "None"],
          ["Repair experiment (RQ3)", "USD 1.18 to 2.77 projected; starts after 11 January 2027"]]
PROBLEMS = [p for p in PROBLEMS if not p[0].startswith("ResearchDesk agents often")] + [
    ("ResearchDesk agents often answered without searching the documents.",
     "Fixed on 25 December. A planned comparison of planted and natural errors inside this application was dropped, "
     "because 14.5% of its trial runs failed for technical reasons (limit: 5%).", "Closed"),
    ("No funds for paid model calls until 11 January 2027.",
     "Work that needs no paid calls comes first: paper, TMLR format and dashboard.", "Managed"),
]
NEXT = [
    "Until 11 January: finish the paper text and build the dashboard. No paid calls.",
    "From 11 January: repair experiment (RQ3).",
    "Repeat the search for competing papers on 1 February 2027.",
    "Paper draft gate: 26 March 2027. Final submission: June 2027.",
]
CHANGELOG = CHANGELOG + [("25 Dec 2026", "Report 16: third dataset tested; the frozen policy does not transfer; paid work paused until 11 January.")]
# ---------------------------------------------------------------- LAYOUT
NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#EEF2F7")


def build(path):
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=15, leading=19,
                        textColor=NAVY, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=NAVY,
                        spaceBefore=10, spaceAfter=4)
    sub = ParagraphStyle("sub", parent=body, alignment=1, textColor=colors.grey)

    def table(rows, widths, header=True):
        data = [[Paragraph(str(c), small) for c in r] for r in rows]
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        st = [("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
              ("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), NAVY),
                   ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(st))
        return t

    for_hdr = lambda r: [f"<font color='white'><b>{c}</b></font>" for c in r]
    W = A4[0] - 4 * cm
    s = [Paragraph(TITLE, h1),
         Paragraph(f"Supervisor Progress Report No. {REPORT_NO} - {REPORT_DATE}", sub),
         Paragraph(AUTHOR, sub), Paragraph(REPO, sub), Spacer(1, 8),
         Paragraph("1. Project in brief", h2), Paragraph(SUMMARY, body), Spacer(1, 4),
         table([for_hdr(["", "Research question"])] + [list(r) for r in RQS], [2.5 * cm, W - 2.5 * cm]),
         Paragraph("2. Progress at a glance", h2),
         Paragraph(f"<b>Overall: {OVERALL}</b> &nbsp;&nbsp; <b>Paper track (M1-M5): {PAPER_TRACK}</b>", body),
         Spacer(1, 4),
         table([for_hdr(["Milestone", "Weight", "Done", "Note"])] +
               [[m, w, f"{d}%", n] for m, w, d, n in PROGRESS],
               [5 * cm, 1.8 * cm, 1.6 * cm, W - 8.4 * cm]),
         Paragraph("3. Work completed", h2)]
    s += [Paragraph(f"- {d}", body) for d in DONE]
    s.append(Paragraph("4. Results so far", h2))
    for cap, hdr, rows in RESULT_TABLES:
        n = len(hdr)
        s.append(KeepTogether([Paragraph(f"<b>{cap}</b>", body), Spacer(1, 2),
                               table([for_hdr(hdr)] + rows, [W / n] * n), Spacer(1, 6)]))
    s.append(Paragraph(RESULT_NOTE, body))
    s += [Paragraph("5. Budget (hard cap USD 20, enforced in code)", h2),
          table(BUDGET, [6 * cm, W - 6 * cm], header=False),
          Paragraph("6. Problems faced and solutions", h2),
          table([for_hdr(["Problem", "Solution", "Status"])] + [list(p) for p in PROBLEMS],
                [6.5 * cm, W - 8.5 * cm, 2 * cm]),
          Paragraph("7. Next steps", h2)]
    s += [Paragraph(f"- {n}", body) for n in NEXT]
    s += [Paragraph("8. Report history", h2),
          table([for_hdr(["Date", "Update"])] + [list(c) for c in CHANGELOG], [3 * cm, W - 3 * cm])]

    def footer(c, d):
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.grey)
        c.drawString(2 * cm, 1.2 * cm, f"AgentDoctor - Report {REPORT_NO} - {REPORT_DATE}")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")

    SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.8 * cm, bottomMargin=2 * cm,
                      title="AgentDoctor Supervisor Report", author="Rehman Ayoub"
                      ).build(s, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "AgentDoctor_Supervisor_Report.pdf")
