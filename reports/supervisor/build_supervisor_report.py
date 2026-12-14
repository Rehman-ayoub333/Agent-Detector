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
REPORT_NO = 1
REPORT_DATE = "13 December 2026"
TITLE = ("AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation "
         "for Failure Attribution in LLM Multi-Agent Systems")
AUTHOR = "Rehman Ayoub - BS Computer Science (Final Year), GCU Faisalabad"
REPO = "github.com/Rehman-ayoub333/Agent-Detector"

SUMMARY = (
    "When a team of LLM agents fails a task, AgentDoctor finds which agent and "
    "which step caused the failure. A small LightGBM step scorer first ranks "
    "the steps, a cheap LLM (Groq gpt-oss-20b) judges the shortlisted steps, "
    "and a router escalates only uncertain cases to a strong LLM (Claude "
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
    ("M2 Scorer + LLM arms", 15, 80, "Strong arm complete; cheap arm in progress"),
    ("M3", 15, 0, ""), ("M4", 15, 0, ""), ("M5", 15, 0, ""),
    ("M6", 10, 0, ""), ("M7", 10, 0, ""), ("M8", 10, 0, ""),
]
OVERALL = "22.0%"
PAPER_TRACK = "31.4%"

DONE = [
    "Data pipeline, cost ledger and baselines built and tested (Milestone 1, four days early).",
    "LightGBM step scorer trained: passed its quality gate on the validation set.",
    "Both LLM arms reach 0% invalid answers (from 20% and 50%) after fixing output budgets, pacing and retries.",
    "Diagnosed provider limits exactly from error messages instead of guessing (Groq token limits, Gemini daily quota).",
    "Robustness checks on the scorer (length-only model, relative shortlist size, long-trace shift).",
    "Prompt frozen on 13 Dec 2026 (26 days before the deadline). Frozen files are hash-locked: any change stops the paid runs.",
    "Strong arm run on all router-fit and test traces: 404 of 404 calls valid. Only predictions stored - no test scores computed yet, to avoid tuning on test data.",
    "644 automated tests pass; every paid call logged; code pushed to GitHub with daily commits.",
]

RESULT_TABLES = [
    ("Step scorer (validation set, in-domain)",
     ["Metric", "Value"],
     [["recall@1", "84.6%"], ["recall@3", "97.0%"], ["MRR", "0.909"],
      ["recall@k, relative k = max(2, 10% of steps)", "94.7% [93.2, 96.2]"],
      ["Length-only baseline gap", "13.0 points below full scorer"]]),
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
    "the router is frozen.")

BUDGET = [["Spent so far", "USD 3.28 of 20.00"],
          ["Test arms", "USD 2.24 of 8.00 cap"],
          ["Router-fit arms", "USD 0.67 of 3.00 cap"],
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
    ("Groq free tier: 200,000 tokens/day. Cheap arm would need about 28 days for three seeds.",
     "Upgrade to Groq's pay-as-you-go Developer tier (estimated about USD 1 for all three seeds).", "Open"),
    ("Hidden bugs: retries on dropped connections, tests writing fake rows into results.",
     "Found and fixed; regression tests added.", "Solved"),
]

NEXT = [
    "Finish the cheap arm (three seeds) on router-fit and test sets - target before 17 Jan 2027 (M2 deadline).",
    "Fit and freeze the router, then compute test results for the first time.",
    "Paper draft gate: 26 March 2027. Final FYP submission: June 2027.",
]

CHANGELOG = [
    ("13 Dec 2026", "Report 1 created: M1 done, M2 at 80%, prompt frozen, strong arm complete."),
]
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

    for_hdr = lambda r: [f"<b>{c}</b>" for c in r]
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
