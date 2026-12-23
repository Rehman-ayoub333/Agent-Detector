"""AgentDoctor research proposal (PDF). Run: python build_proposal.py out.pdf"""
import sys
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether, CondPageBreak)

NAVY = colors.HexColor("#1F3A5F")
TEAL = colors.HexColor("#2E7D7A")
LIGHT = colors.HexColor("#EEF2F7")
AMBER = colors.HexColor("#B7791F")
GREY = colors.HexColor("#5A6270")
W = A4[0] - 4.2 * cm

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=10.3,
                      leading=14.6, alignment=TA_JUSTIFY, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=8.8, leading=11.4, alignment=0, spaceAfter=0)
cap = ParagraphStyle("cap", parent=body, fontSize=8.6, leading=11, textColor=GREY, alignment=0)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=14.5,
                    textColor=NAVY, spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.3,
                    textColor=TEAL, spaceBefore=8, spaceAfter=4)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2)
callout = ParagraphStyle("callout", parent=body, fontSize=10, leading=14, backColor=LIGHT,
                         borderColor=TEAL, borderWidth=0.8, borderPadding=7, spaceBefore=6,
                         spaceAfter=10, alignment=0)


def P(t, s=body):
    if s is h1:
        return KeepTogether([CondPageBreak(4.5 * cm), Paragraph(t, s)])
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


def table(rows, widths, header=True, zebra=True, bold_rows=()):
    data = [[Paragraph(str(c), small) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D1DC")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        st.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]))
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#DCEFEA")))
    t.setStyle(TableStyle(st))
    return t


def H(r):
    return [f"<font color='white'><b>{c}</b></font>" for c in r]


# ------------------------------------------------------------------ pipeline figure
def pipeline():
    import math
    from reportlab.graphics.shapes import Circle
    INK = colors.HexColor("#22313F")
    PURPLE = colors.HexColor("#6B3FA0")
    d = Drawing(W, 250)

    def arrow(x1, y1, x2, y2, col=GREY):
        d.add(Line(x1, y1, x2, y2, strokeColor=col, strokeWidth=1.4))
        a = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2 - 7 * math.cos(a) + 3.6 * math.sin(a), y2 - 7 * math.sin(a) - 3.6 * math.cos(a))
        p2 = (x2 - 7 * math.cos(a) - 3.6 * math.sin(a), y2 - 7 * math.sin(a) + 3.6 * math.cos(a))
        d.add(Polygon([x2, y2, p1[0], p1[1], p2[0], p2[1]], fillColor=col, strokeColor=col))

    def badge(x, y, n):
        d.add(Circle(x, y, 7.5, fillColor=INK, strokeColor=colors.white, strokeWidth=1.2))
        d.add(String(x, y - 3, str(n), fontName="Helvetica-Bold", fontSize=7.5,
                     fillColor=colors.white, textAnchor="middle"))

    def box(x, y, w, h, title, sub, col, num):
        d.add(Rect(x + 2, y - 2, w, h, rx=7, ry=7, fillColor=colors.HexColor("#D5DBE3"),
                   strokeColor=None))
        d.add(Rect(x, y, w, h, rx=7, ry=7, fillColor=colors.white, strokeColor=col,
                   strokeWidth=1.6))
        d.add(Rect(x, y + h - 16, w, 16, rx=7, ry=7, fillColor=col, strokeColor=col))
        d.add(Rect(x, y + h - 16, w, 8, fillColor=col, strokeColor=col))
        d.add(String(x + w / 2, y + h - 12, title, fontName="Helvetica-Bold", fontSize=7.8,
                     fillColor=colors.white, textAnchor="middle"))
        for j, line in enumerate(sub):
            d.add(String(x + w / 2, y + h - 29 - j * 10, line, fontName="Helvetica",
                         fontSize=7, fillColor=INK, textAnchor="middle"))
        badge(x + 3, y + h, num)

    for x, w, lab, col in [(0, 258, "STAGE A  -  CHEAP SCREENING (every failed run)",
                            colors.HexColor("#EAF4F2")),
                           (264, W - 264, "STAGE B  -  STRONG MODEL ONLY WHEN NEEDED",
                            colors.HexColor("#F7EFE3"))]:
        d.add(Rect(x, 52, w, 190, rx=6, ry=6, fillColor=col, strokeColor=None))
        d.add(String(x + 8, 231, lab, fontName="Helvetica-Bold", fontSize=7,
                     fillColor=colors.HexColor("#4A5A6A")))

    bw, bh, y = 76, 64, 150
    box(6, y, bw, bh, "Failed run", ["multi-agent log:", "who did what,", "step by step"], NAVY, 1)
    box(92, y, bw, bh, "Step scorer", ["LightGBM ranker", "no LLM, ~USD 0", "shortlists steps"],
        TEAL, 2)
    box(178, y, bw, bh, "Cheap LLM", ["gpt-oss-20b (Groq)", "agent + step", "+ confidence"],
        TEAL, 3)
    arrow(6 + bw, y + bh / 2, 92, y + bh / 2)
    arrow(92 + bw, y + bh / 2, 178, y + bh / 2)

    cx, cy, r = 322, y + bh / 2, 40
    d.add(Polygon([cx, cy + r, cx + r * 1.3, cy, cx, cy - r, cx - r * 1.3, cy],
                  fillColor=colors.white, strokeColor=AMBER, strokeWidth=1.8))
    for j, (t, f, fs) in enumerate([("Escalation", "Helvetica-Bold", 7.8),
                                    ("policy", "Helvetica-Bold", 7.8),
                                    ("trust the cheap", "Helvetica", 6.8),
                                    ("answer?", "Helvetica", 6.8)]):
        d.add(String(cx, cy + 13 - j * 9, t, fontName=f, fontSize=fs, fillColor=INK,
                     textAnchor="middle"))
    badge(cx, cy + r + 2, 4)
    arrow(178 + bw, cy, cx - r * 1.3, cy)

    fx = W - bw - 6
    box(fx, y, bw, bh, "Diagnosis", ["guilty agent", "+ step + reason", "+ its cost"], NAVY, 6)
    arrow(cx + r * 1.3, cy, fx, cy, col=TEAL)
    d.add(String((cx + r * 1.3 + fx) / 2, cy + 5, "YES", fontName="Helvetica-Bold",
                 fontSize=7, fillColor=TEAL, textAnchor="middle"))

    sx, sy = cx - bw / 2, 64
    box(sx, sy, bw, 54, "Strong LLM", ["Claude Sonnet 5.5", "Batch API, ~8x cost"], PURPLE, 5)
    arrow(cx, cy - r, cx, sy + 54, col=AMBER)
    d.add(String(cx + 5, (cy - r + sy + 54) / 2 - 3, "NO", fontName="Helvetica-Bold",
                 fontSize=7, fillColor=AMBER))
    d.add(Line(sx + bw, sy + 27, fx + bw / 2, sy + 27, strokeColor=PURPLE, strokeWidth=1.4))
    arrow(fx + bw / 2, sy + 27, fx + bw / 2, y, col=PURPLE)

    d.add(Rect(0, 4, W, 34, rx=6, ry=6, fillColor=NAVY, strokeColor=None))
    d.add(String(W / 2, 24, "COST LEDGER: every model call is logged as tokens x official list price",
                 fontName="Helvetica-Bold", fontSize=7.8, fillColor=colors.white,
                 textAnchor="middle"))
    d.add(String(W / 2, 12, "hard USD 20 budget cap in code  |  answers cached, never paid twice  |  "
                 "every method placed on a cost-accuracy curve", fontName="Helvetica",
                 fontSize=7, fillColor=colors.HexColor("#CFE3F0"), textAnchor="middle"))
    for xx in (130, 216, sx + bw / 2):
        d.add(Line(xx, 52 if xx != sx + bw / 2 else sy, xx, 38,
                   strokeColor=colors.HexColor("#9AA8B8"), strokeWidth=0.8, strokeDashArray=[2, 2]))
    return d


# ------------------------------------------------------------------ timeline figure
def timeline():
    months = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    rows = [("M1 Data + first baseline", 1.35, 1.8, "done"),
            ("M2 Scorer + LLM arms", 1.4, 2.55, "now"),
            ("M3 Escalation policy (frozen 22 Dec)", 1.5, 1.75, "done"),
            ("M4 Final runs + results", 1.75, 2.9, "plan"),
            ("M5 Paper draft (26 Mar)", 4.0, 4.85, "plan"),
            ("M6 RQ3 on ResearchDesk", 3.1, 4.4, "plan"),
            ("M7 Dashboard + hardening", 6.1, 6.98, "plan"),
            ("M8 Final FYP submission", 7.0, 7.9, "plan")]
    lw, rh = 132, 15
    cw = (W - lw) / 8
    d = Drawing(W, 20 + rh * len(rows) + 8)
    top = 20 + rh * len(rows)
    for i, m in enumerate(months):
        d.add(String(lw + i * cw + cw / 2, top + 2, m, fontName="Helvetica-Bold", fontSize=7.5,
                     fillColor=NAVY, textAnchor="middle"))
        d.add(Line(lw + i * cw, 4, lw + i * cw, top, strokeColor=colors.HexColor("#DDE3EA"),
                   strokeWidth=0.5))
    col = {"done": TEAL, "now": AMBER, "plan": colors.HexColor("#8DA2BE")}
    for j, (name, a, b, s) in enumerate(rows):
        yy = top - (j + 1) * rh
        d.add(String(0, yy + 4, name, fontName="Helvetica", fontSize=7.6, fillColor=colors.black))
        d.add(Rect(lw + a * cw, yy + 2, (b - a) * cw, rh - 5, rx=2, ry=2, fillColor=col[s],
                   strokeColor=col[s]))
    return d


def build(path):
    s = []
    # ---------------- cover
    s += [Spacer(1, 2.2 * cm),
          P("<font color='#2E7D7A'><b>FINAL YEAR PROJECT &amp; RESEARCH PROPOSAL</b></font>",
            ParagraphStyle("k", parent=body, alignment=TA_CENTER, fontSize=10.5)),
          Spacer(1, 0.5 * cm),
          P("<b>AgentDoctor</b>", ParagraphStyle("t", parent=body, alignment=TA_CENTER,
                                                 fontSize=30, leading=36, textColor=NAVY)),
          Spacer(1, 0.25 * cm),
          P("When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution "
            "in LLM Multi-Agent Systems",
            ParagraphStyle("st", parent=body, alignment=TA_CENTER, fontSize=14.5, leading=19,
                           textColor=colors.HexColor("#2B3A4F"))),
          Spacer(1, 1.0 * cm),
          P("<i>Status report and proposal, with preliminary results — December 2026</i>",
            ParagraphStyle("d", parent=body, alignment=TA_CENTER, textColor=GREY)),
          Spacer(1, 1.6 * cm)]
    team = [H(["Role", "Name", "Roll No."]),
            ["Lead researcher &amp; engineer", "Muhammad Rehman Ayoub", "236132"],
            ["Research assistant (analysis, documentation, presentation)", "Umair Saddiqui",
             "236134"],
            ["Supervisor", "Sir Tahir Abdullah", ""]]
    s += [table(team, [7.6 * cm, 5.6 * cm, 3.4 * cm]), Spacer(1, 1.4 * cm),
          P("Department of Computer Science<br/>Government College University Faisalabad (GCUF), "
            "Pakistan", ParagraphStyle("u", parent=body, alignment=TA_CENTER)),
          Spacer(1, 0.9 * cm),
          P("Code: github.com/Rehman-ayoub333/Agent-Doctor &nbsp;&nbsp;|&nbsp;&nbsp; "
            "Target venue: Transactions on Machine Learning Research (TMLR)",
            ParagraphStyle("c", parent=cap, alignment=TA_CENTER)),
          PageBreak()]

    # ---------------- at a glance
    s += [P("Project at a glance", h1),
          P("<b>AgentDoctor</b> is a research system that finds <b>who</b> broke a failed "
            "multi-agent AI run and <b>when</b>, and asks a question nobody has answered for this "
            "task: <b>when is a cheap AI model good enough, and when is it worth paying for a "
            "strong one?</b>", callout)]
    glance = [["What is built", "A working research pipeline: data loader, a learned step scorer, "
               "a cheap and a strong LLM diagnoser, a cost ledger, and an escalation-policy module (in "
               "progress). 812 automated tests pass."],
              ["What is measured", "Accuracy <i>and</i> money for every diagnosis, from tokens "
               "x list price, so each method sits on a cost-accuracy curve."],
              ["Key result so far", "On 100 calibration traces (no test data used), our frozen "
               "escalation policy reached <b>87%</b> step accuracy, 5 points <b>above</b> always using "
               "the strong model (82%), at only <b>43%</b> of its cost. Final test results follow in "
               "January 2027."],
              ["Budget", "Hard cap of USD 20 for all API use, enforced in code. "
               "USD 3.43 spent so far."],
              ["Publication target", "A journal paper in <b>TMLR</b> (2027), with an arXiv "
               "preprint first; open code."]]
    t = table(glance, [3.6 * cm, W - 3.6 * cm], header=False)
    s += [t]

    # ---------------- 1 problem
    s += [P("1. Problem and motivation", h1),
          P("Modern AI products increasingly use <b>teams of AI agents</b>: one agent plans, "
            "another writes code, another browses the web. When such a team fails, a developer "
            "must find <b>which agent made the decisive mistake and at which step</b>. This is "
            "called <b>failure attribution</b>. Logs are long, the mistake is often early, and "
            "later agents build on it, so the real cause is hidden."),
          P("Current methods mostly ask a large language model to read the whole log. They find "
            "the exact failing step only about 22–55% of the time, depending on the dataset, and "
            "each improvement tends to add more expensive model calls. Strong models cost many "
            "times more than small ones: in our own measurements, about <b>8 times more per "
            "diagnosis</b>. For a company running thousands of agent sessions a day, that "
            "difference decides whether automatic debugging is affordable at all."),
          P("<b>A real example from our data</b> (GAIA benchmark, Magentic-One framework): a user "
            "asked an agent team how many bags of potatoes to bring to a family reunion. At "
            "step 2, the orchestrator agent told the coder to count two relatives who, according "
            "to the task, had died. Every later step built on that wrong number, and the final "
            "answer was wrong. Both our cheap model (cost USD 0.0007) and our strong model "
            "(USD 0.0055) correctly blamed the orchestrator at step 2. On other traces only the "
            "strong model is right, sometimes while the cheap model is very confident. Telling "
            "these cases apart <i>before</i> paying is the core of this project.")]

    # ---------------- 2 RQ
    s += [P("2. Research questions", h1)]
    rq = [H(["", "Question", "How it is measured"]),
          ["<b>RQ1</b>", "How well can a cheap learned step scorer, with no LLM calls, narrow a "
           "failed log down to the guilty step?", "recall@k against position, rule, text and "
           "length baselines, with 95% confidence intervals"],
          ["<b>RQ2</b><br/>(main)", "Using the scorer's confidence and the cheap model's answer "
           "to decide when to escalate, what cost-accuracy trade-off can be reached, compared "
           "with cheap-only, strong-only and fixed filtering?", "Step and agent accuracy vs USD "
           "per diagnosis; pre-registered non-inferiority test against the strong model; "
           "random-escalation control"],
          ["<b>RQ3</b>", "On an app we control, does fixing the attributed step repair failures "
           "more often than simply re-running?", "Repair rate, attribution-guided fix vs plain "
           "re-run (June report)"]]
    s += [table(rq, [1.6 * cm, 8.6 * cm, W - 10.2 * cm])]

    # ---------------- 3 related / novelty
    s += [P("3. Related work and what is new", h1),
          P("Failure attribution became a benchmarked task with <b>Who&amp;When</b> (ICML 2025) "
            "[1], which labels the guilty agent and step in 184 failed multi-agent runs. Later "
            "work built larger injected-fault datasets such as Who&amp;When Pro [2] and further "
            "benchmarks [3-7], LLM-based and graph-based attribution methods [8-13, 17-19], and "
            "trained step classifiers [14-16]. Recent audits question what these benchmarks "
            "really measure [20, 21]. Separately, <b>cost-aware routing</b> between cheap and "
            "strong models (FrugalGPT [26], RouteLLM [25], and recent escalation work [27, 28]) "
            "has been studied for answering questions, but not for diagnosing agent failures."),
          P("<b>Our contribution:</b>", body)]
    s += bullets([
        "The first study, to our knowledge, of <b>cheap-to-strong escalation for failure "
        "attribution</b>, reporting every method as a point on a cost-accuracy curve.",
        "A <b>cheap learned step scorer</b> (LightGBM ranker) that shortlists suspicious steps "
        "before any LLM is paid.",
        "A <b>strict, reproducible protocol</b>: frozen prompts with hashes, held-out test sets "
        "not looked at until the escalation policy is frozen, confidence intervals, a random-escalation control "
        "and a full cost ledger.",
        "A <b>benchmark audit</b>: we found a ground-truth marker leaking into the input text of "
        "part of a public dataset (Section 7), and report all results with and without the "
        "affected runs."])

    # ---------------- 4 system
    s += [CondPageBreak(10 * cm), P("4. System design", h1), pipeline(),
          P("Figure 1. The AgentDoctor pipeline. Stage A runs on every failed run at almost no "
            "cost. The escalation policy (step 4) sends a run to the strong model only when the "
            "cheap answer looks untrustworthy.", cap),
          P("<b>Terminology.</b> Machine-learning papers call this decision component a "
            "<i>router</i> (for example RouteLLM [25]). It is not a network device: it is a "
            "small learned decision rule in software. In AgentDoctor we call it the "
            "<b>escalation policy</b>.", body), Spacer(1, 4)]
    comp = [H(["Component", "What it does", "Status"]),
            ["Data layer", "Loads Who&amp;When and Who&amp;When Pro, checks quality, removes "
             "overlap, makes fixed group-level splits, stores everything in SQLite", "Done"],
            ["Step scorer", "LightGBM ranker on step features and small text embeddings "
             "(model2vec); ranks steps by how likely they are the cause", "Done (v1)"],
            ["Diagnoser", "One frozen prompt for both models; strict JSON answer (agent, step, "
             "failure type, confidence, evidence); invalid answers count as abstentions", "Done"],
            ["Cost ledger &amp; budget guard", "Logs every call's tokens and list price; "
             "refuses calls past the USD 20 cap; caches answers so nothing is paid twice", "Done"],
            ["Escalation policy", "Software decision rule. Pre-call policy (decides before the cheap call) "
             "and cascade policy (decides after it); threshold set on the calibration set, frozen "
             "7 Feb", "In progress"],
            ["Dashboard", "Streamlit app to explore traces, diagnoses and costs", "Planned (May)"]]
    s += [table(comp, [3.4 * cm, W - 6.0 * cm, 2.6 * cm])]

    # ---------------- 5 data and protocol
    s += [P("5. Data and evaluation protocol", h1)]
    data = [H(["Set", "Source", "Size", "Use"]),
            ["Train / validation", "Who&amp;When Pro (text)", "val: 915 runs",
             "Train and tune the step scorer"],
            ["Prompt development", "Who&amp;When Pro", "30 runs", "Develop the prompt; frozen 13 Dec"],
            ["Calibration set", "Who&amp;When Pro", "100 runs", "Set the escalation threshold"],
            ["Test A", "Who&amp;When", "184 runs", "Final evaluation only"],
            ["Test B", "Who&amp;When Pro", "120 runs", "Final evaluation only"],
            ["ResearchDesk", "Own 3-agent HotpotQA app", "from April", "RQ3 repair experiment"]]
    s += [table(data, [3.4 * cm, 4.2 * cm, 2.6 * cm, W - 10.2 * cm])]
    s += [Spacer(1, 4), P("<b>Safeguards against fooling ourselves.</b>", body)]
    s += bullets([
        "Test labels are not used until the escalation policy is frozen (7 Feb 2027).",
        "Prompts are frozen and hash-locked; a paid run refuses to start if a prompt changes.",
        "All accuracies carry bootstrap 95% confidence intervals; the cheap arm runs three seeds.",
        "Every escalation policy is compared with <b>random escalation</b> at the same rate.",
        "Cost is always tokens x official list price on the run date, so results are comparable."])

    # ---------------- 6 results
    s += [CondPageBreak(9 * cm), P("6. Results so far (preliminary)", h1),
          P("All numbers below come from the project's reports. They are <b>development "
            "results</b>: the final test sets have not been scored yet, by design.", callout),
          P("6.1 The opportunity: how much can routing save? (100 calibration runs)", h2)]
    hr = [H(["Strategy", "Step accuracy [95% CI]", "Uses strong model", "Cost per diagnosis",
             "% of strong cost"]),
          ["Always cheap", "76.0% [67.0, 84.0]", "0%", "USD 0.00081", "12.7%"],
          ["Always strong", "85.0% [78.0, 92.0]", "100%", "USD 0.00637", "100%"],
          ["<b>Ideal (oracle) escalation</b>", "<b>91.0% [85.0, 96.0]</b>", "24%", "USD 0.00214",
           "<b>33.7%</b>"],
          ["Random escalation (control)", "78.0% [70.7, 85.1]", "24%", "USD 0.00214", "33.7%"]]
    s += [table(hr, [4.2 * cm, 3.8 * cm, 2.6 * cm, 3.0 * cm, W - 13.6 * cm], bold_rows=(3,)),
          P("Calibration runs contain no leaked label text (Section 7), so this table is clean. The "
            "oracle uses the true label and cannot be reached in practice; it shows the ceiling. "
            "A first exploratory escalation policy (not frozen) does not yet beat the random control at "
            "n = 100, which tells us exactly what M3 must solve.", cap)]
    s += [P("6.2 Cheap vs strong model on the 30 prompt-development runs", h2)]
    pdv = [H(["Method", "Exact step", "Correct agent", "Invalid answers"]),
           ["Position / rule baselines (B0, B1)", "23.3% / 26.7%", "–", "–"],
           ["Cheap LLM (gpt-oss-20b)", "66.7% [50.0, 83.3]", "73.3% [56.7, 90.0]", "0%"],
           ["Strong LLM (Claude Sonnet 5.5)", "80.0% [63.3, 93.3]", "86.7% [73.3, 96.7]", "0%"]]
    s += [table(pdv, [6.0 * cm, 3.6 * cm, 3.6 * cm, W - 13.2 * cm]),
          P("Both models beat simple baselines by a wide margin. With 30 runs the intervals "
            "overlap, so the gap is a promising signal, not yet a finding.", cap)]
    s += [CondPageBreak(6.5 * cm), P("6.3 Step scorer (RQ1), validation set, 915 runs", h2)]
    rq1 = [H(["Method", "recall@1 [95% CI]", "Comment"]),
           ["Always-first step", "0.0%", "position baseline"],
           ["Always-last step", "36.3% [33.2, 39.4]", "position baseline"],
           ["Length-only model", "62.8%", "shows how much length alone explains"],
           ["Scorer without text features", "58.4% [55.1, 61.7]", "ablation"],
           ["<b>AgentDoctor step scorer</b>", "<b>84.6% [82.2, 86.9]</b>", "frozen v1"],
           ["TF-IDF text probe", "90.5% [88.5, 92.3]", "word-cue probe (Section 7)"],
           ["<b>Scorer, leak-free runs</b>", "<b>86.4% [84.0, 88.7]</b>", "improves without "
            "the marked runs"],
           ["TF-IDF probe, leak-free runs", "90.1% [88.1, 92.1]", "injected faults leave word cues"]]
    s += [table(rq1, [5.4 * cm, 4.2 * cm, W - 9.6 * cm], bold_rows=(5,)),
          P("All rows are reported on all runs and on leak-free runs (Section 7). The headline "
            "RQ1 claim will come from Who&amp;When, whose faults occurred naturally.", cap)]
    s += [P("6.4 Engineering and research quality", h2)]
    eng = [H(["Indicator", "Value"]),
           ["Automated tests", "812 passed (17 Dec 2026)"],
           ["API spend", "USD 3.43 of the USD 20 cap"],
           ["Strong-model calls valid", "404 of 404 (calibration set, Test A, Test B)"],
           ["Cheap-model invalid rate", "1.0% on the calibration set (limit 5%)"],
           ["Prompt freeze", "13 Dec 2026, 26 days before the deadline"],
           ["Decisions log", "74 recorded design decisions, each with its reason"]]
    s += [table(eng, [6.0 * cm, W - 6.0 * cm])]

    # ---------------- 7 integrity
    s += [P("7. Research integrity: what we found and how we handle it", h1),
          P("While building text baselines, we found that the label marker "
            "<font face='Courier'>is_injected: True</font> is printed inside the step text of "
            "about 8–10% of Who&amp;When Pro training and validation runs, always on the guilty "
            "step. This means a model can read the answer instead of reasoning about it. "
            "The calibration set, prompt-development set and <b>both test sets are clean</b>, and our step "
            "scorer actually improves without the marked runs (84.6% to 86.4%), so it never "
            "relied on the marker."),
          P("A second finding matters more for the paper: a simple word-count (TF-IDF) model "
            "still beats the scorer on leak-free validation runs (90.1% vs 86.4%). Our analysis "
            "shows that injected faults leave surface word cues (for example the phrase "
            "\"am confident\" appears in 7% of guilty steps and in none of 5,453 others). "
            "This is a useful warning for anyone evaluating on injected-fault benchmarks."),
          P("<b>How we handle it:</b> every affected metric is reported twice, on all runs and on "
            "leak-free runs only. We document the finding so other researchers can avoid it. Finding "
            "and reporting this kind of problem is exactly what strong reviewers expect, and it "
            "makes the final results more trustworthy.")]

    # ---------------- 8 publication
    s += [P("8. Publication and dissemination plan", h1)]
    pub = [H(["When", "Output", "Purpose"]),
           ["Feb–Mar 2027", "arXiv preprint after results are frozen (28 Feb)",
            "Public, citable record of the work"],
           ["1 Feb 2027 (optional)", "ICLR 2027 workshop paper, only if results are ready in "
            "time", "Early feedback"],
           ["26 Mar 2027", "Full paper draft (RQ1 + RQ2)", "Fixed internal gate"],
           ["Apr–Jun 2027", "<b>Journal submission: Transactions on Machine Learning Research "
            "(TMLR)</b>", "Main target: peer-reviewed journal that judges correctness and "
            "evidence"],
           ["After 6 months public", "Journal of Open Source Software (JOSS) paper for the code",
            "Credit for the software"],
           ["June 2027", "Final FYP report, demo video, v1.0 release, defence",
            "University submission"]]
    s += [table(pub, [3.4 * cm, 7.6 * cm, W - 11.0 * cm])]

    # ---------------- 9 timeline
    s += [CondPageBreak(6 * cm), P("9. Timeline", h1), timeline(),
          P("Figure 2. Milestones (green: done, amber: in progress, blue: planned). The escalation "
            "policy was frozen on 22 Dec 2026. Fixed gates: results freeze 28 Feb, paper draft 26 Mar, final submission "
            "June 2027.", cap)]

    # ---------------- 10 team
    s += [P("10. Team and division of work", h1),
          P("Work is split by strength. Rehman leads the research and engineering. Umair owns "
            "tasks that need careful reading, organisation and communication rather than "
            "programming. Each of his tasks produces a document he can present and explain in "
            "the defence.")]
    team2 = [H(["Area", "Rehman Ayoub (lead)", "Umair Saddiqui (research assistant)"]),
             ["Research design", "Research questions, protocol, decisions log, statistics",
              "Literature map: one-page summaries of 8 key papers and a comparison table "
              "(what each method does, its accuracy and cost)"],
             ["Data", "Loading, cleaning, splits, quality checks",
              "Dataset guide: what a multi-agent trace is, explained with real examples like "
              "the potato trace, plus dataset counts"],
             ["Models &amp; system", "Step scorer, LLM diagnoser, cost ledger, escalation policy, tests",
              "Manual error analysis: reads all 34 development traces where the cheap model "
              "failed (22 of them fixed by the strong model) and sorts the reasons in a "
              "spreadsheet, used in the paper's discussion"],
             ["Experiments", "Running both models, calibrating the escalation policy, final evaluation",
              "Cost report: monthly summary of spending per method from the budget tool"],
             ["Product", "Dashboard development (Streamlit)",
              "Dashboard user testing and a short user guide"],
             ["Writing &amp; presenting", "Paper writing, journal submission, technical report",
              "Slides, poster and demo-video script; presents problem, motivation and the live "
              "demo in the defence"]]
    s += [table(team2, [2.8 * cm, 5.6 * cm, W - 8.4 * cm])]

    # ---------------- 11 risks
    s += [P("11. Risks and how they are handled", h1)]
    risk = [H(["Risk", "Mitigation"]),
            ["Free API limits slow the cheap model", "A daily runner uses each day's free quota; "
             "checkpoint on 1 Jan; paid tier costs about USD 1 if needed"],
            ["Escalation policy does not beat random", "Report it honestly as a finding; the cost-accuracy "
             "curve and headroom analysis remain valid contributions"],
            ["Dataset leak inflates results", "Report all and leak-free results; audit test sets "
             "before scoring"],
            ["Budget overrun", "Hard USD 20 cap in code, dry runs before any paid run, Batch API "
             "at half price, caching"],
            ["Model prices or names change", "All prices checked and logged on the run date"]]
    s += [table(risk, [5.6 * cm, W - 5.6 * cm])]

    # ---------------- 12 deliverables
    s += [P("12. Expected outcomes", h1)]
    s += bullets([
        "An open-source failure-attribution system with a cost-aware escalation policy and full test suite.",
        "A cost-accuracy analysis answering <i>when a cheap model is enough</i> for this task.",
        "A journal paper (TMLR target) and an arXiv preprint.",
        "A documented benchmark-leak audit useful to other researchers.",
        "A Streamlit dashboard and a final FYP report and defence."])
    s += [CondPageBreak(5 * cm), P("References", h1)]
    REFS = [
        "S. Zhang, M. Yin, J. Zhang, J. Liu et al. Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems. ICML 2025. arXiv:2505.00212.",
        "J. Liu, H. Xi, S. Zhang, Y. Zeng et al. Who&amp;When Pro: Can LLMs Really Attribute Failures in AI Agents? 2026. arXiv:2607.09996.",
        "M. Chen, J. Wang, F. Mu, Y. Wang et al. Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems. Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Long Papers), 2026. ACL Anthology.",
        "M. Cemri, M. Z. Pan, S. Yang et al. Why Do Multi-Agent LLM Systems Fail? Advances in Neural Information Processing Systems (NeurIPS), 2025. arXiv:2503.13657.",
        "D. Deshpande, V. Gangal, H. Mehta, J. Krishnan et al. TRAIL: Trace Reasoning and Agentic Issue Localization. 2025. arXiv:2505.08638.",
        "Y. Zhang, B. Feng, C. Pei et al. LongRCA Bench: Root-Cause Localization in Long-Horizon Agent Trajectories. 2026. arXiv:2608.15242.",
        "Y. In, M. M. Tanjim, J. Subramanian et al. Rethinking Failure Attribution in Multi-Agent Systems: A Multi-Perspective Benchmark and Evaluation. 2026. arXiv:2603.25001.",
        "Y. Wang, W. Wu, J. Wang, Q. Wang. From Flat Logs to Causal Graphs: Hierarchical Failure Attribution for LLM-based Multi-Agent Systems. 2026. arXiv:2602.23701.",
        "Y. Bakish, A. Dudai, R. Ganz, O. Nuriel et al. Adaptive Influence Graphs for Failure Attribution in Multi-Agent Systems. 2026. arXiv:2608.24361.",
        "M. N. Rafi, M. Ahasanuzzaman, D. J. Kim, Z. Wang et al. FALAT: Tracing Failures in LLM Agent Trajectories via Dependency-Guided Search. 2026. arXiv:2606.00765.",
        "Y. Ge, L. Xie, Z. Li, Y. Pei et al. Who is Introducing the Failure? Automatically Attributing Failures of Multi-Agent Systems via Spectrum Analysis. 2025. arXiv:2509.13782.",
        "G. Zhang, J. Wang, J. Chen, W. Zhou et al. AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems? International Conference on Learning Representations (ICLR), 2026. arXiv:2509.03312.",
        "T. Zhu, Y. Wu, W. Jin, Y. Li et al. StepFinder: A Temporal Semantic Framework for Failure Attribution in Multi-Agent Systems. Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD), 2026. arXiv:2606.03467.",
        "T. W. Li, Y. Bei, X. Lin, H. Tong. Beyond LLM-Based Reasoning: Lightweight GNNs for Agent Failure Attribution. 2026. arXiv:2608.18575.",
        "W. Jin, M. Wang, T. Zhu et al. ReCast: Attribution-Oriented Step Representation Learning for LLM-Based Agent Systems. 2026. arXiv:2610.11334.",
        "Y. Liu, H. Feng, J. Pu, Z. Chen. MASPrism: Lightweight Failure Attribution for Multi-Agent Systems Using Prefill-Stage Signals. Proceedings of the 41st IEEE/ACM International Conference on Automated Software Engineering (ASE), 2026. arXiv:2605.07509.",
        "J. Zhang, Z. Wang, D. Sun, C. Pei et al. Detect Before You Attribute: Cascade Failure Attribution for Multi-Agent Systems. 2026. arXiv:2608.29646.",
        "Y. Luo, Y. Ling, C. Fang. CoLFA: Collaboration-Guided Lightweight Failure Attribution for LLM-Based Multi-Agent Systems. 2026. arXiv:2611.14980.",
        "X. Wang. TRIAGE: Severity-Ranked Multi-Agent Failure Attribution. Proceedings of the 2026 Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the International Joint Conference on Natural Language Processing (Short Papers), 2026. ACL Anthology.",
        "R. A. Naagarajan, S. Streif. Structural Baselines Matter for Agent Failure Detection and Attribution. 2026. arXiv:2610.16661.",
        "T. Xu, J. Gao. Auditing Failure Attribution: Label Predictability and Judge Behavior. 2026. arXiv:2610.17747.",
        "K. Zhu, M. Tian, B. Li et al. AgentDebug: Where LLM Agents Fail and How They Can Learn From Failures. ICML 2026 Workshop on Failure Modes in Agentic AI, 2026. arXiv:2509.25370.",
        "K. Zhu, X. Ye, Z. Han et al. AgentDebugX: An Open-Source Toolkit for Failure Observability, Attribution, and Recovery in LLM Agents. 2026. arXiv:2607.18754.",
        "Z. Luan, X. Zhang, M. Hu, Y. Yang et al. Repair or Resample? Rethinking Failure Debugging in LLM Multi-Agent Systems. 2026. arXiv:2608.25920.",
        "I. Ong, A. Almahairi, V. Wu, W. L. Chiang et al. RouteLLM: Learning to Route LLMs with Preference Data. International Conference on Learning Representations (ICLR), 2025. arXiv:2406.18665.",
        "L. Chen, M. Zaharia, J. Zou. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. Transactions on Machine Learning Research (TMLR), 2024. arXiv:2305.05176.",
        "J. Lei, J. Huang. TACIT-Switch: Cost-Aware Model Escalation for LLM Agents from Censored Supervision. 2026. arXiv:2608.27911.",
        "R. Pishehvar, A. Morandi, M. Viswanathan. Evaluating Escalation Signals for LLM Routing: Targets, Controls, and Five Ways to Fool Yourself. 2026. arXiv:2610.07354.",
        "G. Mialon, C. Fourrier, C. Swift, T. Wolf et al. GAIA: A Benchmark for General AI Assistants. International Conference on Learning Representations (ICLR), 2024. arXiv:2311.12983.",
        "A. Fourney, G. Bansal, H. Mozannar et al. Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks. 2024. arXiv:2411.04468.",
        "Q. Wu, G. Bansal, J. Zhang et al. AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation. 2023. arXiv:2308.08155.",
        "Z. Yang, P. Qi, S. Zhang, Y. Bengio et al. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. Conference on Empirical Methods in Natural Language Processing (EMNLP), 2018. arXiv:1809.09600.",
        "G. Ke, Q. Meng, T. Finley, T. Wang et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30 (NeurIPS), 2017, pp. 3146-3154."
]
    refstyle = ParagraphStyle("ref", parent=cap, fontSize=8.2, leading=10.6, leftIndent=20,
                              firstLineIndent=-20, textColor=colors.HexColor("#2B3A4F"),
                              spaceAfter=2.5)
    s += [Paragraph(f"[{i}]&nbsp;&nbsp;{r}", refstyle) for i, r in enumerate(REFS, 1)]

    def deco(c, d):
        if d.page == 1:
            c.setFillColor(NAVY)
            c.rect(0, A4[1] - 0.9 * cm, A4[0], 0.9 * cm, fill=1, stroke=0)
            c.rect(0, 0, A4[0], 0.5 * cm, fill=1, stroke=0)
            return
        c.setStrokeColor(TEAL)
        c.setLineWidth(0.8)
        c.line(2.1 * cm, A4[1] - 1.3 * cm, A4[0] - 2.1 * cm, A4[1] - 1.3 * cm)
        c.setFont("Helvetica", 7.8)
        c.setFillColor(GREY)
        c.drawString(2.1 * cm, A4[1] - 1.15 * cm, "AgentDoctor - Research Proposal")
        c.drawRightString(A4[0] - 2.1 * cm, A4[1] - 1.15 * cm, "GCUF, Department of Computer Science")
        c.drawString(2.1 * cm, 1.1 * cm, "Rehman Ayoub & Umair Saddiqui - December 2026")
        c.drawRightString(A4[0] - 2.1 * cm, 1.1 * cm, f"Page {d.page}")

    SimpleDocTemplate(path, pagesize=A4, leftMargin=2.1 * cm, rightMargin=2.1 * cm,
                      topMargin=1.9 * cm, bottomMargin=1.8 * cm,
                      title="AgentDoctor - Research Proposal", author="Rehman Ayoub, Umair Saddiqui"
                      ).build(s, onFirstPage=deco, onLaterPages=deco)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "AgentDoctor_Proposal.pdf")
