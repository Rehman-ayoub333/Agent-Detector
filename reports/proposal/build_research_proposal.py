"""AgentDoctor - formal research proposal (international format). Run: python build_research_proposal.py out.pdf"""
import json
import sys
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.graphics.shapes import Drawing, Rect, String, Line
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
                                KeepTogether, CondPageBreak)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
import rp_figures as fig

GF = "/usr/share/fonts/truetype/google-fonts/ofl/"
for n, f in [("Crimson", "crimsontext/CrimsonText-Regular.ttf"), ("Crimson-B", "crimsontext/CrimsonText-Bold.ttf"),
             ("Crimson-I", "crimsontext/CrimsonText-Italic.ttf"), ("Crimson-BI", "crimsontext/CrimsonText-BoldItalic.ttf"),
             ("Crimson-SB", "crimsontext/CrimsonText-SemiBold.ttf"),
             ("Fira", "firasans/FiraSans-Regular.ttf"), ("Fira-B", "firasans/FiraSans-Bold.ttf"),
             ("Fira-SB", "firasans/FiraSans-SemiBold.ttf"), ("Fira-I", "firasans/FiraSans-Italic.ttf"),
             ("Fira-BI", "firasans/FiraSans-BoldItalic.ttf"), ("Fira-L", "firasans/FiraSans-Light.ttf")]:
    pdfmetrics.registerFont(TTFont(n, GF + f))
addMapping("Crimson", 0, 0, "Crimson"); addMapping("Crimson", 1, 0, "Crimson-B")
addMapping("Crimson", 0, 1, "Crimson-I"); addMapping("Crimson", 1, 1, "Crimson-BI")
addMapping("Fira", 0, 0, "Fira"); addMapping("Fira", 1, 0, "Fira-B")
addMapping("Fira", 0, 1, "Fira-I"); addMapping("Fira", 1, 1, "Fira-BI")

NAVY, TEAL, AMBER = fig.NAVY, fig.TEAL, fig.AMBER
LIGHT, GREY = colors.HexColor("#F3F6F9"), fig.MUTED
W = A4[0] - 4.4 * cm
REFS = [r.replace("?.", "?").replace("ICML 2025, 2025.", "ICML 2025.") for r in json.load(open("refs.json"))]

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Crimson", fontSize=11.6, leading=15.8,
                      alignment=TA_JUSTIFY, spaceAfter=6)
small = ParagraphStyle("s", parent=body, fontName="Fira", fontSize=8.3, leading=11, alignment=0, spaceAfter=0)
cap = ParagraphStyle("c", parent=body, fontName="Fira-I", fontSize=8.2, leading=11, textColor=GREY,
                     alignment=TA_CENTER, spaceAfter=8)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Fira-SB", fontSize=14, textColor=NAVY,
                    spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Fira-SB", fontSize=11, textColor=TEAL,
                    spaceBefore=7, spaceAfter=3)
bul = ParagraphStyle("bul", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)
refst = ParagraphStyle("ref", parent=body, fontSize=9.3, leading=12, leftIndent=22, firstLineIndent=-22,
                       alignment=0, spaceAfter=2.5)


def P(t, s=body):
    if s is h1:
        return KeepTogether([CondPageBreak(6 * cm), Paragraph(t, s)])
    if s is h2:
        return KeepTogether([CondPageBreak(5 * cm), Paragraph(t, s)])
    return Paragraph(t, s)


def B(items, numbered=False):
    return [Paragraph(t, bul, bulletText=(f"{i}." if numbered else "\u2022")) for i, t in enumerate(items, 1)]


def T(rows, widths, header=True, bold_rows=()):
    data = [[Paragraph(str(c), small) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#D3DAE2")), ("LINEABOVE", (0, 0), (-1, 0), 0.9, NAVY), ("LINEBELOW", (0, -1), (-1, -1), 0.9, NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, LIGHT])]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#DCEFEA")))
    t.setStyle(TableStyle(st))
    return t


def H(r):
    return [f"<font color='white'><b>{c}</b></font>" for c in r]


def _old_gantt():
    months = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    rows = [("M1  Data, ledger, baselines", 1.3, 1.6, "done"),
            ("M2  Step scorer + LLM diagnosers", 1.35, 2.5, "now"),
            ("M3  Escalation policy (frozen 22 Dec)", 1.5, 1.75, "done"),
            ("M4  Test evaluation + analysis", 1.75, 2.95, "plan"),
            ("M5  Paper draft (gate 26 Mar)", 2.5, 4.85, "plan"),
            ("M6  RQ3 on ResearchDesk", 3.05, 4.5, "plan"),
            ("M7  Dashboard + hardening", 5.0, 6.5, "plan"),
            ("M8  Final report + defence", 6.5, 7.9, "plan")]
    lw, rh = 150, 15
    cw = (W - lw) / 8
    top = 20 + rh * len(rows)
    d = Drawing(W, top + 8)
    for i, m in enumerate(months):
        d.add(String(lw + i * cw + cw / 2, top + 2, m, fontName="Helvetica-Bold", fontSize=7.5, fillColor=NAVY,
                     textAnchor="middle"))
        d.add(Line(lw + i * cw, 4, lw + i * cw, top, strokeColor=colors.HexColor("#DDE3EA"), strokeWidth=0.5))
    col = {"done": TEAL, "now": AMBER, "plan": colors.HexColor("#8DA2BE")}
    for j, (n, a, b, st) in enumerate(rows):
        yy = top - (j + 1) * rh
        d.add(String(0, yy + 4, n, fontName="Helvetica", fontSize=7.6))
        d.add(Rect(lw + a * cw, yy + 2, (b - a) * cw, rh - 5, rx=2, ry=2, fillColor=col[st], strokeColor=col[st]))
    return d


def build(path):
    s = []
    s += [PageBreak()]  # cover is drawn on the canvas
    # ------------------------------------------------ declaration + approval
    sig = lambda who, role: T([[f"<b>{who}</b><br/>{role}", "Signature: ______________________<br/><br/>Date: ____________"]],
                              [8.0 * cm, W - 8.0 * cm], header=False)
    s += [P("Declaration and Approval", h1),
          P("We declare that this proposal is our own work, that all sources are cited, and that the results "
            "reported in it come from experiments we ran and logged. Any use of AI coding assistants is "
            "disclosed in Section 7."),
          Spacer(1, 6), sig("Muhammad Rehman Ayoub", "Roll No. 236132 · Principal investigator"), Spacer(1, 8),
          sig("Umair Saddiqui", "Roll No. 236134 · Research assistant"), Spacer(1, 18),
          P("Supervisor's approval", h2),
          P("I have reviewed this proposal and approve it for the Final Year Project of the BS Computer Science "
            "programme."),
          Spacer(1, 6), sig("Sir Tahir Abdullah", "Supervisor, Department of Computer Science"), Spacer(1, 8),
          T([["Comments:<br/><br/><br/><br/>"]], [W], header=False),
          PageBreak()]

    # ------------------------------------------------ contents
    toc = ["Declaration and Approval", "Abstract", "1. Introduction", "2. Literature Review", "3. Research Gap", "4. Research Questions, "
           "Objectives and Hypotheses", "5. Methodology", "6. Preliminary Results", "7. Research Integrity and "
           "Ethics", "8. Expected Contributions", "9. Work Plan and Timeline", "10. Resources and Budget",
           "11. Risks and Mitigation", "12. Dissemination Plan", "13. Team and Responsibilities", "References"]
    s += [P("Contents", h1)] + [P(t, ParagraphStyle("toc", parent=body, spaceAfter=2, leftIndent=8)) for t in toc]

    # ------------------------------------------------ abstract
    s += [P("Abstract", h1),
          P("Systems in which several large language model (LLM) agents collaborate are increasingly used to solve "
            "complex tasks, but when they fail it is hard to tell which agent caused the failure and at which "
            "step. Automated failure attribution methods rely mostly on large, expensive LLMs and still locate the "
            "decisive step in only about 22-55% of cases on public benchmarks [1-3, 18]. This project studies a "
            "question that has received little study for this task: <i>when is a cheap model "
            "enough?</i> We propose AgentDoctor, a cost-aware pipeline that combines a learned step scorer "
            "(LightGBM), a cheap LLM diagnoser, a strong LLM diagnoser and a calibrated <i>escalation policy</i> "
            "that calls the strong model only when the cheap diagnosis is likely to be wrong. Every model call is "
            "logged at official list price, so each method is evaluated on both accuracy and cost. The study is "
            "pre-specified: prompts, the scorer and the escalation threshold are frozen and hash-locked before "
            "the held-out test sets are opened. On development data, the step scorer reaches 84.6% recall@1 on "
            "915 validation runs (best simple baseline 36.3%), and the frozen escalation policy reaches 87% step "
            "accuracy against 82% for always using the strong model, at 43% of its cost, on a 100-run calibration "
            "set. On the held-out test sets (304 runs, opened once on 23 Dec 2026) the result is split. On "
            "planted errors the policy reaches 90.0% against 79.2% for the strong model at 38% of its cost. On "
            "natural errors it reaches 33.7% against 35.9% at 103% of the cost and does not beat random "
            "escalation, so it fails its target there. Explaining and repairing this transfer failure is now "
            "the main open question. A journal submission is planned to Transactions on Machine Learning Research."),
          P("<b>Keywords:</b> multi-agent systems, large language models, failure attribution, model routing, "
            "cost-aware inference, cascades, pre-specified evaluation")]

    # ------------------------------------------------ 1 introduction
    s += [P("1. Introduction", h1), P("1.1 Background", h2),
          P("LLM-based multi-agent systems such as AutoGen [31] and Magentic-One [30] divide a task among "
            "specialised agents, for example an orchestrator, a coder and a web surfer. They can solve harder "
            "problems than a single model, but they also fail in new ways: one agent's early mistake is passed on "
            "and amplified by the others [4]. Understanding <i>why</i> a run failed is essential for debugging and "
            "improving such systems."),
          P("1.2 Problem statement", h2),
          P("Given the log of a failed multi-agent run, <b>failure attribution</b> asks which agent made the "
            "decisive error and at which step [1]. Logs are long, the decisive step is often early, and later "
            "steps hide it. Current methods ask a large LLM to read the whole log, or add further LLM calls, which "
            "improves accuracy only at a growing cost [8-19]. Strong models cost several times more than small "
            "ones (about 7.5 times per diagnosis in our measurements). Little work has measured, for this task, "
            "how much accuracy is lost or gained for each unit of money saved."),
          P("1.3 Motivation", h2),
          P("For organisations that run thousands of agent sessions per day, the cost of automatic diagnosis "
            "decides whether it is used at all. If a cheap model is sufficient for most failures, and a reliable "
            "signal can identify the rest, automated debugging becomes affordable. The same question matters for "
            "research groups with limited budgets, including those in developing countries.")]

    # ------------------------------------------------ 2 literature
    s += [P("2. Literature Review", h1),
          P("2.1 Benchmarks", h2),
          P("Who&amp;When [1] introduced the task with 184 annotated failure logs from hand-crafted and "
            "algorithm-generated multi-agent systems. Who&amp;When Pro [2] scaled it with injected faults, and further "
            "benchmarks study long horizons, multiple perspectives and agentic issue localisation [3, 5-7]. A "
            "taxonomy of why multi-agent systems fail is given in [4]."),
          P("2.2 Attribution methods", h2),
          P("LLM-based methods range from all-at-once and step-by-step judging [1] to causal graphs [8], "
            "influence graphs [9], dependency-guided search [10], spectrum analysis [11], trained tracer models "
            "[12], temporal semantics [13], collaboration-guided lightweight attribution [18], cascaded detection "
            "[17] and severity ranking [19]. Lighter learned alternatives use graph neural networks [14], step "
            "representations [15] and prefill-stage signals [16]. Recent audits warn that benchmark labels can be "
            "predictable from surface cues and that structural baselines are often under-reported [20, 21]. "
            "Debugging frameworks and repair studies [22-24] ask whether attribution leads to better fixes."),
          P("2.3 Cost-aware routing and cascades", h2),
          P("FrugalGPT [26] and RouteLLM [25] showed that routing between cheap and strong models can preserve "
            "quality at lower cost for question answering. Recent work studies cost-aware escalation for agents "
            "[27] and warns that escalation signals must be compared against matched random controls [28]. These "
            "ideas have only just reached failure attribution. In December 2026, Narayanan Nair and Naveen "
            "Babu Nair [34] studied when a rule-based debugger should ask an LLM judge. Their exploratory "
            "analysis includes a cheap judge that hands over to a strong one on Who&amp;When. They compare "
            "judge calls rather than the price of the cheap judge, and they do not test injected faults.")]

    # ------------------------------------------------ 3 gap
    s += [P("3. Research Gap", h1)]
    s += B(["<b>G1 (main):</b> cheap-to-strong escalation for failure attribution has only been explored after the "
            "fact [34]. We found no study that fixes a learned policy in advance, prices both models, and tests "
            "it on both planted and natural errors.",
            "<b>G2:</b> few attribution papers report cost per diagnosis at all.",
            "<b>G3:</b> learned, LLM-free step scorers are rarely compared against position, length and text "
            "baselines.",
            "<b>G4:</b> evaluation protocols are seldom pre-specified, so thresholds can be tuned on test data.",
            "<b>G5:</b> it is unclear whether attribution-guided repair beats simply re-running the system."])

    # ------------------------------------------------ 4 RQ
    s += [P("4. Research Questions, Objectives and Hypotheses", h1),
          T([H(["", "Research question", "Hypothesis"]),
             ["<b>RQ1</b>", "How accurately can a cheap learned step scorer, with no LLM calls, shortlist the "
              "guilty step?", "H1: the scorer's recall@k exceeds position, rule, length and text baselines."],
             ["<b>RQ2</b> (main)", "Using the scorer's signals and the cheap model's answer to decide when to "
              "escalate, what cost-accuracy trade-off can be reached?", "H2: the frozen escalation policy is "
              "non-inferior to always using the strong model (margin 5 points) at no more than 50% of its cost, "
              "and beats random escalation at the same rate."],
             ["<b>RQ3</b>", "On a system we control, does fixing the attributed step repair failures more often "
              "than a plain re-run?", "H3: attribution-guided repair succeeds more often than re-running."]],
            [2.0 * cm, 7.4 * cm, W - 9.4 * cm]),
          P("<b>Objectives</b>", h2)]
    s += B(["Build a reproducible, cost-logged failure-attribution pipeline under a USD 20 budget.",
            "Train and evaluate an LLM-free step scorer against strong baselines (RQ1).",
            "Calibrate, freeze and test an escalation policy between a cheap and a strong LLM (RQ2).",
            "Test attribution-guided repair on our own three-agent application (RQ3).",
            "Publish the results, code and audit findings openly."], numbered=True)

    # ------------------------------------------------ 5 method
    s += [P("5. Methodology", h1), CondPageBreak(13 * cm), P("5.1 System architecture", h2), fig.architecture(W),
          P("Figure 1. AgentDoctor system architecture. Stage A runs on every failed run at almost no cost. The "
            "escalation policy (4) accepts the cheap diagnosis or escalates the run to the strong model (5). Every "
            "call is written to the cost ledger.", cap),
          P("<b>Terminology.</b> ML papers call this decision component a <i>router</i> [25]; it is a learned "
            "software decision rule, which we call the <b>escalation policy</b>.")]
    s += [P("5.2 Data", h2),
          T([H(["Set", "Source", "Runs", "Role"]),
             ["Training", "Who&amp;When Pro", "70% split", "Train the step scorer (grouped 70/15/15 split)"],
             ["Validation", "Who&amp;When Pro", "915", "Tune and evaluate the scorer (RQ1, in-domain)"],
             ["Prompt development", "Who&amp;When Pro", "30", "Develop the diagnosis prompt (frozen 13 Dec 2026)"],
             ["Calibration", "Who&amp;When Pro", "100", "Calibrate the escalation policy (frozen 22 Dec 2026)"],
             ["Test A", "Who&amp;When [1]", "184", "Final held-out evaluation (natural faults)"],
             ["Test B", "Who&amp;When Pro", "120", "Final held-out evaluation (injected faults)"],
             ["ResearchDesk", "Own 3-agent HotpotQA [32] app", "from Feb 2027", "RQ3 repair experiment"]],
            [3.2 * cm, 4.4 * cm, 2.4 * cm, W - 10.0 * cm]),
          P("Splits are fixed at group level with checksums, overlap between datasets is removed, and test labels "
            "are not read until all models and thresholds are frozen.", small), Spacer(1, 4)]
    s += [P("5.3 Components", h2)]
    s += B(["<b>Step scorer.</b> A LightGBM ranker [33] over structural, length and compact text-embedding features "
            "(model2vec) ranks the steps of a log; the top k = max(2, ceil(0.10 n)) steps form a shortlist.",
            "<b>Diagnosers.</b> A cheap LLM (gpt-oss-20b via Groq) and a strong LLM (Claude Sonnet 5.5 via the "
            "Batch API) receive the same frozen prompt and must answer in a strict JSON schema (agent, step, "
            "failure type, confidence, evidence). Invalid answers count as abstentions, i.e. as errors. Prompts "
            "above 7,500 tokens are trimmed identically for both models.",
            "<b>Escalation policy.</b> A logistic model with 5-fold cross-fitted probabilities estimates whether "
            "the cheap answer is correct. Pre-call and post-call (cascade) variants are fitted; a threshold <font name='Fira'>τ</font> is "
            "selected on the calibration set by a pre-specified rule and frozen (cascade, <font name='Fira'>τ</font> = 0.80).",
            "<b>Cost ledger.</b> Every call records tokens and official list price; a hard USD 20 cap is enforced "
            "in code, answers are cached so nothing is paid twice."])
    s += [CondPageBreak(7 * cm), P("5.4 Evaluation design", h2), fig.protocol(W),
          P("Figure 2. Pre-specified evaluation protocol. Everything left of the red line uses development data only.", cap)]
    s += B(["<b>Metrics:</b> exact-step accuracy, agent accuracy, recall@k, abstention rate, cost per "
            "diagnosis (USD), escalation rate.",
            "<b>Baselines:</b> always-first/last step, rule baselines, length-only and TF-IDF models, scorer without "
            "text features [20, 21]; always-cheap, always-strong, oracle and random escalation for RQ2.",
            "<b>Statistics:</b> bootstrap 95% confidence intervals; paired bootstrap for differences; "
            "pre-specified non-inferiority test (margin 5 points); random escalation at the matched rate "
            "(1,000 draws); three seeds for the cheap model.",
            "<b>Robustness:</b> every result reported on all runs and on leak-free runs, and separately for "
            "trimmed and untrimmed logs."])

    # ------------------------------------------------ 6 results
    s += [CondPageBreak(9 * cm), P("6. Preliminary Results", h1),
          P("Sections 6.1 and 6.2 come from development data. Section 6.3 gives the held-out test results, "
            "computed once with every model and threshold already frozen.", ParagraphStyle("note", parent=body, fontName="Crimson-I",
                                                        fontSize=10.5, textColor=GREY)),
          P("6.1 Step scorer (RQ1), 915 validation runs", h2),
          T([H(["Method", "recall@1 [95% CI]"]),
             ["Always-first step", "0.0%"], ["Always-last step", "36.3% [33.2, 39.4]"],
             ["Length-only model", "62.8%"], ["Scorer without text features", "58.4% [55.1, 61.7]"],
             ["<b>AgentDoctor step scorer</b>", "<b>84.6% [82.2, 86.9]</b>"],
             ["Step scorer, leak-free runs", "86.4% [84.0, 88.7]"],
             ["TF-IDF text probe (surface-cue check)", "90.5% [88.5, 92.3]"]],
            [9.0 * cm, W - 9.0 * cm], bold_rows=(5,)),
          P("Table 1. A simple TF-IDF model scores higher on injected-fault data, which shows surface word cues in "
            "that benchmark; the headline RQ1 claim will therefore rest on Who&amp;When (natural faults).", cap),
          P("6.2 Escalation policy (RQ2), 100 calibration runs", h2),
          T([H(["Strategy", "Step accuracy [95% CI]", "Strong model used", "Cost vs always-strong"]),
             ["Always cheap", "75.0% [66.0, 83.0]", "0%", "13%"],
             ["Always strong", "82.0% [74.0, 89.0]", "100%", "100%"],
             ["<b>Frozen cascade policy, <font name='Fira'>τ</font> = 0.80</b>", "<b>87.0% [80.0, 93.0]</b>", "30%", "<b>43%</b>"],
             ["Random escalation at the same rate", "77.2% [70.0, 84.2]", "30%", "~43%"],
             ["Oracle (upper bound)", "89.0% [83.0, 95.0]", "-", "-"]],
            [5.6 * cm, 4.2 * cm, 3.0 * cm, W - 12.8 * cm], bold_rows=(3,)),
          P("Table 2. The threshold was selected on these same 100 runs, so this estimate is optimistic; "
            "Table 3 gives the held-out result.", cap),
          P("6.3 Held-out test results (RQ2), opened 23 December 2026", h2),
          T([H(["Test set", "Frozen policy", "Always strong", "Random", "Cost", "Target"]),
             ["<b>Test B</b>, planted errors (120 runs)", "<b>90.0%</b> [84.2, 95.0]", "79.2% [71.7, 85.8]", "76.7%", "38.1%", "<b>Met</b>"],
             ["<b>Test A</b>, natural errors (184 runs)", "<b>33.7%</b> [27.2, 40.8]", "35.9% [28.8, 42.9]", "34.6%", "103.1%", "<b>Missed</b>"]],
            [4.6 * cm, 3.5 * cm, 3.5 * cm, 1.8 * cm, 1.6 * cm, W - 15.0 * cm]),
          P("Table 3. Step accuracy with 95% confidence intervals. Cost is relative to always using the strong model.", cap),
          P("<b>Why it fails on natural errors.</b> On Test A the step scorer ranks the guilty step first in only 5.5% of "
            "runs, below always choosing the first step (11.0%), so H1 is not supported there. Exploratory analysis "
            "after the tests were opened shows that planted errors fall mostly in the last third of a log (66.7% "
            "of Test B) while natural errors fall most often in the first third (45.3% of Test A). The scorer also builds the shortened log "
            "that both models read, and in about 34% of Test A runs the guilty step was missing from it. However, "
            "giving the strong model the full log raised its accuracy by only 2.2 points [-3.3, +7.6], so the "
            "shortened log is not the main cause. These findings are exploratory and do not change the "
            "pre-specified result."),
          P("6.4 Engineering indicators", h2),
          T([["Automated tests", "961 passing; continuous integration on Windows and Linux"],
             ["Strong-model reliability", "404 of 404 calls valid before the final test runs"],
             ["Cheap-model invalid rate", "1.0% on the calibration set (pre-specified ceiling 5%)"],
             ["Budget", "USD 7.82 spent of a USD 20 hard cap (3,755 logged calls)"],
             ["Decision log", "More than 80 recorded design decisions, each with its rationale"]],
            [5.0 * cm, W - 5.0 * cm], header=False)]

    # ------------------------------------------------ 7 integrity
    s += [P("7. Research Integrity and Ethics", h1)]
    s += B(["<b>Plan fixed in advance.</b> The prompt (13 Dec 2026), the step scorer and the escalation policy "
            "(22 Dec 2026) are frozen by file hashes and git tags before any test result is computed.",
            "<b>Benchmark audit.</b> We found the ground-truth marker printed inside the step text of about 8-10% "
            "of Who&amp;When Pro training and validation runs; both test sets are unaffected, and all affected "
            "metrics are reported with and without those runs.",
            "<b>Transparency.</b> Protocol deviations (for example a conflict between two pre-specified selection "
            "rules, resolved before any test data was opened) are recorded and will be disclosed in the paper.",
            "<b>Ethics.</b> The study uses public research datasets and involves no human participants or personal "
            "data. API keys are kept out of version control. AI coding assistants were used under the "
            "investigator's direction, with every change reviewed."])

    # ------------------------------------------------ 8 contributions
    s += [P("8. Expected Contributions", h1)]
    s += B(["A cost-accuracy study of a learned cheap-to-strong escalation policy, fixed before testing and "
            "evaluated on both planted and natural errors.",
            "An LLM-free step scorer with a full set of reviewer-requested baselines.",
            "A pre-specified, budget-capped evaluation protocol that others can reuse.",
            "A documented benchmark audit (label leak and surface cues).",
            "Open-source code, results and a demonstration dashboard."], numbered=True)

    # ------------------------------------------------ 9 timeline
    s += [CondPageBreak(10 * cm), P("9. Work Plan and Timeline", h1), fig.gantt(W),
          P("Figure 3. Milestones (green: done, amber: in progress, blue: planned). Fixed gates: results freeze by "
            "28 Feb 2027, paper draft by 26 Mar 2027, final submission June 2027.", cap)]

    # ------------------------------------------------ 10 budget
    s += [P("10. Resources and Budget", h1),
          T([H(["Item", "Cost", "Notes"]),
             ["LLM API usage (cheap + strong)", "USD 20 hard cap", "USD 7.82 spent; Batch API at half price"],
             ["Computing", "None", "Own laptop (8 GB RAM, no GPU); no cloud servers"],
             ["Software", "None", "Open-source Python stack (uv, LightGBM, model2vec, SQLite, Streamlit)"],
             ["Datasets", "None", "Public research benchmarks"]],
            [5.4 * cm, 3.0 * cm, W - 8.4 * cm])]

    # ------------------------------------------------ 11 risks
    s += [P("11. Risks and Mitigation", h1),
          T([H(["Risk", "Mitigation"]),
             ["The policy fails on natural errors (this happened on Test A)", "Reported openly as a main finding; the "
              "cost-accuracy and headroom analysis remain contributions"],
             ["Benchmark artefacts inflate results", "Leak-free and surface-cue analyses; natural-fault test set"],
             ["API rate limits or price changes", "Budget cap in code, caching, paid tier when needed, prices logged"],
             ["Small calibration set (100 runs)", "Confidence intervals reported; conclusions drawn only from the "
              "held-out test sets"]],
            [6.2 * cm, W - 6.2 * cm])]

    # ------------------------------------------------ 12 dissemination
    s += [P("12. Dissemination Plan", h1)]
    s += B(["arXiv preprint after the results freeze (early 2027).",
            "Journal submission to <b>Transactions on Machine Learning Research (TMLR)</b>, April-June 2027; a "
            "workshop paper if timing allows.",
            "Open-source release of code and analysis scripts; a software paper (JOSS) after six months.",
            "Final FYP report, demonstration and defence at GCU Faisalabad, 2027."])

    # ------------------------------------------------ 13 team
    s += [P("13. Team and Responsibilities", h1),
          T([H(["Member", "Responsibilities"]),
             ["Muhammad Rehman Ayoub (principal investigator)", "Research design and questions; method; system "
              "implementation (with AI coding assistance under his direction); experiments; statistics; paper "
              "writing; project management"],
             ["Umair Saddiqui (research assistant)", "Literature summary table; dataset guide; manual error analysis "
              "of failed diagnoses; cost reporting; dashboard testing; presentation material"],
             ["Sir Tahir Abdullah (supervisor)", "Supervision, review of progress and research direction"]],
            [5.4 * cm, W - 5.4 * cm])]

    # ------------------------------------------------ references
    s += [P("References", h1)] + [Paragraph(f"[{i}]&nbsp;&nbsp;{r}", refst) for i, r in enumerate(REFS, 1)]

    def cover(c):
        pw, ph = A4
        c.setFillColor(NAVY); c.rect(0, 0, 1.6 * cm, ph, fill=1, stroke=0)
        c.setFillColor(TEAL); c.rect(1.6 * cm, 0, 0.18 * cm, ph, fill=1, stroke=0)
        x0, x1 = 3.2 * cm, pw - 2.4 * cm
        c.setFillColor(NAVY); c.setFont("Fira-SB", 12.5)
        c.drawString(x0, ph - 3.0 * cm, "GOVERNMENT COLLEGE UNIVERSITY FAISALABAD")
        c.setFillColor(GREY); c.setFont("Fira", 10)
        c.drawString(x0, ph - 3.6 * cm, "Department of Computer Science")
        c.setStrokeColor(NAVY); c.setLineWidth(1.2); c.line(x0, ph - 4.1 * cm, x1, ph - 4.1 * cm)
        c.setFillColor(TEAL); c.setFont("Fira-SB", 9.5)
        c.drawString(x0, ph - 6.0 * cm, "FINAL YEAR PROJECT  ·  RESEARCH PROPOSAL")
        tw = x1 - x0
        ts = ParagraphStyle("ct", fontName="Crimson-B", fontSize=34, leading=38, textColor=NAVY)
        p = Paragraph("AgentDoctor", ts); _, h = p.wrap(tw, 200); y = ph - 6.4 * cm - h; p.drawOn(c, x0, y)
        ts2 = ParagraphStyle("ct2", fontName="Crimson-SB", fontSize=20, leading=25, textColor=NAVY)
        p = Paragraph("When Is a Cheap Model Enough?", ts2); _, h = p.wrap(tw, 200); y -= h + 4; p.drawOn(c, x0, y)
        ts3 = ParagraphStyle("ct3", fontName="Crimson-I", fontSize=15, leading=20, textColor=colors.HexColor("#3A4756"))
        p = Paragraph("Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems", ts3)
        _, h = p.wrap(tw * 0.85, 200); y -= h + 8; p.drawOn(c, x0, y)
        c.setFillColor(TEAL); c.rect(x0, y - 0.7 * cm, 2.2 * cm, 0.12 * cm, fill=1, stroke=0)
        ky = y - 2.0 * cm
        for k, v in (("Research area", "LLM multi-agent systems  \u00b7  failure attribution  \u00b7  cost-aware inference"),
                     ("Research questions", "RQ1 step scorer  \u00b7  RQ2 cost\u2013accuracy escalation (main)  \u00b7  RQ3 repair vs re-run"),
                     ("Target venue", "Transactions on Machine Learning Research (TMLR)")):
            c.setFillColor(GREY); c.setFont("Fira-SB", 8); c.drawString(x0, ky, k.upper())
            c.setFillColor(colors.HexColor("#1E2833")); c.setFont("Fira", 9.2); c.drawString(x0 + 3.6 * cm, ky, v)
            ky -= 0.6 * cm

        def block(yy, label, rows):
            c.setFillColor(GREY); c.setFont("Fira-SB", 8.5); c.drawString(x0, yy, label)
            yy -= 0.65 * cm
            for name, meta in rows:
                c.setFillColor(colors.HexColor("#1E2833")); c.setFont("Crimson-SB", 14); c.drawString(x0, yy, name)
                c.setFillColor(GREY); c.setFont("Fira", 9); c.drawRightString(x1, yy + 1, meta)
                c.setStrokeColor(colors.HexColor("#DDE3EA")); c.setLineWidth(0.5); c.line(x0, yy - 6, x1, yy - 6)
                yy -= 0.85 * cm
            return yy
        yy = block(11.6 * cm, "SUBMITTED BY", [("Muhammad Rehman Ayoub", "Roll No. 236132  ·  Principal investigator"),
                                                 ("Umair Saddiqui", "Roll No. 236134  ·  Research assistant")])
        block(yy - 0.5 * cm, "SUPERVISED BY", [("Sir Tahir Abdullah", "Department of Computer Science, GCUF")])
        c.setFillColor(colors.HexColor("#3A4756")); c.setFont("Crimson-I", 10.5)
        c.drawString(x0, 4.3 * cm, "A proposal submitted in partial fulfilment of the requirements for the degree of")
        c.drawString(x0, 3.8 * cm, "Bachelor of Science in Computer Science (Session 2023–2027)")
        c.setStrokeColor(NAVY); c.setLineWidth(0.8); c.line(x0, 3.1 * cm, x1, 3.1 * cm)
        c.setFillColor(NAVY); c.setFont("Fira-SB", 9); c.drawString(x0, 2.5 * cm, "December 2026")
        c.setFillColor(GREY); c.setFont("Fira", 8.5)
        c.drawRightString(x1, 2.5 * cm, "github.com/Rehman-ayoub333/Agent-Doctor")

    def deco(c, d):
        if d.page == 1:
            cover(c)
            return
        c.setStrokeColor(colors.HexColor("#C5CDD6")); c.setLineWidth(0.5)
        c.line(2.2 * cm, A4[1] - 1.35 * cm, A4[0] - 2.2 * cm, A4[1] - 1.35 * cm)
        c.line(2.2 * cm, 1.45 * cm, A4[0] - 2.2 * cm, 1.45 * cm)
        c.setFont("Fira", 7.6); c.setFillColor(GREY)
        c.drawString(2.2 * cm, A4[1] - 1.15 * cm, "AgentDoctor  ·  Research Proposal")
        c.drawRightString(A4[0] - 2.2 * cm, A4[1] - 1.15 * cm, "GCU Faisalabad  ·  Department of Computer Science")
        c.drawString(2.2 * cm, 1.0 * cm, "M. R. Ayoub & U. Saddiqui  ·  Supervisor: Sir Tahir Abdullah")
        c.setFont("Fira-SB", 8); c.setFillColor(NAVY)
        c.drawRightString(A4[0] - 2.2 * cm, 1.0 * cm, str(d.page))

    SimpleDocTemplate(path, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.0 * cm,
                      bottomMargin=2.0 * cm, title="AgentDoctor - Research Proposal",
                      author="Muhammad Rehman Ayoub, Umair Saddiqui").build(s, onFirstPage=deco, onLaterPages=deco)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "AgentDoctor_Research_Proposal.pdf")
