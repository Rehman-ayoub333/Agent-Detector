"""Figures for the AgentDoctor research proposal (reportlab vector drawings)."""
import math
from reportlab.lib import colors
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon, Circle, PolyLine

NAVY = colors.HexColor("#1B2F4B")
TEAL = colors.HexColor("#1F7A6E")
TEAL_L = colors.HexColor("#E6F2EF")
PURP = colors.HexColor("#5B3A8C")
PURP_L = colors.HexColor("#F0EBF7")
AMBER = colors.HexColor("#B7791F")
AMBER_L = colors.HexColor("#FBF3E4")
INK = colors.HexColor("#25303B")
MUTED = colors.HexColor("#6B7785")
LINE = colors.HexColor("#C5CDD6")
PAPER = colors.HexColor("#F6F8FA")
SANS, SANS_B, SANS_SB = "Fira", "Fira-B", "Fira-SB"


def _arrow(d, pts, color=INK, w=1.1, dash=None, head=5.5):
    flat = [c for p in pts for c in p]
    pl = PolyLine(flat, strokeColor=color, strokeWidth=w)
    if dash:
        pl.strokeDashArray = dash
    d.add(pl)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    a = math.atan2(y2 - y1, x2 - x1)
    l, s = head, head * 0.55
    p1 = (x2 - l * math.cos(a) + s * math.sin(a), y2 - l * math.sin(a) - s * math.cos(a))
    p2 = (x2 - l * math.cos(a) - s * math.sin(a), y2 - l * math.sin(a) + s * math.cos(a))
    d.add(Polygon([x2, y2, *p1, *p2], fillColor=color, strokeColor=color, strokeWidth=0.5))


def _text(d, x, y, t, size=7.2, font=None, color=INK, anchor="middle"):
    d.add(String(x, y, t, fontName=font or SANS, fontSize=size, fillColor=color, textAnchor=anchor))


def _card(d, x, y, w, h, title, lines, accent, num=None, tint=colors.white):
    """Card with a coloured header bar. (x, y) = bottom-left."""
    d.add(Rect(x + 1.2, y - 1.2, w, h, rx=4, ry=4, fillColor=colors.HexColor("#E3E8EE"), strokeColor=None))
    d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=tint, strokeColor=accent, strokeWidth=0.9))
    hh = 17
    d.add(Rect(x, y + h - hh, w, hh, rx=4, ry=4, fillColor=accent, strokeColor=accent))
    d.add(Rect(x, y + h - hh, w, 5, fillColor=accent, strokeColor=accent))
    _text(d, x + w / 2 + (6 if num else 0), y + h - 12, title, 7.8, SANS_B, colors.white)
    if num is not None:
        d.add(Circle(x + 10, y + h - 8.5, 6, fillColor=colors.white, strokeColor=None))
        _text(d, x + 10, y + h - 11.2, str(num), 7.2, SANS_B, accent)
    ty = y + h - hh - 12
    for i, ln in enumerate(lines):
        _text(d, x + w / 2, ty - i * 9.4, ln, 6.9, SANS_B if i == 0 else SANS, INK if i == 0 else MUTED)


def architecture(W):
    H = 304
    d = Drawing(W, H)
    cw, ch, top, hw, hh = 80, 76, 158, 38, 38
    g = (W - 20 - 4 * cw - 2 * hw) / 4
    xs = [10, 10 + cw + g, 10 + 2 * (cw + g)]
    cx = xs[2] + cw + g + hw
    fx = cx + hw + g
    mid = top + ch / 2
    za = cx + hw + g / 2 - 3
    # zones
    d.add(Rect(0, 76, za, 184, rx=6, ry=6, fillColor=TEAL_L, strokeColor=None))
    d.add(Rect(za + 6, 76, W - za - 6, 184, rx=6, ry=6, fillColor=PURP_L, strokeColor=None))
    _text(d, 10, 248, "STAGE A  \u00b7  CHEAP SCREENING  \u00b7  runs on every failed run", 7, SANS_B, TEAL, "start")
    _text(d, za + 12, 248, "STAGE B  \u00b7  ONLY IF ESCALATED", 7, SANS_B, PURP, "start")
    # stage A cards
    _card(d, xs[0], top, cw, ch, "Failed run", ["Multi-agent log", "who did what,", "step by step"], NAVY, 1)
    _card(d, xs[1], top, cw, ch, "Step scorer", ["LightGBM ranker", "no LLM call", "top-k shortlist"], TEAL, 2)
    _card(d, xs[2], top, cw, ch, "Cheap LLM", ["gpt-oss-20b", "via Groq", "agent + step + JSON"], TEAL, 3)
    _arrow(d, [(xs[0] + cw, mid), (xs[1] - 1.5, mid)])
    _arrow(d, [(xs[1] + cw, mid), (xs[2] - 1.5, mid)])
    _arrow(d, [(xs[2] + cw, mid), (cx - hw - 1.5, mid)])
    # decision
    cy = mid
    d.add(Polygon([cx, cy + hh, cx + hw, cy, cx, cy - hh, cx - hw, cy], fillColor=AMBER_L, strokeColor=AMBER,
                  strokeWidth=1.1))
    _text(d, cx, cy + 8, "Escalation", 7.4, SANS_B, AMBER)
    _text(d, cx, cy - 0.5, "policy", 7.4, SANS_B, AMBER)
    _text(d, cx, cy - 10, "P(correct) \u2265 \u03c4", 6.4, SANS, INK)
    d.add(Circle(cx, cy + hh + 1, 6, fillColor=AMBER, strokeColor=colors.white, strokeWidth=1))
    _text(d, cx, cy + hh - 1.6, "4", 7, SANS_B, colors.white)
    # final + strong
    _card(d, fx, top, cw, ch, "Diagnosis", ["guilty agent", "decisive step", "reason + cost"], NAVY, 6)
    _arrow(d, [(cx + hw, cy), (fx - 1.5, cy)], TEAL, 1.3)
    _text(d, (cx + hw + fx) / 2, cy + 5, "YES", 6.6, SANS_B, TEAL)
    sy, sh = 82, 52
    _card(d, fx, sy, cw, sh, "Strong LLM", ["Claude Sonnet 5.5", "Batch API, \u2248 7.5\u00d7 cost"], PURP, 5)
    _arrow(d, [(cx, cy - hh), (cx, sy + sh / 2), (fx - 1.5, sy + sh / 2)], PURP, 1.3)
    _text(d, cx + 4, cy - hh - 12, "NO", 6.6, SANS_B, PURP, "start")
    _arrow(d, [(fx + cw / 2, sy + sh), (fx + cw / 2, top - 1.5)], PURP, 1.3)
    # feature feed
    fy = 136
    _arrow(d, [(xs[1] + cw / 2, top), (xs[1] + cw / 2, fy), (cx - 14, fy), (cx - 14, cy - hh + 14 - 1)],
           MUTED, 0.8, dash=[2, 2], head=4.5)
    _text(d, xs[1] + cw / 2 + 6, fy - 10, "scorer margins + cheap-answer confidence = policy features", 6.1,
          SANS, MUTED, "start")
    # ledger
    d.add(Rect(0, 8, W, 54, rx=6, ry=6, fillColor=NAVY, strokeColor=None))
    _text(d, W / 2, 44, "COST LEDGER & BUDGET GUARD  (SQLite)", 8.2, SANS_B, colors.white)
    _text(d, W / 2, 30, "every call logged as tokens \u00d7 official list price  \u00b7  hard USD 20 cap in code"
          "  \u00b7  answers cached, never paid twice", 6.8, SANS, colors.HexColor("#C9D6E6"))
    _text(d, W / 2, 17, "every method is placed on a cost\u2013accuracy curve", 6.8, SANS, colors.HexColor("#C9D6E6"))
    _arrow(d, [(xs[2] + cw / 2, top), (xs[2] + cw / 2, 64)], colors.HexColor("#8C9AAB"), 0.7, dash=[1.5, 2], head=4)
    _arrow(d, [(fx + cw / 2, sy), (fx + cw / 2, 64)], colors.HexColor("#8C9AAB"), 0.7, dash=[1.5, 2], head=4)
    # frozen strip
    d.add(Rect(0, 270, W, 26, rx=6, ry=6, fillColor=colors.white, strokeColor=LINE, strokeWidth=0.8))
    _text(d, 12, 280, "FROZEN BEFORE TEST", 7, SANS_B, NAVY, "start")
    _text(d, 102, 280, "prompt v1 (13 Dec 2026)  \u00b7  step-scorer file hash  \u00b7  cascade policy \u03c4 = 0.80 "
          "(22 Dec 2026)  \u00b7  git tags", 6.8, SANS, INK, "start")
    return d


def protocol(W):
    H = 96
    d = Drawing(W, H)
    steps = [("1  Develop", ["train / val splits", "prompt-dev (30)"], TEAL),
             ("2  Freeze prompt", ["13 Dec 2026", "git tag + hash"], TEAL),
             ("3  Calibrate", ["100 runs", "\u03c4 by fixed rule"], AMBER),
             ("4  Freeze policy", ["22 Dec 2026", "git tag + hash"], AMBER),
             ("5  Open tests", ["304 held-out runs", "logged decision"], NAVY),
             ("6  Report all", ["incl. negatives", "+ leak-free view"], NAVY)]
    n = len(steps)
    gap = 6
    w = (W - gap * (n - 1)) / n
    y, h, tip = 22, 50, 9
    for i, (t, lines, c) in enumerate(steps):
        x = i * (w + gap)
        pts = [x, y, x + w - tip, y, x + w, y + h / 2, x + w - tip, y + h, x, y + h]
        if i:
            pts += [x + tip, y + h / 2]
        d.add(Polygon(pts, fillColor=c, strokeColor=None))
        _text(d, x + w / 2 + 2, y + h - 15, t, 7.3, SANS_B, colors.white)
        for j, ln in enumerate(lines):
            _text(d, x + w / 2 + 2, y + h - 28 - j * 9, ln, 6.3, SANS, colors.HexColor("#E8EEF5"))
    d.add(Line(0, 12, W, 12, strokeColor=LINE, strokeWidth=0.6))
    _text(d, W * 0.33, 2, "development data only \u2014 test labels never read", 6.6, SANS, MUTED)
    _text(d, W * 0.83, 2, "one-shot held-out evaluation", 6.6, SANS, MUTED)
    d.add(Line(W * 0.666, 8, W * 0.666, 80, strokeColor=colors.HexColor("#B3261E"), strokeWidth=0.9,
               strokeDashArray=[3, 2]))
    _text(d, W * 0.666, 84, "pre-registration line", 6.6, SANS_B, colors.HexColor("#B3261E"))
    return d


def gantt(W):
    months = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    rows = [("M1  Data, ledger, baselines", 0.3, 1.6, "done"),
            ("M2  Step scorer + LLM diagnosers", 1.35, 2.5, "now"),
            ("M3  Escalation policy (frozen 22 Dec)", 1.5, 1.75, "done"),
            ("M4  Test evaluation + analysis", 1.75, 2.95, "plan"),
            ("M5  Paper draft (gate 26 Mar)", 2.5, 4.85, "plan"),
            ("M6  RQ3 on ResearchDesk", 3.05, 4.5, "plan"),
            ("M7  Dashboard + hardening", 5.0, 6.5, "plan"),
            ("M8  Final report + defence", 6.5, 7.9, "plan")]
    lw, rh = 158, 16
    cw = (W - lw) / 8
    top = 22 + rh * len(rows)
    d = Drawing(W, top + 26)
    for i, m in enumerate(months):
        if i % 2 == 0:
            d.add(Rect(lw + i * cw, 4, cw, top - 4, fillColor=PAPER, strokeColor=None))
        _text(d, lw + i * cw + cw / 2, top + 4, m, 7.4, SANS_B, NAVY)
    _text(d, lw + cw, top + 15, "2026", 6.6, SANS, MUTED)
    _text(d, lw + 5 * cw, top + 15, "2027", 6.6, SANS, MUTED)
    col = {"done": TEAL, "now": AMBER, "plan": colors.HexColor("#8DA2BE")}
    for j, (n, a, b, st) in enumerate(rows):
        yy = top - (j + 1) * rh
        _text(d, 0, yy + 5, n, 7.3, SANS, INK, "start")
        d.add(Rect(lw + a * cw, yy + 3, (b - a) * cw, rh - 6, rx=3, ry=3, fillColor=col[st], strokeColor=None))
    for mk, label in ((4.82, "paper gate"), (7.9, "final")):
        x = lw + mk * cw
        d.add(Line(x, 4, x, top, strokeColor=colors.HexColor("#B3261E"), strokeWidth=0.8, strokeDashArray=[2, 2]))
    today = lw + 1.73 * cw
    d.add(Line(today, 4, today, top, strokeColor=NAVY, strokeWidth=0.8))
    _text(d, today + 2, 6, "today", 6.2, SANS_B, NAVY, "start")
    return d
