"""Draws the validation-graph framework figure for the paper, as SVG.

Usage: python make_figure.py <out.svg>
"""

import sys

W, H = 1600, 1040
INK, MUTED, LINE = "#1d2522", "#5b6862", "#c9d2cd"
TRUE, FALSE, UNK, GREY = "#1f7a3d", "#b3261e", "#9a6400", "#8a948f"
D, I, K = "#9a6400", "#0e6b5a", "#7a2f86"  # level colours: data, information, knowledge
FONT = "Helvetica, Arial, sans-serif"

out = []


def text(x, y, s, size=15, weight=400, fill=INK, anchor="start", italic=False):
    style = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
               f'fill="{fill}" text-anchor="{anchor}"{style}>{s}</text>')


def box(x, y, w, h, stroke=INK, fill="#ffffff", dash=None, r=8, sw=1.6):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, color=INK, dash=None, sw=1.6, head=True):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = ' marker-end="url(#a)"' if head and color == INK else (' marker-end="url(#ad)"' if head else "")
    out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" stroke-width="{sw}" fill="none"{d}{m}/>')


def curve(path, color=INK, dash=None, sw=1.6, marker="a"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="{path}" stroke="{color}" stroke-width="{sw}" fill="none"{d} marker-end="url(#{marker})"/>')


def node(x, y, w, h, title, sub, level_color, status_color, dash=None, tag=None):
    """A graph node: level colour on the left edge, status as the border and as a tag above the box."""
    box(x, y, w, h, stroke=status_color, dash=dash, sw=2.2)
    out.append(f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{level_color}"/>')
    text(x + 16, y + 21, title, 14, 600)
    text(x + 16, y + 39, sub, 12, 400, MUTED)
    if tag:
        text(x + w, y - 6, tag, 11, 700, status_color, "end")


# ---- frame and arrowheads
out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
out.append('<defs>'
           f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
           f'<marker id="ad" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{UNK}"/></marker>'
           f'<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{FALSE}"/></marker>'
           f'<marker id="ag2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{GREY}"/></marker>'
           f'<marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{K}"/></marker>'
           '</defs>')

# ---- (a) question as an experiment
text(40, 46, "(a) Question as experiment", 18, 700)
box(40, 66, 340, 82)
text(56, 92, "Question", 14, 600)
text(56, 114, "“How many kindergartens are there", 13, 400, MUTED, italic=True)
text(56, 132, "in Jurong West?”", 13, 400, MUTED, italic=True)
arrow(205, 148, 205, 178)
box(40, 180, 340, 150)
text(56, 206, "Question record", 14, 600)
for i, (k, v) in enumerate([("measure", "number of kindergartens"), ("controls", "Jurong West planning area"),
                            ("extent · time", "Singapore · now"), ("conditions", "factual / counterfactual / projected")]):
    text(56, 230 + 22 * i, k, 12, 600, MUTED)
    text(160, 230 + 22 * i, v, 12)
arrow(205, 330, 205, 360)
text(40, 386, "Purpose decides the knowledge routes", 14, 600)
cols = [("3.1", "target"), ("3.2", "condition"), ("3.3", "inference")]
purposes = [("Contemporary inference", "is … given that", ["✓", "✓", "✓"]),
            ("Prediction", "will be … given that", ["later", "✓", "✓"]),
            ("Retrodiction", "could have been … given that", ["–", "✓", "✓"]),
            ("Projection", "would be … if", ["–", "posited", "✓"]),
            ("Retrojection", "should be … so that", ["–", "–", "✓"])]
for j, (n, t) in enumerate(cols):
    text(258 + 40 * j, 408, n, 12, 700, K, "middle")
for i, (p, form, marks) in enumerate(purposes):
    y = 432 + 34 * i
    out.append(f'<line x1="40" y1="{y + 10}" x2="380" y2="{y + 10}" stroke="{LINE}"/>')
    text(40, y - 4, p, 12.5, 600)
    text(40, y + 7, form, 10.5, 400, MUTED, italic=True)
    for j, m in enumerate(marks):
        color = TRUE if m == "✓" else MUTED
        text(258 + 40 * j, y + 2, m, 11 if len(m) > 1 else 14, 700 if m == "✓" else 400, color, "middle")

# ---- (b) validation graph, in level swimlanes (the Fort Canning nearest-exit example)
ICON = {TRUE: "✓", FALSE: "✗", UNK: "?", GREY: "⊘"}


def rounded(pts, color, dash=None, sw=1.6, marker="a"):
    """An orthogonal polyline with rounded corners."""
    d = f"M{pts[0][0]},{pts[0][1]}"
    for (ax, ay), (bx, by), (cx, cy) in zip(pts, pts[1:], pts[2:]):
        r = min(8, (abs(bx - ax) + abs(by - ay)) / 2, (abs(cx - bx) + abs(cy - by)) / 2)
        sgn = lambda v: (v > 0) - (v < 0)
        ux, uy, vx, vy = sgn(bx - ax), sgn(by - ay), sgn(cx - bx), sgn(cy - by)
        d += f" L{bx - ux * r},{by - uy * r} Q{bx},{by} {bx + vx * r},{by + vy * r}"
    d += f" L{pts[-1][0]},{pts[-1][1]}"
    curve(d, color, dash, sw, marker)


def gnode(x, y, w, h, title, lines, level_color, status_color, dash=None, observed=None, inputs=None, root=False, faded=False):
    """A graph node: level colour on the left edge, status as border and icon; checks add what they measured and from where."""
    op = ' opacity="0.55"' if faded else ""
    out.append(f"<g{op}>")
    if root:
        box(x - 5, y - 5, w + 10, h + 10, stroke=FALSE, fill="none", r=12, sw=4)
        out[-1] = out[-1].replace("/>", ' stroke-opacity="0.3"/>')
        text(x, y - 10, "ROOT CAUSE", 10.5, 700, FALSE)
    box(x, y, w, h, stroke=status_color, dash=dash, sw=2)
    out.append(f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2.5" fill="{level_color}"/>')
    text(x + 13, y + 17, title, 12, 700)
    out.append(f'<circle cx="{x + w - 15}" cy="{y + 13}" r="8.5" fill="{status_color}"/>')
    text(x + w - 15, y + 17.5, ICON.get(status_color, "–") if not dash or dash != "2 4" else "…", 11, 700, "#ffffff", "middle")
    for i, ln in enumerate(lines):
        text(x + 13, y + 35 + 15 * i, ln, 12)
    if observed is not None:
        out.append(f'<line x1="{x + 10}" x2="{x + w - 10}" y1="{y + h - 30}" y2="{y + h - 30}" stroke="{LINE}"/>')
        text(x + 13, y + h - 16, observed, 10.5, 600, I if not dash else MUTED)
        text(x + 13, y + h - 4, inputs or "", 9.5, 400, MUTED)
    out.append("</g>")


text(420, 46, "(b) Validation graph", 18, 700)
PX, PW = 405, 790
box(PX, 62, PW, 758, stroke=LINE, fill="#ffffff", r=12, sw=1.2)
lanes = [(K, "K knowledge", "justified", 148, 196), (I, "I information", "answers the question", 344, 196), (D, "D data", "readable, interpretable", 540, 190)]
text(PX + 14, 112, "Answer", 13, 700)
for c, name, note, ly, lh in lanes:
    out.append(f'<rect x="{PX + 1}" y="{ly}" width="{PW - 2}" height="{lh}" fill="{c}" fill-opacity="0.06"/>')
    out.append(f'<rect x="{PX + 1}" y="{ly}" width="4" height="{lh}" fill="{c}"/>')
    out.append(f'<line x1="{PX + 1}" x2="{PX + PW - 1}" y1="{ly}" y2="{ly}" stroke="{c}" stroke-opacity="0.35"/>')
    text(PX + 14, ly + 24, name.split(" ")[0], 17, 700, c)
    text(PX + 14, ly + 42, name.split(" ")[1], 11.5, 600, c)
    text(PX + 14, ly + 57, note.replace(", ", ",<tspan x='419' dy='13'>") + ("</tspan>" if ", " in note else ""), 10, 400, MUTED)
NW, NH, CH = 172, 50, 74
C1, C2, AN, SC = 492, 702, 597, 912  # column x of claim c1, claim c2, the anchor obligation, the scope obligation
HK, CK, HI, CI, HD, CD = 170, 250, 366, 446, 562, 638  # head and check rows of each lane
cx = lambda x: x + NW / 2
# containment edges
rounded([(755, 128), (755, 138), (cx(C1), 138), (cx(C1), HK - 3)], FALSE, sw=2.2, marker="ah")
rounded([(775, 128), (775, 138), (cx(C2), 138), (cx(C2), HK - 3)], FALSE, sw=2.2, marker="ah")
rounded([(800, 128), (800, 138), (SC + NW + 22, 138), (SC + NW + 22, HI - 12), (cx(SC), HI - 12), (cx(SC), HI - 3)], GREY, sw=1.4, marker="ag2")
for x, y1, y2, c, d in [(cx(C1), HK + NH, CK - 3, GREY, "3 3"), (cx(C2), HK + NH, CK - 3, GREY, "3 3"), (cx(AN), HI + NH, CI - 3, FALSE, None),
                        (cx(SC), HI + NH, CI - 3, GREY, None), (cx(AN), HD + NH, CD - 3, GREY, None)]:
    curve(f"M{x},{y1} L{x},{y2}", c, d, 2.2 if c == FALSE else 1.4, "ah" if c == FALSE else "ag2")
# requirement edges: from the prerequisite up to what rests on it
rounded([(cx(AN), HI), (cx(AN), HK + NH / 2), (C1 + NW + 3, HK + NH / 2)], FALSE, "6 4", 2.2, "ah")
rounded([(cx(AN), HK + NH / 2), (C2 - 3, HK + NH / 2)], FALSE, "6 4", 2.2, "ah")
rounded([(cx(AN), HD), (cx(AN), 551), (AN - 18, 551), (AN - 18, HI + NH / 2), (AN - 3, HI + NH / 2)], UNK, "6 4", 1.8, "ad")
text(cx(AN) + 6, HK + NH + 22, "requires", 11, 700, FALSE)
text(AN - 24, 470, "requires", 11, 700, UNK, "end")
# nodes
gnode(640, 82, 230, 46, "Answer", ["valid for the question"], INK, UNK)
gnode(C1, HK, NW, NH, "Claim c1", ["nearest exit: Dhoby Ghaut A"], K, GREY, "6 4")
gnode(C2, HK, NW, NH, "Claim c2", ["distance about 285 m"], K, GREY, "6 4")
gnode(C1, CK, NW, CH, "Check · 3.1 target", ["re-rank the exits"], K, GREY, "6 4", "not fetched", "parks, MRT exits", faded=True)
gnode(C2, CK, NW, CH, "Check · 3.1 target", ["re-measure distance"], K, GREY, "6 4", "not fetched", "parks, MRT exits", faded=True)
gnode(AN, HI, NW, NH, "Obligation", ["one map point, or disclosed"], I, FALSE)
gnode(SC, HI, NW, NH, "Obligation", ["straight-line reading"], I, TRUE)
gnode(AN, CI, NW, CH, "Check", ["official points agree?"], I, FALSE, None, "pin→FC B · park→DG A", "attractions, parks, exits", root=True)
gnode(SC, CI, NW, CH, "Check", ["says straight line"], I, TRUE, None, "stated in answer", "answer text")
gnode(AN, HD, NW, NH, "Obligation", ["anchor is one record"], D, TRUE)
gnode(AN, CD, NW, CH, "Check", ["record readable"], D, TRUE, None, "1 record", "parks")
# roles and operators, in the free corner of the data lane
text(820, 566, "Roles and operators", 12.5, 700)
for i, (c, dash, label) in enumerate([(FALSE, None, "diagnostic: reported, not counted"), (GREY, "2 4", "deferred: target observable later"),
                                      (INK, None, "inner nodes: ∀ = Kleene ∧ · ∃ = ∨ · ¬")]):
    y = 580 + 24 * i
    box(820, y, 22, 14, stroke=c, dash=dash, r=4, sw=2)
    text(850, y + 12, label, 11.5)
# legend
y5 = 746
for x, c, label, dash in [(420, TRUE, "✓ TRUE", None), (510, FALSE, "✗ FALSE", None), (605, UNK, "? UNKNOWN: no evidence", None),
                          (800, GREY, "BLOCKED: requirement not TRUE", "6 4")]:
    box(x, y5, 22, 14, stroke=c, dash=dash, r=4, sw=2)
    text(x + 30, y5 + 12, label, 11.5)
curve(f"M420,{y5 + 38} L452,{y5 + 38}", GREY, None, 1.4, "ag2"); text(460, y5 + 42, "contains", 11.5)
curve(f"M540,{y5 + 38} L572,{y5 + 38}", UNK, "6 4", 1.8, "ad"); text(580, y5 + 42, "requires (prerequisite → dependent)", 11.5)
curve(f"M800,{y5 + 38} L832,{y5 + 38}", FALSE, None, 2.2, "ah"); text(840, y5 + 42, "path from root cause to the answer", 11.5)
text(420, y5 + 64, "Check boxes show what the evidence measured and which data it read.", 11.5, 400, MUTED)

# ---- (c) evidence and loop
text(1230, 46, "(c) Evidence and revision", 18, 700)
box(1230, 70, 330, 132)
text(1246, 96, "Evidence service (Data Agent)", 14, 600)
text(1246, 120, "replay the DataRef a claim cites", 12.5, 400, MUTED)
text(1246, 140, "run the validator's own queries", 12.5, 400, MUTED)
text(1246, 160, "re-run cited experiments", 12.5, 400, MUTED)
text(1246, 186, "only for the checks the graph reaches", 12.5, 600, K)
curve("M1230,180 C 1212,180 1212,375 1180,375", K, None, 1.6, "ag")
box(1230, 240, 330, 150)
text(1246, 266, "Validation report", 14, 600)
for i, s_ in enumerate(["verdict per claim", "root causes, by level and route", "evidence requests for UNKNOWN",
                        "the evaluated graph"]):
    text(1246, 292 + 22 * i, "· " + s_, 12.5, 400, MUTED)
arrow(1195, 315, 1228, 315)
box(1230, 430, 330, 112)
text(1246, 456, "Answering Agent revises", 14, 600)
text(1246, 480, "D: re-read data · I: change indicator", 12.5, 400, MUTED)
text(1246, 500, "K: add evidence, or narrow the claim", 12.5, 400, MUTED)
text(1246, 520, "to what the evidence measures", 12.5, 400, MUTED)
arrow(1395, 390, 1395, 428)
curve("M1395,542 L1395,630 L1197,630", INK, "6 4", 1.4)
text(1300, 622, "revised answer, reviewed again", 12, 600, INK, "middle")
text(1395, 654, "Stop: passed · no new evidence and same", 12, 400, MUTED, "middle")
text(1395, 672, "issues · round limit → human review", 12, 400, MUTED, "middle")

# ---- footer
out.append(f'<line x1="40" y1="846" x2="1560" y2="846" stroke="{LINE}"/>')
text(40, 876, "Obligations come from the question, claims from the answer, and atomic checks are the leaves. Inner nodes join children with "
     "Kleene AND (∀), OR (∃) or NOT;", 13, 400, MUTED)
text(40, 898, "a node whose requirement is not TRUE is BLOCKED, so its evidence is never fetched and the report names the requirement as root cause. "
     "Diagnostic and deferred", 13, 400, MUTED)
text(40, 920, "nodes are reported but not counted. Routes 3.1–3.3 follow Scheider and Verstegen (COSIT 2024, §4); "
     "the example is a nearest-exit question whose place has two official map points.", 13, 400, MUTED)

svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H - 90}" width="{W}" height="{H - 90}">' + "".join(out) + "</svg>"
open(sys.argv[1], "w", encoding="utf-8").write(svg)
