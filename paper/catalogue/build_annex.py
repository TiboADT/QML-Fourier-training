"""Portrait (US letter) version of the circuit-catalogue annex, sized to be
appended to the article with \\includepdf. One vector panel per generic-ansatz code
(4 qubits, one period of the repetition pattern + closing layer), one
connectivity diagram per structure, and annex_circuits.tex that arranges them
by connectivity / structure (rows: two-qubit gate, columns: rotation).

Gate content comes from generic_ansatz.py (decode, entangling_pairs, and the
same control/target convention as build()), so the annex cannot drift from the
code. Only matplotlib is needed.

    python build_annex.py                     # from anywhere; reads ../codes.txt
    cd <this folder> && pdflatex annex_circuits.tex   (twice)
"""
from __future__ import annotations

import sys
import types

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

try:
    import pennylane  # noqa: F401
except ImportError:
    stub = types.ModuleType("pennylane")
    for _n in ("CNOT", "CZ", "CRX", "CRY", "CRZ", "RX", "RY", "RZ", "Rot"):
        setattr(stub, _n, _n)
    sys.modules["pennylane"] = stub
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_up(name, start=HERE):
    """First directory at or above `start` containing `name` (so the script keeps
    working wherever it sits under Circuits_training/)."""
    d = start
    while True:
        if os.path.exists(os.path.join(d, name)):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            raise FileNotFoundError(f"{name} not found in {start} or any parent directory")
        d = parent


sys.path.insert(0, _find_up("generic_ansatz.py"))  # Circuits_training/
import generic_ansatz as ga

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "cmr10"          # Computer Modern, as in the article
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"
N = 4                     # qubits drawn
U = 0.185                 # inches per column / wire spacing (same scale everywhere)
ROT = {1: ["RY"], 2: ["RX", "RZ"], 3: ["Rot"]}
FIXED = {0: "CNOT", 1: "CZ"}
PARAM = {0: "RX", 1: "RY", 2: "RZ"}
C_ROT, C_ENT, C_CLOSE = "#dbe9f6", "#fbe3c8", "#dcefdc"
E_ROT, E_ENT, E_CLOSE = "#3a78b5", "#c9731c", "#3d8b3d"
SIM = {20000: 1, 21010: 2, 21022: 3, 21020: 4, 22022: 5, 22020: 6, 21122: 7,
       21120: 8, 11411: 10, 21110: 11, 21111: 12, 11322: 13, 11320: 14,
       11310: 15, 21222: 16, 21220: 17, 21422: 18, 21420: 19}
STRUCT = {0: "Sequential chain", 1: "Brickwall", 2: "Double brickwall",
          3: "Circular, alternating", 4: "Circular"}


def period(spec):
    if spec.connectivity == 0:
        return 0
    return 2 if spec.connectivity == 1 and spec.structure in (1, 3) else 1


def schedule(gates):
    cols, last = [], {}
    for g in gates:
        span = range(min(g[1]), max(g[1]) + 1)
        c = max((last.get(w, -1) for w in span), default=-1) + 1
        while len(cols) <= c:
            cols.append([])
        cols[c].append(g)
        for w in span:
            last[w] = c
    return cols


def segments(code):
    spec = ga.decode(code)
    rot = ROT[spec.rotation]
    segs = []
    for rep in range(period(spec)):
        pairs = ga.entangling_pairs(spec, N, rep)
        touched = sorted({w for p in pairs for w in p})
        segs.append(("rot", [[("rot", (w,), l) for w in touched] for l in rot]))
        swap = not (spec.structure == 3 and rep % 2 == 1)
        ent = []
        for (w0, w1) in pairs:
            if spec.gate_class == 1:
                ent.append(("fixed", (w0, w1), FIXED[spec.gate]))
            else:
                c, t = (w1, w0) if swap else (w0, w1)
                ent.append(("param", (c, t), PARAM[spec.gate]))
        segs.append(("ent", schedule(ent)))
    segs.append(("close", [[("rot", (w,), l) for w in range(N)] for l in rot]))
    return segs


GAP = 0.3
WIDE = 14.0   # panels wider than this (in units) use the two-column layout


def width_units(code):
    segs = segments(code)
    return sum(len(c) for _, c in segs) + GAP * (len(segs) - 1) + 1.1


def draw_panel(code, path, u=U):
    segs = segments(code)
    w_units = width_units(code)
    fig = plt.figure(figsize=((w_units + 0.5) * u, (N + 0.16) * u))
    ax = fig.add_axes([0, 0, 1, 1])
    y = lambda w: N - 1 - w
    k = u / 0.185
    lw_box, lw_wire, fs = 0.9 * k, 0.6 * k, max(4.0, 5.6 * k)
    bw = 0.76

    def box(x, w, t):
        bx = bw * 1.2 if len(t) > 2 else bw      # room for "Rot"
        ax.add_patch(FancyBboxPatch((x - bx / 2, y(w) - bw / 2), bx, bw,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="white", ec="black", lw=lw_box, zorder=3))
        ax.text(x, y(w), t, ha="center", va="center", fontsize=fs, zorder=4)

    def dot(x, w):
        ax.add_patch(Circle((x, y(w)), 0.11, fc="black", ec="none", zorder=4))

    def oplus(x, w):
        r = 0.24
        ax.add_patch(Circle((x, y(w)), r, fc="white", ec="black", lw=lw_wire, zorder=3))
        ax.plot([x - r, x + r], [y(w)] * 2, c="black", lw=lw_wire, zorder=4)
        ax.plot([x, x], [y(w) - r, y(w) + r], c="black", lw=lw_wire, zorder=4)

    x = 1.1 + 0.5
    for kind, cols in segs:
        x0 = x - 0.5
        for col in cols:
            for g, ws, lab in col:
                if g == "rot":
                    box(x, ws[0], lab)
                else:
                    c, t = ws
                    ax.plot([x, x], [y(c), y(t)], c="black", lw=lw_wire, zorder=2)
                    dot(x, c)
                    if g == "fixed":
                        oplus(x, t) if lab == "CNOT" else dot(x, t)
                    else:
                        box(x, t, lab)
            x += 1
        fc, ec = {"rot": (C_ROT, E_ROT), "ent": (C_ENT, E_ENT), "close": (C_CLOSE, E_CLOSE)}[kind]
        ax.add_patch(Rectangle((x0 + 0.04, -0.5), (x - 0.5) - x0 - 0.08, N,
                               fc=fc, ec=ec, lw=0.4, zorder=0))
        x += GAP
    for w in range(N):
        ax.plot([0.75, x - GAP - 0.4], [y(w)] * 2, c="black", lw=lw_wire, zorder=1)
        ax.text(0.4, y(w), str(w), ha="center", va="center", fontsize=fs, color="#444444")
    ax.set_xlim(0, w_units + 0.5)
    ax.set_ylim(-0.58, N - 0.42)
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def draw_graph(kind, path, edge_sets, labels=None, ring=False, numbered=True):
    """edge_sets: list of edge lists, drawn side by side (e.g. even / odd reps)."""
    k = len(edge_sets)
    fig, axes = plt.subplots(1, k, figsize=(1.45 * k, 1.0))
    axes = [axes] if k == 1 else list(axes)
    import math
    if ring:
        pos = {i: (math.cos(math.pi / 2 - 2 * math.pi * i / N), math.sin(math.pi / 2 - 2 * math.pi * i / N)) for i in range(N)}
    else:
        pos = {i: (-1.35 + 0.9 * i, 0) for i in range(N)}
    for a, edges, lab in zip(axes, edge_sets, labels or [None] * k):
        for idx, (i, j) in enumerate(edges):
            (x1, y1), (x2, y2) = pos[i], pos[j]
            if not ring and abs(i - j) > 1:     # chain layout: arc for long edges
                xm, ym = (x1 + x2) / 2, 0.35 * abs(i - j)
                import numpy as np
                t = np.linspace(0, 1, 30)
                a.plot((1 - t) ** 2 * x1 + 2 * t * (1 - t) * xm + t ** 2 * x2,
                       2 * t * (1 - t) * ym * 2, c=E_ENT, lw=1.3, zorder=1)
            else:
                a.plot([x1, x2], [y1, y2], c=E_ENT, lw=1.6, zorder=1)
            if numbered:
                a.text((x1 + x2) / 2, (y1 + y2) / 2 + (0.13 if not ring else 0), str(idx + 1),
                       fontsize=6, ha="center", va="center", color="#7a4a10",
                       bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="none"), zorder=3)
        for i, (px, py) in pos.items():
            a.add_patch(Circle((px, py), 0.17, fc="white", ec="black", lw=0.9, zorder=2))
            a.text(px, py, str(i), fontsize=7, ha="center", va="center", zorder=3)
        if lab:
            a.set_title(lab, fontsize=7, pad=2)
        a.set_aspect("equal")
        a.set_xlim(-1.55, 1.55)
        a.set_ylim(-1.3 if ring else -0.35, 1.3 if ring else 0.55)
        a.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main(codes_file):
    codes = [int(l.split()[0]) for l in open(codes_file) if l.strip()]
    os.makedirs("figs", exist_ok=True)
    groups = {}
    for c in codes:
        groups.setdefault(str(c)[1:3], []).append(c)
    for key, cs in groups.items():
        wmax = max(width_units(c) + 0.5 for c in cs)
        if key == "00":
            u = 0.30
        else:
            u = min(0.21, 2.08 / wmax)      # three-column layout; wide groups are drawn smaller
        for c in cs:
            draw_panel(c, f"figs/c{c}.pdf", u)
    # connectivity diagrams, from the code's own pair lists
    S = lambda s: ga.decode(int(f"21{s}10"))
    draw_graph("s0", "figs/g_s0.pdf", [ga.entangling_pairs(S(0), N, 0)])
    draw_graph("s1", "figs/g_s1.pdf", [ga.entangling_pairs(S(1), N, 0), ga.entangling_pairs(S(1), N, 1)],
               labels=["even repetitions", "odd repetitions"])
    draw_graph("s2", "figs/g_s2.pdf", [ga.entangling_pairs(S(2), N, 0)])
    draw_graph("s3", "figs/g_s3.pdf", [ga.entangling_pairs(S(3), N, 0), ga.entangling_pairs(S(3), N, 1)],
               labels=["even repetitions", "odd repetitions"], ring=True)
    draw_graph("s4", "figs/g_s4.pdf", [ga.entangling_pairs(S(4), N, 0)], ring=True)
    a2a = sorted({tuple(sorted(p)) for p in ga.entangling_pairs(ga.decode(22010), N, 0)})
    draw_graph("a2a", "figs/g_a2a.pdf", [a2a], ring=True, numbered=False)
    write_tex(codes)


def cell(code, label=""):
    spec = ga.decode(code)
    tags = []
    if code in SIM:
        tags.append(rf"$\approx$\,S{SIM[code]}")
    real = spec.rotation == 1 and (spec.gate_class == 1 or
                                         (spec.gate_class == 2 and spec.gate == 1))
    if real and spec.connectivity != 0:
        tags.append(r"$\mathbb{R}$")
    if spec.connectivity == 0:
        tags.append(r"$\mathbb{R}$" if spec.rotation == 1 else "")
    if spec.connectivity == 2 and spec.gate_class == 1 and spec.gate == 1:
        tags.append(r"$\varnothing$")
    if spec.connectivity == 1 and spec.structure == 3 and spec.gate_class == 1 and spec.gate == 1:
        tags.append(rf"$\equiv$\,{spec.rotation}1411")
    tag = r"\,\textperiodcentered\,".join(t for t in tags if t)
    return (rf"\begin{{tabular}}[c]{{@{{}}c@{{}}}}\includegraphics{{figs/c{code}.pdf}}\\[-1pt]"
            rf"{{\scriptsize\texttt{{{code}}}{label}{(r'\;' + tag) if tag else ''}}}\end{{tabular}}")


GATE_ROWS = [(1, 0, "CNOT"), (1, 1, "CZ"), (2, 0, "CRX"), (2, 1, "CRY"), (2, 2, "CRZ")]
ROT_COLS = [(1, r"$R_Y$"), (2, r"$R_X R_Z$"), (3, r"$R_Z R_Y R_Z$")]


def grid2(prefix_topo, s, codes):
    """Two-column layout for wide panels: cells in gate-major order,
    each captioned with its gate and rotation layer."""
    cells = []
    for g, k, name in GATE_ROWS:
        for a, lab in ROT_COLS:
            code = int(f"{a}{prefix_topo}{s}{g}{k}")
            if code in codes:
                cells.append(cell(code, rf"\;--\;{name}, {lab}"))
    rows = []
    for i in range(0, len(cells), 2):
        pair = cells[i:i + 2] + ([""] if len(cells[i:i + 2]) == 1 else [])
        rows.append(" & ".join(pair) + r" \\[8pt]")
    return ("\\begin{center}\\begin{tabular}{@{}*{2}{>{\\centering\\arraybackslash}m{8.6cm}}@{}}\\toprule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{center}")


def any_wide(prefix_topo, s, codes):
    cs = [c for c in codes if str(c)[1:3] == f"{prefix_topo}{s}"]
    return max(width_units(c) + 0.5 for c in cs) > WIDE


def grid(prefix_topo, s, codes):
    rows = []
    for g, k, name in GATE_ROWS:
        cells = []
        for a, _ in ROT_COLS:
            code = int(f"{a}{prefix_topo}{s}{g}{k}")
            cells.append(cell(code) if code in codes else "--")
        rows.append(rf"\textbf{{{name}}} & " + " & ".join(cells) + r" \\[6pt]")
    head = r" & " + " & ".join(rf"{lab}" for _, lab in ROT_COLS) + r" \\ \midrule"
    return ("\\begin{center}\\begin{tabular}{@{}>{\\small}m{1.15cm}@{\\hspace{2pt}}*{3}{>{\\centering\\arraybackslash}m{5.25cm}}@{}}\\toprule\n" + head + "\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{center}")


DESC = {
    0: r"Pairs $(0,1),(1,2),(2,3)$ applied in this order in every repetition.",
    1: r"Pairs $(2i,2i{+}1)$ on even repetitions and $(2i{+}1,2i{+}2)$ on odd ones; "
       r"qubits idle in a repetition are not rotated in it (qubits 0 and 3 on odd repetitions).",
    2: r"Both brickwall pair sets in every repetition, even pairs first; the wiring does not alternate.",
    3: r"The ring $(0,1),(1,2),(2,3),(3,0)$ on even repetitions and the same ring started at the "
       r"wrap edge on odd ones; on odd repetitions controlled rotations keep the orientation "
       r"$(i \to j)$ instead of $(j \to i)$, reproducing circuits 13--14 of Sim et al.",
    4: r"The ring $(0,1),(1,2),(2,3),(3,0)$, in this order, in every repetition.",
}


def overview_rows(codes):
    rows = []
    groups = ([("None", "--", "a0000", "00")]
              + [("Local", STRUCT[s], f"a1{s}gk", f"1{s}") for s in range(5)]
              + [("All-to-all", "all ordered pairs", "a20gk", "20")])
    for conn, struct, pat, key in groups:
        cs = sorted(c for c in codes if str(c)[1:3] == key)
        if key == "00":
            per, ng = "--", "0"
        else:
            spec = ga.decode(int(f"2{key}10"))
            p = period(spec)
            per = str(p)
            ng = " / ".join(str(len(ga.entangling_pairs(spec, N, r))) for r in range(p))
        sims = ", ".join(str(SIM[c]) for c in sorted((c for c in cs if c in SIM), key=SIM.get))
        rows.append(rf"{conn} & {struct} & \texttt{{{pat.replace('gk', 'kg')}}} & {per} & {ng} & "
                    rf"{len(cs)} (p.\,\pageref{{grp:{key}}}) & {sims or '--'} \\")
    return "\n".join(rows) + "\n"


def write_tex(codes):
    codes = set(codes)
    out = [r"""\documentclass[10pt]{article}
\usepackage[letterpaper,margin=1.8cm]{geometry}
\usepackage{graphicx,booktabs,array,amssymb,xcolor}

\pagestyle{plain}
\setlength{\tabcolsep}{4pt}

\definecolor{crot}{HTML}{dbe9f6}\definecolor{cent}{HTML}{fbe3c8}\definecolor{cclose}{HTML}{dcefdc}
\definecolor{erot}{HTML}{3a78b5}\definecolor{eent}{HTML}{c9731c}\definecolor{eclose}{HTML}{3d8b3d}
\newcommand{\swatch}[2]{\fcolorbox{#2}{#1}{\rule{0pt}{5pt}\rule{9pt}{0pt}}}
\begin{document}
\section*{Appendix: catalogue of the generic ansätze}

Every ansatz is identified by a five-digit code $a\,c\,s\,k\,g$: rotation angles per qubit ($a$),
connectivity ($c$), structure ($s$, local connectivity only), entangling-gate class ($k$) and gate ($g$),
as defined in the code table of the main text.
The """ + str(len(codes)) + r""" codes below are all the canonical codes, drawn on $n=4$ qubits (gate counts in the overview are for $n=4$).
Each panel shows one period of the repetition pattern --- one repetition, or two for the alternating
structures (brickwall and circular, alternating) --- followed by the closing rotation layer:
\swatch{crot}{erot}~rotation layer, \swatch{cent}{eent}~entangling layer,
\swatch{cclose}{eclose}~closing rotation layer. Circuits are grouped by connectivity and structure;
within a group, rows give the entangling gate and columns the rotation layer.
Controlled rotations act with control $j$ and target $i$ on a listed pair $(i,j)$; fixed gates use $i$ as control.

\smallskip
\noindent Markers: $\approx$\,S$k$ --- closest code to circuit $k$ of Sim et al.\ (see the correspondence table
in the main text); $\mathbb{R}$ --- every gate is real, so the ansatz generates only orthogonal matrices and
$\mathcal{F}^{(2)} \geq 3$ at any depth; $\varnothing$ --- the entangling layer reduces to the identity (see the all-to-all page); $\equiv$\,code --- identical to that ansatz: CZ gates are diagonal and commute, so the order in which the ring is traversed is irrelevant and the circular-alternating and circular structures coincide.

\subsection*{Overview}
\begin{center}\footnotesize
\begin{tabular}{@{}llccccl@{}}\toprule
Connectivity & Structure & Code & Period & 2q gates / rep. & Codes & Sim et al. \\ \midrule
""" + overview_rows(codes) + r"""\bottomrule\end{tabular}\end{center}

\subsection*{No entanglement}\label{grp:00}
\begin{center}\begin{tabular}{ccc}"""]
    out.append(" & ".join(cell(c) for c in (10000, 20000, 30000) if c in codes) + r"\\")
    out.append(r"""\end{tabular}\end{center}
Without connectivity the ansatz reduces to its closing rotation layer, whatever the number of repetitions.
\clearpage""")
    for s in range(5):
        out.append(rf"\subsection*{{Local connectivity --- {STRUCT[s]} ($c=1$, $s={s}$)}}\label{{grp:1{s}}}")
        out.append(rf"\noindent\begin{{minipage}}[c]{{0.36\linewidth}}\centering\includegraphics{{figs/g_s{s}.pdf}}\end{{minipage}}\hfill"
                   rf"\begin{{minipage}}[c]{{0.60\linewidth}}\small {DESC[s]} Numbers on the edges give the order in which the gates are applied.\end{{minipage}}")
        out.append(grid(1, s, codes))
        out.append(r"\clearpage")
    out.append(r"\subsection*{All-to-all connectivity ($c=2$)}\label{grp:20}")
    out.append(r"\noindent\begin{minipage}[c]{0.36\linewidth}\centering\includegraphics{figs/g_a2a.pdf}\end{minipage}\hfill"
               r"\begin{minipage}[c]{0.60\linewidth}\small Every ordered pair $(i,j)$ with $i\neq j$, i.e.\ $n(n-1)=12$ "
               r"two-qubit gates per repetition on 4 qubits, so both orientations of every edge are used. "
               r"Controlled rotations are grouped by target qubit and fixed gates by control qubit. "
               r"$\varnothing$: CZ is symmetric and diagonal, so the 12 CZ gates of a repetition commute and cancel in pairs: "
               r"the entangling layer is the identity and these three ansätze create no entanglement.\end{minipage}")
    out.append(grid(2, 0, codes))
    out.append(r"\end{document}")
    open("annex_circuits.tex", "w").write("\n".join(out))


if __name__ == "__main__":
    # codes file: argument if given, else the shared codes.txt found above this script;
    # figures and .tex are always written next to this script.
    codes = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(_find_up("codes.txt"), "codes.txt")
    os.chdir(HERE)
    main(codes)
