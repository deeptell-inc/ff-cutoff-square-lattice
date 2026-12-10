"""Figures 1-5 of the manuscript (vector PDF, one file per figure).

    python make_figures.py        # checks every plotted number against its source file, then writes fig1.pdf .. fig5.pdf

Every number drawn here is checked against a results file of the parent directory (check_sources), derived from
such checked data (Fig. 1), or recomputed (the generic series of Fig. 3); the only exception is the classical chain
cutoff d + 1, which is a theorem. Schematic panels use only exact combinatorial data.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- data (checked in check_sources)
CLASSICAL = {2: 3, 3: 4, 4: 6}                    # lattice cutoff, interactions diagonal in a product basis
D_INT = [3, 6, 10, 14, 16, 17, 17, 16, 14, 11, 7, 3, 1, 0]     # exact over Q
D_P13 = [3, 6, 10, 14, 16, 12, 7, 6, 5, 4, 3, 2, 1, 0]         # product path of 13 rays, modulo a prime
D_P11 = [3, 6, 9, 9, 7, 6, 5, 4, 3, 2, 1, 0]                   # product path of 11 rays, modulo a prime
STRIP14 = [8, 32, 72, 96, 72, 48, 24, 14, 12, 10, 8, 6, 4, 2, 0]            # modulo 11
STRIP16 = [8, 32, 72, 96, 72, 52, 32, 20, 16, 14, 12, 10, 8, 6, 4, 2, 0]    # modulo 17
ON16, ROWS16 = [0, 2, 3, 5, 8, 10, 11, 13, 16], ((-2, 13), (2, 17))         # positions on the line; rows A, B
ON14, ROWS14 = [0, 2, 3, 5, 8, 10, 11, 13], ((-2, 11), (2, 15))
QUBIT_KERNEL = [2, 1, 0]                                                     # L = 2, 3, 4


def check_sources():
    def has(name, text):
        assert text in (ROOT / name).read_text(), (name, text)

    has("qutrit_long_paths_output.txt", str(D_INT))
    has("qutrit_long_paths_output.txt", str(D_P13))
    has("qutrit_long_paths_output.txt", str(D_P11))
    has("qutrit_2d_round2_output.txt", str(STRIP14))
    has("certificates_data.md", str(STRIP16))
    has("certificates_data.md", "positions 0, 2, 3, 5, 8, 10, 11, 13, 16 lie on l")
    has("certificates_data.md", "0, 2, 3, 5, 8, 10, 11, 13 lie on l")
    has("e1_check_output.txt", "kernel dim at L=2,3,4: [2, 1, 0]")
    out = (ROOT / "classical_d4_output.txt").read_text()
    for d, c in CLASSICAL.items():
        assert f"classical cutoff = {c}" in out, d
    for on, (a, b) in ((ON16, ROWS16), (ON14, ROWS14)):    # every column has a ray on the line
        width = a[1] - a[0] + 1
        assert b[1] - b[0] + 1 == width
        assert all(a[0] + j in on or b[0] + j in on for j in range(width)), on
    import qudit_chain_probe as q
    generic = q.dims_mod(np.random.default_rng(0).integers(-3, 4, size=(3, 9)), 3)
    assert generic == [3, 6, 9, 9, 0], generic
    return generic


# ---------------------------------------------------------------- style
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#1a1a19", "#77766f"
ONE, TWO = 3.37, 6.69          # column widths in inches
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3,
    "ytick.major.size": 3, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "lines.linewidth": 1.2, "lines.markersize": 4.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(HERE / name)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1
def lattice(ax, x0, y0, n, step, color, lw=0.6, ms=2.2):
    for i in range(n):
        ax.plot([x0, x0 + (n - 1) * step], [y0 + i * step] * 2, color=color, lw=lw, zorder=1)
        ax.plot([x0 + i * step] * 2, [y0, y0 + (n - 1) * step], color=color, lw=lw, zorder=1)
    xs, ys = np.meshgrid(x0 + step * np.arange(n), y0 + step * np.arange(n))
    ax.plot(xs.ravel(), ys.ravel(), "o", color=color, ms=ms, zorder=2)


def fig1():
    fig = plt.figure(figsize=(TWO, 2.55))
    a = fig.add_axes([0.01, 0.04, 0.36, 0.84])
    a.set_xlim(0, 10), a.set_ylim(0, 8.6), a.set_aspect("equal"), a.axis("off")
    lattice(a, 0.3, 3.5, 4, 0.75, BLUE)
    a.text(1.42, 3.05, r"$L(d)\times L(d)$", ha="center", va="top")
    a.text(1.42, 6.3, "frustration-free", ha="center", va="bottom", color=INK)
    a.add_patch(FancyArrowPatch((3.2, 4.6), (4.6, 4.6), arrowstyle="-|>", mutation_scale=9, color=INK, lw=0.9))
    lattice(a, 5.1, 2.3, 8, 0.62, MUTED, lw=0.45, ms=1.7)
    lattice(a, 5.1, 2.3, 4, 0.62, BLUE, lw=0.6, ms=1.9)
    a.text(7.27, 6.95, "frustration-free at every size", ha="center", va="bottom")
    a.text(7.27, 1.85, "any larger lattice", ha="center", va="top", color=MUTED)
    a.text(5.0, 0.95, r"$L(d)$ is finite for each $d$ and" + "\n" + r"uncomputable as a function of $d$",
           ha="center", va="top", color=MUTED)
    a.text(0.0, 1.0, "(a)", transform=a.transAxes, fontweight="bold", va="bottom")

    b = fig.add_axes([0.47, 0.17, 0.37, 0.71])
    clean(b)
    d = np.array([2, 3, 4])
    off = 0.07
    q2 = 2 + QUBIT_KERNEL.index(0)        # first size without a zero-energy state: 4
    qc, ql = len(D_INT), len(STRIP16)     # first chain length / strip width with zero kernel: 14 and 17
    assert (q2, qc, ql) == (4, 14, 17)
    cl = [CLASSICAL[k] for k in (2, 3, 4)]
    series = [  # label, values, lower bound?, by embedding?, color, marker, linestyle, x offset
        # classical chains: d + 1 (longest path of an acyclic directed graph on d symbols has d vertices)
        ("classical chain", [3, 4, 5], [0, 0, 0], [0, 0, 0], BLUE, "o", (0, (3, 2)), -off),
        ("classical lattice", cl, [0, 0, 0], [0, 0, 0], BLUE, "s", "-", off),
        ("quantum chain", [q2, qc, qc], [0, 1, 1], [0, 0, 1], ORANGE, "o", (0, (3, 2)), -off),
        ("quantum lattice", [q2, ql, ql], [0, 1, 1], [0, 0, 1], ORANGE, "s", "-", off),
    ]
    for label, v, lower, emb, color, mk, ls, dx in series:
        b.plot(d + dx, v, color=color, ls=ls, zorder=2)
        for x, y, lo, e in zip(d + dx, v, lower, emb):
            b.plot([x], [y], mk, color=color, mfc="white" if e else color, mew=1.1, zorder=3)
            if lo:
                b.annotate("", xy=(x, y + 2.0), xytext=(x, y + 0.45),
                           arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7))
        b.text(4 + 0.24, {"classical chain": 4.3, "classical lattice": 6.6}.get(label, v[-1]), label,
               va="center", ha="left")
    for x, y, t, ha, va in [(2 - off - 0.11, 3, "3", "right", "center"), (2 - off - 0.11, 4, "4", "right", "center"),
                            (3 + off + 0.16, 18.6, r"$\geq$17", "left", "center"),
                            (3 - off - 0.13, 14, r"$\geq$14", "right", "center"), (3, 2.9, "4", "center", "top"),
                            (4 + off, 7.1, "6", "center", "bottom"), (4 - off, 3.9, "5", "center", "top")]:
        b.text(x, y, t, ha=ha, va=va, color=INK)
    b.set_xlim(1.6, 4.4), b.set_ylim(0, 20.5)
    b.set_xticks(d), b.set_yticks([0, 5, 10, 15, 20])
    b.set_xlabel(r"local dimension $d$"), b.set_ylabel("cutoff size (sites per side)")
    b.plot([], [], "s", color=MUTED, label="value or bound for this $d$"), b.plot([], [], "s", color=MUTED, mfc="white", mew=1.1,
                                                              label=r"bound inherited from $d=3$")
    b.plot([], [], marker=r"$\uparrow$", ls="", color=MUTED, ms=6, label="lower bound")
    b.legend(frameon=False, loc="center", bbox_to_anchor=(0.72, 0.50), handletextpad=0.3, labelspacing=0.3)
    b.text(-0.17, 1.03, "(b)", transform=b.transAxes, fontweight="bold", va="bottom")
    save(fig, "fig1.pdf")


# ---------------------------------------------------------------- Fig. 2
def fig2():
    fig = plt.figure(figsize=(ONE, 2.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10), ax.set_ylim(0, 6.38), ax.axis("off")
    cols = {"e0": BLUE, "e1": ORANGE, "u": AQUA}
    names = {"e0": r"$e_0$", "e1": r"$e_1$", "u": r"$u$"}

    def grid(x0, y0, rows, n, s=0.62):
        for r, key in enumerate(rows):
            for c in range(n):
                x, y = x0 + c * s, y0 + r * s
                if c < n - 1:
                    ax.plot([x, x + s], [y, y], color=MUTED, lw=0.5, zorder=1)
                if r < len(rows) - 1:
                    ax.plot([x, x], [y, y + s], color=MUTED, lw=0.5, zorder=1)
                if key is None:
                    ax.plot([x], [y], "o", mfc="white", mec=INK, mew=0.7, ms=6.5, zorder=2)
                    ax.text(x, y - 0.01, "?", ha="center", va="center", fontsize=6)
                else:
                    ax.plot([x], [y], "o", color=cols[key], ms=6.5, zorder=2)
            ax.text(x0 - 0.32, y0 + r * s, "no ray" if key is None else names[key], ha="right", va="center")

    # (a) allowed vertical pairs and the 3 x 3 ground state
    ax.text(0.15, 6.0, "(a)", fontweight="bold", va="center")
    ax.text(0.95, 6.0, "allowed (lower, upper) pairs", ha="left", va="center", color=MUTED, fontsize=7)
    for i, key in enumerate(["e0", "e1", "u"]):
        ax.plot([1.25 + 1.25 * i], [5.2], "o", color=cols[key], ms=6.5)
        ax.text(1.25 + 1.25 * i, 4.85, names[key], ha="center", va="top")
        if i < 2:
            ax.add_patch(FancyArrowPatch((1.43 + 1.25 * i, 5.2), (2.32 + 1.25 * i, 5.2), arrowstyle="-|>",
                                         mutation_scale=8, color=INK, lw=0.9))
    grid(1.88, 2.05, ["e0", "e1", "u"], 3)
    ax.text(2.5, 1.45, r"$3\times3$: product ground state", ha="center", va="top")
    # (b) 4 x 4
    ax.text(5.15, 6.0, "(b)", fontweight="bold", va="center")
    ax.text(7.75, 5.35, "a column needs a walk of three\nsteps; the path has only two", ha="center", va="center",
            color=MUTED, fontsize=7)
    grid(6.85, 2.05, ["e0", "e1", "u", None], 4)
    ax.text(7.78, 1.45, r"$4\times4$: no zero-energy state", ha="center", va="top")
    ax.text(5.0, 0.33, "dimension of the zero-energy space: "
            + ", ".join(f"{k} ($L={L}$)" for L, k in zip((2, 3, 4), QUBIT_KERNEL)), ha="center", va="center")
    save(fig, "fig2.pdf")


# ---------------------------------------------------------------- Fig. 3
def fig3(generic):
    fig, ax = plt.subplots(figsize=(ONE, 2.5))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.16, top=0.98)
    clean(ax)
    n = lambda v: np.arange(1, len(v) + 1)
    ax.plot(n(generic), generic, color=MUTED, ls=(0, (1, 1.5)), marker="D", ms=3.5, zorder=2)
    ax.plot(n(D_P11), D_P11, color=AQUA, ls=(0, (3, 2)), marker="^", mfc="white", mew=1.0, zorder=3)
    ax.plot(n(D_P13), D_P13, color=ORANGE, ls=(0, (3, 2)), marker="s", mfc="white", mew=1.0, zorder=4)
    ax.plot(n(D_INT), D_INT, color=BLUE, marker="o", zorder=5)
    ax.legend(["generic choice", "product state on 11 sites (modulo a prime)",
               "product state on 13 sites (modulo a prime)", "integer example (exact over the rationals)"],
              frameon=False, loc="upper left", handletextpad=0.5, borderaxespad=0.0, labelspacing=0.25,
              handlelength=2.6)
    ax.set_xlim(0.5, 14.5), ax.set_ylim(-0.8, 29)
    ax.set_xticks(range(1, 15)), ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel(r"number of sites $n$"), ax.set_ylabel(r"dimension $D_n$ of the zero-energy space")
    save(fig, "fig3.pdf")


# ---------------------------------------------------------------- Fig. 4
def fig4():
    fig = plt.figure(figsize=(TWO, 3.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 30), ax.set_ylim(-0.35, 15.9), ax.axis("off")

    def dot(x, y, on, ms=6.2):
        ax.plot([x], [y], "o", color=BLUE if on else "white", mec=BLUE if on else INK, mew=0.8, ms=ms, zorder=3)

    # (a) local rules
    ax.text(0.3, 15.1, "(a)", fontweight="bold", va="center")
    dot(1.2, 13.4, True), ax.text(1.75, 13.4, r"ray on the line $z=0$", va="center")
    dot(1.2, 12.5, False), ax.text(1.75, 12.5, "ray off the line", va="center")
    ax.text(0.9, 11.2, "vertical neighbors:", va="center", color=MUTED)
    for k, (lo, up) in enumerate([(True, True), (True, False), (False, True)]):
        x = 1.4 + 1.3 * k
        ax.plot([x, x], [9.0, 10.1], color=MUTED, lw=0.5)
        dot(x, 9.0, lo), dot(x, 10.1, up)
    ax.plot([6.0, 6.0], [9.0, 10.1], color=MUTED, lw=0.5)
    dot(6.0, 9.0, False), dot(6.0, 10.1, False)
    ax.plot([5.65, 6.35], [9.2, 9.9], color=ORANGE, lw=1.4), ax.plot([5.65, 6.35], [9.9, 9.2], color=ORANGE, lw=1.4)
    ax.text(2.7, 8.2, "allowed", ha="center", va="top"), ax.text(6.0, 8.2, "forbidden", ha="center", va="top")
    ax.text(0.9, 6.5, "horizontal neighbors:", va="center", color=MUTED)
    ax.text(0.9, 5.5, "each ray of the orbit is\nfollowed by the next one", va="top")
    for k in range(3):
        dot(1.4 + 1.5 * k, 3.0, k == 1)
        if k < 2:
            ax.add_patch(FancyArrowPatch((1.7 + 1.5 * k, 3.0), (2.6 + 1.5 * k, 3.0), arrowstyle="-|>",
                                         mutation_scale=7, color=INK, lw=0.8))
    ax.text(1.4, 2.3, r"$k$", ha="center", va="top"), ax.text(2.9, 2.3, r"$k+1$", ha="center", va="top")
    ax.text(4.4, 2.3, r"$k+2$", ha="center", va="top")

    def block(letter, x0, ytop, on, rows, s):
        (a0, a1), (b0, b1) = rows
        width, last = a1 - a0 + 1, b1
        px = lambda p: x0 + (p - a0) * s
        ax.text(x0 - 2.3, ytop + 1.55, f"({letter})", fontweight="bold", va="center")
        ax.text(x0 - 0.75, ytop, "orbit", ha="right", va="center")
        for p in range(a0, last + 1):
            dot(px(p), ytop, p in on, ms=5.4)
            ax.text(px(p), ytop - 0.6, str(p), ha="center", va="top", fontsize=6)
            if p < last:
                ax.plot([px(p) + 0.26, px(p + 1) - 0.26], [ytop, ytop], color=MUTED, lw=0.5, zorder=1)
        for name, (p0, p1), dy, xl, ha in (("A", (a0, a1), 0.7, px(a0) - 0.25, "left"),
                                          ("B", (b0, b1), 1.2, px(b1) + 0.25, "right")):
            ax.plot([px(p0) - 0.25, px(p0) - 0.25, px(p1) + 0.25, px(p1) + 0.25],
                    [ytop + dy - 0.2, ytop + dy, ytop + dy, ytop + dy - 0.2], color=INK, lw=0.7)
            ax.text(xl, ytop + 1.32, f"row {name}", ha=ha, va="bottom")
        y0 = ytop - 2.45
        ax.text(x0 - 0.75, y0 + 0.62, "column", ha="right", va="center", fontsize=6, color=MUTED)
        for j in range(width):
            ax.text(x0 + j * s + 2 * s, y0 + 0.62, str(j + 1), ha="center", va="center", fontsize=6, color=MUTED)
        for r, (name, p0) in enumerate((("A", a0), ("B", b0), ("A", a0), ("B", b0))):
            y = y0 - r * 0.66
            ax.text(x0 - 0.75, y, name, ha="right", va="center")
            for j in range(width):
                x = x0 + j * s + 2 * s
                dot(x, y, (p0 + j) in on, ms=5.4)
                if j < width - 1:
                    ax.plot([x + 0.26, x + s - 0.26], [y, y], color=MUTED, lw=0.5, zorder=1)
                if r < 3:
                    ax.plot([x, x], [y - 0.26, y - 0.40], color=MUTED, lw=0.5, zorder=1)
        ax.text(x0 + 2 * s + (width - 1) * s / 2, y0 - 3 * 0.66 - 0.5,
                f"width {width}: every column has a ray on the line in A or in B", ha="center", va="top")

    block("b", 10.3, 13.75, ON16, ROWS16, 0.94)
    block("c", 10.3, 5.65, ON14, ROWS14, 0.94)
    save(fig, "fig4.pdf")


# ---------------------------------------------------------------- Fig. 5
def fig5():
    fig, ax = plt.subplots(figsize=(ONE, 2.5))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.16, top=0.97)
    clean(ax)
    for v, color, mk, label, xy in ((STRIP14, BLUE, "o", "width-14 example\n(modulo 11)", (5.2, 2.6)),
                                    (STRIP16, ORANGE, "s", "width-16 example\n(modulo 17)", (11.2, 40))):
        w = np.arange(1, len(v) + 1)
        ax.plot(w[:-1], v[:-1], color=color, marker=mk, zorder=3)
        ax.plot([w[-2], w[-1]], [v[-2], 0], color=color, ls=(0, (1, 1.5)), zorder=2)
        ax.plot([w[-1]], [0], mk, color=color, mfc="white", mew=1.1, zorder=4, clip_on=False)
        ax.text(*xy, label, ha="center", va="center")
    ax.text(10.3, 0.5, "no zero-energy state\nat widths 15 and 17", ha="center", va="center")
    ax.set_yscale("symlog", linthresh=1, linscale=0.6)
    ax.set_ylim(0, 150), ax.set_xlim(0.4, 17.8)
    ax.set_yticks([0, 1, 10, 100]), ax.set_yticklabels(["0", "1", "10", "100"])
    ax.set_xticks(range(1, 18, 2))
    ax.set_xlabel("width of the two-row strip (columns)"), ax.set_ylabel("dimension of the zero-energy space")
    save(fig, "fig5.pdf")


if __name__ == "__main__":
    generic = check_sources()
    fig1(), fig2(), fig3(generic), fig4(), fig5()
    print("sources checked; wrote fig1.pdf .. fig5.pdf")
