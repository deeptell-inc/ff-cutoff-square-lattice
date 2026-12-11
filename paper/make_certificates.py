"""Verifies the certificates of Appendix A and writes their data as LaTeX macros to certdata.tex.

    python make_certificates.py

The numbers printed in the appendix are generated here from the same objects that are verified (the stored
certificates of ../qutrit_long_paths.py and ../qutrit_2d_round3.py), so they cannot drift apart.
"""
import contextlib
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import qudit_chain_probe as qc      # noqa: E402
import qutrit_2d_round3 as r3       # noqa: E402
import qutrit_long_paths as q       # noqa: E402
import theta_star                   # noqa: E402

XYZ = "xyz"
BRK = ",\\ \\allowbreak "      # separator of long lists in inline math
macros = {}


def quiet(f, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a)
    return out, buf.getvalue()


def tup(v):
    return "(" + ",".join(map(str, v)) + ")"


def seq(v):
    return ",".join(map(str, v))


def form(w):
    """Integer row of length 9 (index 3i + j) as a polynomial in noncommuting x, y, z."""
    out = ""
    for k, c in enumerate(w):
        if c:
            mono = XYZ[k // 3] + XYZ[k % 3]
            mono = mono[0] + "^2" if mono[0] == mono[1] else mono
            out += ("+" if c > 0 else "-") + (str(abs(c)) if abs(c) != 1 else "") + mono
    return out.lstrip("+")


def pmatrix(M, names):
    """3 x 3 matrix with symbols at the positions listed in names {(i, j): tex}."""
    return "\\begin{pmatrix}" + "\\\\".join("&".join(names.get((i, j), str(M[i][j])) for j in range(3))
                                            for i in range(3)) + "\\end{pmatrix}"


# ---------------------------------------------------------------- integer examples (exact over Q)
for r, name in ((3, "Three"), (4, "Four"), (5, "Five")):
    life, K = q.INT_EXAMPLES[r]
    forms = q._int_null(K, 9)
    dims = qc.dims_exact(forms, 3)
    assert len(forms) == r and dims[-1] == 0 and len(dims) - 1 == life
    macros[f"Int{name}Forms"] = ",\\quad ".join(form(w) for w in forms)
    macros[f"Int{name}Dims"] = seq(dims)
GEN = {"Three": ([[-2, -2, 1, 0, 0, 1, 1, -2, 0], [-2, 0, 2, 0, -2, 0, -2, 1, 2], [2, 1, 2, -1, -2, 0, 0, 1, 2]],
                 [3, 6, 9, 9, 0]),
       "Four": ([[2, -2, -2, -1, -2, 2, 2, 0, -2], [-2, -1, 0, 1, 0, -1, -2, 1, 1], [-2, -2, 0, -1, 2, 0, 0, 0, 1],
                 [0, -2, 1, 1, 2, 1, -1, -1, 1]], [3, 5, 3, 0]),
       "Five": ([[1, 1, 2, -1, 2, -2, -2, 2, 2], [-1, -2, -1, -2, 2, 1, 0, -1, 0], [-2, 1, 0, -2, -1, 1, 0, -1, -1],
                 [-2, 1, 1, 0, 2, 2, -1, 1, 1], [-1, -1, 0, 1, -1, 1, 1, -1, -1]], [3, 4, 0])}
for name, (W, dims) in GEN.items():
    assert qc.dims_exact(W, 3) == dims
    macros[f"Gen{name}Rows"] = BRK.join("(" + ",\\allowbreak ".join(map(str, w)) + ")" for w in W)

# ---------------------------------------------------------------- product path with 11 rays
p, fixed, theta0 = q.CERTS[10]
dims, log = quiet(q.certify, 10, p, fixed, theta0)
assert dims == [3, 6, 9, 9, 7, 6, 5, 4, 3, 2, 1, 0]
rays = [[str(x) for x in b] for b in fixed]
for k, (i, c) in enumerate(q.FREE[:len(theta0)]):
    rays[i][c] = f"\\theta_{k + 1}"
macros["CertElevenRays"] = BRK.join(f"b_{i}=({','.join(b)})" for i, b in enumerate(rays))
macros["CertElevenTheta"], macros["CertElevenPrime"] = tup(theta0), str(p)
macros["CertElevenJac"] = re.search(r"det\(Jacobian\) = (\d+)", log).group(1)
macros["CertElevenDims"] = seq(dims)
# conventions stated in the appendix: the forms are the identity on the last three coordinates (pivots = first six),
# and the cross product of the first two rows of each of the four matrices is nonzero mod p
b = [list(r) for r in fixed]
for (i, c), t in zip(q.FREE, theta0):
    b[i][c] = t
W11 = q.ann([[x * y % p for x in b[i] for y in b[i + 1]] for i in range(6)], p, p)
assert [w[6:] for w in W11] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
cross = lambda s, t: [(s[1] * t[2] - s[2] * t[1]) % p, (s[2] * t[0] - s[0] * t[2]) % p, (s[0] * t[1] - s[1] * t[0]) % p]
c1 = cross(*q.rmat(W11, b[6], p)[:2]); cm1 = cross(*q.lmat(W11, b[0], p)[:2])
for v in (c1, cm1, cross(*q.rmat(W11, c1, p)[:2]), cross(*q.lmat(W11, cm1, p)[:2])):
    assert any(v)
# the cubics det R(a) and det L(b) have no common zero on the line z = 0, hence no common component
import sympy as sp  # noqa: E402
u_ = sp.symbols("u")
a_ = [u_, 1, 0]                               # same index conventions as q.rmat and q.lmat
cubR = sp.Poly(sp.Matrix([[sum(w[3 * s + j] * a_[s] for s in range(3)) for j in range(3)] for w in W11]).det(), u_, modulus=p)
cubL = sp.Poly(sp.Matrix([[sum(w[3 * j + t] * a_[t] for t in range(3)) for j in range(3)] for w in W11]).det(), u_, modulus=p)
res = int(cubR.resultant(cubL)) % p
assert cubR.degree() == 3 and cubL.degree() == 3 and res != 0
macros["CertElevenCubicR"] = sp.latex(cubR.as_expr())
macros["CertElevenCubicL"] = sp.latex(cubL.as_expr())
macros["CertElevenRes"] = str(res)

# ---------------------------------------------------------------- product path with 13 rays
p, Wfix, theta0 = q.SQ_CERTS[0]
dims, log = quiet(q.sq_certify, p, Wfix, theta0)
assert dims == [3, 6, 10, 14, 16, 12, 7, 6, 5, 4, 3, 2, 1, 0]
for f, name in ((0, "Wtwo"), (1, "Wthree")):
    names = {(i, j): f"\\theta_{k + 1}" for k, (g, i, j) in enumerate(q.SQ_FREE) if g == f}
    macros[f"CertThirteen{name}"] = pmatrix(Wfix[f], names)
macros["CertThirteenTheta"], macros["CertThirteenPrime"] = tup(theta0), str(p)
macros["CertThirteenJac"] = re.search(r"det\(Jacobian\) = (\d+)", log).group(1)
macros["CertThirteenDims"] = seq(dims)
macros["CertThirteenSteps"] = "\\ ".join(f"\\mathrm{{{c}}}" for c in q.SQ_PATTERN)

# ---------------------------------------------------------------- lattice examples
for ex, name in ((r3.EX14, "Fourteen"), (r3.EX16, "Sixteen")):
    dims, _ = quiet(r3.certify, ex, name)              # all assertions of the certificate
    rays, on, W = r3.extended(ex)
    p, pre = ex["p"], ex["pre"]
    assert dims[-1] == 0 and len(dims) == ex["width"] + 1
    flat = [[x for row in M for x in row] for M in W]             # W2, W3 independent modulo p
    assert any((flat[0][i] * flat[1][j] - flat[0][j] * flat[1][i]) % p for i in range(9) for j in range(i))
    for f, wn in ((0, "Wtwo"), (1, "Wthree")):
        names = {(i, j): f"\\theta_{k + 1}" for k, (g, i, j) in enumerate(ex["free"]) if g == f}
        macros[f"Cert{name}{wn}"] = pmatrix(ex["Wfix"][f], names)
    macros[f"Cert{name}Theta"], macros[f"Cert{name}Prime"] = tup(ex["theta0"]), str(p)
    macros[f"Cert{name}Jac"] = str(r3.jacobian_det(ex, ex["theta0"]))
    macros[f"Cert{name}Lift"] = tup(theta_star.lift(ex, 6))        # theta* modulo p^6
    macros[f"Cert{name}Steps"] = "\\ ".join(f"\\mathrm{{{c}}}" for c in ex["pattern"])
    macros[f"Cert{name}On"] = seq([i - pre for i, o in enumerate(on) if o])
    macros[f"Cert{name}Strip"] = seq(dims)
    macros[f"Cert{name}Rays"] = BRK.join(tup([c % p for c in ray]) for ray in rays)
    macros[f"Cert{name}Last"] = str(len(ex["pattern"]) + ex["post"])
    macros[f"Cert{name}Start"] = f"(1,\\theta_{len(ex['theta0'])},0)"

# ---------------------------------------------------------------- same data as the separately verified file
SRC = (HERE.parent / "certificates_data.md").read_text()
for needle in ("| 10 | [1,20,24] [1,0,25] [1,14,15] [1,19,8] [1,30,1] [1,8,11] [1,17,12] | [2, 2, 19, 18] |",
               "theta_0 = (9, 4, 12, 6, 10, 4, 8)", "theta_0 = (0, 2, 0, 9, 8, 7, 8)",
               "theta_0 = (15, 1, 7, 5, 14, 16, 14, 12)",
               "W2 = [[t1, t2, 9], [t3, 0, 1], [10, 12, 0]],     W3 = [[t4, t5, 5], [3, 10, 3], [5, 8, 0]]",
               "W2 = [[t1, t2, 2], [t3, 2, 9], [9, 6, 0]],   W3 = [[t4, t5, 5], [t6, 5, 3], [2, 7, 0]]",
               "W2 = [[t1, t2, 5], [t3, 13, 14], [9, 3, 0]],   W3 = [[t4, t5, 3], [t6, 12, 7], [t7, 1, 0]]",
               str([[c % 17 for c in ray] for ray in r3.extended(r3.EX16)[0]]),
               "[8, 32, 72, 96, 72, 52, 32, 20, 16, 14, 12, 10, 8, 6, 4, 2, 0]"):
    assert needle in SRC, needle
assert q.CERTS[10] == (31, [[1, 20, 24], [1, 0, 25], [1, 14, 15], [1, 19, 8], [1, 30, 1], [1, 8, 11], [1, 17, 12]],
                       [2, 2, 19, 18])
symbols = lambda M, free, f: [[f"t{free.index((f, i, j)) + 1}" if (f, i, j) in free else M[i][j] for j in range(3)]
                              for i in range(3)]
show = lambda M: "[" + ", ".join("[" + ", ".join(map(str, row)) + "]" for row in M) + "]"
for Wfix, free in ((q.SQ_CERTS[0][1], q.SQ_FREE), (r3.EX14["Wfix"], r3.EX14["free"]), (r3.EX16["Wfix"], r3.EX16["free"])):
    for f in (0, 1):
        assert show(symbols(Wfix[f], free, f)) in SRC, show(symbols(Wfix[f], free, f))

(HERE / "certdata.tex").write_text(
    "% generated by make_certificates.py -- do not edit\n"
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
print(f"all certificates verified and equal to certificates_data.md; wrote {len(macros)} macros to certdata.tex")
