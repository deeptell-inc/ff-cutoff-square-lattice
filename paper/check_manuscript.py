"""Exact checks of statements of the manuscript that are not covered by the scripts of the parent directory.
Sec. III (not covered by ../e1_check.py):
Lemma (chains on a path): kernel dimensions 2, 1, 0 on 2, 3, 4 sites for K = span{e0(x)e1, e1(x)u}, u = e0 + e1;
the even-size torus example: zero-energy states on the 2 x 2 torus, none on the 3 x 3 torus.
The examples of Sec. V and Appendix A are checked by make_certificates.py.
    python check_manuscript.py
"""
import itertools

import sympy as sp

e0, e1 = sp.Matrix([1, 0]), sp.Matrix([0, 1])
K = sp.Matrix.hstack(sp.kronecker_product(e0, e1), sp.kronecker_product(e1, e0 + e1))
forms = sp.Matrix.vstack(*[v.T for v in K.T.nullspace()])        # bilinear forms vanishing on K


def chain_dim(n):
    rows = [sp.kronecker_product(sp.eye(2 ** k), forms[f, :], sp.eye(2 ** (n - k - 2)))
            for k in range(n - 1) for f in range(forms.rows)]
    return 2 ** n - sp.Matrix.vstack(*rows).rank()


def torus_dim(L):   # horizontal bonds must not be (e1, e1), vertical bonds must not be (e0, e0): diagonal constraints
    n, idx = L * L, lambda i, j: (i % L) * L + (j % L)
    bad = set()
    for i, j in itertools.product(range(L), repeat=2):
        for a, b, bit in ((idx(i, j), idx(i + 1, j), 1), (idx(i, j), idx(i, j + 1), 0)):
            bad |= {c for c in itertools.product((0, 1), repeat=n) if c[a] == bit and c[b] == bit}
    return 2 ** n - len(bad)


assert [chain_dim(n) for n in (2, 3, 4)] == [2, 1, 0]
assert torus_dim(2) > 0 and torus_dim(3) == 0
print("chain on a path: 2, 1, 0; even-size torus example: FF at L = 2, not at L = 3  -- OK")

# Sec. VI: the column condition of the two examples, consecutive rays off the line, and the classical value for d = 3
from pathlib import Path  # noqa: E402

for S, last, w in (({0, 2, 3, 5, 8, 10, 11, 13, 16}, 17, 16), ({0, 2, 3, 5, 8, 10, 11, 13}, 15, 14)):
    assert -2 + 4 + w - 1 == last and all((j - 2) in S or (j + 2) in S for j in range(w))
    assert not all((j - 2) in S or (j + 2) in S for j in range(w + 1))       # the same windows do not cover w + 1 columns
assert 6 not in {0, 2, 3, 5, 8, 10, 11, 13, 16} and 7 not in {0, 2, 3, 5, 8, 10, 11, 13, 16}
out = (Path(__file__).resolve().parent.parent / "classical_d4_output.txt").read_text()
d3 = out[out.index("VALIDATION 2: d = 3"):out.index("---- d = 3 again")]
assert "T = 3:           0           0        1536           0           0" in d3     # T = 3 only with a finite chain
assert "T = 2:           0        4416        7296           0       31932" in d3     # T = 2 occurs with both chains infinite
print("width-16 and width-14 column conditions; classical d = 3: T <= 2 when both chains are infinite  -- OK")

# Appendix C: the example attaining the bound of 7 sites for four forbidden vectors, and the product state on 5 sites
sys_path = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(sys_path))
import qudit_chain_probe as qc      # noqa: E402
import qutrit_long_paths as q       # noqa: E402

pts = [(2, 0, -1), (0, 1, 0), (1, 0, 1), (0, 1, -1), (1, 0, -2), (0, 0, 1), (0, 1, -2)]
K7 = [[a * b for a in pts[i] for b in pts[i + 1]] for i in range(5)]
R7 = q._int_null(K7, 9)
assert len(R7) == 4 and qc.dims_exact(R7, 3) == [3, 5, 6, 4, 3, 2, 1, 0]
assert all(sum(r[i] * x for i, x in enumerate([a * b for a in pts[5] for b in pts[6]])) == 0 for r in R7)

forms5 = sp.Matrix(q._int_null(q.INT_EXAMPLES[5][1], 9))            # five forbidden forms, lifetime 5
rows = [sp.kronecker_product(sp.eye(3 ** k), forms5[f, :], sp.eye(3 ** (3 - k))) for k in range(4) for f in range(5)]
ker = sp.Matrix.vstack(*rows).nullspace()
assert len(ker) == 1
top = ker[0]
for cut in range(1, 5):                                              # rank 1 across every cut: a product state
    assert top.reshape(3 ** cut, 3 ** (5 - cut)).rank() == 1
print("seven-site example: 3,5,6,4,3,2,1,0 with a product state; five-site state of the r = 5 example is a product  -- OK")


# Sec. V: the forms of the example with lifetime 13 as printed; its 13-site state is not a product;
# after a change of variables the relations are those of a member of family (9.12) of arXiv:1806.06844
import numpy as np  # noqa: E402
import e1_check     # noqa: E402

F13 = [[0, 0, 1, -2, -6, 3, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0, 0, 0, 1]]  # order xx,xy,xz,yx,..,zz
assert sp.Matrix(F13 + q._int_null(q.INT_EXAMPLES[3][1], 9)).rank() == 3
v = e1_check.chain_kernel(np.array(F13, dtype=np.int64) % e1_check.P, 3, 13)
assert v.shape[1] == 1
ranks = []
for k in range(1, 13):                       # ranks modulo a prime: lower bounds for the ranks over Q
    M = v.reshape(3 ** k, 3 ** (13 - k))
    M = M if M.shape[0] >= M.shape[1] else M.T
    ranks.append(M.shape[1] - e1_check.null_mod(M).shape[1])
assert ranks == [2, 3, 4, 3, 2] + [1] * 7, ranks
lam = sp.sqrt(sp.Rational(-1, 10))
S = sp.Matrix([[1, -3 * lam, sp.Rational(3, 2)], [0, lam, 0], [0, 0, 1]])        # (x, y, z)^T = S (X, Y, z)^T
al, a, b, pp, qq = 3 * lam, sp.Rational(-3, 2), 5 * lam / 2, 1 / (2 * lam), sp.Rational(-3, 2)
fam = [sp.Matrix([[1, -al, 0], [0, -1, 0], [-a, -b, 0]]), sp.Matrix([[0, 0, -pp], [1, 0, -qq], [0, 0, 0]]),
       sp.Matrix([[0, 0, 0], [0, 0, 0], [0, 0, 1]])]                              # XX-al XY-YY-a zX-b zY, YX-p Xz-q Yz, zz
new = [S.T * sp.Matrix(3, 3, r) * S for r in F13]
flat = lambda Ms: sp.Matrix([list(M) for M in Ms]).applyfunc(sp.nsimplify)
assert flat(new).rank(simplify=True) == 3 and flat(new + fam).rank(simplify=True) == 3
print("lifetime-13 example: printed forms, Schmidt ranks 2,3,4,3,2,1,...,1 (mod p), member of family (9.12)  -- OK")
