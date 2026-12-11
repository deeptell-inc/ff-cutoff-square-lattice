# Frustration-freeness cutoff on the square lattice: data and programs

Programs, outputs, certificate data and formal proofs for the article

> H. Wakaura, "Frustration-freeness cutoff on the square lattice: The value for qubits and a lower bound for qutrits".

Every `*_output.txt` file is the output of the program with the same name, recorded when the computation was made.

## Requirements

- Python 3 with `numpy`, `sympy` and `matplotlib` (tested with Python 3.13, numpy 2.2, sympy 1.14, matplotlib 3.10)
- a C compiler, for `classical_d4.c`
- Lean 4 (tested with version 4.36.0; core library only, no Mathlib)

Run every program from the directory that contains it. Several programs start worker processes.

## What supports which statement

| Statement in the article | Files | How to run | Time |
|---|---|---|---|
| Certificates of Appendix A (integer examples, Hensel-lifting certificates, the lattice example with L(3) >= 17, the resultant) | `certificates_data.md`, `paper/make_certificates.py` | `cd paper && python3 make_certificates.py` | under a minute |
| Numbers printed in the text and tables | `paper/check_manuscript.py` | `cd paper && python3 check_manuscript.py` | seconds |
| Figures 1 to 5 | `paper/make_figures.py` | `cd paper && python3 make_figures.py` | seconds |
| Qubits, open boundary conditions (Sec. III) | `e1_check.py` | `python3 e1_check.py` (`--quick` for a sample) | a few minutes on 8 cores |
| Qubits, 3 x 3 torus | `pbc_check.py` | `python3 pbc_check.py` | not timed |
| Qubits, pairs that need size 4 | `late_failure_check.py` | `python3 late_failure_check.py` | not timed |
| Classical cutoffs for d = 2, 3 and a sample for d = 4 (Sec. IV) | `classical_cutoff.py` | `python3 classical_cutoff.py` | not timed |
| Classical cutoff for d = 4, all pairs, with and without the symmetry reduction, and the comparison with `classical_cutoff.py` on 28 000 random pairs | `classical_d4.c` | `cc -O2 -o classical_d4 classical_d4.c && ./classical_d4 4` | see the header of the file |
| Qutrit chains: stored certificates, lifetime-13 example (Sec. V) | `qutrit_long_paths.py`, `qudit_chain_probe.py` | `python3 qutrit_long_paths.py` | under a minute |
| Qutrit lattice examples (Sec. VI) | `qutrit_2d_probe.py`, `qutrit_2d_round2.py`, `qutrit_2d_round3.py`, `z2_family.py` | `python3 qutrit_2d_round3.py` | 1 to 4 minutes |
| Hensel lift of the parameters of the lattice examples and search for minimal polynomials (Appendix A) | `theta_star.py` | `python3 theta_star.py 16`, `python3 theta_star.py 14` | under 2 minutes each |
| Census over the two-element field, allowed subspaces of dimension 4 (Appendix C) | `upper_bound_r5.py` | `python3 upper_bound_r5.py` (`--quick` for self-checks) | see the header |
| Census over the two-element field, dimension 5 | `upper_bound_r4.py` | `python3 upper_bound_r4.py` | about 15 minutes with 8 workers |
| Second, independently written computation of the two-row strip of the lattice example (Sec. VI) | `independent/independent_strip_rank.py` | `cd independent && python3 -I independent_strip_rank.py` | seconds |
| Second, independently written census over the two-element field | `independent/binary_audit.py` | `cd independent && python3 -I binary_audit.py` | seconds |
| Formal proofs of Appendix B | `E1Lemmas.lean`, `E1Lemma2.lean` | `lean E1Lemmas.lean`, `lean E1Lemma2.lean` | seconds |

The second census prints, for dimension 4 and dimension 5, the number of distinct finite sequences and the largest lifetime: `summary 4 8 ... max 5` and `summary 5 22 ... max 7`.

Each Lean file ends by printing the axioms on which each theorem depends; only `propext`, `Classical.choice` and `Quot.sound` occur.

## Notes

- `paper/make_certificates.py` writes `paper/certdata.tex`, the LaTeX macros with the numbers of Appendix A; the article is typeset from this file.
- The programs in `paper/` import the programs in the top directory, so the directory layout must be kept.
- Comments and docstrings in the programs refer in places to working notes by file name (`*.md`) and to working labels for statements. These notes are not part of this deposit; the table above gives the correspondence with the article.
- Programs that call `Pool()` without an argument use all processor cores.
- In the Lean files the lemmas carry working numbers; Table IV of the article gives the correspondence by theorem name.

## License

MIT License; see `LICENSE`.
