# Exterior stability of subextremal Kerr black holes

[Read the revised paper](black_hole_stability_conjecture.pdf) · [LaTeX source](black_hole_stability_conjecture.tex) · [Previous roadmap](historical/black_hole_stability_conjecture.tex)

The earlier Master Stability statement is **false**. The exterior theorem holds for each fixed subextremal spin under the precise hypotheses in the revised paper. The principal external results are the 2026 preprints of [Peter Hintz](https://arxiv.org/abs/2606.28253v2) and [Jérémie Szeftel](https://arxiv.org/abs/2609.40068v2). The paper uses those results with attribution. It makes no priority claim for resolving the full-spin problem.

| Question | Where to look |
| --- | --- |
| Can the entire spacetime be future geodesically complete? | Proposition 2.1 gives an exact counterexample. Corollary 9.1 proves future null incompleteness using trapped spheres in the perturbed spacetimes. |
| Can the original global unweighted metric estimate hold? | Theorem 3.1 constructs scalar-flat data that fail it on the initial slice for every standard Kerr comparison. Corollary 10.1 gives a weighted replacement. |
| What follows from geometric initial layers? | Theorem 4.1 uses Szeftel's Theorem 1.4 with the precise Klainerman–Szeftel layer norm. It gives a complete future null infinity, exterior convergence and a Bondi flux bound. |
| How does a nonlinear Cauchy argument close with derivative loss? | Theorem 5.1 and Sections 6–9 use Hintz's initial construction, parametrization and tame right inverse. The proof includes a smoothing iteration, constraint propagation, affine completion and the late horizon. |
| Does smallness in the earlier single weighted norm justify these imports? | No. Proposition 5.2 gives an exact vacuum end without the required expansion in the stated chart. The general exterior problem under only that bound is outside the theorem. |

The previous text and its compiled copy are preserved in [historical](historical/). Certificate files and the [research ledger](research_ledger.md) track a separate proposed multiplier argument. That argument still has open analytic steps. Its verifiers should continue to reject the incomplete status package.

## Reproduction

Run from this directory with a standard TeX Live installation, Python 3 and SymPy.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error black_hole_stability_conjecture.tex
python3 -m unittest discover -s tests -p 'test_exterior_stability_identities.py' -v
python3 -m unittest discover -s tests -p 'test_*unconditional_completion*.py' -v
python3 route_status.py
python3 report_unconditional_completion_status.py
```

The six new checks cover geodesic normalization and acceleration, the Kerr area and normal, the Cotton calculation, trace reversal, the Hamiltonian root, and the smoothing exponents. They check local identities. The global PDE results remain mathematical inputs to the paper.
