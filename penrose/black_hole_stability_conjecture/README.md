# Exterior stability of subextremal Kerr black holes

[Read the paper](black_hole_stability_conjecture.pdf) · [LaTeX source](black_hole_stability_conjecture.tex) · [Archived manuscript](historical/black_hole_stability_conjecture.tex)

**The original Master Stability statement is false.** The unperturbed Schwarzschild bridge has zero perturbation in every norm in the question. An observer falling radially with unit conserved energy from radius $r_0$ reaches unbounded curvature after proper time $2r_0^{3/2}/(3\sqrt{2M})$. Proposition 2.1 also gives an incomplete null geodesic.

**The exterior statement holds under the precise data conditions of Theorems 4.1 or 5.1.** For each fixed $|a|<M$, the future exterior has complete null infinity and converges polynomially to a nearby Kerr solution. The nonlinear inputs are [Jérémie Szeftel, Theorem 1.4](https://arxiv.org/abs/2609.40068v2) for admissible initial layers and [Peter Hintz, Theorem 13.1](https://arxiv.org/abs/2606.28253v2) for Cauchy data with specified asymptotic expansions. These are distinct theorems with different gauges and norms. The paper uses these preprints with attribution. Corollary 12.1 states the resulting Sobolev estimate.

## Where to read the proofs

| Question | Result |
| --- | --- |
| Does the old norm guarantee small initial energy variation? | Theorem 3.2 constructs smooth vacuum data converging to Schwarzschild with diverging ADM energy. For metric weight $1/2<q<1$ it proves the sharp threshold $q_k=3/2$ for energy control at this bridge in the stated norm convention. |
| Can an unweighted whole-slice estimate hold? | Theorem 3.1 gives a scalar-flat counterexample for the specified Kerr comparisons. Corollary 10.1 gives a weighted replacement. |
| Which mass does the exterior approach? | Theorem 4.1 identifies the final Bondi mass and bounds the remaining flux with the time normalization of Klainerman–Szeftel (3.8.13). Section 2 tests the proposed balance against stationary mass variations. |
| What enters the Cauchy proof? | Theorem 5.1 checks the required data. Sections 6–8 discuss the iteration with derivative loss, constraint propagation and affine conformal completion. Proposition 5.2 shows that the old smallness condition alone does not give the expansion in the chosen chart. |
| What happens at and inside the horizon? | Corollary 9.1 proves null incompleteness in the full development using trapped spheres. Corollary 9.2 proves future affine completeness of late horizon generators and bounds the remaining area increase by $O((1+\tau)^{-3-2\alpha_K})$. |
| Can a trapped photon have a superradiant frequency? | Theorems 11.1–11.2 prove the exact minimum of the frequency ratio. Corollary 11.3 gives a localized commutator. Theorem 11.4 controls rays in a time-dependent perturbation on a fixed exterior annulus. |

## The trapping calculation

Write $d=\sqrt{1-a^2/M^2}$ and let $y_*\in(0,2]$ solve $y_*^2(3-y_*)=4d^2$. For the two-sided trapped set $\Gamma$ of nonzero Kerr null covectors, $E=-\xi_t$, $L=\xi_\phi$, and $\Omega_H=a/(2Mr_+)$, the paper proves

$$
\min_{\Gamma}\frac{E-\Omega_H L}{E}
=\frac{(y_*-d)(y_*+d+2d/y_*)}{2(1+d)}
\ge (1-\sqrt{3}/2)d.
$$

The coefficient is optimal as $d\downarrow0$. The separation itself is known in the Kerr literature. The proof gives an explicit escape function and tracks the gap along a perturbed ray for a long but finite interval. In particular, the earlier periodic-orbit condition is vacuous for the physical superradiant band. This conclusion depends on the actual cutoff support. It does not imply the global integrated wave estimate required by the [earlier certificate program](research_ledger.md).

The argument gives no spin-uniform nonlinear threshold, extremal stability theorem or general exterior theorem under just the single norm of the archived draft. The certificate files retain their separate status.

## Reproduction

Use a standard TeX Live installation, Python 3 and SymPy from this directory.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error black_hole_stability_conjecture.tex
python3 -m unittest discover -s tests -p 'test_exterior_stability_identities.py' -v
python3 -m unittest discover -s tests -p 'test_kerr_trapping_and_energy.py' -v
python3 -m unittest discover -s tests -p 'test_*unconditional_completion*.py' -v
python3 report_unconditional_completion_status.py
```

The first two test groups check 16 identities and estimates. The last group checks ten cases for the historical completion verifier and report. The current historical package is expected to be rejected. These tests do not certify the global PDE theorems.
