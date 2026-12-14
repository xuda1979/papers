"""Exact algebra for the shell construction, horizon and Kerr flow.

The PDE theorems, ODE bounds and functional estimates require the proofs
in the manuscript. No numerical test or finite certificate replaces them.
"""

import unittest

try:
    import sympy as sp
except ImportError:
    sp = None


@unittest.skipIf(sp is None, "Install sympy for symbolic identity checks")
class TrappingAndEnergy(unittest.TestCase):
    def zero(self, expr):
        self.assertEqual(sp.cancel(expr), 0)

    def test_transverse_traceless_symbol(self):
        x, y, z = sp.symbols("x y z")
        xi = sp.Matrix([x, y, z])
        B = xi.dot(xi) * sp.eye(3) - xi * xi.T
        T = sp.diag(1, -1, 0)
        TT = B * T * B - (B * T).trace() * B / 2
        for component in TT - TT.T:
            self.zero(component)
        self.zero(TT.trace())
        for component in TT * xi:
            self.zero(component)
        self.assertEqual(TT.subs({x: 0, y: 0, z: 1}), T)

    def test_conformal_divergence_cancellation(self):
        # gamma = phi**4 delta, k = phi**(-2) S. Check the terms with
        # derivatives of phi separately from phi**(-6) div_delta S.
        u = sp.symbols("phi", positive=True)
        du = sp.symbols("ux uy uz")
        x, y, b, c, d = sp.symbols("x y b c d")
        S = sp.Matrix([[x, b, c], [b, y, d], [c, d, -x-y]])
        I = sp.eye(3)

        def christoffel(k, i, j):
            return 2 * (I[k, i] * du[j] + I[k, j] * du[i]
                        - I[i, j] * du[k]) / u

        for i in range(3):
            terms = sum(-2 * du[j] * S[i, j] / u**3 for j in range(3))
            terms -= sum((christoffel(k, j, i) * S[k, j]
                          + christoffel(k, j, j) * S[i, k]) / u**2
                         for j in range(3) for k in range(3))
            self.zero(terms / u**4)

    def test_shell_scaling_exponents(self):
        b, q, qk, j = sp.symbols("b q qk j")
        # Exponents of R for the shell integral and each local squared norm.
        amplitude = b / 2 - sp.Rational(3, 2)
        self.zero(2 * amplitude + 3 - b)
        self.zero(2 * (amplitude - j) + 2 * (qk + j) - (b + 2*qk - 3))
        self.zero(2 * (b - 1 - j) + 2 * (q + j) - 2 * (b + q - 1))

    def test_horizon_nonaffinity_and_area(self):
        rp, rm, a, x = sp.symbols("rp rm a x", positive=True)
        r = sp.symbols("r")
        rho2 = r**2 + a**2 * x**2
        delta = (r-rp)*(r-rm)
        b = (r**2 + a**2 - delta) / rho2  # N(v-r)
        kappa = (sp.diff(delta / rho2, r) / (2*b)).subs(r, rp)
        self.zero(kappa - (rp-rm)/(2*(rp**2+a**2)))
        area = (r**2+a**2)**2 - a**2*delta*(1-x**2)
        self.zero(area.subs(r, rp) - (rp**2+a**2)**2)

    def test_null_hamiltonian_from_boyer_lindquist(self):
        r, m, a, s = sp.symbols("r m a s", positive=True)
        E, L, nu, eta = sp.symbols("E L nu eta")
        # s = sin(theta)**2. Invert the metric independently of separation.
        rho2 = r**2 + a**2*(1-s)
        delta = r**2-2*m*r+a**2
        k = 2*m*r/rho2
        block = sp.Matrix([[k-1, -a*k*s], [-a*k*s, (r**2+a**2+a**2*k*s)*s]])
        self.zero(block.det() + delta*s)
        v = sp.Matrix([-E, L])
        contraction = (v.T * block.adjugate() * v)[0] / (-delta*s)
        P = (r**2+a**2)*E-a*L
        K = eta**2 + (L-a*E*s)**2/s
        self.zero(rho2 * contraction + delta*nu**2 + eta**2
                  - (delta*nu**2 + K - P**2/delta))
        self.zero(K - (L-a*E)**2 - eta**2 - (1-s)*(L**2/s-a**2*E**2))

    def test_full_radial_poisson_bracket_off_shell(self):
        r, m, a, nu, E, L, K = sp.symbols("r m a nu E L K")
        delta = r**2 - 2*m*r + a**2
        P = (r**2+a**2)*E-a*L
        f = r**2+a**2-2*r*delta/(r-m)
        D = a*L-E*f
        h = (delta*nu**2 + K - P**2/delta)/2

        def flow(g):
            return sp.diff(h, nu)*sp.diff(g, r) - sp.diff(h, r)*sp.diff(g, nu)

        self.zero(-sp.diff(f, r)-2*(r-m)-2*m*(m**2-a**2)/(r-m)**2)
        radial = (r-m)*D*(nu**2+P**2/delta**2)
        self.zero(flow(P*nu) - radial)
        self.zero(flow(P*D*nu) - D*radial + E*sp.diff(f, r)*P*delta*nu**2)

    def test_opposite_sign_square_remainder(self):
        r, m, delta, e, p = sp.symbols("r m delta e p", positive=True)
        t = 2*r*delta*e/(r-m)
        self.zero((r-m)*(t+p)**2 - 8*r*delta*e*p - (r-m)*(t-p)**2)

    def test_trapped_radial_relations_and_photon_polynomial(self):
        y, d = sp.symbols("y d", positive=True)
        r = 1+y
        spin2 = 1-d**2
        delta = r**2-2*r+spin2
        F = 2-y**2+d**2+2*d**2/y
        self.zero(F - (r**2+spin2-2*r*delta/y))
        K = (r**2+spin2-F)**2/delta
        self.zero(K - 4*(1+y)**2*(y**2-d**2)/y**2)
        self.zero(K - (F-spin2)**2/spin2
                  - (1+y)**3*(y**2*(3-y)-4*d**2)/(spin2*y**2))
        self.zero((F-spin2).subs(d**2, y**2*(3-y)/4) - (2-y)*(1+y)**2/2)
        self.zero(F.subs({y: 2, d: 1}))
        self.zero(K.subs({y: 2, d: 1})-27)

    def test_exact_gap_and_near_extremal_limit(self):
        y, d, z = sp.symbols("y d z", positive=True)
        F = 2-y**2+d**2+2*d**2/y
        gap = 1-F/(2*(1+d))
        self.zero(gap - (y-d)*(y+d+2*d/y)/(2*(1+d)))
        ratio = sp.cancel((gap/d).subs(d, z*y))
        self.zero(ratio - (1-z) - (1-z)**2*(1+2*z)*y/(2*z*(1+z*y)))
        self.zero(ratio.subs({y: 0, z: sp.sqrt(3)/2}) - 1 + sp.sqrt(3)/2)
        self.assertTrue(1-sp.sqrt(3)/2 > sp.Rational(1, 8))
        self.zero(gap.subs({y: 2, d: 1})-1)

    def test_both_spin_signs_at_an_exact_corotating_orbit(self):
        # y*=1, d**2=1/2, M=1, E=1. Check the original radial potential.
        r = sp.symbols("r")
        for a in (sp.sqrt(2)/2, -sp.sqrt(2)/2):
            d = sp.sqrt(1-a**2)
            L = sp.Rational(5, 2)/a
            delta = r**2-2*r+a**2
            R = (r**2+a**2-a*L)**2-delta*(L-a)**2
            self.zero(R.subs(r, 2))
            self.zero(sp.diff(R, r).subs(r, 2))
            omega = a / (2*(1+d))
            self.zero(1-omega*L - (1-d)*(1+3*d)/(2*(1+d)))
            self.assertTrue(1-omega*L > d/8)


if __name__ == "__main__":
    unittest.main()
