"""Exact local checks for the exterior-stability manuscript.

Run with Python 3 and SymPy. These tests cover tensor and scalar identities.
They do not test the global PDE estimates or certify the stability theorem.
"""

from fractions import Fraction
import unittest

try:
    import sympy as sp
except ImportError:
    sp = None


@unittest.skipIf(sp is None, "Install sympy to check the symbolic identities")
class LocalIdentities(unittest.TestCase):
    def assert_zero(self, expr):
        self.assertEqual(sp.simplify(expr), 0)

    def test_schwarzschild_normalization_and_radial_geodesic(self):
        r, m = sp.symbols("r m", positive=True)
        f = 1 - 2*m/r
        vr = -sp.sqrt(2*m/r)
        vv = 1/(1-vr)
        self.assert_zero(-f*vv**2 + 2*vv*vr + 1)
        self.assert_zero(f*vv-vr-1)
        self.assert_zero(sp.diff(vv, r)*vr + sp.diff(f, r)*vv**2/2)
        self.assert_zero(sp.diff(vr, r)*vr + sp.diff(f, r)*(f*vv**2/2-vv*vr))
        time_left = 2*r**sp.Rational(3, 2)/(3*sp.sqrt(2*m))
        self.assert_zero(vr*sp.diff(time_left, r)+1)

    def test_ingoing_kerr_normal_and_area(self):
        r, m, a, s = sp.symbols("r m a s", positive=True)
        # s = sin(theta)^2, 0 < s <= 1. Variables are v, r, theta, phi.
        sig = r**2 + a**2*(1-s)
        delta = r**2-2*m*r+a**2
        b = 2*m*r/sig
        g = sp.Matrix([
            [b-1, 1, 0, -a*s*b],
            [1, 0, 0, -a*s],
            [0, 0, sig, 0],
            [-a*s*b, -a*s, 0, (r**2+a**2+a**2*s*b)*s],
        ])
        grad_r = sp.Matrix([r**2+a**2, delta, 0, a])/sig
        for v in g*grad_r - sp.Matrix([0, 1, 0, 0]):
            self.assert_zero(v)
        area = (r**2+a**2)**2-a**2*delta*s
        self.assert_zero(g[2:, 2:].det()-area*s)
        # A sum of positive terms for r,m>0 and 0<=s<=1.
        self.assert_zero(sp.diff(area, r) - (4*r**3+2*r*a**2*(2-s)+2*m*a**2*s))

    def test_cotton_from_connection_variation(self):
        x, y = sp.symbols("x y", real=True)
        z, p = sp.symbols("z p", positive=True)
        xyz = (x, y, z)
        f = (x**2+y**2+z**2)**(-p/2)

        def component(h):
            # Compute D Ric from D Gamma so the specialized formula in
            # the paper is not used as the definition of this test.
            def gamma(k, i, j):
                return (h[j, k].diff(xyz[i]) + h[i, k].diff(xyz[j])
                        - h[i, j].diff(xyz[k])) / 2

            def ricci(i, j):
                return sum(gamma(k, i, j).diff(xyz[k])
                           - gamma(k, k, i).diff(xyz[j]) for k in range(3))

            scalar = sum(ricci(i, i) for i in range(3))
            return (ricci(0, 0) - scalar/4).diff(z) - ricci(0, 2).diff(x)

        self.assert_zero(component(f * sp.eye(3)))
        axis = component(sp.diag(f, -f, 0)).subs({x: 0, y: 0})
        self.assert_zero(axis - p**2*(p+2)*z**(-p-3)/2)

    def test_trace_reversed_gauge_constraint(self):
        z = sp.Matrix(sp.symbols("z0:4"))
        e = sp.Matrix([1, 0, 0, 0])
        g = sp.diag(-1, 1, 1, 1)
        d = (e*z.T+z*e.T)/2
        rev = d - g*(g*d).trace()/2
        self.assertEqual(rev[0, :].T, z/2)

    def test_transverse_null_root(self):
        a, b, c, w = sp.symbols("a b c w")
        p = -c/(b+w)
        for expr in (a*p**2 + 2*b*p + c, a*p + b - w):
            num = sp.together(expr).as_numer_denom()[0]
            self.assert_zero(sp.rem(num, w**2 - (b**2-a*c), w))


class SmoothingBounds(unittest.TestCase):
    def test_iteration_has_strict_slack(self):
        # Exponents in units of the derivative loss d.
        growth = Fraction(3, 2)
        high, low, regularity = 6, -12, 40
        source_at_d = low + Fraction(high-low, regularity-1)
        self.assertLess(1+source_at_d, -10)
        self.assertLess(high+2, growth*high)
        self.assertLess(3-regularity+high, growth*low)
        self.assertLess(-20, growth*low)
        self.assertLessEqual((-10+growth*high)/2, Fraction(-1, 2))


if __name__ == "__main__":
    unittest.main()

