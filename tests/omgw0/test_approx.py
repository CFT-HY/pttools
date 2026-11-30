r"""Tests for the approximations of $\Omega_{\text{gw},0}$ of :py:mod:`pttools.omgw0.approx`."""

import unittest

import numpy as np

from pttools.omgw0.approx import S_sw_approx, f0_peak_approx, f_peak_approx, omgw_approx

#: Frequencies for the tests
F: np.ndarray = np.array([1e-4, 1e-3, 1e-2])


class ApproxTest(unittest.TestCase):
    r"""Tests for the approximations of :caprini_2016:`\ ` eqs. 13-15.

    The reference values are the existing output of the functions.
    """

    @staticmethod
    def test_f0_peak_approx() -> None:
        r"""Test $f_{\text{peak},0}$ against the reference values."""
        np.testing.assert_allclose(f0_peak_approx(100., r_star=0.1, ge_star=100.), 0.0005565449172733789, rtol=1e-12)
        np.testing.assert_allclose(
            f0_peak_approx(200., r_star=0.05, ge_star=106.75), 0.002250547547739778, rtol=1e-12)

    @staticmethod
    def test_f0_peak_approx_literature() -> None:
        r"""Test $f_{\text{peak},0}$ against :caprini_2016:`\ ` eq. 15.

        $$f_\text{sw} = 1.9 \cdot 10^{-5} \text{Hz} \frac{1}{v_w} \frac{\beta}{H_*} \frac{T_*}{100 \text{GeV}}
        \left( \frac{g_*}{100} \right)^\frac{1}{6},$$
        where $r_* = (8 \pi)^\frac{1}{3} v_w \frac{H_*}{\beta}$.
        """
        v_wall = 0.5
        beta_tilde = 100.
        r_star = (8 * np.pi)**(1/3) * v_wall / beta_tilde
        for ge_star in (10., 100., 106.75):
            expected = 1.9e-5 / v_wall * beta_tilde * 200. / 100 * (ge_star / 100)**(1/6)
            np.testing.assert_allclose(f0_peak_approx(200., r_star=r_star, ge_star=ge_star), expected, rtol=1e-12)

    @staticmethod
    def test_f_peak_approx() -> None:
        r"""Test $f_\text{peak}$ against the reference value."""
        np.testing.assert_allclose(f_peak_approx(0.5, 10.), 23.094010767585033, rtol=1e-12)

    @staticmethod
    def test_omgw_approx() -> None:
        r"""Test $\Omega_{\text{gw},0}$ against the reference values."""
        np.testing.assert_allclose(
            omgw_approx(F, alpha=0.1, kappa_v=0.3, r_star=0.1, temp=100., ge_star=100.),
            [9.33239961e-11, 1.36981214e-09, 4.52775390e-13], rtol=1e-8)
        np.testing.assert_allclose(
            omgw_approx(F, alpha=0.2, kappa_v=0.4, r_star=0.05, temp=200., ge_star=106.75),
            [1.82575077e-12, 1.13186154e-09, 1.16858197e-10], rtol=1e-8)

    @staticmethod
    def test_omgw_approx_ge_star_scaling() -> None:
        r"""Test that $\Omega_{\text{gw},0} \propto (100 / g_*)^\frac{1}{3}$ for a fixed peak frequency."""
        kwargs = {"alpha": 0.1, "kappa_v": 0.3, "r_star": 0.1, "f0_peak": 1e-3}
        ref = omgw_approx(F, ge_star=100., **kwargs)
        for ge_star in (10., 106.75, 1000.):
            np.testing.assert_allclose(
                omgw_approx(F, ge_star=ge_star, **kwargs), ref * (100 / ge_star)**(1/3), rtol=1e-12)

    @staticmethod
    def test_S_sw_approx() -> None:
        r"""Test the spectral shape $S_\text{sw}$ against the reference values, and that its peak is 1."""
        np.testing.assert_allclose(S_sw_approx(F, 1e-3), [0.00690678, 1., 0.00185262], rtol=1e-5)
        assert S_sw_approx(1e-3, 1e-3) == 1.


if __name__ == "__main__":
    unittest.main()
