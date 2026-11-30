r"""Approximations for $\Omega_{\text{gw},0}$."""

import math

import numpy as np

from pttools.omgw0 import const
from pttools.type_hints import FloatOrArr

__all__ = ["S_sw_approx", "f0_peak_approx", "f_peak_approx", "omgw0_h2_approx"]


def omgw0_h2_approx[T: FloatOrArr](
        f: T,
        alpha: T | float,
        kappa_v: T | float,
        r_star: T | float,
        temp: T | float = const.DEFAULT_T_STAR,
        ge_star: T | float = const.DEFAULT_GE_STAR,
        f0_peak: T | float | None = None) -> T:
    r"""$\Omega_{\text{gw},0} h^2$, approximate GW power spectrum of sound waves today.

    $$h^2 \Omega_{\text{sw}}(f) = 2.65 \cdot 10^{-6} \frac{H_*}{\beta}
    \left( \frac{\kappa_v \alpha}{1 + \alpha} \right)^2
    \left( \frac{100}{g_*} \right)^\frac{1}{3} v_w S_{\text{sw}}(f)$$
    :caprini_2016:`\ ` eq. 13, where $g_* = g_{e,*} = g_{s,*}$.
    The mean bubble separation of exponential nucleation $R_* = (8 \pi)^\frac{1}{3} \frac{v_w}{\beta}$
    (:caprini_2020:`\ ` eq. 6 without the correction for deflagrations)
    gives $\frac{H_*}{\beta} v_w = (8 \pi)^{-\frac{1}{3}} r_*$.

    :param f: $f$, frequencies today in Hz
    :param alpha: $\alpha$, transition strength
    :param kappa_v: $\kappa_v$, fraction of the latent heat that is transformed into bulk motion of the fluid
    :param r_star: $r_* = H_* R_*$, Hubble-scaled mean bubble separation
    :param temp: $T_*$, temperature at the time of GW production in GeV
    :param ge_star: $g_{e,*}$, degrees of freedom for energy density at the time of GW production.
        The article assumes $g_{s,*} = g_{e,*}$.
    :param f0_peak: $f_\text{sw}$, peak frequency today in Hz. Defaults to :py:func:`f0_peak_approx`.
    :return: $\Omega_{\text{gw},0} h^2$
    """
    if f0_peak is None:
        f0_peak = f0_peak_approx(temp, r_star, ge_star)
    return \
        2.65e-6 * (8*np.pi)**(-1/3) * r_star * ((kappa_v * alpha) / (1 + alpha))**2 * (100 / ge_star)**(1/3) * \
        S_sw_approx(f, f0_peak)


def S_sw_approx[T: FloatOrArr](f: T, f_peak: T | float) -> T:
    r""":caprini_2016:`\ ` eq. 14."""
    f_relative = f / f_peak
    return f_relative**3 * (7 / (4 + 3 * f_relative**2)) ** (7/2)  # pyrefly: ignore[bad-return]


def f_peak_approx[T: FloatOrArr](v_wall: T, beta: T | float) -> T:
    r"""$f_\text{peak}$, approximate peak frequency of the sound wave GW spectrum at the time of GW production.

    $$f_\text{peak} = \frac{2 \beta}{\sqrt{3} v_{\text{wall}}}$$
    This corresponds to the peak frequency before redshifting in :caprini_2016:`\ ` eq. 15.

    :param v_wall: $v_\text{wall}$, wall speed
    :param beta: $\beta$, inverse duration of the phase transition
    :return: $f_\text{peak}$, peak frequency
    """
    return 2 * beta / (math.sqrt(3) * v_wall)  # pyrefly: ignore[bad-return]


def f0_peak_approx[T: FloatOrArr](temp: T, r_star: T | float, ge_star: T | float) -> T:
    r""":caprini_2016:`\ ` eq. 15.

    :param ge_star: $g_{e,*}$, degrees of freedom for energy density at the time of GW production.
        The article assumes $g_{s,*} = g_{e,*}$.
    """
    # return 1.9e-5 * beta * temp / (v_wall * H_star * 100) * (ge_star / 100) ** (1/6)
    return 1.9e-5 * (8 * np.pi)**(1/3) / r_star * temp / 100 * (ge_star / 100) ** (1/6)
