"""Constants for the bubble module."""

from math import sqrt
import typing as tp

from pttools.utils.module import public_contents_table

__all__ = [
    "ALPHA_PLUS_MAX_DEF",
    "CS0",
    "CS0_2",
    "DEFAULT_ADIABATIC_INDEX",
    "DEFAULT_DELTA_N",
    "DEFAULT_NU_GDH2024",
    "DEFAULT_N_XI",
    "DEFAULT_SOLVER_RTOL",
    "DEFAULT_T_END",
    "DXI_SMALL",
    "FIND_ALPHA_PLUS_TOL",
    "JUNCTION_CACHE_SIZE",
    "JUNCTION_RTOL",
    "MU_BAG",
    "N_XI_MAX",
    "THIN_SHELL_T_POINTS_MIN",
]

# -----
# Default values
# -----
DEFAULT_ADIABATIC_INDEX: float = 4 / 3
r"""
Default mean adiabatic index $\Gamma$, aka. adiabatic ratio.

This is the value for an ultrarelativistic plasma, or the bag model with $V = 0$.
In the bag model,
$$\Gamma \equiv \frac{w}{e} = \frac{4aT^4}{3aT^4 + V} \approx \frac{4}{3}$$.

For the corresponding function, please see
:py:func:`pttools.bubble.thermo.mean_adiabatic_index`.
"""

#: Default $\delta_n = 0$, which corresponds to the bag model with $V_- = 0$.
DEFAULT_DELTA_N: float = 0.
#: Default number of entries in $\xi$ array
DEFAULT_N_XI: int = 5000
#: $\nu_\text{gdh2024}$ of :giombi_2024_cs:`\ ` eq. 2.11 for the bag model
DEFAULT_NU_GDH2024: float = 0.
#: Default relative tolerance for the hybrid solvers
DEFAULT_SOLVER_RTOL: float = 1e-10
#: Integration limit for the parametric form of the fluid equations
DEFAULT_T_END: float = 50.

# -----
# Limits
# -----
#: Maximum number of entries in $\xi$ array
N_XI_MAX: int = 1000000
#: Limit of points for a shell to be so thin that it should be re-computed with more points
THIN_SHELL_T_POINTS_MIN: int = 100

# -----
# Tolerances
# -----
#: How accurate is $\alpha_+ (\alpha_n)$
FIND_ALPHA_PLUS_TOL: float = 1e-6
# JUNCTION_ATOL: float = 2.4e-8
#: Relative tolerance of the junction solver
JUNCTION_RTOL: float = 1e-6

# -----
# Constants
# -----
ALPHA_PLUS_MAX_DEF: tp.Final[float] = 1 / 3
r"""
Fluid must flow into the bubble
($\tilde{v}_+ > 0$) in :py:func:`pttools.bubble.v_plus`.
For the deflagration branch, which has the negative sign,
this requires that $\alpha_+ < \frac{1}{3}$.
This applies for both subsonic deflagrations and hybrids.
:notes:`\ ` p. 36
"""

#: $c_s$, bag model sound speed
CS0: tp.Final[float] = 1 / sqrt(3)
#: $c_s^2$, bag model sound speed squared
CS0_2: tp.Final[float] = 1 / 3

#: Difference between consequent $\xi$ values
DXI_SMALL: float = 1. / DEFAULT_N_XI
#: Cache size for the junction solver
JUNCTION_CACHE_SIZE: int = 1024

#: $\mu = 1 + \frac{1}{c_s^2}$ of the bag model
MU_BAG: float = 4.


if __name__ == "__main__":
    print(public_contents_table())
