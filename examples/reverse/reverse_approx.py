"""
Approximate reverse
===================

Find thermodynamic parameters for a given peak of the gravitational wave spectrum.
This is very much work in progress and not yet functional.
"""

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from pttools.omgw0.approx import f0_peak_approx, omgw0_h2_approx
import pttools.type_hints as th
from pttools.utils.time import log_duration


def solvable(
        params: th.FloatArr1D,
        f_peak_target: float,
        omgw0_h2_peak_target: float,
        temp: float,
        ge_star: float) -> float:
    """This function is minimized when the parameters produce the desired peak frequency and amplitude"""
    alpha, kappa_v, r_star = params
    f0_peak = f0_peak_approx(temp, r_star=r_star, ge_star=ge_star)
    omgw0_h2_peak = omgw0_h2_approx(
        f=f0_peak, alpha=alpha, kappa_v=kappa_v, r_star=r_star, temp=temp, ge_star=ge_star, f0_peak=f0_peak)
    f_diff = np.log10(f0_peak) - np.log10(f_peak_target)
    omega_diff = np.log10(omgw0_h2_peak) - np.log10(omgw0_h2_peak_target)
    diff = f_diff**2 + omega_diff**2
    print(f"alpha={alpha}, kappa_v={kappa_v}, r_star={r_star}, f_diff={f_diff}, omega_diff={omega_diff}, diff={diff}")
    return diff


def solver(
        f_peak_target: float,
        omgw0_h2_peak_target: float,
        v_wall_guess: float,
        alpha_n_guess: float,
        r_star_guess: float,
        temp: float,
        ge_star: float) -> tuple[float | None, float | None, float | None, float]:
    """Find thermodynamic parameters for a given peak of the gravitational wave spectrum"""
    # The limits for v_wall and alpha_n come from the limits of the suppression data.
    x0 = np.array([v_wall_guess, alpha_n_guess, r_star_guess])
    sol: OptimizeResult = minimize(
        solvable,
        x0=x0,
        args=(f_peak_target, omgw0_h2_peak_target, temp, ge_star),
        bounds=((1e-3, 0.1), (1e-4, 0.999), (1e-4, 0.1))
    )
    err = solvable(sol.x, f_peak_target, omgw0_h2_peak_target, temp, ge_star)
    if not sol.success:
        return None, None, None, err
    return *sol.x, err


@log_duration
def main() -> None:
    """Usage example"""
    print("Starting solver")
    temp = 100  # GeV
    ge_star = 100
    ret = solver(
        f_peak_target=6e-3, omgw0_h2_peak_target=3e-11,
        # f_peak_target = 1e-3, omgw0_h2_peak_target=3e-11,
        # f_peak_target = 6e-3, omgw0_h2_peak_target=1e-11,
        v_wall_guess=0.5, alpha_n_guess=0.05, r_star_guess=0.1,
        temp=temp, ge_star=ge_star
    )
    print("Results:")
    alpha  = ret[0]
    kappa_v = ret[1]
    r_star = ret[2]
    if alpha is None or kappa_v is None or r_star is None:
        print(f"The solver did not converge. diff={ret[3]}")
        return
    f0_peak = f0_peak_approx(temp, r_star=r_star, ge_star=ge_star)
    omgw0_h2_peak = omgw0_h2_approx(
        f=f0_peak, alpha=alpha, kappa_v=kappa_v, r_star=r_star, temp=temp, ge_star=ge_star, f0_peak=f0_peak
    )
    print(
        f"v_wall={ret[0]}, alpha_n={ret[1]}, r_star={ret[2]}, "
        f"f0_peak={f0_peak}, omgw0_h2_peak={omgw0_h2_peak}, diff={ret[3]}"
    )


if __name__ == "__main__":
    main()
