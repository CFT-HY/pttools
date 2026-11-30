r"""Tests for importing the data of hydrodynamic lattice simulations."""

from pathlib import Path
import tempfile
import typing as tp
import unittest

import numpy as np
import pytest

from pttools.lattice import (
    CHRW25_RUNS,
    INPUT_FILE_NAME,
    LatticeComparison,
    LatticeRun,
    Quantity,
    chrw25_data_dir,
    compare_chrw25_runs,
    integral_scale,
    load_chrw25_run,
    load_chrw25_runs,
    mean_square,
    parse_input_file,
    read_globals,
)
from pttools.omgw0 import const, freq
from pttools.omgw0.base import BaseOmgw0
from pttools.omgw0.noise import signal_to_noise_ratio
from pttools.omgw0.spectrum import Spectrum
from pttools.ssm.nucleation import NucType
from pttools.ssm.suppression import SuppressionMethod
from pttools.ssm.suppression.fit import lattice_artifact_start
from tests.utils.const import LOW_ACCURACY_SPECTRUM_KWARGS

#: Columns of the ``.out`` file that are used by the importer
OUT_COLUMNS: tuple[str, ...] = (
    "step", "time", "rest E sym", "rest E broken", "kin fluid sym", "kin fluid broken",
    "pressure sym", "pressure broken", "N broken", "N links",
)


class SyntheticRunTest(unittest.TestCase):
    """Tests with a small synthetic run directory with known values."""

    L: tp.ClassVar[int] = 64
    n_bubbles: tp.ClassVar[int] = 8
    dt: tp.ClassVar[float] = 0.2
    epsilon_0: tp.ClassVar[float] = 0.5
    enthalpy: tp.ClassVar[float] = 0.6
    tmpdir: tp.ClassVar[tempfile.TemporaryDirectory]
    lattice_run: tp.ClassVar[LatticeRun]

    @classmethod
    @tp.override
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.TemporaryDirectory()
        path = Path(cls.tmpdir.name)
        (path / INPUT_FILE_NAME).write_text(
            f"# Comment\nLx {cls.L}\nLy {cls.L}\nLz {cls.L}\ndx 1.0\ndt {cls.dt} # time step\n"
            f"bubbles {cls.n_bubbles}\nTconst 0.25\n\n",
            encoding="utf-8")
        volume = cls.L**3
        steps = np.arange(0, 1001, 50)
        rows = []
        for step in steps:
            # rest E + pressure = enthalpy * volume, rest E = epsilon_0 * volume at step 0
            rest_e = cls.epsilon_0 * volume
            pressure = (cls.enthalpy - cls.epsilon_0) * volume
            rows.append([step, step * cls.dt, rest_e / 2, rest_e / 2, 0.01 * volume, 0.01 * volume,
                         pressure / 2, pressure / 2, step, 100])
        lines = [",".join(OUT_COLUMNS)] + [",".join(f"{value:f}" for value in row) for row in rows]
        (path / "run_1.out").write_text("\n".join(lines) + "\n", encoding="utf-8")

        k = (np.arange(cls.L) + 0.5) * 2 * np.pi / cls.L
        counts = np.ones_like(k)
        counts[-5:] = 0
        for step in (0, 500, 1000):
            for quantity in Quantity:
                amplitude = step / 1000 if quantity == Quantity.GW_TT else 1.
                p = amplitude * k**3 * np.exp(-k)
                np.savetxt(path / f"{quantity.file_prefix}{step}.txt", np.column_stack((k, p, counts)))
        cls.lattice_run = LatticeRun(path, v_wall=0.5, alpha_n=0.1, nuc_type=NucType.SIMULTANEOUS)

    @classmethod
    @tp.override
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def test_params(self) -> None:
        """The parameters are read from the input file."""
        params = parse_input_file(self.lattice_run.path / INPUT_FILE_NAME)
        assert params["dt"] == "0.2"
        assert self.lattice_run.L == self.L
        assert self.lattice_run.n_bubbles == self.n_bubbles
        assert self.lattice_run.T_n == 0.25
        assert self.lattice_run.R_star == pytest.approx(self.L / 2)

    def test_globals(self) -> None:
        r"""$\bar{\epsilon}_0$, $H_n$, $\bar{w}$ and $\Gamma$ are computed from the ``.out`` file."""
        assert self.lattice_run.epsilon_0 == pytest.approx(self.epsilon_0)
        assert self.lattice_run.H_star == pytest.approx(np.sqrt(8 * np.pi * self.epsilon_0 / 3))
        assert self.lattice_run.r_star == pytest.approx(self.lattice_run.H_star * self.lattice_run.R_star)
        assert self.lattice_run.enthalpy(500) == pytest.approx(self.enthalpy)
        assert self.lattice_run.mean_adiabatic_index(500) == pytest.approx(self.enthalpy / self.epsilon_0)
        assert self.lattice_run.time(500) == pytest.approx(100)
        # Linear extrapolation beyond the last row
        assert self.lattice_run.time(1100) == pytest.approx(220)
        np.testing.assert_allclose(self.lattice_run.ubarf_global, np.sqrt(0.02 / self.enthalpy))

    def test_steps(self) -> None:
        """The available time steps are found from the file names."""
        assert self.lattice_run.steps(Quantity.X_DIV).tolist() == [0, 500, 1000]

    def test_empty_bins_removed(self) -> None:
        """The bins without modes and the first bin, which contains only the zero mode, are removed."""
        k, _, counts = self.lattice_run.power_spectrum(Quantity.X_DIV, 500)
        assert k.size == self.L - 6
        assert k[0] == pytest.approx(1.5 * 2 * np.pi / self.L)
        assert np.all(counts > 0)

    def test_rms(self) -> None:
        r"""$\bar{U}$ is computed from $X$ normalised by $\bar{w}$."""
        k, p, _ = self.lattice_run.power_spectrum(Quantity.X_DIV, 500)
        assert self.lattice_run.rms(Quantity.X_DIV, 500) == pytest.approx(np.sqrt(mean_square(k, p) / self.enthalpy))
        assert self.lattice_run.rms(Quantity.VEL_DIV, 500) == pytest.approx(np.sqrt(mean_square(k, p)))
        spectrum = self.lattice_run.spectrum(500)
        assert spectrum.ubar_par == pytest.approx(self.lattice_run.rms(Quantity.X_DIV, 500), rel=1e-3)

    def test_mean_square_analytic(self) -> None:
        r"""For $\mathcal{P} = k^3 e^{-k}$, $\int \frac{dk}{k} \mathcal{P} = 2$ and $\xi = \Gamma(2) / 2 = 1/2$."""
        k = np.linspace(1e-4, 60, 100000)
        p = k**3 * np.exp(-k)
        assert mean_square(k, p) == pytest.approx(2, rel=1e-6)
        assert integral_scale(k, p) == pytest.approx(0.5, rel=1e-6)

    def test_gw_rate(self) -> None:
        r"""The GW power growth rate is $\Delta \mathcal{P}_\text{gw} / (\bar{\epsilon}_0 H_n \Delta t H_n R_*)$."""
        spectrum = self.lattice_run.spectrum(1000, 500)
        k, p, _ = self.lattice_run.power_spectrum(Quantity.GW_TT, 1000)
        delta_t = 500 * self.dt
        run = self.lattice_run
        expected = 0.5 * p / self.epsilon_0 / (run.H_star * delta_t) / (run.H_star * run.R_star)
        np.testing.assert_allclose(spectrum.pow_gw_rate, expected)
        np.testing.assert_allclose(spectrum.y, k * self.lattice_run.R_star)
        assert self.lattice_run.omega_gw(1000) == pytest.approx(mean_square(k, p) / self.epsilon_0)

    def test_omega_gw_rate_series(self) -> None:
        r"""The growth rate of $\Omega_\text{gw}$ is the finite difference, which is constant for the linear growth."""
        t, rate = self.lattice_run.omega_gw_rate_series(500)
        run = self.lattice_run
        np.testing.assert_allclose(t, [50., 150.])
        expected = (run.omega_gw(1000) - run.omega_gw(500)) / (run.H_star * 500 * self.dt) / run.r_star
        np.testing.assert_allclose(rate, expected, rtol=1e-12)

    def test_ssm_spectrum(self) -> None:
        """The SSM spectrum has the parameters of the run, simultaneous nucleation and no suppression."""
        ssm = self.lattice_run.ssm_spectrum(compute=False, r_star=0.1)
        assert (ssm.bubble.v_wall, ssm.bubble.alpha_n) == (0.5, 0.1)
        assert ssm.nuc_type == NucType.SIMULTANEOUS
        assert ssm.suppression_method == SuppressionMethod.NONE
        assert ssm.r_star == 0.1

    def test_spectrum_omgw0_base(self) -> None:
        """By default, the Hubble rate and the bubble spacing of the spectrum should be those of the run."""
        spectrum = self.lattice_run.spectrum(500)
        assert isinstance(spectrum, BaseOmgw0)
        assert spectrum.r_star == self.lattice_run.r_star
        assert spectrum.R_star == self.lattice_run.R_star
        assert spectrum.H_star == pytest.approx(self.lattice_run.H_star, rel=1e-15)
        np.testing.assert_array_equal(
            spectrum.pow_gw_flat, self.lattice_run.pow_normalised(Quantity.GW_TT, 500)[1])

    def test_spectrum_expansion(self) -> None:
        r"""The GW power spectrum is reduced by the expansion of the universe during $t$ as in the SSM."""
        r_star = 0.1
        spectrum = self.lattice_run.spectrum(1000, 500, r_star=r_star)
        assert spectrum.nu_gdh2024 == 0
        assert spectrum.dilution_of_e == 1
        assert spectrum.delta_tau_v == pytest.approx(1000 * self.dt / self.lattice_run.R_star, rel=1e-12)
        x = r_star * spectrum.delta_tau_v
        # For radiation domination: eta_v / Delta eta_v = 1 / (1 + Delta eta_v / eta_*)
        assert spectrum.eta_ratio == pytest.approx(x, rel=1e-15)
        assert spectrum.expansion_factor == pytest.approx(1 / (1 + x), rel=1e-12)
        assert spectrum.pow_gw_scale == pytest.approx(spectrum.pow_gw_r_star_scale / (1 + x), rel=1e-12)
        np.testing.assert_allclose(spectrum.pow_gw, spectrum.pow_gw_flat / (1 + x), rtol=1e-12)
        # The relation of the SSM: P_gw = r_* H_* eta_v (a_*/a_r)^(2 nu / (1 + nu)) * mean growth rate
        mean_rate = spectrum.pow_gw_flat / (r_star**2 * spectrum.delta_tau_v)
        np.testing.assert_allclose(
            spectrum.pow_gw, r_star * spectrum.H_star_eta_v * spectrum.dilution_of_e * mean_rate, rtol=1e-12)
        np.testing.assert_allclose(spectrum.omgw0_h2(), spectrum.F_gw0_h2() * spectrum.pow_gw, rtol=1e-15)

        # Another equation of state and dilution
        other = self.lattice_run.spectrum(1000, 500, r_star=r_star, nu_gdh2024=0.2, a_star_a_r_ratio=0.5)
        assert other.dilution_of_e == pytest.approx(0.5**(0.4 / 1.2), rel=1e-15)
        assert other.eta_ratio == pytest.approx(x / 1.2, rel=1e-15)
        assert other.expansion_factor == pytest.approx(
            other.H_star_eta_v / (r_star * other.delta_tau_v), rel=1e-12)
        np.testing.assert_allclose(
            other.pow_gw, other.expansion_factor * other.dilution_of_e * spectrum.pow_gw_flat, rtol=1e-12)

    def test_spectrum_r_star(self) -> None:
        r"""The flat-space GW power spectrum should be scaled with $r_*^2$, and the other spectra should not change."""
        r_star = 0.1
        ref = self.lattice_run.spectrum(1000, 500)
        spectrum = self.lattice_run.spectrum(1000, 500, r_star=r_star)
        assert spectrum.r_star == r_star
        assert spectrum.R_star == ref.R_star
        assert spectrum.H_star * spectrum.R_star == pytest.approx(r_star, rel=1e-15)
        assert ref.pow_gw_r_star_scale == 1
        assert spectrum.pow_gw_r_star_scale == pytest.approx((r_star / self.lattice_run.r_star)**2, rel=1e-15)
        np.testing.assert_allclose(spectrum.pow_gw_flat, spectrum.pow_gw_r_star_scale * ref.pow_gw_flat, rtol=1e-15)
        np.testing.assert_array_equal(spectrum.y, ref.y)
        np.testing.assert_array_equal(spectrum.pow_U_par, ref.pow_U_par)
        np.testing.assert_array_equal(spectrum.pow_gw_rate, ref.pow_gw_rate)
        with pytest.raises(ValueError, match="r_star must be positive"):
            self.lattice_run.spectrum(500, r_star=-1.)

    def test_spectrum_omgw0(self) -> None:
        r"""The conversion to $\Omega_{\text{gw},0}$ should use the given $r_*$, $T_*$, $g_{e,*}$ and $g_{s,*}$."""
        spectrum = self.lattice_run.spectrum(1000, r_star=0.1, T_star=200., ge_star=90., gs_star=100.)
        assert (spectrum.T_star, spectrum.ge_star, spectrum.gs_star) == (200., 90., 100.)
        assert spectrum.f_star0 == freq.f_star0(T_star=200., ge_star=90., gs_star=100.)
        # The energy density at GW formation is in physical units, unlike H_star, which is in lattice units.
        assert spectrum.e_star == pytest.approx(np.pi**2 / 30 * 90. * 200.**4, rel=1e-14)
        np.testing.assert_allclose(spectrum.f(), freq.f(z=spectrum.y, r_star=0.1, f_star0=spectrum.f_star0))
        np.testing.assert_allclose(spectrum.omgw0_h2(), spectrum.F_gw0_h2() * spectrum.pow_gw)
        assert spectrum.snr()[0] > 0
        # Defaults
        spectrum = self.lattice_run.spectrum(1000, ge_star=80.)
        assert (spectrum.T_star, spectrum.ge_star, spectrum.gs_star) == (const.DEFAULT_T_STAR, 80., 80.)

    def test_spectrum_valid_slice(self) -> None:
        r"""The lattice artifact at high $z$ is excluded from the valid part of the spectrum and from the SNR."""
        spectrum = self.lattice_run.spectrum(1000, r_star=0.1)
        assert spectrum.valid_slice == slice(None)
        np.testing.assert_array_equal(spectrum.f(valid=True), spectrum.f())
        with pytest.raises(ValueError, match="valid"):
            spectrum.f(spectrum.y, valid=True)

        # A main peak that falls by many orders of magnitude, followed by a separate high-z peak
        spectrum = self.lattice_run.spectrum(1000, r_star=0.1)
        i = np.arange(spectrum.y.size)
        i_peak2 = spectrum.y.size - 5
        spectrum.pow_gw = 1e-10 * (np.exp(-((i - 10) / 4)**2) + 1e-4 * np.exp(-((i - i_peak2) / 2)**2))
        i_artifact = lattice_artifact_start(spectrum.y, spectrum.pow_gw)
        assert i_artifact is not None
        assert 10 < i_artifact < i_peak2
        assert spectrum.valid_slice == slice(None, i_artifact)
        f = spectrum.f()[:i_artifact]
        omgw0_h2 = spectrum.omgw0_h2()[:i_artifact]
        np.testing.assert_array_equal(spectrum.f(valid=True), f)
        np.testing.assert_array_equal(spectrum.omgw0_h2(valid=True), omgw0_h2)
        snr, f_snr, omgw0_h2_snr, _, _ = spectrum.snr()
        np.testing.assert_array_equal(f_snr, f)
        np.testing.assert_array_equal(omgw0_h2_snr, omgw0_h2)
        assert snr == signal_to_noise_ratio(f=f, signal=omgw0_h2)[0]

    def test_read_globals_incomplete_last_row(self) -> None:
        """The incomplete last row of an interrupted run should be ignored."""
        path = self.lattice_run.path / "run_1.out"
        lines = path.read_text(encoding="utf-8").splitlines()
        truncated = Path(self.tmpdir.name) / "truncated.out"
        truncated.write_text("\n".join([*lines, lines[-1].rsplit(",", 3)[0] + ","]) + "\n", encoding="utf-8")
        ref = read_globals(path)
        data = read_globals(truncated)
        assert data.keys() == ref.keys()
        for key, values in ref.items():
            np.testing.assert_array_equal(data[key], values)

    def test_comparison_scalars(self) -> None:
        """The table of the scalar comparison has the values of the simulation and of PTtools, and their ratio."""
        ssm = self.lattice_run.ssm_spectrum(y=np.logspace(-1, 3, 200), r_star=0.1, **LOW_ACCURACY_SPECTRUM_KWARGS)
        comparison = LatticeComparison(self.lattice_run.spectrum(1000, 500, r_star=0.1), ssm=ssm)
        scalars = comparison.scalars()
        assert list(scalars.columns) == ["Simulation", "PTtools", "Ratio"]
        assert scalars.index.name == "Quantity"
        np.testing.assert_allclose(scalars["Ratio"], scalars["Simulation"] / scalars["PTtools"])
        assert scalars.loc["Gamma", "Simulation"] == pytest.approx(self.lattice_run.mean_adiabatic_index(1000))
        assert scalars.loc["Gamma", "PTtools"] == pytest.approx(ssm.bubble.mean_adiabatic_index)

    def test_comparison_check_ssm(self) -> None:
        """Warnings are logged if the parameters of the SSM spectrum differ from those of the simulation spectrum."""
        spectrum = self.lattice_run.spectrum(1000, 500, r_star=0.1, T_star=100, ge_star=100)
        ssm = self.lattice_run.ssm_spectrum(compute=False, r_star=0.1)
        bubble = ssm.bubble

        def omgw0_spectrum(
                T_star: float = 100, ge_star: float = 100, gs_star: float = 100,
                nuc_type: NucType = NucType.SIMULTANEOUS) -> Spectrum:
            return Spectrum(
                bubble, r_star=0.1, T_star=T_star, ge_star=ge_star, gs_star=gs_star, nuc_type=nuc_type, compute=False)

        with self.assertNoLogs("pttools.lattice.comparison", level="WARNING"):
            LatticeComparison._check_ssm(spectrum, ssm)  # noqa: SLF001
            LatticeComparison._check_ssm(spectrum, omgw0_spectrum())  # noqa: SLF001
        cases = {
            "nucleation type": omgw0_spectrum(nuc_type=NucType.EXPONENTIAL),
            "r_star": self.lattice_run.ssm_spectrum(compute=False, r_star=0.2),
            "T_star": omgw0_spectrum(T_star=200),
            "ge_star": omgw0_spectrum(ge_star=50),
            "gs_star": omgw0_spectrum(gs_star=50),
        }
        for name, case in cases.items():
            with self.subTest(name), self.assertLogs("pttools.lattice.comparison", level="WARNING") as logs:
                LatticeComparison._check_ssm(spectrum, case)  # noqa: SLF001
            assert len(logs.output) == 1
            assert name in logs.output[0]
        with self.assertLogs("pttools.lattice.comparison", level="WARNING") as logs:
            LatticeComparison._check_ssm(self.lattice_run.spectrum(1000, 500), ssm)  # noqa: SLF001
        assert len(logs.output) == 1
        assert "r_star" in logs.output[0]

    def test_gw_rate_requires_step_prev(self) -> None:
        """The growth rate cannot be computed without the earlier time step."""
        with pytest.raises(ValueError, match="step_prev"):
            _ = self.lattice_run.spectrum(1000).pow_gw_rate

    def test_delta_steps(self) -> None:
        """The difference of the time steps requires the earlier time step, as does the comparison."""
        assert self.lattice_run.spectrum(1000, 500).delta_steps == 500
        spectrum = self.lattice_run.spectrum(1000)
        with pytest.raises(ValueError, match="step_prev"):
            _ = spectrum.delta_steps
        with pytest.raises(ValueError, match="step_prev"):
            LatticeComparison(spectrum)


class LoadRunsTest(unittest.TestCase):
    r"""Tests for loading the runs of :correia_2025:`\ ` when the data is not available."""

    @staticmethod
    def test_missing_data() -> None:
        """Missing data raises an error, or returns an empty dict if allowed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "missing"
            assert not load_chrw25_runs(path, missing_ok=True)
            with pytest.raises(FileNotFoundError):
                load_chrw25_runs(path)
            assert not compare_chrw25_runs(path=path, missing_ok=True)
            with pytest.raises(FileNotFoundError):
                compare_chrw25_runs(path=path)


@pytest.mark.skipif(chrw25_data_dir() is None, reason="The data of Correia et al. is not available.")
class CorreiaDataTest(unittest.TestCase):
    r"""Tests with the data of :correia_2025:`\ `, which are skipped if the data is not available."""

    def test_load_runs(self) -> None:
        """All the runs are loaded with the parameters of :py:data:`pttools.lattice.chrw25.CHRW25_RUNS`."""
        runs = load_chrw25_runs()
        assert list(runs) == list(CHRW25_RUNS)
        for name, run in runs.items():
            assert (run.name, run.v_wall, run.alpha_n) == (name, CHRW25_RUNS[name].v_wall, CHRW25_RUNS[name].alpha_n)

    def test_table_iv(self) -> None:
        r"""The maximum of $\bar{U}_\parallel$ and the shock time agree with :correia_2025:`\ ` table IV."""
        for name, ubar_max, t_sh in (("detonation", 0.35, 2920), ("deflagration", 0.21, 4958)):
            with self.subTest(name=name):
                run = load_chrw25_run(name)
                assert run.R_star == pytest.approx(1024)
                assert run.ubar_par_max[1] == pytest.approx(ubar_max, abs=0.005)
                # The zero mode has to be excluded for this agreement, see LatticeRun.power_spectrum().
                assert run.t_sh == pytest.approx(t_sh, abs=2)

    def test_table_v(self) -> None:
        r"""The indices of the extrapolation of the GW power agree with :correia_2025:`\ ` tables IV and V.

        The fits use the last time steps of the scripts of the article,
        see :py:attr:`pttools.lattice.params.LatticeRunParams.fit_step_end`.
        """
        cases = (
            ("detonation", CHRW25_RUNS["detonation"].fit_step_end, (1.48, 0.23, 2.40, 0.61)),
            ("deflagration", CHRW25_RUNS["deflagration"].fit_step_end, (0.86, 0.01, 0.74, 0.79)),
        )
        for name, step_end, (zeta, lambda_, prediction, d_tot) in cases:
            with self.subTest(name=name):
                run = load_chrw25_run(name)
                assert run.kinetic_energy_decay_index(step_end).index == pytest.approx(zeta, abs=0.01)
                # The uncertainty of the detonation is 0.02 in the article.
                assert run.integral_scale_growth_index(step_end).index == pytest.approx(lambda_, abs=0.02)
                assert run.gw_growth_index_prediction(step_end)[0] == pytest.approx(prediction, abs=0.015)
                assert run.omega_gw_asymptote(step_end=step_end).index == pytest.approx(d_tot, abs=0.01)

    def test_artifact(self) -> None:
        r"""The GW power growth rate of fig. 5 has its peak at $kR_* \approx 4$-$7$ and a separate high-$k$ peak."""
        from pttools.ssm.suppression import lattice_artifact_start  # noqa: PLC0415
        for name, meta in CHRW25_RUNS.items():
            with self.subTest(name=name):
                spectrum = load_chrw25_run(name).spectrum(*meta.fig_steps)
                rate = spectrum.pow_gw_rate
                assert 3 < spectrum.y[np.argmax(rate)] < 8
                i_artifact = lattice_artifact_start(spectrum.y, rate)
                assert i_artifact is not None
                assert 300 < spectrum.y[i_artifact] < 3000


if __name__ == "__main__":
    unittest.main()
