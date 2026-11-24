"""Tests for plotting examples."""

import unittest

import numpy as np

from examples.basic import basic, datamodel, parallel, spectra
from examples.const_cs import (
    const_cs,
    const_cs_bag_comparison,
    const_cs_find,
    const_cs_gw,
    const_cs_xi_v,
    const_cs_xi_v_w,
)
from examples.dataset import load, save
from examples.entropy import entropy_comparison, entropy_grid, entropy_old, entropy_profile
from examples.gksvdv import (
    gksvdv_bubble,
    gksvdv_comparison,
    gksvdv_fig2,
    gksvdv_testing,
    gksvdv_testing2,
    gksvdv_testing3,
)
from examples.lattice import (
    chw19,
    lattice_growth,
    lattice_gw_asymptote,
    lattice_quantities,
    lattice_spectra,
    lattice_suppression,
)
from examples.low_k import low_k
from examples.props import (
    chapman_jouguet,
    const,
    delta_theta,
    ke_frac,
    n_points,
    noise,
    reference_props,
    ssm_process,
    suppression,
    vp_vm_plane,
    w_by_w,
    xi_kappa,
)
from examples.reverse import reverse, reverse_approx
from examples.solvers import bag, old_new, xi_kappa_bag
from examples.standard_model import standard_model_xi_v
from pttools.analysis.dataset import WARM_UP_ACCURACY
from pttools.export import Importer, Table
from pttools.plot import close_figs
from pttools.speedup.options import NUMBA_DISABLE_JIT
from tests.utils.const import (
    LOW_ACCURACY_SPECTRUM_KWARGS,
    TEST_ACCURACY,
    TEST_N_POINTS_REFERENCE,
    TEST_N_POINTS_VALUES,
    TEST_RESULT_PATH,
)
from tests.utils.mark import mark_xfail_pickle_without_jit, skip_slow, uses_parallel


class ExampleTest(unittest.TestCase):
    """Tests that run the examples and close the resulting figures."""

    # Basic
    @staticmethod
    def test_basic() -> None:
        """Test that the example ``examples.basic.basic`` runs without errors."""
        close_figs(*basic.main())

    @staticmethod
    def test_datamodel() -> None:
        """Test that the example ``examples.basic.datamodel`` runs without errors."""
        close_figs(datamodel.main())

    @staticmethod
    def test_parallel() -> None:
        """Test that the example ``examples.basic.parallel`` runs without errors."""
        close_figs(parallel.main().fig)

    @staticmethod
    def test_spectra() -> None:
        """Test that the example ``examples.basic.spectra`` runs without errors."""
        close_figs(spectra.main())

    # ConstCS
    @staticmethod
    def test_const_cs() -> None:
        """Test that the example ``examples.const_cs.const_cs`` runs without errors."""
        plot, fig1, fig2 = const_cs.main()
        close_figs(plot.fig, fig1, fig2)

    @staticmethod
    def test_const_cs_bag_comparison() -> None:
        """Test that the example ``examples.const_cs.const_cs_bag_comparison`` runs without errors."""
        close_figs(const_cs_bag_comparison.main().fig)

    @staticmethod
    def test_const_cs_find() -> None:
        """Test that the example ``examples.const_cs.const_cs_find`` runs without errors."""
        const_cs_find.main()

    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_const_cs_gw() -> None:
        """Test that the example ``examples.const_cs.const_cs_gw`` runs without errors."""
        figs1, figs2, _table = const_cs_gw.main(spectrum_kwargs=LOW_ACCURACY_SPECTRUM_KWARGS)
        close_figs(*figs1)
        close_figs(*figs2.flat)

    @staticmethod
    def test_const_cs_xi_v() -> None:
        """Test that the example ``examples.const_cs.const_cs_xi_v`` runs without errors."""
        close_figs(const_cs_xi_v.main())

    @staticmethod
    def test_plot_const_cs_xi_v_w() -> None:
        """Test that the example ``examples.const_cs.const_cs_xi_v_w`` runs without errors."""
        const_cs_xi_v_w.main().fig()

    # Dataset
    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_dataset_save_load() -> None:
        """Test that ``examples.dataset.save`` creates a dataset and ``examples.dataset.load`` loads it."""
        path = TEST_RESULT_PATH / "const_cs_dataset.h5"
        save.main(
            n_points=save.MIN_POINTS, path=path, overwrite=True, max_workers=4, progress_interval=0,
            accuracy=WARM_UP_ACCURACY
        )
        grid = save.create_grid(save.MIN_POINTS)
        with Importer(path, verify=True) as importer:
            assert importer.n_models == grid.n_models
            assert importer.n_bubbles == grid.n_bubbles
            assert 0 < importer.n_spectra_f <= grid.n_spectra
            failed = importer.read(Table.BUBBLES, "failed")
        assert failed.dtype == np.bool_
        close_figs(*load.main(path, verify=True))

    @staticmethod
    def test_dataset_save_dry_run() -> None:
        """Test that the size of the dataset can be estimated without computing it."""
        path = TEST_RESULT_PATH / "const_cs_dataset_dry_run.h5"
        path.unlink(missing_ok=True)
        save.main(n_points=save.SIZES["large"], path=path, dry_run=True, accuracy=WARM_UP_ACCURACY)
        assert not path.exists()

    # Entropy
    @staticmethod
    def test_entropy_comparison() -> None:
        """Test that the example ``examples.entropy.entropy_comparison`` runs without errors."""
        entropy_comparison.main()

    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_entropy_grid() -> None:
        """Test that the example ``examples.entropy.entropy_grid`` runs without errors."""
        close_figs(entropy_grid.main())

    @staticmethod
    @unittest.expectedFailure
    def test_entropy_old() -> None:
        """Run the example ``examples.entropy.entropy_old``, which is currently expected to fail."""
        close_figs(entropy_old.main())

    @staticmethod
    def test_entropy_profile() -> None:
        """Test that the example ``examples.entropy.entropy_profile`` runs without errors."""
        close_figs(entropy_profile.main())

    # GKSVDV
    @staticmethod
    def test_gksvdv_bubble() -> None:
        """Test that the example ``examples.gksvdv.gksvdv_bubble`` runs without errors."""
        close_figs(gksvdv_bubble.main())

    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_gksvdv_comparison() -> None:
        """Test that the example ``examples.gksvdv.gksvdv_comparison`` runs without errors."""
        close_figs(*gksvdv_comparison.main(n_v_walls=5))

    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_gksvdv_fig2() -> None:
        """Test that the example ``examples.gksvdv.gksvdv_fig2`` runs without errors."""
        close_figs(*gksvdv_fig2.main(n_v_walls=5))

    @staticmethod
    def test_gksvdv_testing() -> None:
        """Test that the example ``examples.gksvdv.gksvdv_testing`` runs without errors."""
        close_figs(gksvdv_testing.main())

    @staticmethod
    def test_gksvdv_testing2() -> None:
        """Test that the example ``examples.gksvdv.gksvdv_testing2`` runs without errors."""
        close_figs(gksvdv_testing2.main())

    @staticmethod
    def test_gksvdv_testing3() -> None:
        """Test that the example ``examples.gksvdv.gksvdv_testing3`` runs without errors."""
        close_figs(gksvdv_testing3.main())

    # Lattice
    @staticmethod
    def test_lattice_quantities() -> None:
        """Test that the example ``examples.lattice.lattice_quantities`` runs without errors.

        Without the simulation data the example is skipped.
        """
        close_figs(*lattice_quantities.main().values())

    @staticmethod
    def test_lattice_growth() -> None:
        """Test that the example ``examples.lattice.lattice_growth`` runs without errors.

        Without the simulation data the example is skipped.
        """
        close_figs(*lattice_growth.main().values())

    @staticmethod
    def test_lattice_spectra() -> None:
        """Test that the example ``examples.lattice.lattice_spectra`` runs without errors.

        Without the simulation data the example is skipped.
        """
        close_figs(*lattice_spectra.main().values())

    @staticmethod
    def test_lattice_gw_asymptote() -> None:
        """Test that the example ``examples.lattice.lattice_gw_asymptote`` runs without errors."""
        close_figs(*lattice_gw_asymptote.main().values())

    @staticmethod
    def test_chw19() -> None:
        """Test that the example ``examples.lattice.chw19`` runs without errors for one run.

        Without the simulation data the example is skipped.
        """
        close_figs(*chw19.main(["alph-0.5-vw-0.92-Nb-8-L-480-dx-2.0"]).values())

    @staticmethod
    def test_lattice_suppression() -> None:
        """Test that the example ``examples.lattice.lattice_suppression`` runs without errors."""
        close_figs(*(plot.fig for plot in lattice_suppression.main()))

    # Low-k
    @staticmethod
    def test_low_k() -> None:
        """Test that the example ``examples.low_k.low_k`` runs without errors."""
        close_figs(low_k.main())

    @staticmethod
    def test_plot_chapman_jouguet() -> None:
        """Test that the example ``examples.props.chapman_jouguet`` runs without errors."""
        close_figs(chapman_jouguet.main().fig)

    @staticmethod
    def test_const() -> None:
        """Test that the example ``examples.props.const`` runs without errors."""
        assert set(const.main()) == {"bubble", "ssm", "omgw0"}

    @staticmethod
    def test_delta_theta() -> None:
        """Test that the example ``examples.props.delta_theta`` runs without errors."""
        delta_theta.main().fig()

    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_ke_frac() -> None:
        """Test that the example ``examples.props.ke_frac`` runs without errors."""
        close_figs(ke_frac.main())

    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_n_points() -> None:
        """Test that the example ``examples.props.n_points`` runs without errors."""
        close_figs(*n_points.main(
            cases=n_points.CASES[:2],
            values=TEST_N_POINTS_VALUES,
            base=WARM_UP_ACCURACY,
            reference=TEST_N_POINTS_REFERENCE,
            accuracy=TEST_ACCURACY,
        ))

    @staticmethod
    def test_noise() -> None:
        """Test that the example ``examples.props.noise`` runs without errors."""
        close_figs(noise.main())

    @staticmethod
    def test_reference_props() -> None:
        """Test that the example ``examples.props.reference_props`` runs without errors."""
        close_figs(reference_props.main())

    @staticmethod
    def test_ssm_process() -> None:
        """Test that the example ``examples.props.ssm_process`` runs without errors."""
        close_figs(*ssm_process.main())

    @staticmethod
    def test_suppression() -> None:
        """Test that the example ``examples.props.suppression`` runs without errors."""
        close_figs(*[plot.fig for (name, plot) in suppression.main().items()])

    @staticmethod
    def test_vm_vp_plane() -> None:
        """Test that the example ``examples.props.vp_vm_plane`` runs without errors."""
        close_figs(vp_vm_plane.main())

    @staticmethod
    def test_w_by_w() -> None:
        """Test that the example ``examples.props.w_by_w`` runs without errors."""
        close_figs(w_by_w.main())

    @staticmethod
    @mark_xfail_pickle_without_jit
    @skip_slow
    @uses_parallel
    def test_xi_kappa() -> None:
        """Test that the example ``examples.props.xi_kappa`` runs without errors."""
        close_figs(xi_kappa.main(n_v_walls=3))

    # Reverse
    @staticmethod
    def test_reverse() -> None:
        """Test that the example ``examples.reverse.reverse`` runs without errors.

        The accuracy and the number of iterations are reduced, as the result is not compared with a reference.
        Without Numba, even the second iteration would take several minutes,
        as the first step of the optimizer goes to the boundary of the parameter space,
        where the spectra are slower to compute, and therefore only one iteration is run.
        """
        reverse.main(n_t=TEST_ACCURACY.nT, n_z_lookup=TEST_ACCURACY.n_z_lookup, maxiter=1 if NUMBA_DISABLE_JIT else 2)

    @staticmethod
    def test_reverse_approx() -> None:
        """Test that the example ``examples.reverse.reverse_approx`` runs without errors."""
        close_figs(reverse_approx.main())

    # Solvers
    @staticmethod
    def test_bag() -> None:
        """Test that the example ``examples.solvers.bag`` runs without errors."""
        close_figs(bag.main())

    @staticmethod
    def test_old_new() -> None:
        """Test that the example ``examples.solvers.old_new`` runs without errors.

        Without Numba, the accuracy is reduced, as the default accuracy would take several minutes.
        """
        close_figs(old_new.main(accuracy=TEST_ACCURACY if NUMBA_DISABLE_JIT else None))

    @staticmethod
    def test_xi_kappa_bag() -> None:
        """Test that the example ``examples.solvers.xi_kappa_bag`` runs without errors."""
        close_figs(xi_kappa_bag.main())

    # Standard Model
    @staticmethod
    def test_standard_model() -> None:
        """Test that the example ``examples.standard_model.standard_model`` runs without errors."""
        import examples.standard_model.standard_model as script  # noqa: PLC0415
        close_figs(script.fig)
        close_figs(script.plot.fig)
        close_figs(script.plot2.fig)

    @staticmethod
    def test_standard_model_xi_v() -> None:
        """Test that the example ``examples.standard_model.standard_model_xi_v`` runs without errors."""
        close_figs(standard_model_xi_v.main())


if __name__ == "__main__":
    unittest.main()
