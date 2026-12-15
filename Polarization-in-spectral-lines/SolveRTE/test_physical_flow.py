import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from atmosphere import C_LIGHT
from compare_hanle_zeeman import calculate_comparison, comparison_terms, no_alignment, plot_run_comparison
from compare_magnetic_rf import (RUN_LABELS, convergence_summary, main as rf_comparison_main,
                                 plot_rf_comparison, rf_runs, rf_terms)
from formal_solver import solve_delo
from grid_opacity import H_PLANCK, eta0, fill_grid, planck
from line_profiles import voigt_function
from plot_model_file import (
    DEFAULT_MODEL, build_grid, cumulative_tau, plt, read_model,
    resolve_model, transfer,
)
from plot_physical_flow import (continuum_from_line_center, emergent_continuum_intensity,
                                magnetic_response, model_parameters,
                                physical_flow, plot_magnetic_propagation_maps, plot_magnetic_response,
                                plot_magnetic_response_maps, response_per_km,
                                plot_spectra, spherical_field_cartesian, wavelength_grid)


class PhysicalFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.col, header = read_model(resolve_model(DEFAULT_MODEL))
        cls.line, cls.v_turb = model_parameters(cls.col, header, 87.62)
        cls.wavelength, cls.width = wavelength_grid(
            cls.line, cls.line.doppler_width(cls.col["T_K"], cls.v_turb), 31, 8, None)
        cls.mu = np.array([0.5, 1.0])

    def test_hanle_comparison_controls_and_normalization(self):
        col = dict(self.col)
        for key in ("Jbar21_re", "Jbar21_im", "Jbar22_re", "Jbar22_im"):
            col[key] = self.col["Jbar20"] * 0.1
        isotropic = no_alignment(col)
        for key in ("Jbar20", "Jbar21_re", "Jbar21_im", "Jbar22_re", "Jbar22_im"):
            np.testing.assert_array_equal(isotropic[key], 0.)
            self.assertTrue(np.any(col[key] != 0.))
        wavelength = self.wavelength[::10]
        stokes = calculate_comparison(col, self.line, self.v_turb, wavelength, 0.5,
                                       [0., 50.], 90., 0., 0.)
        self.assertEqual(stokes.shape, (3, 2, 4, len(wavelength)))
        np.testing.assert_allclose(stokes[1, 0], stokes[2, 0], rtol=1e-12, atol=1e-20)
        self.assertGreater(np.max(np.abs(stokes[2, 1] - stokes[1, 1])), 1e-8 * np.max(stokes[2, 1, 0]))
        continuum = emergent_continuum_intensity(col, self.line, self.v_turb, wavelength, [0.5])[:, 0]
        terms = comparison_terms(stokes, continuum)
        np.testing.assert_allclose(terms.sum(axis=0), stokes[2] / continuum, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(terms[2, 0], 0., atol=1e-15)

    def test_hanle_switch_propagates_through_response(self):
        wavelength = self.wavelength[::10]
        options = dict(step=0.5, spherical=[50., 90., 0.], emergent_only=True, gamma=np.pi / 2)
        full = magnetic_response(self.col, self.line, self.v_turb, wavelength, [0.5], [59], **options)[1]
        off = magnetic_response(self.col, self.line, self.v_turb, wavelength, [0.5], [59],
                                hanle=False, **options)[1]
        self.assertEqual(full.shape, (3, 1, 1, 4, len(wavelength), 1, 1))
        self.assertGreater(np.max(np.abs(full - off)), 0.)
        isotropic = no_alignment(self.col)
        a = magnetic_response(isotropic, self.line, self.v_turb, wavelength, [0.5], [59], **options)[1]
        b = magnetic_response(isotropic, self.line, self.v_turb, wavelength, [0.5], [59],
                              hanle=False, **options)[1]
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-20)

    def test_comparison_rf_runs_and_convergence(self):
        wavelength = self.wavelength[::10]
        options = dict(spherical=[20., 90., 0.], d2=0., gamma=np.pi / 2)
        baselines, responses = rf_runs(self.col, self.line, self.v_turb, wavelength, 0.5,
                                       [59], step=0.5, angle_step=1., **options)
        self.assertEqual(responses.shape, (3, 3, 1, 1, 4, len(wavelength), 1, 1))
        expected = magnetic_response(self.col, self.line, self.v_turb, wavelength, [0.5], [59],
                                     step=0.5, angle_step=1., gamma=np.pi / 2, emergent_only=True,
                                     spherical=[20., 90., 0.])
        np.testing.assert_array_equal(baselines[2], expected[0])
        np.testing.assert_array_equal(responses[2], expected[1])
        terms = rf_terms(responses)
        np.testing.assert_allclose(terms[3], responses[1] - responses[0], atol=0.)
        np.testing.assert_allclose(terms[4], responses[2] - responses[1], atol=0.)
        continuum = np.linspace(1., 2., len(wavelength))
        change, amplitude = convergence_summary(responses * 2, responses, continuum)
        normalized = np.abs(terms / continuum[None, None, None, None, None, :, None, None])
        np.testing.assert_allclose(amplitude, np.max(normalized, axis=(2, 3, 4, 5, 6, 7)))
        np.testing.assert_allclose(change, amplitude)

    def test_comparison_rf_maps_show_signed_differences(self):
        wavelength = self.wavelength[::10]
        n = len(self.col["height_km"])
        responses = np.zeros((3, 3, n, 1, 4, len(wavelength), 1, 1))
        responses[0] = 1.
        responses[1] = 3.
        responses[2] = -1.
        stokes = np.ones((3, 4, len(wavelength)))
        with patch("matplotlib.figure.Figure.savefig") as save, \
                patch("compare_magnetic_rf.plt.close") as close:
            plot_rf_comparison(responses, stokes, np.full(len(wavelength), 2.),
                               self.col["height_km"], wavelength, [20., 90., 0.],
                               0.5, 0.5, 1., Path("unused"))
            self.assertEqual(save.call_count, 3)
            plot_rf_comparison(responses, stokes, np.full(len(wavelength), 2.),
                               self.col["height_km"], wavelength, [20., 90., 0.],
                               0.5, 0.5, 1., Path("unused"), plot_differences=True)
        figures = [call.args[0] for call in close.call_args_list]
        self.addCleanup(lambda: [plt.close(fig) for fig in figures])
        self.assertEqual(save.call_count, 9)
        filenames = [call.args[0].name for call in save.call_args_list]
        self.assertTrue(all(name.startswith("rf_comparison_") for name in filenames[:3]))
        for figure, filename in zip(figures, filenames):
            maps = [ax for ax in figure.axes if ax.get_ylabel().endswith("Height [km]")]
            expected = (1., -2.) if filename.startswith("rf_difference_") else (0.5, 1.5, -0.5)
            self.assertEqual(len(maps), 4 * len(expected))
            for component in range(4):
                group = maps[component * len(expected):(component + 1) * len(expected)]
                self.assertEqual(len({ax.collections[0].get_clim() for ax in group}), 1)
                for ax, value in zip(group, expected):
                    np.testing.assert_allclose(ax.collections[0].get_array(), value)
                    np.testing.assert_allclose(ax.get_ylim(), (self.col["height_km"][-1], 800.))

    def test_saved_rf_can_be_replotted_without_recalculation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, outdir = Path(tmp) / "rf.npz", Path(tmp) / "plots"
            np.savez_compressed(path, responses=np.ones((3, 3, 3, 1, 4, 3, 1, 1)),
                                stokes=np.ones((3, 3, 4, 3, 1, 1)),
                                height_km=[900., 400., 0.], wavelength_cm=[4.5e-5, 4.6e-5, 4.7e-5],
                                continuum_intensity_nu=[2., 2., 2.], spherical=[20., 90., 0.],
                                run_order=RUN_LABELS, depth_indices=[0, 1, 2], mu=0.5,
                                step_gauss=0.5, angle_step_deg=1.)
            arguments = ["compare_magnetic_rf.py", "--plot-only", str(path),
                         "--outdir", str(outdir), "--plot-differences"]
            with patch.object(sys, "argv", arguments), \
                    patch("compare_magnetic_rf.plot_rf_comparison") as plot, \
                    patch("compare_magnetic_rf.rf_runs") as calculate:
                rf_comparison_main()
            self.assertTrue(outdir.is_dir())
            calculate.assert_not_called()
            self.assertTrue(plot.call_args.kwargs["plot_differences"])
            np.testing.assert_array_equal(plot.call_args.args[1], np.ones((3, 4, 3)))

    def test_direct_comparison_plots_use_each_normalized_run(self):
        stokes = np.arange(3 * 2 * 4 * 3, dtype=float).reshape(3, 2, 4, 3) - 25
        stokes[:, :, 0] = np.arange(18, dtype=float).reshape(3, 2, 3) + 10
        continuum = np.array([2., 3., 4.])
        expected = stokes.copy()
        expected[:, :, 0] = stokes[:, :, 0] / continuum
        expected[:, :, 1:] = 100 * stokes[:, :, 1:] / stokes[:, :, 0, None, :]
        fields = np.array([0., 20.])
        with patch("matplotlib.figure.Figure.savefig") as save, \
                patch("compare_hanle_zeeman.plt.close") as close:
            plot_run_comparison(stokes, continuum, self.wavelength[:3], fields,
                                90., 0., 0.5, Path("unused"))
        figures = [call.args[0] for call in close.call_args_list]
        self.addCleanup(lambda: [plt.close(fig) for fig in figures])
        self.assertEqual(len(figures), 9)
        for component, figure in enumerate(figures[:4]):
            images = [ax.images[0] for ax in figure.axes[:3]]
            for run, image in enumerate(images):
                np.testing.assert_allclose(image.get_array(), expected[run, :, component])
            self.assertEqual(len({image.get_clim() for image in images}), 1)
        for field_index, figure in enumerate(figures[4:6]):
            for component, ax in enumerate(figure.axes):
                for run, line in enumerate(ax.lines):
                    np.testing.assert_allclose(line.get_ydata(), expected[run, field_index, component])
        for run, figure in enumerate(figures[6:]):
            for component, ax in enumerate(figure.axes):
                for field_index, line in enumerate(ax.lines):
                    np.testing.assert_allclose(line.get_ydata(), expected[run, field_index, component])
        self.assertEqual(save.call_count, 9)

    def test_direct_comparison_rejects_nonpositive_intensity(self):
        stokes = np.ones((3, 2, 4, 3))
        stokes[1, 0, 0, 1] = 0.
        with self.assertRaisesRegex(ValueError, "positive I"):
            plot_run_comparison(stokes, np.ones(3), self.wavelength[:3], np.array([0., 20.]),
                                90., 0., 0.5, Path("unused"))

    def test_static_flow_matches_tabulated_depth_and_source(self):
        nu, x, source, tau, stokes = physical_flow(
            self.col, self.line, self.v_turb, self.wavelength, self.mu,
            continuum=True, gamma=np.pi / 2)
        chi_c = continuum_from_line_center(self.col, self.line, self.v_turb)
        grid = build_grid(self.col, self.line, self.v_turb, self.mu, nu,
                          np.ones_like(nu), chi_c, np.pi / 2, use_populations=True)
        fill_grid(grid, gamma=np.pi / 2, wavelength_profile=True)
        expected_source = grid.emis[:, :3] / grid.eta[:, 0, None]
        dz = -np.diff(grid.atm.z)
        opacity = grid.eta[:, 0, :, 0, 0]
        expected_tau = cumulative_tau(opacity, dz) + opacity[0] * dz[0] / 2
        expected_stokes = transfer(expected_source, expected_tau, self.mu, self.line,
                                   grid.atm.T[-1],
                                   planck(C_LIGHT / self.wavelength, grid.atm.T[-1])[:, None, None],
                                   "sc")
        self.assertEqual(x.shape, (len(grid.atm.z), 31, 2, 1))
        np.testing.assert_allclose(source, expected_source, rtol=1e-12)
        np.testing.assert_allclose(tau[:, :, 0, 0], expected_tau, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(tau[:, :, 1, 0], expected_tau, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(stokes, expected_stokes, rtol=1e-11, atol=1e-20)
        center = len(nu) // 2
        np.testing.assert_allclose(tau[:, center, :, 0],
                                   np.broadcast_to((10 ** self.col["log_tau_line"])[:, None],
                                                   (len(dz) + 1, len(self.mu))), rtol=1e-9)
        self.assertGreater(np.ptp(stokes[0, 0, :, 0, 0]), 0.01 * stokes[0, 0, 0, 0, 0])

    def test_near_limb_ray_preserves_existing_ray_solutions(self):
        wavelength = self.wavelength[::10]
        for solver in ("sc", "delo"):
            combined = physical_flow(self.col, self.line, self.v_turb, wavelength,
                                     [0.01, 0.05, 0.1], continuum=False, solver=solver)[-1]
            previous = physical_flow(self.col, self.line, self.v_turb, wavelength,
                                     [0.1], continuum=False, solver=solver)[-1]
            self.assertTrue(np.all(np.isfinite(combined)))
            self.assertTrue(np.all(combined[0, 0] > 0))
            np.testing.assert_allclose(combined[:, :, :, 2, :], previous[:, :, :, 0, :],
                                       rtol=1e-12, atol=1e-20)

    def test_projected_velocity_changes_profile_and_ray_optical_depth(self):
        velocity = 3e5
        nu, x, _, tau, stokes = physical_flow(
            self.col, self.line, self.v_turb, self.wavelength, self.mu, v_z=velocity,
            continuum=False)
        width = self.line.doppler_width(self.col["T_K"], self.v_turb)
        delta_lambda = self.line.lambda0 * width / self.line.nu0
        expected = (self.wavelength[None, :, None] - self.line.lambda0
                    * (1 - velocity * self.mu / C_LIGHT))
        expected = expected / delta_lambda[:, None, None]
        np.testing.assert_allclose(x[..., 0], expected)
        amplitude = eta0(self.line, (self.col["n_lower"] - self.col["n_upper"] / 3) * 1e-6) / width
        opacity = amplitude[:, None, None] * voigt_function(
            expected, self.col["a_damp"][:, None, None]).real
        dz = -np.diff(self.col["height_km"] * 1e5)
        for k in range(len(self.mu)):
            expected_tau = cumulative_tau(opacity[:, :, k], dz) + opacity[0, :, k] * dz[0] / 2
            np.testing.assert_allclose(tau[:, :, k, 0], expected_tau, rtol=2e-10, atol=1e-14)
        self.assertFalse(np.allclose(tau[-1, :, 0, 0], tau[-1, :, 1, 0]))
        np.testing.assert_allclose(
            stokes[-1, 0, :, :, 0],
            np.broadcast_to(planck(C_LIGHT / self.wavelength, self.col["T_K"][-1])[:, None],
                            (len(self.wavelength), len(self.mu))))
        np.testing.assert_array_equal(stokes[-1, 1:, :, :, 0], 0)

    def test_isotropic_source_matches_line_plus_continuum_formula(self):
        # With Jbar20 = 0 only the isotropic part remains, so
        # S = (chi_L S_L + chi_c B_lambda) / (chi_L + chi_c) must hold exactly.
        col = dict(self.col)
        col["Jbar20"] = np.zeros_like(col["Jbar20"])
        _, x, source, _, _ = physical_flow(
            col, self.line, self.v_turb, self.wavelength, self.mu, continuum=True)
        n_l, n_u = col["n_lower"] * 1e-6, col["n_upper"] * 1e-6
        width = self.line.doppler_width(col["T_K"], self.v_turb)
        chi_line = (eta0(self.line, n_l - n_u / 3) / width)[:, None, None] * voigt_function(
            x[..., 0], col["a_damp"][:, None, None]).real
        two_h_nu3_c2 = 2 * H_PLANCK * self.line.nu0**3 / C_LIGHT**2
        source_line = (two_h_nu3_c2 / (3 * n_l / n_u - 1))[:, None, None]
        chi_c = continuum_from_line_center(col, self.line, self.v_turb)[:, None, None]
        b_lambda = planck(C_LIGHT / self.wavelength, col["T_K"][:, None])[:, :, None]
        expected = (chi_line * source_line + chi_c * b_lambda) / (chi_line + chi_c)
        np.testing.assert_allclose(source[:, 0, :, :, 0], expected, rtol=1e-10)
        np.testing.assert_allclose(source[:, 1:], 0, atol=1e-30)

    def test_inconsistent_line_center_depth_is_rejected(self):
        col = dict(self.col)
        col["log_tau_line"] = np.full_like(col["log_tau_line"], -9.)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            continuum_from_line_center(col, self.line, self.v_turb)
        col["log_tau_line"] = self.col["log_tau_line"] - 6.
        with self.assertRaisesRegex(ValueError, "negative or nonfinite continuum"):
            continuum_from_line_center(col, self.line, self.v_turb)

    def test_continuum_only_intensity_with_transparent_layers(self):
        col = {"height_km": np.array([100., 50., 0.]), "T_K": np.full(3, 5000.)}
        wavelength = self.wavelength[::10]
        expected = np.broadcast_to(planck(C_LIGHT / wavelength, 5000.)[:, None],
                                   (len(wavelength), len(self.mu)))
        for opacity in ([1e-6, 0., 1e-6], [0., 0., 0.]):
            with patch("plot_physical_flow.continuum_from_line_center", return_value=np.array(opacity)):
                intensity = emergent_continuum_intensity(col, self.line, None, wavelength, self.mu)
                np.testing.assert_allclose(intensity, expected, rtol=1e-14)
        with self.assertRaisesRegex(ValueError, "outward rays"):
            emergent_continuum_intensity(col, self.line, None, wavelength, [-0.5])

    def test_continuum_only_intensity_matches_delo(self):
        wavelength = self.wavelength[::10]
        opacity = np.array([1e-8, 2e-7, 1e-6])
        col = {"height_km": np.array([100., 50., 0.]), "T_K": np.array([4200., 5000., 6000.])}
        shape = (3, len(wavelength), len(self.mu), 1)
        eta = np.zeros((shape[0], 7, *shape[1:]))
        eta[:, 0] = opacity[:, None, None, None]
        emis = np.zeros((shape[0], 4, *shape[1:]))
        emis[:, 0] = opacity[:, None, None, None] * planck(
            C_LIGHT / wavelength, col["T_K"][:, None])[:, :, None, None]
        top = np.zeros((4, *shape[1:]))
        bottom = top.copy()
        bottom[0] = planck(C_LIGHT / wavelength, col["T_K"][-1])[:, None, None]
        expected = solve_delo(emis, eta, col["height_km"] * 1e5, self.mu, top, bottom)[0, 0, :, :, 0]
        with patch("plot_physical_flow.continuum_from_line_center", return_value=opacity):
            actual = emergent_continuum_intensity(col, self.line, None, wavelength, self.mu)
        np.testing.assert_allclose(actual, expected, rtol=2e-12)

    def test_delo_zero_field_matches_linear_scalar_transfer(self):
        nu, _, source, tau, scalar = physical_flow(
            self.col, self.line, self.v_turb, self.wavelength, self.mu,
            continuum=True, gamma=np.pi / 2, solver="sc")
        _, _, _, _, delo = physical_flow(
            self.col, self.line, self.v_turb, self.wavelength, self.mu,
            continuum=True, gamma=np.pi / 2, solver="delo")
        grid = build_grid(
            self.col, self.line, self.v_turb, self.mu, nu, np.ones_like(nu),
            continuum_from_line_center(self.col, self.line, self.v_turb), np.pi / 2,
            use_populations=True)
        fill_grid(grid, gamma=np.pi / 2, wavelength_profile=True)
        scalar_source = grid.emis[:, :3] / grid.eta[:, 0, None]
        dz = -np.diff(grid.atm.z)
        scalar_tau = cumulative_tau(grid.eta[:, 0, :, 0, 0], dz)
        scalar_tau += grid.eta[0, 0, :, 0, 0][None, :] * dz[0] / 2
        top = np.zeros((3, len(nu), len(self.mu), 1))
        bottom = np.zeros_like(top)
        bottom[0] = planck(C_LIGHT / self.wavelength, grid.atm.T[-1])[:, None, None]
        linear = transfer(scalar_source, scalar_tau, self.mu, self.line,
                          grid.atm.T[-1], bottom[0], "fs")
        self.assertEqual(delo.shape[1], 4)
        np.testing.assert_allclose(delo[:, :3], linear, rtol=2e-12, atol=1e-20)
        np.testing.assert_array_equal(delo[:, 3], 0.0)
        self.assertEqual(scalar.shape[1], 3)

    def test_magnetic_delo_spectra_and_depth_dependent_fields(self):
        wavelength = self.wavelength[::3]
        n = len(self.col["height_km"])
        zero = physical_flow(self.col, self.line, self.v_turb, wavelength, self.mu,
                             solver="delo")
        field = np.tile([40., 25., 30.], (n, 1))
        magnetic = physical_flow(self.col, self.line, self.v_turb, wavelength, self.mu,
                                 solver="delo", B=field, D2=np.zeros(n))
        emergent = magnetic[-1][0, :, :, 0, 0]
        self.assertTrue(np.all(np.isfinite(emergent)))
        self.assertGreater(np.max(np.abs(emergent[2])), 1e-12 * np.max(emergent[0]))
        self.assertGreater(np.max(np.abs(emergent[3])), 1e-12 * np.max(emergent[0]))
        self.assertGreater(np.max(np.abs(emergent[1] - zero[-1][0, 1, :, 0, 0])),
                           1e-8 * np.max(emergent[0]))
        constant = physical_flow(self.col, self.line, self.v_turb, wavelength, self.mu,
                                 solver="delo", B=[40., 25., 30.], D2=0.)
        np.testing.assert_allclose(magnetic[-1], constant[-1], rtol=1e-12, atol=1e-30)
        with self.assertRaisesRegex(ValueError, "require solver"):
            physical_flow(self.col, self.line, self.v_turb, wavelength, self.mu, B=field)
        with self.assertRaisesRegex(ValueError, "D2"):
            physical_flow(self.col, self.line, self.v_turb, wavelength, self.mu, D2=-1.)

    def test_magnetic_response_propagates_and_predicts_perturbed_stokes(self):
        col = {key: value[::20] for key, value in self.col.items()}
        v_turb = self.v_turb[::20]
        wavelength = self.wavelength[::5]
        n = len(col["height_km"])
        field = np.tile([40., 25., 30.], (n, 1))
        depth = n // 2
        args = (col, self.line, v_turb, wavelength, np.array([0.5]))
        baseline, rf = magnetic_response(*args, [depth], step=0.02, B=field,
                                         continuum=False, gamma=np.pi / 2)
        finer_baseline, finer = magnetic_response(*args, [depth], step=0.01, B=field,
                                                   continuum=False, gamma=np.pi / 2)
        top_baseline, top = magnetic_response(*args, [depth], step=0.01, B=field,
                                               continuum=False, gamma=np.pi / 2,
                                               emergent_only=True)
        self.assertEqual(rf.shape, (3, 1, n, 4, len(wavelength), 1, 1))
        np.testing.assert_array_equal(baseline, finer_baseline)
        np.testing.assert_array_equal(top_baseline, finer_baseline)
        np.testing.assert_array_equal(top, finer[:, :, :1])
        for component in range(3):
            change = 0.04
            perturbed = field.copy()
            perturbed[depth, component] += change
            actual = physical_flow(*args, solver="delo", B=perturbed, continuum=False,
                                   gamma=np.pi / 2)[-1] - baseline
            prediction = finer[component, 0] * change
            scale = np.max(np.abs(actual))
            self.assertGreater(scale, 0.)
            self.assertLess(np.max(np.abs(actual - prediction)) / scale, 0.02)
            self.assertLess(np.max(np.abs(rf[component, 0] - finer[component, 0]))
                            / np.max(np.abs(finer[component, 0])), 0.01)
            # For outward rays a node affects the two adjacent cells but not
            # an output on the incoming side beyond its nearest neighbor.
            np.testing.assert_array_equal(finer[component, 0, depth + 1:], 0.)
            np.testing.assert_array_equal(finer[component, 0, -1], 0.)
            self.assertGreater(np.max(np.abs(finer[component, 0, :depth + 1])), 0.)
        np.testing.assert_array_equal(field, np.tile([40., 25., 30.], (n, 1)))

    def test_magnetic_response_zero_mean_and_unresolved_field(self):
        col = {key: value[::40] for key, value in self.col.items()}
        args = (col, self.line, self.v_turb[::40], self.wavelength[::10], [0.5])
        for unresolved in (0., 10.):
            baseline, rf = magnetic_response(*args, [1], step=0.02, B=[0., 0., 0.],
                                               B_unres=unresolved, n_theta=2, n_chi=4,
                                               continuum=False)
            self.assertTrue(np.all(np.isfinite(rf)))
            self.assertGreater(np.max(np.abs(rf[:, :, 0])), 0.)
            np.testing.assert_array_equal(rf[:, :, -1], 0.)
            self.assertTrue(np.all(np.isfinite(baseline)))

    def test_spherical_response_matches_cartesian_chain_rule(self):
        col = {key: value[::40] for key, value in self.col.items()}
        args = (col, self.line, self.v_turb[::40], self.wavelength[::10], [0.5])
        spherical = np.array([30., 55., -35.])
        field = spherical_field_cartesian(spherical)
        cart_base, cart = magnetic_response(*args, [1], step=0.01, B=field,
                                             continuum=False, emergent_only=True)
        sph_base, sph = magnetic_response(*args, [1], step=0.01, spherical=spherical,
                                           angle_step=0.05, continuum=False, emergent_only=True)
        np.testing.assert_allclose(sph_base, cart_base, rtol=1e-12, atol=1e-30)
        theta, chi = np.deg2rad(spherical[1:])
        jacobian = np.array([
            [np.sin(theta) * np.cos(chi), np.sin(theta) * np.sin(chi), np.cos(theta)],
            [spherical[0] * np.cos(theta) * np.cos(chi), spherical[0] * np.cos(theta) * np.sin(chi),
             -spherical[0] * np.sin(theta)],
            [-spherical[0] * np.sin(theta) * np.sin(chi), spherical[0] * np.sin(theta) * np.cos(chi), 0.],
        ])
        jacobian[1:] *= np.pi / 180
        expected = np.einsum("ij,j...->i...", jacobian, cart)
        for component in range(3):
            scale = np.max(np.abs(expected[component]))
            self.assertGreater(scale, 0.)
            self.assertLess(np.max(np.abs(sph[component] - expected[component])) / scale, 0.002)

    def test_spherical_singularities_and_strength_boundary(self):
        col = {"height_km": np.array([2., 1., 0.])}
        args = (col, None, None, None, None, [1])

        def fake_flow(*args, B, **kwargs):
            field = np.asarray(B)
            value = field[:, 0] + 2 * field[:, 1] + 3 * field[:, 2] + field[:, 0]**2
            return (value[:, None, None, None, None],)

        with patch("plot_physical_flow.physical_flow", side_effect=fake_flow):
            for strength in (0., 0.005):
                _, rf = magnetic_response(*args, spherical=[strength, 90., 0.], step=0.01)
                self.assertAlmostEqual(rf[0, 0, 1, 0, 0, 0, 0], 1 + 2 * strength)
                if strength == 0:
                    np.testing.assert_array_equal(rf[1:], 0.)
            for theta in (0., 180.):
                _, rf = magnetic_response(*args, spherical=[5., theta, 90.], angle_step=0.01)
                self.assertAlmostEqual(rf[1, 0, 1, 0, 0, 0, 0],
                                       10 * np.cos(np.deg2rad(theta)) * np.pi / 180, places=7)
                np.testing.assert_array_equal(rf[2], 0.)
            with self.assertRaisesRegex(ValueError, "theta"):
                magnetic_response(*args, spherical=[1., 181., 0.])
            with self.assertRaisesRegex(ValueError, "either"):
                magnetic_response(*args, B=[0., 0., 1.], spherical=[1., 0., 0.])
            with self.assertRaisesRegex(ValueError, "angle_step"):
                magnetic_response(*args, spherical=[1., 0., 0.], angle_step=0.)

    def test_magnetic_response_validation_and_plots(self):
        col = {key: value[::40] for key, value in self.col.items()}
        args = (col, self.line, self.v_turb[::40], self.wavelength[::10], [0.5])
        for indices, step in (([], 0.01), ([0, 0], 0.01), ([-1], 0.01),
                              ([len(col["height_km"])], 0.01), ([0.5], 0.01), ([0], 0.)):
            with self.assertRaises(ValueError):
                magnetic_response(*args, indices, step=step, continuum=False)
        _, rf = magnetic_response(*args, [1], continuum=False, B=[20., 10., 5.])
        with tempfile.TemporaryDirectory() as folder:
            plot_magnetic_response(rf, [1], col["height_km"], self.wavelength[::10],
                                   np.array([0.5]), self.line, folder)
            import os
            self.assertEqual(sorted(os.listdir(folder)), ["rf_emergent_depth1.png", "rf_propagation_depth1.png"])

    def test_per_km_normalization_uses_full_grid_for_selected_nodes(self):
        heights = [100., 80., 30., 0.]
        indices = [3, 1, 0]
        response = np.arange(1., 19.).reshape(2, 3, 3)
        original = response.copy()
        density = response_per_km(response, indices, heights)
        weights = np.array([15., 35., 10.])
        np.testing.assert_allclose(density * weights[None, :, None], response)
        np.testing.assert_array_equal(response, original)
        for invalid_heights in ([100., 100., 0.], [100., np.nan, 0.], [100.]):
            with self.assertRaises(ValueError):
                response_per_km(response, indices, invalid_heights)
        for invalid_indices in ([0, 0, 1], [0, 1, 4], [0., 1., 2.], []):
            with self.assertRaises(ValueError):
                response_per_km(response, invalid_indices, heights)
        with self.assertRaises(ValueError):
            response_per_km(response, [0, 1], heights)

    def test_per_km_plot_units_and_filenames(self):
        heights = [100., 60., 0.]
        wavelength = self.wavelength[::10]
        response = np.ones((3, 1, 3, 4, len(wavelength), 1, 1))
        outputs = []

        def capture(fig, path, *args, **kwargs):
            outputs.append((str(path), [ax.get_ylabel() for ax in fig.axes]))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            plot_magnetic_response(response, [1], heights, wavelength, [0.5], self.line,
                                   folder, per_km=True)
            plot_magnetic_response_maps(response, [1], heights, wavelength, [0.5], folder,
                                        B=[0, 0, 5], step=0.2, per_km=True)
            plot_magnetic_propagation_maps(response, [1], heights, wavelength, [0.5],
                                           folder, per_km=True)
        self.assertEqual(len(outputs), 6)
        for path, labels in outputs:
            self.assertTrue(path.endswith("_per_km.png"))
            self.assertTrue(any("per km" in label or r"km$^{-1}$" in label for label in labels))

    def test_emergent_maps_use_sampled_heights_and_per_nm_conversion(self):
        heights = np.array([100., 60., 0.])
        indices = [2, 0]
        wavelength = self.wavelength[::10]
        response = np.zeros((3, 2, 3, 4, len(wavelength), 1, 1))
        response[0, 0, 0, 0, :, 0, 0] = [1., -2., 3., -4.]
        response[0, 1, 0, 0, :, 0, 0] = [5., 6., 7., 8.]
        response[:, :, 1:] = 999.
        plots = []

        def capture(fig, path, *args, **kwargs):
            fig.canvas.draw()
            ax = fig.axes[0]
            plots.append((str(path), ax.collections[0].get_array().copy(),
                          ax.collections[0].get_coordinates().copy(),
                          ax.xaxis.get_major_formatter().get_offset(),
                          ax.collections[0].get_clim(), ax.get_ylabel(), fig._suptitle.get_text()))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            plot_magnetic_response_maps(response, indices, heights, wavelength, [0.5], folder,
                                        B=[40., -25., 30.], step=0.01)
        path, image, coordinates, offset, clim, ylabel, title = plots[0]
        conversion = C_LIGHT / wavelength**2 * 1e-7 / 1e3
        image = image.reshape((3, len(wavelength)))
        np.testing.assert_allclose(image[0], np.array([1., -2., 3., -4.]) * conversion)
        self.assertTrue(np.all(image.mask[1]))
        np.testing.assert_allclose(image[2], np.array([5., 6., 7., 8.]) * conversion)
        np.testing.assert_allclose(coordinates[:, 0, 1], [0., 30., 80., 100.])
        self.assertTrue(path.endswith("rf_map_Bx_Bx_40.0_By_-25.0_Bz_30.0_step_0.01.png"))
        self.assertTrue(offset)
        self.assertAlmostEqual(clim[0], -clim[1])
        self.assertEqual(ylabel, "Height [km]")
        self.assertEqual(title, "Emergent fixed-J, fixed-population RF to Bx; mu=0.5"
                         "\nB=(40.0, -25.0, 30.0) G; finite-difference step=0.01 G")
        self.assertEqual(len(plots), 3)

    def test_map_names_preserve_field_and_step(self):
        heights = np.array([100., 0.])
        wavelength = self.wavelength[::10]
        response = np.zeros((3, 2, 1, 4, len(wavelength), 1, 1))
        outputs = []

        def capture(fig, path, *args, **kwargs):
            outputs.append((str(path), fig._suptitle.get_text()))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            for field, step in (([40., 25., 30.], 0.01),
                                ([np.nextafter(40., np.inf), 25., 30.], 0.01),
                                ([40., 25., 30.], np.nextafter(0.01, np.inf))):
                plot_magnetic_response_maps(response, [1, 0], heights, wavelength, [0.5], folder,
                                            B=field, step=step)
        bx_paths = [outputs[i][0] for i in (0, 3, 6)]
        self.assertEqual(len(set(bx_paths)), 3)
        self.assertTrue(bx_paths[0].endswith("rf_map_Bx_Bx_40.0_By_25.0_Bz_30.0_step_0.01.png"))
        for _, title in outputs:
            self.assertEqual(len(title.splitlines()), 2)

    def test_emergent_spectral_rf_uses_per_nm_and_absolute_wavelength_axis(self):
        wavelength = self.wavelength[::10]
        response = np.zeros((3, 1, 1, 4, len(wavelength), 1, 1))
        response[0, 0, 0, 0, :, 0, 0] = [1., -2., 3., -4.]
        plots = []

        def capture(fig, path, *args, **kwargs):
            fig.canvas.draw()
            ax = fig.axes[0]
            plots.append((ax.lines[0].get_xdata().copy(), ax.lines[0].get_ydata().copy(),
                          ax.xaxis.get_major_formatter().get_offset(), ax.get_ylabel()))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            plot_magnetic_response(response, [1], [100., 50., 0.], wavelength,
                                   [0.5], self.line, folder, emergent_only=True)
        x, y, offset, ylabel = plots[0]
        np.testing.assert_allclose(x, wavelength * 1e7)
        np.testing.assert_allclose(y, np.array([1., -2., 3., -4.])
                                   * C_LIGHT / wavelength**2 * 1e-7 / 1e3)
        self.assertTrue(offset)
        self.assertIn("per nm per G", ylabel)

    def test_propagation_maps_use_output_heights_and_fixed_input_node(self):
        heights = np.array([100., 60., 0.])
        indices = [2, 0]
        wavelength = self.wavelength[::10]
        response = np.zeros((3, 2, 3, 4, len(wavelength), 1, 1))
        response[0, 0, :, 0, :, 0, 0] = np.array([1., 2., 3.])[:, None]
        response[0, 1, :, 0, :, 0, 0] = np.array([-4., -5., -6.])[:, None]
        plots = []

        def capture(fig, path, *args, **kwargs):
            fig.canvas.draw()
            ax = fig.axes[0]
            plots.append((str(path), ax.collections[0].get_array().copy(),
                          ax.collections[0].get_coordinates().copy(),
                          ax.lines[0].get_ydata(), ax.xaxis.get_major_formatter().get_offset(),
                          ax.collections[0].get_clim(), ax.get_ylabel(), ax.get_ylim()))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            plot_magnetic_propagation_maps(response, indices, heights, wavelength, [0.5], folder,
                                           height_limits=(10., 90.))
            with self.assertRaisesRegex(ValueError, "every output depth"):
                plot_magnetic_propagation_maps(response[:, :, :1], indices, heights, wavelength, [0.5], folder)
            with self.assertRaisesRegex(ValueError, "increasing heights"):
                plot_magnetic_propagation_maps(response, indices, heights, wavelength, [0.5], folder,
                                               height_limits=(90., 10.))
        conversion = C_LIGHT / wavelength**2 * 1e-7 / 1e3
        self.assertEqual(len(plots), 2)
        for i, (path, image, coordinates, marker, offset, clim, ylabel, ylim) in enumerate(plots):
            expected = ([3., 2., 1.] if i == 0 else [-6., -5., -4.])
            np.testing.assert_allclose(image.reshape(3, -1), np.array(expected)[:, None] * conversion)
            np.testing.assert_allclose(coordinates[:, 0, 1], [0., 30., 80., 100.])
            np.testing.assert_allclose(marker, [heights[indices[i]]] * 2)
            self.assertIn(f"rf_propagation_map_depth{indices[i]}.png", path)
            self.assertEqual(ylabel, "Output height [km]")
            np.testing.assert_array_equal(ylim, [10., 90.])
            self.assertTrue(offset)
            self.assertAlmostEqual(clim[0], -clim[1])

    def test_normalized_maps_show_emergent_profiles_and_limit_height(self):
        heights = np.array([1000., 500., 0.])
        wavelength = self.wavelength[::10]
        mu = np.array([0.9, 0.5])
        continuum = np.array([[10., 2.], [10., 4.], [10., 5.], [10., 8.]])
        baseline = np.full((3, 4, len(wavelength), 2, 1), 999.)
        baseline[0, :, :, 1, 0] = np.arange(1, 5)[:, None] * continuum[:, 1]
        response = np.zeros((3, 1, 3, 4, len(wavelength), 2, 1))
        response[:, 0, :, :, :, 1, 0] = np.arange(1, 4)[:, None, None, None] * continuum[:, 1]
        plots = []
        spectra = []

        def capture(fig, path, *args, **kwargs):
            if "delo_continuum_wavelength" in str(path):
                spectra.append(([[line.get_ydata().copy() for line in ax.lines] for ax in fig.axes],
                                [ax.get_ylabel() for ax in fig.axes]))
                return
            rows = 3 if "propagation_map" in str(path) else 1
            profile_axes = [fig.axes[i * (rows + 1)] for i in range(4)]
            image = fig.axes[1]
            plots.append((str(path), [[line.get_ydata().copy() for line in ax.lines] for ax in profile_axes],
                          image.collections[0].get_array().copy(),
                          image.get_ylim(), fig._suptitle.get_text(),
                          [ax.get_ylabel() for ax in fig.axes],
                          [ax.get_ylabel() for ax in profile_axes]))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            plot_spectra(wavelength, self.line.nu0 - C_LIGHT / wavelength, baseline, mu, self.line,
                         self.width, folder, continuum=True, solver="delo", spectral_axis="wavelength")
            plot_magnetic_response_maps(response, [1], heights, wavelength, mu, folder,
                                        B=[0, 0, 5], step=0.1,
                                        continuum_intensity=continuum, baseline=baseline,
                                        spherical=[5., 30., 0.], per_km=True)
            plot_magnetic_propagation_maps(response, [1], heights, wavelength, mu, folder,
                                           continuum_intensity=continuum, baseline=baseline,
                                           height_limits=(100., 900.))
            plot_magnetic_propagation_maps(response, [1], heights, wavelength, mu, folder,
                                           baseline=baseline)
            with self.assertRaisesRegex(ValueError, "continuum_intensity"):
                plot_magnetic_response_maps(response, [1], heights, wavelength, mu, folder,
                                            B=[0, 0, 5], step=0.1,
                                            continuum_intensity=np.zeros_like(continuum))
        self.assertEqual(len(plots), 5)
        for path, profile, image, ylim, title, labels, profile_labels in plots:
            for component in range(4):
                for ray in range(2):
                    np.testing.assert_allclose(profile[component][ray], spectra[0][0][component][ray])
            self.assertEqual(profile_labels, spectra[0][1])
            self.assertTrue(path.endswith("_profiles.png"))
        for path, _, _, _, title, _, _ in plots[:4]:
            self.assertTrue(path.endswith("_continuum_profiles.png"))
            self.assertIn("continuum", title)
        np.testing.assert_allclose(plots[0][2].reshape(3, -1)[1], 1.)
        np.testing.assert_allclose(plots[3][2].reshape(3, -1), 1.)
        self.assertEqual(plots[0][3], (0., 800.))
        self.assertEqual(plots[3][3], (100., 900.))
        self.assertEqual(plots[4][3], (0., 800.))
        self.assertTrue(any(r"deg$^{-1}$" in label and r"km$^{-1}$" in label
                            for label in plots[1][5]))

    def test_map_height_limit_only_zooms_and_profiles_have_large_output(self):
        heights = np.array([1200., 900., 600., 0.])
        wavelength = self.wavelength[::10]
        response = np.ones((3, len(heights), 1, 4, len(wavelength), 1, 1))
        baseline = np.ones((len(heights), 4, len(wavelength), 1, 1))
        captures = []

        def capture(fig, path, *args, **kwargs):
            image = fig.axes[1]
            captures.append((image.get_ylim(), image.collections[0].get_array().copy(),
                             fig.get_size_inches() * kwargs["dpi"]))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            plot_magnetic_response_maps(response, np.arange(len(heights)), heights, wavelength, [0.5],
                                        folder, B=[0, 0, 5], step=0.1, baseline=baseline)
        self.assertEqual(len(captures), 3)
        for limits, data, pixels in captures:
            self.assertEqual(limits, (0., 800.))
            self.assertFalse(np.any(np.ma.getmaskarray(data)))
            self.assertEqual(data.size, len(heights) * len(wavelength))
            self.assertTrue(np.all(data > 0))
            self.assertGreaterEqual(pixels[0], 3000)
            self.assertGreaterEqual(pixels[1], 1500)

    def test_all_depth_cli_and_emergent_only_output(self):
        import os
        import sys
        from plot_physical_flow import main

        n = len(self.col["height_km"])
        baseline = np.zeros((n, 4, 5, 1, 1))
        rf = np.zeros((3, n, 1, 4, 5, 1, 1))
        flow_result = (np.zeros(5), np.zeros(1), np.zeros(1), np.zeros(1), baseline)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(sys, "argv", ["plot_physical_flow.py", "--solver", "delo",
                                         "--n-lambda", "5", "--mu", "0.5", "--line-only",
                                         "--rf-depth", "all", "--rf-emergent-only", "--rf-maps-only",
                                         "--outdir", folder]), \
                patch("plot_physical_flow.physical_flow", return_value=flow_result), \
                patch("plot_physical_flow.magnetic_response", return_value=(baseline, rf)) as calculate, \
                patch("plot_physical_flow.plot_spectra"), \
                patch("plot_physical_flow.plot_magnetic_response_maps") as maps, \
                patch("plot_physical_flow.plot_magnetic_response") as per_node:
            main()
            np.testing.assert_array_equal(calculate.call_args.args[5], np.arange(n))
            self.assertTrue(calculate.call_args.kwargs["emergent_only"])
            maps.assert_called_once()
            np.testing.assert_array_equal(maps.call_args.kwargs["B"], [0., 0., 0.])
            self.assertEqual(maps.call_args.kwargs["step"], 0.01)
            per_node.assert_not_called()
            with np.load(os.path.join(folder, "magnetic_response.npz")) as data:
                np.testing.assert_array_equal(data["depth_indices"], np.arange(n))
                np.testing.assert_array_equal(data["output_depth_indices"], [0])
                self.assertEqual(data["response"].shape, rf.shape)

    def test_normalization_cli_preserves_raw_response_and_saves_reference(self):
        import os
        import sys
        from plot_physical_flow import main

        n = len(self.col["height_km"])
        baseline = np.ones((n, 4, 5, 1, 1))
        rf = np.arange(60.).reshape(3, 1, 1, 4, 5, 1, 1)
        reference = np.arange(1., 6.)[:, None]
        flow_result = (np.zeros(5), np.zeros(1), np.zeros(1), np.zeros(1), baseline)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(sys, "argv", ["plot_physical_flow.py", "--solver", "delo",
                                         "--n-lambda", "5", "--mu", "0.5",
                                         "--rf-depth", "20", "--rf-emergent-only", "--rf-maps-only",
                                         "--rf-continuum-normalized", "--rf-show-stokes", "--outdir", folder]), \
                patch("plot_physical_flow.physical_flow", return_value=flow_result), \
                patch("plot_physical_flow.magnetic_response", return_value=(baseline, rf)), \
                patch("plot_physical_flow.emergent_continuum_intensity", return_value=reference), \
                patch("plot_physical_flow.plot_spectra"), \
                patch("plot_physical_flow.plot_magnetic_response_maps") as maps:
            main()
            np.testing.assert_array_equal(maps.call_args.kwargs["continuum_intensity"], reference)
            np.testing.assert_array_equal(maps.call_args.kwargs["baseline"], baseline)
            with np.load(os.path.join(folder, "magnetic_response.npz")) as data:
                np.testing.assert_array_equal(data["response"], rf)
                np.testing.assert_array_equal(data["continuum_intensity_nu"], reference)

    def test_magnetic_response_cli_writes_reusable_data(self):
        import os
        import subprocess
        import sys

        script = os.path.join(os.path.dirname(__file__), "plot_physical_flow.py")
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, script, "--solver", "delo",
                 "--n-lambda", "5", "--mu", "0.5", "--b-field", "40", "25", "30",
                 "--rf-depth", "20", "--rf-step", "0.02", "--rf-propagation-maps",
                 "--outdir", folder],
                check=True, capture_output=True, text=True,
                env={**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            with np.load(os.path.join(folder, "magnetic_response.npz")) as data:
                n = len(self.col["height_km"])
                self.assertEqual(data["response"].shape, (3, 1, n, 4, 5, 1, 1))
                self.assertEqual(data["stokes"].shape, (n, 4, 5, 1, 1))
                np.testing.assert_array_equal(data["depth_indices"], [20])
                self.assertEqual(data["step_gauss"], 0.02)
                self.assertTrue(data["continuum"])
                self.assertTrue(np.all(np.isfinite(data["response"])))
            self.assertTrue(os.path.isfile(os.path.join(folder, "rf_propagation_depth20.png")))
            self.assertTrue(os.path.isfile(os.path.join(folder, "rf_emergent_depth20.png")))
            self.assertTrue(os.path.isfile(os.path.join(folder, "rf_propagation_map_depth20.png")))
            self.assertTrue(os.path.isfile(os.path.join(
                folder, "rf_map_Bx_Bx_40.0_By_25.0_Bz_30.0_step_0.02.png")))
            subprocess.run(
                [sys.executable, script, "--solver", "delo",
                 "--n-lambda", "5", "--mu", "0.5", "--b-field", "40", "25", "30",
                 "--rf-depth", "20", "--rf-step", "0.02", "--rf-per-km",
                 "--rf-emergent-only", "--rf-maps-only", "--rf-npz-parameters",
                 "--outdir", folder],
                check=True, capture_output=True, text=True,
                env={**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            density_path = os.path.join(
                folder, "magnetic_response_Bx_40.0_By_25.0_Bz_30.0_step_0.02_per_km.npz")
            with np.load(os.path.join(folder, "magnetic_response.npz")) as nodal, \
                    np.load(density_path) as density:
                self.assertEqual(nodal["response_normalization"], "nodal")
                self.assertEqual(density["response_normalization"], "per_km")
                expected = response_per_km(nodal["response"][:, :, :1], [20], self.col["height_km"])
                np.testing.assert_allclose(density["response"], expected, rtol=1e-12, atol=0)
                np.testing.assert_array_equal(density["stokes"], nodal["stokes"])
            self.assertTrue(os.path.isfile(os.path.join(
                folder, "rf_map_Bx_Bx_40.0_By_25.0_Bz_30.0_step_0.02_per_km.png")))

    def test_spherical_cli_outputs_and_units(self):
        import os
        import subprocess
        import sys

        script = os.path.join(os.path.dirname(__file__), "plot_physical_flow.py")
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, script, "--solver", "delo", "--n-lambda", "5", "--mu", "0.5",
                 "--b-spherical", "10", "45", "-90", "--rf-depth", "20",
                 "--rf-step", "0.2", "--rf-angle-step", "2", "--rf-emergent-only",
                 "--rf-per-km", "--rf-npz-parameters", "--outdir", folder],
                check=True, capture_output=True, text=True,
                env={**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            suffix = "_B_10.0_theta_45.0_chi_-90.0_step_0.2_angle_step_2.0_per_km"
            with np.load(os.path.join(folder, "magnetic_response_spherical" + suffix + ".npz")) as data:
                self.assertEqual(data["response_coordinates"], "spherical")
                np.testing.assert_array_equal(data["response_parameters"], ["B", "theta_B", "chi_B"])
                np.testing.assert_array_equal(data["response_parameter_units"], ["G", "degree", "degree"])
                np.testing.assert_array_equal(data["field_spherical"], [10., 45., -90.])
                np.testing.assert_allclose(data["field_gauss"], spherical_field_cartesian([10., 45., -90.]))
                self.assertEqual(data["angle_step_deg"], 2.)
                self.assertEqual(data["response"].shape, (3, 1, 1, 4, 5, 1, 1))
                self.assertTrue(np.all(np.isfinite(data["response"])))
            for label in ("B", "theta_B", "chi_B"):
                self.assertTrue(os.path.isfile(os.path.join(folder, f"rf_spherical_map_{label}{suffix}.png")))
            self.assertTrue(os.path.isfile(os.path.join(folder, "rf_spherical_emergent_depth20_per_km.png")))

    def test_spherical_plot_angular_units(self):
        wavelength = self.wavelength[::10]
        response = np.ones((3, 1, 1, 4, len(wavelength), 1, 1))
        outputs = []

        def capture(fig, path, *args, **kwargs):
            outputs.append((str(path), [ax.get_ylabel() for ax in fig.axes]))

        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", capture):
            plot_magnetic_response_maps(response, [1], [100., 50., 0.], wavelength, [0.5], folder,
                                        B=[0., 0., 5.], step=0.1, spherical=[5., 0., 90.],
                                        angle_step=1.)
            plot_magnetic_response(response, [1], [100., 50., 0.], wavelength, [0.5],
                                   self.line, folder, emergent_only=True, spherical=[5., 0., 90.])
        self.assertIn(r"G$^{-1}$", outputs[0][1][-1])
        self.assertIn(r"deg$^{-1}$", outputs[1][1][-1])
        self.assertIn(r"deg$^{-1}$", outputs[2][1][-1])
        self.assertTrue(any("per degree" in label for label in outputs[3][1]))

    def test_parameterized_npz_names_and_refuses_existing_file(self):
        import io
        import os
        import sys
        from plot_physical_flow import main

        n = len(self.col["height_km"])
        baseline = np.zeros((n, 4, 5, 1, 1))
        rf = np.zeros((3, 1, 1, 4, 5, 1, 1))
        flow_result = (np.zeros(5), np.zeros(1), np.zeros(1), np.zeros(1), baseline)
        with tempfile.TemporaryDirectory() as folder, \
                patch("plot_physical_flow.physical_flow", return_value=flow_result) as flow, \
                patch("plot_physical_flow.magnetic_response", return_value=(baseline, rf)) as calculate, \
                patch("plot_physical_flow.plot_spectra") as spectra, \
                patch("plot_physical_flow.plot_magnetic_response_maps"):
            base_args = ["plot_physical_flow.py", "--solver", "delo", "--n-lambda", "5",
                         "--mu", "0.5", "--line-only", "--rf-depth", "1",
                         "--rf-emergent-only", "--rf-maps-only", "--rf-npz-parameters",
                         "--outdir", folder]
            for bz, step in (("5", "0.1"), ("5", "0.5"), ("-5", "0.1")):
                args = base_args + ["--b-field", "0", "0", bz, "--rf-step", step]
                with patch.object(sys, "argv", args):
                    main()
                name = f"magnetic_response_Bx_0.0_By_0.0_Bz_{float(bz)}_step_{float(step)}.npz"
                with np.load(os.path.join(folder, name)) as data:
                    np.testing.assert_array_equal(data["field_gauss"], [0., 0., float(bz)])
                    self.assertEqual(data["step_gauss"], float(step))
                    np.testing.assert_array_equal(data["response"], rf)
            self.assertEqual(len(os.listdir(folder)), 3)
            path = os.path.join(folder, "magnetic_response_Bx_0.0_By_0.0_Bz_5.0_step_0.1.npz")
            with open(path, "rb") as saved:
                before = saved.read()
            flow.reset_mock()
            calculate.reset_mock()
            spectra.reset_mock()
            duplicate = base_args + ["--b-field", "0", "0", "5", "--rf-step", "0.1"]
            with patch.object(sys, "argv", duplicate), patch("sys.stderr", new_callable=io.StringIO) as error:
                with self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, 2)
                self.assertIn("NPZ output already exists", error.getvalue())
            flow.assert_not_called()
            calculate.assert_not_called()
            spectra.assert_not_called()
            with open(path, "rb") as saved:
                self.assertEqual(saved.read(), before)
            with patch.object(sys, "argv", duplicate), patch("plot_physical_flow.os.path.lexists", return_value=False):
                with self.assertRaises(FileExistsError):
                    main()
            with open(path, "rb") as saved:
                self.assertEqual(saved.read(), before)

    def test_each_optional_tensor_component_affects_emergent_polarization(self):
        wavelength = self.wavelength[::5]
        _, _, _, tau, stokes = physical_flow(
            self.col, self.line, self.v_turb, wavelength, [0.5], solver="delo")
        for name in ("Jbar21_re", "Jbar21_im", "Jbar22_re", "Jbar22_im"):
            col = dict(self.col)
            col[name] = self.col["Jbar00"] * 0.02
            _, _, _, changed_tau, changed = physical_flow(
                col, self.line, self.v_turb, wavelength, [0.5], solver="delo")
            np.testing.assert_allclose(changed_tau, tau, rtol=1e-12)
            difference = np.max(np.abs(changed[0, 1:3] - stokes[0, 1:3]))
            self.assertGreater(difference, 1e-7 * np.max(stokes[0, 0]), name)

    def test_unresolved_field_and_depolarization_flow(self):
        col = {key: value[::20] for key, value in self.col.items()}
        v_turb = self.v_turb[::20]
        wavelength = self.wavelength[::5]
        zero = physical_flow(col, self.line, v_turb, wavelength, [0.5],
                             solver="delo", continuum=False)[-1]
        damped = physical_flow(col, self.line, v_turb, wavelength, [0.5],
                               D2=10 * self.line.A_ul, solver="delo", continuum=False)[-1]
        random = physical_flow(col, self.line, v_turb, wavelength, [0.5], B_unres=50.,
                               n_theta=4, n_chi=8, solver="delo", continuum=False)[-1]
        self.assertLess(np.max(np.abs(damped[0, 1])), np.max(np.abs(zero[0, 1])) / 10)
        self.assertTrue(np.all(np.isfinite(random)))
        self.assertLess(np.max(np.abs(random[0, 3])), np.max(np.abs(random[0, 0])) * 1e-12)
        self.assertGreater(np.max(np.abs(random[0, 1] - zero[0, 1])), 0.)
        with self.assertRaisesRegex(ValueError, "require solver"):
            physical_flow(col, self.line, v_turb, wavelength, [0.5], B_unres=1.)
        with self.assertRaisesRegex(ValueError, "B_unres"):
            physical_flow(col, self.line, v_turb, wavelength, [0.5],
                          B_unres=-1., solver="delo", continuum=False)

    def test_inferred_continuum_tracks_tabulated_depth(self):
        baseline = continuum_from_line_center(self.col, self.line, self.v_turb)
        dz = -np.diff(self.col["height_km"] * 1e5)
        extra_chi = 1e-6
        extra_tau = extra_chi * (dz[0] / 2 + np.r_[0., np.cumsum(dz)])
        col = dict(self.col)
        col["log_tau_line"] = np.log10(10 ** self.col["log_tau_line"] + extra_tau)
        inferred = continuum_from_line_center(col, self.line, self.v_turb)
        np.testing.assert_allclose(inferred, baseline + extra_chi, rtol=1e-10, atol=1e-16)

    def test_wavelength_intensity_conversion_and_emergent_boundary(self):
        wavelength = np.array([4.5e-5, 4.6e-5, 4.7e-5])
        nu = C_LIGHT / wavelength - self.line.nu0
        stokes = np.zeros((2, 3, 3, 1, 1))
        stokes[0, :, :, 0, 0] = [[2, 4, 8], [0.2, 0.8, 2.4], [-0.4, 0.4, 1.6]]
        stokes[1, 0, :, 0, 0] = 100
        figures = []
        titles = []
        paths = []
        coordinates = []

        def capture(fig, path, *args, **kwargs):
            figures.append([[curve.get_ydata().copy() for curve in ax.lines] for ax in fig.axes])
            titles.append(fig._suptitle.get_text())
            paths.append(str(path))
            coordinates.append((fig.axes[0].get_xlabel(), fig.axes[0].lines[0].get_xdata().copy()))

        with tempfile.TemporaryDirectory() as outdir, patch("matplotlib.figure.Figure.savefig", capture):
            plot_spectra(wavelength, nu, stokes, [0.5], self.line, self.width, outdir, False,
                         field_label="B=(40, 25, 30) G, D2=1e7 s^-1", B=[40., 25., 30.])
        expected = stokes[0, 0, :, 0, 0] / 1e3 * C_LIGHT / wavelength**2 * 1e-7
        np.testing.assert_allclose(figures[0][0][0], expected)
        np.testing.assert_allclose(figures[0][1][0], [10, 20, 30])
        np.testing.assert_allclose(figures[0][2][0], [-20, 10, 20])
        np.testing.assert_allclose(figures[1][0][0], [8e-3, 4e-3, 2e-3])
        self.assertEqual(len(figures), 2)
        self.assertEqual(coordinates[0][0], "Wavelength [nm]")
        np.testing.assert_allclose(coordinates[0][1], wavelength * 1e7, rtol=0, atol=1e-10)
        self.assertEqual(coordinates[1][0], "Frequency [GHz]")
        np.testing.assert_allclose(coordinates[1][1], np.sort(C_LIGHT / wavelength / 1e9),
                                   rtol=0, atol=1e-8)
        for title in titles:
            self.assertNotIn(r"\Delta", title)
            self.assertNotIn("Doppler", title)
            self.assertIn("B=(40, 25, 30) G, D2=1e7 s^-1", title)
            self.assertIn("|B|=55.902 G, inclination=57.543692 deg, azimuth=32.005383 deg", title)
        for path in paths:
            self.assertTrue(path.endswith("_B55.901699G_inc57.543692deg_azi32.005383deg.png"))

    def test_plot_field_angles_when_direction_is_undefined(self):
        wavelength = self.wavelength[::15]
        nu = C_LIGHT / wavelength - self.line.nu0
        stokes = np.zeros((2, 4, len(wavelength), 1, 1))
        stokes[:, 0] = 1.
        with tempfile.TemporaryDirectory() as outdir, patch("matplotlib.figure.Figure.savefig") as save:
            for field in ([0., 0., 0.], [0., 0., -10.]):
                plot_spectra(wavelength, nu, stokes, [0.5], self.line, self.width,
                             outdir, False, B=field)
            paths = [str(call.args[0]) for call in save.call_args_list]
        self.assertIn("_B0.000000G_incNAdeg_aziNAdeg.png", paths[0])
        self.assertIn("_B10.000000G_inc180.000000deg_aziNAdeg.png", paths[2])

    def test_tiny_v_percent_is_zero_only_in_plots(self):
        wavelength = self.wavelength[::5]
        nu = C_LIGHT / wavelength - self.line.nu0
        stokes = np.zeros((1, 4, len(wavelength), 1, 1))
        stokes[0, 0, :, 0, 0] = 1.
        original_v_percent = np.array([0.5e-15, -0.5e-15, 2e-15, -2e-15, 0., 0., 0.])
        stokes[0, 3, :, 0, 0] = original_v_percent / 100
        original = stokes.copy()
        curves = []

        def capture(fig, *args, **kwargs):
            curves.append(fig.axes[3].lines[0].get_ydata().copy())

        with tempfile.TemporaryDirectory() as outdir, patch("matplotlib.figure.Figure.savefig", capture):
            plot_spectra(wavelength, nu, stokes, [0.05], self.line, self.width, outdir, False)
        expected = np.array([0., 0., 2e-15, -2e-15, 0., 0., 0.])
        np.testing.assert_allclose(curves[0], expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(curves[1], expected[::-1], rtol=1e-12, atol=0)
        np.testing.assert_array_equal(stokes, original)

    def test_plot_spectral_axis_selection(self):
        wavelength = self.wavelength[::15]
        nu = C_LIGHT / wavelength - self.line.nu0
        stokes = np.zeros((2, 4, len(wavelength), 1, 1))
        stokes[:, 0] = 1.
        with tempfile.TemporaryDirectory() as outdir, patch("matplotlib.figure.Figure.savefig") as save:
            for axis in ("frequency", "wavelength"):
                plot_spectra(wavelength, nu, stokes, [0.5], self.line, self.width,
                             outdir, False, spectral_axis=axis)
            paths = [str(call.args[0]) for call in save.call_args_list]
            self.assertEqual(len(paths), 2)
            self.assertTrue(paths[0].endswith("_frequency.png"))
            self.assertTrue(paths[1].endswith("_wavelength.png"))
            with self.assertRaisesRegex(ValueError, "spectral_axis"):
                plot_spectra(wavelength, nu, stokes, [0.5], self.line, self.width,
                             outdir, False, spectral_axis="doppler")

    def test_spectral_tick_labels_do_not_overlap_on_model_grid(self):
        wavelength = self.wavelength
        nu = C_LIGHT / wavelength - self.line.nu0
        stokes = np.ones((1, 4, len(wavelength), 1, 1))
        captured = []

        def capture(fig, *args, **kwargs):
            fig.canvas.draw()
            captured.append(fig)
            self.assertEqual(tuple(fig.get_size_inches()), (19, 5.2))
            for ax in fig.axes:
                formatter = ax.xaxis.get_major_formatter()
                self.assertAlmostEqual(formatter.offset,
                                       650500 if ax.get_xlabel() == "Frequency [GHz]" else 460.8)
                self.assertTrue(ax.xaxis.get_offset_text().get_text().startswith("+"))
                labels = [label for label in ax.get_xticklabels() if label.get_visible()]
                self.assertTrue(all(label.get_rotation() == 0 for label in labels))
                boxes = [label.get_window_extent() for label in labels]
                self.assertGreater(len(boxes), 4)
                self.assertFalse(any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])))

        with tempfile.TemporaryDirectory() as outdir, patch("matplotlib.figure.Figure.savefig", capture):
            plot_spectra(wavelength, nu, stokes, [0.5], self.line, self.width, outdir, False)
        self.assertEqual(len(captured), 2)

    def test_wavelength_grid_rejects_bad_limits(self):
        with self.assertRaisesRegex(ValueError, "wavelength limits"):
            wavelength_grid(self.line, np.array([1e9]), 5, 5, [500, 400])


if __name__ == "__main__":
    unittest.main()
