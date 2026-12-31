"""Deterministic unit tests for J2 secular propagation, Foster/Alfano Pc, and CAM solver."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.collision_prob import (
    compute_collision_probability,
    compute_foster_pc,
    eci_to_kepler,
    j2_secular_rates_rad_s,
    propagate_j2_secular,
    rtn_cov_to_eci,
    rtn_to_eci_rotation,
    solve_min_dv_cam,
)
from src.screener import (
    EARTH_RADIUS_KM,
    OrbitalElements,
    find_closest_approach,
    propagate_kepler,
)


def _marcum_q_isotropic_cdf(miss_km: float, sigma_km: float, hbr_km: float, terms: int = 80) -> float:
    """Exact Poisson-weighted chi-square series for isotropic 2D Gaussian disk integral."""
    lam = (miss_km / sigma_km) ** 2
    x = (hbr_km / sigma_km) ** 2
    half_lam = 0.5 * lam
    half_x = 0.5 * x
    total = 0.0
    for k in range(terms):
        log_w = k * math.log(half_lam) - half_lam - math.lgamma(k + 1) if half_lam > 0 else (-float("inf") if k > 0 else 0.0)
        # Central chi2_{2k+2} CDF = 1 - exp(-x/2) * sum_{j=0}^{k} (x/2)^j / j!
        tail = sum(math.exp(j * math.log(half_x) - half_x - math.lgamma(j + 1)) for j in range(k + 1))
        cdf = 1.0 - tail
        if log_w > -700:
            total += math.exp(log_w) * cdf
    return total


class TestFosterCollisionProbability(unittest.TestCase):
    def test_foster_pc_matches_isotropic_closed_form(self) -> None:
        sigma = 0.25
        hbr = 0.05
        expected = 1.0 - math.exp(-(hbr * hbr) / (2.0 * sigma * sigma))
        actual = compute_foster_pc(0.0, 0.0, sigma, sigma, hbr, n_quad=128)
        self.assertAlmostEqual(actual, expected, places=10)

    def test_foster_pc_matches_noncentral_chi2_series(self) -> None:
        sigma = 0.20
        hbr = 0.03
        miss_x, miss_y = 0.18, -0.14
        miss = math.hypot(miss_x, miss_y)
        expected = _marcum_q_isotropic_cdf(miss, sigma, hbr)
        actual = compute_foster_pc(miss_x, miss_y, sigma, sigma, hbr, n_quad=128)
        self.assertAlmostEqual(actual, expected, places=9)

    def test_anisotropic_symmetry_monotonicity_and_dilution_peak(self) -> None:
        sx, sy, hbr = 0.6, 0.12, 0.02
        p_pp = compute_foster_pc(0.25, 0.10, sx, sy, hbr)
        p_pn = compute_foster_pc(0.25, -0.10, sx, sy, hbr)
        p_np = compute_foster_pc(-0.25, 0.10, sx, sy, hbr)
        self.assertAlmostEqual(p_pp, p_pn, places=12)
        self.assertAlmostEqual(p_pp, p_np, places=12)

        p_closer = compute_foster_pc(0.10, 0.10, sx, sy, hbr)
        p_farther = compute_foster_pc(0.50, 0.10, sx, sy, hbr)
        self.assertGreater(p_closer, p_pp)
        self.assertGreater(p_pp, p_farther)

        # Alfano Pc_max must bound nominal Pc for arbitrary scaled covariance.
        cov_eci = (
            (sx * sx, 0.0, 0.0),
            (0.0, sy * sy, 0.0),
            (0.0, 0.0, 0.05 * 0.05),
        )
        res = compute_collision_probability((0.8, 0.0, 0.0), (0.0, 0.0, 10.0), cov_eci, hbr)
        self.assertGreaterEqual(res.pc_max, res.pc)
        self.assertGreater(res.dilution_ratio, 1.0)


class TestJ2AndFrameTransforms(unittest.TestCase):
    def test_j2_secular_sso_nodal_precession(self) -> None:
        sso = OrbitalElements(
            name="SSO-550",
            norad_id="51001",
            semi_major_axis_km=EARTH_RADIUS_KM + 550.0,
            eccentricity=0.001,
            inclination_deg=97.6,
            raan_deg=0.0,
            arg_perigee_deg=0.0,
            mean_anomaly_deg=0.0,
        )
        raan_dot, _, _ = j2_secular_rates_rad_s(sso)
        raan_deg_per_day = math.degrees(raan_dot * 86400.0)
        # Sun-synchronous target precession is +0.9856 deg/day.
        self.assertAlmostEqual(raan_deg_per_day, 0.9856, delta=0.05)

        # Prograde equatorial orbit precesses westward (negative RAAN rate).
        eq = OrbitalElements("EQ", "2", EARTH_RADIUS_KM + 550.0, 0.001, 28.5, 0.0, 0.0, 0.0)
        raan_dot_eq, _, _ = j2_secular_rates_rad_s(eq)
        self.assertLess(raan_dot_eq, 0.0)

        # Verify J2 propagation shifts state relative to pure two-body over 1 day.
        r_kep, _ = propagate_kepler(sso, 86400.0)
        r_j2, _ = propagate_j2_secular(sso, 86400.0)
        sep = math.sqrt(sum((a - b) ** 2 for a, b in zip(r_kep, r_j2)))
        self.assertGreater(sep, 100.0)

    def test_rtn_rotation_and_eci_roundtrip(self) -> None:
        orbit = OrbitalElements("TEST", "1", EARTH_RADIUS_KM + 600.0, 0.02, 53.0, 35.0, 42.0, 110.0)
        pos, vel = propagate_kepler(orbit, 0.0)
        rot = rtn_to_eci_rotation(pos, vel)

        # Orthonormality R^T * R = I
        for i in range(3):
            for j in range(3):
                dot = sum(rot[k][i] * rot[k][j] for k in range(3))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=12)

        cov_rtn = (
            (0.02 ** 2, 0.001, 0.0),
            (0.001, 0.25 ** 2, -0.0005),
            (0.0, -0.0005, 0.04 ** 2),
        )
        cov_eci = rtn_cov_to_eci(cov_rtn, pos, vel)
        trace_rtn = cov_rtn[0][0] + cov_rtn[1][1] + cov_rtn[2][2]
        trace_eci = cov_eci[0][0] + cov_eci[1][1] + cov_eci[2][2]
        self.assertAlmostEqual(trace_rtn, trace_eci, places=12)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(cov_eci[i][j], cov_eci[j][i], places=14)

        recovered = eci_to_kepler(pos, vel, epoch_s=0.0, name="REC", norad_id="1")
        self.assertAlmostEqual(recovered.semi_major_axis_km, orbit.semi_major_axis_km, places=6)
        self.assertAlmostEqual(recovered.eccentricity, orbit.eccentricity, places=8)
        self.assertAlmostEqual(recovered.inclination_deg, orbit.inclination_deg, places=6)
        self.assertAlmostEqual(recovered.raan_deg, orbit.raan_deg, places=6)


class TestCamTradeSpaceSolver(unittest.TestCase):
    def test_cam_reduces_pc_below_target_and_favors_along_track(self) -> None:
        leo_a = EARTH_RADIUS_KM + 550.0
        primary = OrbitalElements("PRIM", "51001", leo_a, 0.0, 90.0, 0.0, 0.0, 0.0)
        debris = OrbitalElements("DEB", "89901", leo_a, 0.0, 90.0, 90.0, 0.0, 0.001)
        event = find_closest_approach(primary, debris, window_s=primary.orbital_period_s, step_s=20.0, threshold_km=5.0)
        self.assertIsNotNone(event)

        cov_primary_rtn = (
            (0.02 ** 2, 0.0, 0.0),
            (0.0, 0.15 ** 2, 0.0),
            (0.0, 0.0, 0.03 ** 2),
        )
        cov_secondary_rtn = (
            (0.05 ** 2, 0.0, 0.0),
            (0.0, 0.35 ** 2, 0.0),
            (0.0, 0.0, 0.08 ** 2),
        )

        report = solve_min_dv_cam(
            primary,
            debris,
            tca_s=event.tca_s,
            cov_primary_rtn_km2=cov_primary_rtn,
            cov_secondary_rtn_km2=cov_secondary_rtn,
            hard_body_radius_km=0.02,
            pc_target=1e-5,
            lead_orbits=(0.5, 1.0, 2.0),
            use_j2=True,
        )

        self.assertTrue(report.maneuver_required)
        self.assertGreater(report.baseline_pc, 1e-5)
        self.assertEqual(len(report.optimal_by_lead), 3)

        for opt in report.optimal_by_lead:
            self.assertLessEqual(opt.post_burn_pc, 1e-5)
            self.assertGreater(opt.dv_ms, 0.0)

        # Longer lead time must reduce required delta-V due to secular along-track drift.
        self.assertGreater(report.optimal_by_lead[0].dv_ms, report.optimal_by_lead[2].dv_ms)

        # At 2-orbit lead time, tangential (T) burn must be far cheaper than radial (R).
        two_orbit_axes = {
            opt.direction_label[1]: opt
            for opt in report.axis_comparisons
            if abs(opt.lead_orbits - 2.0) < 1e-9
        }
        self.assertIn("T", two_orbit_axes)
        self.assertIn("R", two_orbit_axes)
        self.assertLess(two_orbit_axes["T"].dv_ms, two_orbit_axes["R"].dv_ms)

    def test_cli_cam_mode_json_and_markdown(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "cam.json"
            proc_json = subprocess.run(
                [sys.executable, "-m", "src.cli", "--mode", "cam", "--json", "--out", str(out_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_json.returncode, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["maneuver_required"])
            self.assertEqual(len(payload["optimal_by_lead"]), 3)
            for opt in payload["optimal_by_lead"]:
                self.assertLessEqual(opt["post_burn_pc"], payload["pc_target"])

            proc_md = subprocess.run(
                [sys.executable, "-m", "src.cli", "--mode", "cam"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_md.returncode, 0)
            self.assertIn("Optimal Minimum Delta-V Maneuvers", proc_md.stdout)


if __name__ == "__main__":
    unittest.main()
