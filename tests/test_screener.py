"""Comprehensive unit tests for Kepler propagation, filtering, and TCA search."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.screener import (
    EARTH_RADIUS_KM,
    MU_EARTH_KM3_S2,
    OrbitalElements,
    find_closest_approach,
    format_screening_report,
    passes_apogee_perigee_filter,
    propagate_kepler,
    screen_catalog,
    solve_kepler_elliptical,
)


def _norm(vec: tuple[float, float, float]) -> float:
    return math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)


def _cross(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


class TestKeplerPropagation(unittest.TestCase):
    def test_kepler_equation_and_energy_angular_momentum_conservation(self) -> None:
        for ecc in (0.0, 0.25, 0.85):
            m_target = 1.85
            e_anom = solve_kepler_elliptical(m_target, ecc)
            self.assertAlmostEqual(e_anom - ecc * math.sin(e_anom), m_target, places=11)

        orbit = OrbitalElements(
            name="ELLIPTICAL-TEST",
            norad_id="90001",
            semi_major_axis_km=10000.0,
            eccentricity=0.3,
            inclination_deg=63.4,
            raan_deg=40.0,
            arg_perigee_deg=270.0,
            mean_anomaly_deg=0.0,
        )
        expected_energy = -MU_EARTH_KM3_S2 / (2.0 * orbit.semi_major_axis_km)

        # At t=0 (M=0), spacecraft is at perigee; at t=T/2, at apogee
        r0, v0 = propagate_kepler(orbit, 0.0)
        self.assertAlmostEqual(_norm(r0), orbit.perigee_km, places=6)

        r_half, _ = propagate_kepler(orbit, orbit.orbital_period_s / 2.0)
        self.assertAlmostEqual(_norm(r_half), orbit.apogee_km, places=6)

        h0 = _norm(_cross(r0, v0))
        for frac in (0.0, 0.15, 0.4, 0.72, 1.0):
            r, v = propagate_kepler(orbit, frac * orbit.orbital_period_s)
            energy = (_norm(v) ** 2) / 2.0 - MU_EARTH_KM3_S2 / _norm(r)
            self.assertAlmostEqual(energy, expected_energy, places=7)
            self.assertAlmostEqual(_norm(_cross(r, v)), h0, places=6)

    def test_validates_orbital_elements(self) -> None:
        with self.assertRaises(ValueError):
            OrbitalElements("bad-a", "1", -100.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            OrbitalElements("bad-e", "2", 7000.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            OrbitalElements("bad-i", "3", 7000.0, 0.1, 185.0, 0.0, 0.0, 0.0)


class TestConjunctionScreening(unittest.TestCase):
    def test_apogee_perigee_coarse_filter(self) -> None:
        leo = OrbitalElements("LEO", "1", 6900.0, 0.001, 53.0, 0.0, 0.0, 0.0)
        meo = OrbitalElements("MEO", "2", 20000.0, 0.01, 55.0, 0.0, 0.0, 0.0)
        nearby = OrbitalElements("NEAR", "3", 6915.0, 0.002, 98.0, 90.0, 0.0, 0.0)

        self.assertFalse(passes_apogee_perigee_filter(leo, meo, threshold_km=50.0))
        self.assertTrue(passes_apogee_perigee_filter(leo, nearby, threshold_km=25.0))

    def test_orthogonal_polar_crossing_exact_tca_and_relative_velocity(self) -> None:
        # Two circular orbits of radius 7000 km crossing orthogonally at the North Pole (t = T/4)
        a_km = 7000.0
        sat_a = OrbitalElements("SAT-A", "101", a_km, 0.0, 90.0, 0.0, 0.0, 0.0)
        sat_b = OrbitalElements("SAT-B", "102", a_km, 0.0, 90.0, 90.0, 0.0, 0.0)

        t_expected = sat_a.orbital_period_s / 4.0
        v_circ = math.sqrt(MU_EARTH_KM3_S2 / a_km)
        v_rel_expected = math.sqrt(2.0) * v_circ

        event = find_closest_approach(
            sat_a,
            sat_b,
            window_s=sat_a.orbital_period_s / 2.0,
            step_s=25.0,
            threshold_km=10.0,
            tol_s=1e-5,
        )
        self.assertIsNotNone(event)
        self.assertAlmostEqual(event.tca_s, t_expected, delta=0.01)
        self.assertLess(event.miss_distance_km, 0.01)
        self.assertAlmostEqual(event.relative_velocity_kms, v_rel_expected, places=3)
        self.assertEqual(event.severity, "CRITICAL")

    def test_boundary_tca_at_epoch_zero(self) -> None:
        a_km = EARTH_RADIUS_KM + 600.0
        # Both start at the North Pole at t=0 on orthogonal planes and immediately diverge
        sat_a = OrbitalElements("PRIMARY", "1", a_km, 0.0, 90.0, 0.0, 0.0, 90.0)
        sat_b = OrbitalElements("COMPANION", "2", a_km, 0.0, 90.0, 90.0, 0.0, 90.02)

        event = find_closest_approach(
            sat_a,
            sat_b,
            window_s=1800.0,
            step_s=30.0,
            threshold_km=10.0,
        )
        self.assertIsNotNone(event)
        self.assertLess(event.tca_s, 10.0)
        self.assertLess(event.miss_distance_km, 5.0)
        self.assertEqual(event.severity, "HIGH")

    def test_catalog_screening_report_and_cli(self) -> None:
        a_km = EARTH_RADIUS_KM + 550.0
        primary = OrbitalElements("PRIM", "10", a_km, 0.0, 90.0, 0.0, 0.0, 0.0)
        catalog = [
            OrbitalElements("THREAT", "20", a_km, 0.0, 90.0, 90.0, 0.0, 0.02),
            OrbitalElements("FAR-GEO", "30", 42164.0, 0.0, 0.1, 0.0, 0.0, 0.0),
            OrbitalElements("COPLANAR-SAFE", "40", a_km, 0.0, 90.0, 0.0, 0.0, 180.0),
        ]

        report = screen_catalog(primary, catalog, window_s=4000.0, threshold_km=25.0)
        self.assertEqual(report.total_catalog_objects, 3)
        self.assertEqual(report.filtered_by_altitude, 1)
        self.assertEqual(report.fine_screened, 2)
        self.assertEqual(len(report.conjunctions), 1)
        self.assertEqual(report.conjunctions[0].secondary_id, "20")

        md = format_screening_report(report)
        self.assertIn("Conjunction Screening Report: `PRIM`", md)
        self.assertIn("| **HIGH** | `20` | THREAT |", md)

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "screen.json"
            proc = subprocess.run(
                [sys.executable, "-m", "src.cli", "--json", "--out", str(out_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["filtered_by_altitude"], 1)
            self.assertGreaterEqual(len(data["conjunctions"]), 1)


if __name__ == "__main__":
    unittest.main()
