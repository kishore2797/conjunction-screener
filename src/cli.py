"""CLI screening demo for a sample LEO primary spacecraft and orbital catalog."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .collision_prob import format_cam_report, solve_min_dv_cam
from .screener import (
    EARTH_RADIUS_KM,
    OrbitalElements,
    find_closest_approach,
    format_screening_report,
    screen_catalog,
)


def build_sample_catalog() -> tuple[OrbitalElements, list[OrbitalElements]]:
    """Create a deterministic primary spacecraft and sample orbital debris catalog."""
    leo_a = EARTH_RADIUS_KM + 550.0
    primary = OrbitalElements(
        name="LEO-OBS-1",
        norad_id="51001",
        semi_major_axis_km=leo_a,
        eccentricity=0.001,
        inclination_deg=97.6,
        raan_deg=0.0,
        arg_perigee_deg=0.0,
        mean_anomaly_deg=0.0,
    )

    catalog = [
        # Crossing polar-inclined debris intersecting at ascending/descending nodes (~1.2 km miss)
        OrbitalElements(
            name="DEB-NODE-101",
            norad_id="84101",
            semi_major_axis_km=leo_a,
            eccentricity=0.001,
            inclination_deg=53.0,
            raan_deg=0.0,
            arg_perigee_deg=0.0,
            mean_anomaly_deg=0.01,
        ),
        # Crossing debris with ~9.7 km miss at descending node (~2869 s)
        OrbitalElements(
            name="SL-16-DEB-202",
            norad_id="84202",
            semi_major_axis_km=leo_a + 1.0,
            eccentricity=0.002,
            inclination_deg=82.0,
            raan_deg=0.0,
            arg_perigee_deg=0.0,
            mean_anomaly_deg=0.08,
        ),
        # Same altitude shell, 180 deg out of phase (passes filter, zero conjunction)
        OrbitalElements(
            name="OPS-COPLANAR-303",
            norad_id="51303",
            semi_major_axis_km=leo_a,
            eccentricity=0.001,
            inclination_deg=97.6,
            raan_deg=0.0,
            arg_perigee_deg=0.0,
            mean_anomaly_deg=180.0,
        ),
        # High-altitude MEO object (filtered out by apogee/perigee radial check)
        OrbitalElements(
            name="MEO-NAV-404",
            norad_id="41404",
            semi_major_axis_km=26560.0,
            eccentricity=0.01,
            inclination_deg=55.0,
            raan_deg=45.0,
            arg_perigee_deg=15.0,
            mean_anomaly_deg=30.0,
        ),
    ]
    return primary, catalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Screen orbital conjunctions and solve Pc/CAM trade spaces."
    )
    parser.add_argument("--mode", choices=("screen", "cam"), default="screen")
    parser.add_argument("--window-hours", type=float, default=6.0)
    parser.add_argument("--threshold-km", type=float, default=25.0)
    parser.add_argument("--step-s", type=float, default=20.0)
    parser.add_argument("--pc-target", type=float, default=1e-5)
    parser.add_argument("--hbr-m", type=float, default=20.0)
    parser.add_argument("--lead-orbits", type=str, default="0.5,1.0,2.0")
    parser.add_argument("--no-j2", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    primary, catalog = build_sample_catalog()
    if args.mode == "screen":
        report = screen_catalog(
            primary,
            catalog,
            window_s=args.window_hours * 3600.0,
            step_s=args.step_s,
            threshold_km=args.threshold_km,
        )
        rendered = (
            json.dumps(asdict(report), indent=2)
            if args.as_json
            else format_screening_report(report)
        )
    else:
        # Analyze orthogonal polar close encounter with realistic RTN covariance.
        leo_a = EARTH_RADIUS_KM + 550.0
        cam_primary = OrbitalElements(
            name="LEO-OBS-1",
            norad_id="51001",
            semi_major_axis_km=leo_a,
            eccentricity=0.0,
            inclination_deg=90.0,
            raan_deg=0.0,
            arg_perigee_deg=0.0,
            mean_anomaly_deg=0.0,
        )
        cam_debris = OrbitalElements(
            name="DEB-POLAR-901",
            norad_id="89901",
            semi_major_axis_km=leo_a,
            eccentricity=0.0,
            inclination_deg=90.0,
            raan_deg=90.0,
            arg_perigee_deg=0.0,
            mean_anomaly_deg=0.001,
        )
        event = find_closest_approach(
            cam_primary,
            cam_debris,
            window_s=cam_primary.orbital_period_s,
            step_s=20.0,
            threshold_km=5.0,
        )
        tca_s = event.tca_s if event is not None else cam_primary.orbital_period_s / 4.0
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
        leads = tuple(float(tok.strip()) for tok in args.lead_orbits.split(",") if tok.strip())
        cam_report = solve_min_dv_cam(
            cam_primary,
            cam_debris,
            tca_s=tca_s,
            cov_primary_rtn_km2=cov_primary_rtn,
            cov_secondary_rtn_km2=cov_secondary_rtn,
            hard_body_radius_km=args.hbr_m * 1e-3,
            pc_target=args.pc_target,
            lead_orbits=leads,
            use_j2=not args.no_j2,
        )
        rendered = cam_report.to_json(indent=2) if args.as_json else format_cam_report(cam_report)
    print(rendered)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
