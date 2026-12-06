"""CLI screening demo for a sample LEO primary spacecraft and orbital catalog."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .screener import (
    EARTH_RADIUS_KM,
    OrbitalElements,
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
        description="Screen orbital conjunctions using two-body Kepler propagation."
    )
    parser.add_argument("--window-hours", type=float, default=6.0)
    parser.add_argument("--threshold-km", type=float, default=25.0)
    parser.add_argument("--step-s", type=float, default=20.0)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    primary, catalog = build_sample_catalog()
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
    print(rendered)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
