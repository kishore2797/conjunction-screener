# conjunction-screener

[![CI](https://github.com/kishore2797/conjunction-screener/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Zero-dependency **Python 3** orbital conjunction screening engine using two-body Keplerian propagation, apogee/perigee altitude-shell pre-filtering, and coarse-grid + golden-section Time of Closest Approach (TCA) refinement.

---

## Architecture

```mermaid
flowchart LR
  Catalog["Primary + Secondary Catalog<br/>(OrbitalElements)"] --> Filter["Apogee/Perigee Coarse Filter<br/>(passes_apogee_perigee_filter)"]
  Filter -- "Radial gap > threshold" --> Pruned["Skipped (Altitude Separated)"]
  Filter -- "Overlapping shell" --> Coarse["Coarse Time Grid Scan<br/>(propagate_kepler)"]
  Coarse --> Fine["Golden-Section TCA Refinement<br/>(find_closest_approach)"]
  Fine --> Report["Severity · Miss Distance · Rel. Velocity<br/>(format_screening_report)"]
```

### Capabilities
- **Two-Body Keplerian Propagation (`propagate_kepler`)**: Newton-Raphson elliptical Kepler solver ($M = E - e \sin E$) and PQW-to-ECI transformation conserving orbital energy and angular momentum.
- **Apogee/Perigee Altitude Filter (`passes_apogee_perigee_filter`)**: Eliminates non-overlapping orbital shells before numerical propagation.
- **Coarse-Grid + Golden-Section TCA Search (`find_closest_approach`)**: Scans all local-minimum brackets and window boundaries, refining TCA to `1e-4 s` tolerance and computing miss distance (km), relative velocity (km/s), and severity (`CRITICAL`, `HIGH`, `MODERATE`, `LOW`).
- **Catalog Screening CLI (`src/cli.py`)**: Screens a sample LEO constellation against crossing debris, coplanar safe traffic, and MEO objects.

---

## Usage

### Python API

```python
from src.screener import EARTH_RADIUS_KM, OrbitalElements, screen_catalog, format_screening_report

primary = OrbitalElements(
    name="LEO-OBS-1",
    norad_id="51001",
    semi_major_axis_km=EARTH_RADIUS_KM + 550.0,
    eccentricity=0.001,
    inclination_deg=97.6,
    raan_deg=0.0,
    arg_perigee_deg=0.0,
    mean_anomaly_deg=0.0,
)
debris = OrbitalElements(
    name="DEB-POLAR-101",
    norad_id="84101",
    semi_major_axis_km=EARTH_RADIUS_KM + 550.0,
    eccentricity=0.001,
    inclination_deg=90.0,
    raan_deg=90.0,
    arg_perigee_deg=0.0,
    mean_anomaly_deg=0.01,
)

report = screen_catalog(primary, [debris], window_s=21600.0, threshold_km=25.0)
print(format_screening_report(report))
```

### CLI Demo

```bash
python3 -m src.cli
python3 -m src.cli --mode cam --pc-target 1e-5 --hbr-m 20 --lead-orbits 0.5,1.0,2.0
```

### J2 Secular Propagation, Foster/Alfano 2D Pc & CAM Solver

The `src.collision_prob` module adds:
- First-order Brouwer/Vallado J2 secular propagation (`propagate_j2_secular`, `j2_secular_rates_rad_s`) and osculating `eci_to_kepler` conversion.
- RTN-to-ECI covariance rotation (`rtn_to_eci_rotation`, `rtn_cov_to_eci`) and 2D B-plane projection (`project_to_encounter_plane`).
- Foster/Alfano 2D collision probability (`compute_foster_pc`) using analytical `erf` reduction plus singularity-free trigonometric Simpson quadrature, and Alfano worst-case dilution `pc_max` (`compute_collision_probability`).
- Minimum delta-V collision-avoidance maneuver trade-space solver (`solve_min_dv_cam`) comparing whitened optimal sensitivity burns against pure `+/-R`, `+/-T`, `+/-N` burns across lead times.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

[MIT](./LICENSE)
