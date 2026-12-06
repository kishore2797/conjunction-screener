"""Two-body Kepler propagator, apogee/perigee coarse filter, and TCA conjunction screener."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Tuple

MU_EARTH_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6378.137
GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class OrbitalElements:
    """Classical Keplerian orbital elements in the Earth-Centered Inertial (ECI) frame."""

    name: str
    norad_id: str
    semi_major_axis_km: float
    eccentricity: float
    inclination_deg: float
    raan_deg: float
    arg_perigee_deg: float
    mean_anomaly_deg: float
    epoch_s: float = 0.0

    def __post_init__(self) -> None:
        if self.semi_major_axis_km <= 0:
            raise ValueError("semi_major_axis_km must be positive")
        if not (0.0 <= self.eccentricity < 1.0):
            raise ValueError("eccentricity must satisfy 0 <= e < 1 for elliptical orbits")
        if not (0.0 <= self.inclination_deg <= 180.0):
            raise ValueError("inclination_deg must be in [0, 180]")

    @property
    def perigee_km(self) -> float:
        return self.semi_major_axis_km * (1.0 - self.eccentricity)

    @property
    def apogee_km(self) -> float:
        return self.semi_major_axis_km * (1.0 + self.eccentricity)

    @property
    def orbital_period_s(self) -> float:
        return 2.0 * math.pi * math.sqrt((self.semi_major_axis_km ** 3) / MU_EARTH_KM3_S2)


@dataclass(frozen=True)
class ConjunctionEvent:
    """Detected close-approach event between a primary spacecraft and secondary object."""

    primary_id: str
    secondary_id: str
    secondary_name: str
    tca_s: float
    miss_distance_km: float
    relative_velocity_kms: float
    severity: str
    primary_position_km: Tuple[float, float, float]
    secondary_position_km: Tuple[float, float, float]


@dataclass(frozen=True)
class ScreeningReport:
    """Summary of conjunction screening across a space object catalog."""

    primary_id: str
    primary_name: str
    window_s: float
    threshold_km: float
    total_catalog_objects: int
    filtered_by_altitude: int
    fine_screened: int
    conjunctions: list[ConjunctionEvent]


def solve_kepler_elliptical(
    mean_anomaly_rad: float,
    eccentricity: float,
    tol: float = 1e-12,
    max_iter: int = 50,
) -> float:
    """Solve Kepler's equation M = E - e*sin(E) for eccentric anomaly E in radians."""
    m = math.remainder(mean_anomaly_rad, 2.0 * math.pi)
    if m < 0.0:
        m += 2.0 * math.pi

    e_anom = m if eccentricity < 0.8 else math.pi
    for _ in range(max_iter):
        f_val = e_anom - eccentricity * math.sin(e_anom) - m
        f_prime = 1.0 - eccentricity * math.cos(e_anom)
        delta = f_val / f_prime
        e_anom -= delta
        if abs(delta) < tol:
            return e_anom
    return e_anom


def propagate_kepler(
    elements: OrbitalElements,
    t_s: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Propagate classical orbital elements to ECI position (km) and velocity (km/s)."""
    a = elements.semi_major_axis_km
    e = elements.eccentricity
    n = math.sqrt(MU_EARTH_KM3_S2 / (a ** 3))
    dt = t_s - elements.epoch_s
    m_rad = math.radians(elements.mean_anomaly_deg) + n * dt

    e_anom = solve_kepler_elliptical(m_rad, e)
    cos_e = math.cos(e_anom)
    sin_e = math.sin(e_anom)

    sqrt_one_minus_e2 = math.sqrt(1.0 - e * e)
    nu = math.atan2(sqrt_one_minus_e2 * sin_e, cos_e - e)
    r = a * (1.0 - e * cos_e)
    p = a * (1.0 - e * e)
    v_scale = math.sqrt(MU_EARTH_KM3_S2 / p)

    # Perifocal (PQW) frame position and velocity
    r_p = r * math.cos(nu)
    r_q = r * math.sin(nu)
    v_p = -v_scale * math.sin(nu)
    v_q = v_scale * (e + math.cos(nu))

    # Rotation matrix from PQW -> ECI: Rz(raan) * Rx(inc) * Rz(argp)
    raan = math.radians(elements.raan_deg)
    inc = math.radians(elements.inclination_deg)
    argp = math.radians(elements.arg_perigee_deg)

    cO, sO = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    co, so = math.cos(argp), math.sin(argp)

    p1 = cO * co - sO * so * ci
    p2 = -cO * so - sO * co * ci
    q1 = sO * co + cO * so * ci
    q2 = -sO * so + cO * co * ci
    w1 = so * si
    w2 = co * si

    pos = (p1 * r_p + p2 * r_q, q1 * r_p + q2 * r_q, w1 * r_p + w2 * r_q)
    vel = (p1 * v_p + p2 * v_q, q1 * v_p + q2 * v_q, w1 * v_p + w2 * v_q)
    return pos, vel


def _vec_diff_norm(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def passes_apogee_perigee_filter(
    primary: OrbitalElements,
    secondary: OrbitalElements,
    threshold_km: float,
) -> bool:
    """Return True if orbital altitude shells overlap within `threshold_km`."""
    min_radial_gap = max(
        0.0,
        max(primary.perigee_km, secondary.perigee_km)
        - min(primary.apogee_km, secondary.apogee_km),
    )
    return min_radial_gap <= threshold_km


def _separation_distance(
    primary: OrbitalElements,
    secondary: OrbitalElements,
    t_s: float,
) -> float:
    pos1, _ = propagate_kepler(primary, t_s)
    pos2, _ = propagate_kepler(secondary, t_s)
    return _vec_diff_norm(pos1, pos2)


def _golden_section_min(
    fn,
    left: float,
    right: float,
    tol_s: float = 1e-4,
    max_iter: int = 100,
) -> tuple[float, float]:
    """Minimize unimodal scalar `fn(t)` on `[left, right]` via golden-section search."""
    a = left
    b = right
    c = b - GOLDEN_RATIO * (b - a)
    d = a + GOLDEN_RATIO * (b - a)
    fc = fn(c)
    fd = fn(d)

    for _ in range(max_iter):
        if abs(b - a) <= tol_s:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - GOLDEN_RATIO * (b - a)
            fc = fn(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + GOLDEN_RATIO * (b - a)
            fd = fn(d)

    t_best = 0.5 * (a + b)
    return t_best, fn(t_best)


def _classify_severity(miss_distance_km: float) -> str:
    if miss_distance_km <= 1.0:
        return "CRITICAL"
    if miss_distance_km <= 5.0:
        return "HIGH"
    if miss_distance_km <= 15.0:
        return "MODERATE"
    return "LOW"


def find_closest_approach(
    primary: OrbitalElements,
    secondary: OrbitalElements,
    window_s: float = 86400.0,
    step_s: float = 20.0,
    threshold_km: float = 25.0,
    tol_s: float = 1e-4,
) -> ConjunctionEvent | None:
    """Find minimum separation between `primary` and `secondary` over `[0, window_s]`.

    Uses apogee/perigee radial shell pre-filtering, coarse grid scanning to locate all
    local-minimum brackets (including window boundaries), and golden-section refinement.
    Returns a `ConjunctionEvent` if miss distance <= `threshold_km`, else `None`.
    """
    if window_s <= 0 or step_s <= 0 or threshold_km < 0:
        raise ValueError("window_s, step_s must be positive and threshold_km >= 0")

    if not passes_apogee_perigee_filter(primary, secondary, threshold_km):
        return None

    steps = max(2, int(math.ceil(window_s / step_s)))
    times = [min(window_s, i * (window_s / steps)) for i in range(steps + 1)]
    dists = [_separation_distance(primary, secondary, t) for t in times]

    def dist_fn(t: float) -> float:
        return _separation_distance(primary, secondary, t)

    # Candidate brackets: interior local minima + boundary intervals
    brackets: list[tuple[float, float]] = [
        (times[0], times[1]),
        (times[-2], times[-1]),
    ]
    for idx in range(1, len(times) - 1):
        if dists[idx] <= dists[idx - 1] and dists[idx] <= dists[idx + 1]:
            brackets.append((times[idx - 1], times[idx + 1]))

    best_t = times[0]
    best_dist = dists[0]
    for left, right in brackets:
        t_min, d_min = _golden_section_min(dist_fn, left, right, tol_s=tol_s)
        if d_min < best_dist:
            best_dist = d_min
            best_t = t_min

    # Also compare exact window endpoints in case minimum sits right on a boundary
    for endpoint in (0.0, window_s):
        d_end = dist_fn(endpoint)
        if d_end < best_dist:
            best_dist = d_end
            best_t = endpoint

    if best_dist > threshold_km:
        return None

    pos1, vel1 = propagate_kepler(primary, best_t)
    pos2, vel2 = propagate_kepler(secondary, best_t)
    rel_vel = _vec_diff_norm(vel1, vel2)

    return ConjunctionEvent(
        primary_id=primary.norad_id,
        secondary_id=secondary.norad_id,
        secondary_name=secondary.name,
        tca_s=round(best_t, 4),
        miss_distance_km=round(best_dist, 6),
        relative_velocity_kms=round(rel_vel, 4),
        severity=_classify_severity(best_dist),
        primary_position_km=tuple(round(v, 4) for v in pos1),
        secondary_position_km=tuple(round(v, 4) for v in pos2),
    )


def screen_catalog(
    primary: OrbitalElements,
    catalog: Iterable[OrbitalElements],
    window_s: float = 86400.0,
    step_s: float = 20.0,
    threshold_km: float = 25.0,
    tol_s: float = 1e-4,
) -> ScreeningReport:
    """Screen `primary` against a catalog of secondary space objects."""
    catalog_list = list(catalog)
    filtered_by_altitude = 0
    fine_screened = 0
    conjunctions: list[ConjunctionEvent] = []

    for secondary in catalog_list:
        if secondary.norad_id == primary.norad_id and secondary.name == primary.name:
            continue
        if not passes_apogee_perigee_filter(primary, secondary, threshold_km):
            filtered_by_altitude += 1
            continue

        fine_screened += 1
        event = find_closest_approach(
            primary,
            secondary,
            window_s=window_s,
            step_s=step_s,
            threshold_km=threshold_km,
            tol_s=tol_s,
        )
        if event is not None:
            conjunctions.append(event)

    conjunctions.sort(key=lambda ev: (ev.miss_distance_km, ev.tca_s, ev.secondary_id))

    return ScreeningReport(
        primary_id=primary.norad_id,
        primary_name=primary.name,
        window_s=window_s,
        threshold_km=threshold_km,
        total_catalog_objects=len(catalog_list),
        filtered_by_altitude=filtered_by_altitude,
        fine_screened=fine_screened,
        conjunctions=conjunctions,
    )


def format_screening_report(report: ScreeningReport) -> str:
    """Render a ScreeningReport as a structured Markdown summary table."""
    lines = [
        f"## Conjunction Screening Report: `{report.primary_name}` (NORAD {report.primary_id})",
        "",
        f"- **Screening Window:** {report.window_s:.0f} s ({report.window_s / 3600:.1f} h)",
        f"- **Miss Threshold:** {report.threshold_km:.2f} km",
        f"- **Catalog Objects:** {report.total_catalog_objects} "
        f"(Altitude-Filtered: {report.filtered_by_altitude}, Fine-Screened: {report.fine_screened})",
        f"- **Conjunctions Flagged:** {len(report.conjunctions)}",
        "",
    ]

    if not report.conjunctions:
        lines.append("No conjunctions detected within threshold.")
        return "\n".join(lines)

    lines.extend([
        "| Severity | Secondary ID | Object | TCA (s) | Miss Distance (km) | Rel. Velocity (km/s) |",
        "| :---: | :--- | :--- | ---: | ---: | ---: |",
    ])
    for ev in report.conjunctions:
        lines.append(
            f"| **{ev.severity}** | `{ev.secondary_id}` | {ev.secondary_name} | "
            f"{ev.tca_s:.2f} | {ev.miss_distance_km:.4f} | {ev.relative_velocity_kms:.3f} |"
        )
    return "\n".join(lines)
