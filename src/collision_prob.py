"""J2 secular propagation, Foster/Alfano 2D Pc, and minimum delta-V CAM solver."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Sequence, Tuple

from .screener import (
    EARTH_RADIUS_KM,
    MU_EARTH_KM3_S2,
    OrbitalElements,
    propagate_kepler,
)

J2_EARTH = 1.08262668e-3

Vec3 = Tuple[float, float, float]
Mat2 = Tuple[Tuple[float, float], Tuple[float, float]]
Mat3 = Tuple[Vec3, Vec3, Vec3]


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _unit(a: Vec3) -> Vec3:
    n = _norm(a)
    if n <= 0.0:
        raise ValueError("Cannot normalize zero-length vector")
    return _scale(a, 1.0 / n)


def _mat3_mul_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        _dot(m[0], v),
        _dot(m[1], v),
        _dot(m[2], v),
    )


def _mat3_mul(a: Mat3, b: Mat3) -> Mat3:
    bt = (
        (b[0][0], b[1][0], b[2][0]),
        (b[0][1], b[1][1], b[2][1]),
        (b[0][2], b[1][2], b[2][2]),
    )
    return tuple(
        tuple(_dot(row, col) for col in bt)
        for row in a
    )  # type: ignore[return-value]


def _mat3_transpose(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def _mat3_add(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(a[i][j] + b[i][j] for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def j2_secular_rates_rad_s(elements: OrbitalElements) -> Tuple[float, float, float]:
    """Return first-order J2 secular rates (raan_dot, argp_dot, mean_anomaly_dot) in rad/s."""
    a = elements.semi_major_axis_km
    e = elements.eccentricity
    inc = math.radians(elements.inclination_deg)
    n = math.sqrt(MU_EARTH_KM3_S2 / (a ** 3))
    p = a * (1.0 - e * e)
    cos_i = math.cos(inc)
    cos2_i = cos_i * cos_i
    factor = J2_EARTH * ((EARTH_RADIUS_KM / p) ** 2) * n

    raan_dot = -1.5 * factor * cos_i
    argp_dot = 0.75 * factor * (5.0 * cos2_i - 1.0)
    m_dot = n + 0.75 * factor * math.sqrt(1.0 - e * e) * (3.0 * cos2_i - 1.0)
    return raan_dot, argp_dot, m_dot


def propagate_j2_secular(
    elements: OrbitalElements,
    t_s: float,
) -> tuple[Vec3, Vec3]:
    """Propagate orbital elements with first-order J2 secular RAAN, argp, and M drift."""
    dt = t_s - elements.epoch_s
    raan_dot, argp_dot, m_dot = j2_secular_rates_rad_s(elements)
    mean_motion = math.sqrt(MU_EARTH_KM3_S2 / (elements.semi_major_axis_km ** 3))
    delta_m_j2 = (m_dot - mean_motion) * dt

    shifted = OrbitalElements(
        name=elements.name,
        norad_id=elements.norad_id,
        semi_major_axis_km=elements.semi_major_axis_km,
        eccentricity=elements.eccentricity,
        inclination_deg=elements.inclination_deg,
        raan_deg=(elements.raan_deg + math.degrees(raan_dot * dt)) % 360.0,
        arg_perigee_deg=(elements.arg_perigee_deg + math.degrees(argp_dot * dt)) % 360.0,
        mean_anomaly_deg=(elements.mean_anomaly_deg + math.degrees(delta_m_j2)) % 360.0,
        epoch_s=elements.epoch_s,
    )
    return propagate_kepler(shifted, t_s)


def eci_to_kepler(
    pos_km: Vec3,
    vel_kms: Vec3,
    epoch_s: float = 0.0,
    name: str = "STATE",
    norad_id: str = "00000",
) -> OrbitalElements:
    """Convert ECI position (km) and velocity (km/s) to elliptical Keplerian elements."""
    r = _norm(pos_km)
    v2 = _dot(vel_kms, vel_kms)
    h = _cross(pos_km, vel_kms)
    h_mag = _norm(h)
    if h_mag <= 0.0:
        raise ValueError("Degenerate rectilinear state vector (zero angular momentum)")

    n_vec = _cross((0.0, 0.0, 1.0), h)
    n_mag = _norm(n_vec)

    r_dot_v = _dot(pos_km, vel_kms)
    inv_mu = 1.0 / MU_EARTH_KM3_S2
    e_vec = _scale(
        _sub(_scale(pos_km, v2 - MU_EARTH_KM3_S2 / r), _scale(vel_kms, r_dot_v)),
        inv_mu,
    )
    ecc = _norm(e_vec)
    if ecc >= 1.0:
        raise ValueError("Only elliptical orbits (e < 1) are supported")

    energy = 0.5 * v2 - MU_EARTH_KM3_S2 / r
    a = -MU_EARTH_KM3_S2 / (2.0 * energy)
    inc = math.acos(min(1.0, max(-1.0, h[2] / h_mag)))

    if n_mag > 1e-12:
        raan = math.atan2(n_vec[1], n_vec[0]) % (2.0 * math.pi)
    else:
        raan = 0.0

    if n_mag > 1e-12 and ecc > 1e-10:
        cos_w = min(1.0, max(-1.0, _dot(n_vec, e_vec) / (n_mag * ecc)))
        argp = math.acos(cos_w)
        if e_vec[2] < 0.0:
            argp = 2.0 * math.pi - argp
    elif ecc > 1e-10:
        argp = math.atan2(e_vec[1], e_vec[0]) % (2.0 * math.pi)
    else:
        argp = 0.0

    if ecc > 1e-10:
        cos_nu = min(1.0, max(-1.0, _dot(e_vec, pos_km) / (ecc * r)))
        nu = math.acos(cos_nu)
        if r_dot_v < 0.0:
            nu = 2.0 * math.pi - nu
    elif n_mag > 1e-12:
        cos_u = min(1.0, max(-1.0, _dot(n_vec, pos_km) / (n_mag * r)))
        nu = math.acos(cos_u)
        if pos_km[2] < 0.0:
            nu = 2.0 * math.pi - nu
    else:
        nu = math.atan2(pos_km[1], pos_km[0]) % (2.0 * math.pi)

    sin_e = math.sqrt(max(0.0, 1.0 - ecc * ecc)) * math.sin(nu) / (1.0 + ecc * math.cos(nu))
    cos_e = (ecc + math.cos(nu)) / (1.0 + ecc * math.cos(nu))
    e_anom = math.atan2(sin_e, cos_e)
    m_rad = (e_anom - ecc * math.sin(e_anom)) % (2.0 * math.pi)

    return OrbitalElements(
        name=name,
        norad_id=norad_id,
        semi_major_axis_km=a,
        eccentricity=ecc,
        inclination_deg=math.degrees(inc),
        raan_deg=math.degrees(raan),
        arg_perigee_deg=math.degrees(argp),
        mean_anomaly_deg=math.degrees(m_rad),
        epoch_s=epoch_s,
    )


def rtn_to_eci_rotation(pos_eci_km: Vec3, vel_eci_kms: Vec3) -> Mat3:
    """Return 3x3 direction cosine matrix mapping RTN vectors into ECI coordinates."""
    r_hat = _unit(pos_eci_km)
    h_vec = _cross(pos_eci_km, vel_eci_kms)
    n_hat = _unit(h_vec)
    t_hat = _unit(_cross(n_hat, r_hat))
    return (
        (r_hat[0], t_hat[0], n_hat[0]),
        (r_hat[1], t_hat[1], n_hat[1]),
        (r_hat[2], t_hat[2], n_hat[2]),
    )


def rtn_cov_to_eci(cov_rtn_km2: Mat3, pos_eci_km: Vec3, vel_eci_kms: Vec3) -> Mat3:
    """Rotate a 3x3 position covariance matrix from RTN frame into ECI frame."""
    rot = rtn_to_eci_rotation(pos_eci_km, vel_eci_kms)
    eci = _mat3_mul(_mat3_mul(rot, cov_rtn_km2), _mat3_transpose(rot))
    return tuple(
        tuple(0.5 * (eci[i][j] + eci[j][i]) for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


@dataclass(frozen=True)
class EncounterPlaneMetrics:
    """Relative miss vector and principal covariance parameters in the 2D B-plane."""

    miss_x_km: float
    miss_y_km: float
    sigma_x_km: float
    sigma_y_km: float
    mahalanobis_distance: float
    cov_2d_km2: Mat2


def _build_encounter_basis(r_rel_km: Vec3, v_rel_kms: Vec3) -> tuple[Vec3, Vec3]:
    v_mag = _norm(v_rel_kms)
    if v_mag <= 0.0:
        raise ValueError("Relative velocity must be non-zero to define the encounter plane")
    u_v = _scale(v_rel_kms, 1.0 / v_mag)

    # Project relative position perpendicular to relative velocity (exact at TCA).
    r_perp = _sub(r_rel_km, _scale(u_v, _dot(r_rel_km, u_v)))
    if _norm(r_perp) > 1e-12:
        e1 = _unit(r_perp)
    else:
        trial = (1.0, 0.0, 0.0) if abs(u_v[0]) < 0.9 else (0.0, 1.0, 0.0)
        e1 = _unit(_cross(trial, u_v))
    e2 = _unit(_cross(u_v, e1))
    return e1, e2


def _eig_2x2_sym(cov: Mat2) -> tuple[float, float, tuple[float, float], tuple[float, float]]:
    """Exact eigenvalues and orthonormal eigenvectors of a 2x2 symmetric matrix."""
    a = cov[0][0]
    b = 0.5 * (cov[0][1] + cov[1][0])
    c = cov[1][1]
    trace = a + c
    disc = math.sqrt((a - c) ** 2 + 4.0 * b * b)
    lam1 = 0.5 * (trace + disc)
    lam2 = 0.5 * (trace - disc)
    if lam1 <= 0.0 or lam2 <= 0.0:
        raise ValueError("Encounter-plane 2x2 covariance must be positive definite")

    if abs(b) > 1e-18:
        v1 = (lam1 - c, b)
        n1 = math.hypot(v1[0], v1[1])
        v1 = (v1[0] / n1, v1[1] / n1)
    elif a >= c:
        v1 = (1.0, 0.0)
    else:
        v1 = (0.0, 1.0)
    v2 = (-v1[1], v1[0])
    return lam1, lam2, v1, v2


def project_to_encounter_plane(
    r_rel_km: Vec3,
    v_rel_kms: Vec3,
    cov_eci_km2: Mat3,
) -> EncounterPlaneMetrics:
    """Project relative miss vector and combined ECI covariance onto the 2D B-plane."""
    e1, e2 = _build_encounter_basis(r_rel_km, v_rel_kms)
    ce1 = _mat3_mul_vec(cov_eci_km2, e1)
    ce2 = _mat3_mul_vec(cov_eci_km2, e2)
    c11 = _dot(e1, ce1)
    c12 = _dot(e1, ce2)
    c22 = _dot(e2, ce2)
    cov_2d: Mat2 = ((c11, c12), (c12, c22))

    lam1, lam2, v1, v2 = _eig_2x2_sym(cov_2d)
    r_e1 = _dot(r_rel_km, e1)
    r_e2 = _dot(r_rel_km, e2)

    miss_x = r_e1 * v1[0] + r_e2 * v1[1]
    miss_y = r_e1 * v2[0] + r_e2 * v2[1]
    sigma_x = math.sqrt(lam1)
    sigma_y = math.sqrt(lam2)
    d_m = math.hypot(miss_x / sigma_x, miss_y / sigma_y)

    return EncounterPlaneMetrics(
        miss_x_km=miss_x,
        miss_y_km=miss_y,
        sigma_x_km=sigma_x,
        sigma_y_km=sigma_y,
        mahalanobis_distance=d_m,
        cov_2d_km2=cov_2d,
    )


def compute_foster_pc(
    miss_x_km: float,
    miss_y_km: float,
    sigma_x_km: float,
    sigma_y_km: float,
    hard_body_radius_km: float,
    n_quad: int = 128,
) -> float:
    """Evaluate Foster/Alfano 2D collision probability over a circular hard-body disk.

    Reduces the 2D Gaussian integral analytically in x via `math.erf` and integrates
    over y = R_c * sin(theta), theta in [-pi/2, pi/2], eliminating endpoint singularities.
    """
    if sigma_x_km <= 0.0 or sigma_y_km <= 0.0:
        raise ValueError("Principal sigmas must be positive")
    if hard_body_radius_km < 0.0:
        raise ValueError("hard_body_radius_km must be non-negative")
    if hard_body_radius_km == 0.0:
        return 0.0
    if n_quad < 16 or n_quad % 2 != 0:
        raise ValueError("n_quad must be an even integer >= 16")

    inv_sqrt2_sx = 1.0 / (math.sqrt(2.0) * sigma_x_km)
    inv_2sy2 = 0.5 / (sigma_y_km * sigma_y_km)
    prefactor = 1.0 / (2.0 * math.sqrt(2.0 * math.pi) * sigma_y_km)

    # Composite Simpson rule on smooth trigonometric variable theta in [-pi/2, pi/2].
    h = math.pi / n_quad
    theta0 = -0.5 * math.pi
    total = 0.0
    for k in range(n_quad + 1):
        theta = theta0 + k * h
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        y = hard_body_radius_km * sin_t
        dy_dtheta = hard_body_radius_km * cos_t
        if dy_dtheta == 0.0:
            continue
        x_lim = dy_dtheta
        dy_m = y - miss_y_km
        exp_term = math.exp(-dy_m * dy_m * inv_2sy2)
        erf_sum = (
            math.erf((x_lim - miss_x_km) * inv_sqrt2_sx)
            + math.erf((x_lim + miss_x_km) * inv_sqrt2_sx)
        )
        weight = 1.0 if (k == 0 or k == n_quad) else (4.0 if k % 2 == 1 else 2.0)
        total += weight * exp_term * erf_sum * dy_dtheta

    pc = prefactor * (h / 3.0) * total
    return min(1.0, max(0.0, pc))


@dataclass(frozen=True)
class CollisionProbabilityResult:
    """2D encounter-plane collision probability and Alfano dilution-region diagnostics."""

    pc: float
    pc_max: float
    dilution_ratio: float
    hard_body_radius_km: float
    miss_distance_km: float
    mahalanobis_distance: float
    sigma_x_km: float
    sigma_y_km: float
    miss_x_km: float
    miss_y_km: float
    covariance_aspect_ratio: float


def compute_collision_probability(
    r_rel_km: Vec3,
    v_rel_kms: Vec3,
    cov_combined_eci_km2: Mat3,
    hard_body_radius_km: float,
    n_quad: int = 128,
) -> CollisionProbabilityResult:
    """Compute nominal Foster 2D Pc and Alfano worst-case dilution Pc_max."""
    ep = project_to_encounter_plane(r_rel_km, v_rel_kms, cov_combined_eci_km2)
    pc = compute_foster_pc(
        ep.miss_x_km,
        ep.miss_y_km,
        ep.sigma_x_km,
        ep.sigma_y_km,
        hard_body_radius_km,
        n_quad=n_quad,
    )

    # Alfano maximum probability under isotropic covariance scaling k >= 0.
    # For small hard-body radius relative to miss, k* = d_M^2 / 2 maximizes Pc.
    d_m = ep.mahalanobis_distance
    if d_m > 1e-6:
        k_star = max(1e-6, 0.5 * d_m * d_m)
        s_star = math.sqrt(k_star)
        pc_at_kstar = compute_foster_pc(
            ep.miss_x_km,
            ep.miss_y_km,
            ep.sigma_x_km * s_star,
            ep.sigma_y_km * s_star,
            hard_body_radius_km,
            n_quad=n_quad,
        )
        pc_max = max(pc, pc_at_kstar)
    else:
        pc_max = 1.0

    miss_km = math.hypot(ep.miss_x_km, ep.miss_y_km)
    aspect = ep.sigma_x_km / ep.sigma_y_km
    dilution_ratio = pc_max / pc if pc > 1e-300 else float("inf")

    return CollisionProbabilityResult(
        pc=pc,
        pc_max=pc_max,
        dilution_ratio=dilution_ratio,
        hard_body_radius_km=hard_body_radius_km,
        miss_distance_km=miss_km,
        mahalanobis_distance=d_m,
        sigma_x_km=ep.sigma_x_km,
        sigma_y_km=ep.sigma_y_km,
        miss_x_km=ep.miss_x_km,
        miss_y_km=ep.miss_y_km,
        covariance_aspect_ratio=aspect,
    )


@dataclass(frozen=True)
class CamOption:
    """Single impulsive collision-avoidance maneuver solution at a given lead time."""

    lead_time_s: float
    lead_orbits: float
    burn_time_s: float
    direction_label: str
    dv_ms: float
    dv_rtn_ms: Vec3
    post_burn_miss_km: float
    post_burn_pc: float
    post_burn_mahalanobis: float


@dataclass(frozen=True)
class CamTradeSpaceReport:
    """Baseline Pc assessment and minimum delta-V CAM trade space across lead times."""

    primary_id: str
    secondary_id: str
    tca_s: float
    use_j2: bool
    hard_body_radius_km: float
    pc_target: float
    baseline_miss_km: float
    baseline_rel_vel_kms: float
    baseline_pc: float
    baseline_pc_max: float
    baseline_mahalanobis: float
    sigma_x_km: float
    sigma_y_km: float
    maneuver_required: bool
    optimal_by_lead: list[CamOption] = field(default_factory=list)
    axis_comparisons: list[CamOption] = field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)


def _solve_dv_along_direction(
    eval_pc,
    pc_target: float,
    max_dv_ms: float = 50.0,
    tol_ms: float = 1e-4,
) -> float | None:
    """Find minimum non-negative delta-V (m/s) along a fixed direction achieving Pc <= target."""
    if eval_pc(0.0)[0] <= pc_target:
        return 0.0

    # Exponentially bracket the target threshold.
    lo = 0.0
    hi = 0.01
    while hi <= max_dv_ms:
        if eval_pc(hi)[0] <= pc_target:
            break
        lo = hi
        hi *= 2.0
    else:
        return None

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_pc(mid)[0] <= pc_target:
            hi = mid
        else:
            lo = mid
        if hi - lo <= tol_ms:
            break
    return hi


def _whitened_optimal_rtn_direction(
    sensitivity_2x3: tuple[tuple[float, float, float], tuple[float, float, float]],
    cov_2d: Mat2,
    miss_2d: tuple[float, float],
) -> Vec3:
    """Compute unit RTN burn direction maximizing whitened B-plane Mahalanobis shift."""
    lam1, lam2, v1, v2 = _eig_2x2_sym(cov_2d)
    inv_s1 = 1.0 / math.sqrt(lam1)
    inv_s2 = 1.0 / math.sqrt(lam2)

    # Transform sensitivity S (2x3) into whitened eigenbasis A = Lambda^{-1/2} V^T S.
    a_rows = (
        tuple(inv_s1 * (v1[0] * sensitivity_2x3[0][j] + v1[1] * sensitivity_2x3[1][j]) for j in range(3)),
        tuple(inv_s2 * (v2[0] * sensitivity_2x3[0][j] + v2[1] * sensitivity_2x3[1][j]) for j in range(3)),
    )
    # 2x2 Gram matrix G = A * A^T shares singular values with A.
    g11 = _dot(a_rows[0], a_rows[0])
    g12 = _dot(a_rows[0], a_rows[1])
    g22 = _dot(a_rows[1], a_rows[1])
    _, _, u1, _ = _eig_2x2_sym(((g11, g12), (g12, g22)))

    # Right singular vector v = A^T * u1.
    v_opt: Vec3 = (
        u1[0] * a_rows[0][0] + u1[1] * a_rows[1][0],
        u1[0] * a_rows[0][1] + u1[1] * a_rows[1][1],
        u1[0] * a_rows[0][2] + u1[1] * a_rows[1][2],
    )
    if _norm(v_opt) <= 1e-18:
        return (0.0, 1.0, 0.0)
    d_hat = _unit(v_opt)

    # Choose sign moving away from the origin in whitened coordinates.
    z0 = (
        inv_s1 * (v1[0] * miss_2d[0] + v1[1] * miss_2d[1]),
        inv_s2 * (v2[0] * miss_2d[0] + v2[1] * miss_2d[1]),
    )
    dz = (_dot(a_rows[0], d_hat), _dot(a_rows[1], d_hat))
    if z0[0] * dz[0] + z0[1] * dz[1] < 0.0:
        d_hat = _scale(d_hat, -1.0)
    return d_hat


def solve_min_dv_cam(
    primary: OrbitalElements,
    secondary: OrbitalElements,
    tca_s: float,
    cov_primary_rtn_km2: Mat3,
    cov_secondary_rtn_km2: Mat3,
    hard_body_radius_km: float = 0.02,
    pc_target: float = 1e-5,
    lead_orbits: Sequence[float] = (0.5, 1.0, 2.0),
    use_j2: bool = True,
    max_dv_ms: float = 50.0,
    n_quad: int = 128,
) -> CamTradeSpaceReport:
    """Solve minimum delta-V impulsive CAM trade space across maneuver lead times."""
    if not (0.0 < pc_target < 1.0):
        raise ValueError("pc_target must lie strictly in (0, 1)")
    if hard_body_radius_km <= 0.0:
        raise ValueError("hard_body_radius_km must be positive")

    prop = propagate_j2_secular if use_j2 else propagate_kepler

    r1_tca, v1_tca = prop(primary, tca_s)
    r2_tca, v2_tca = prop(secondary, tca_s)
    r_rel_0 = _sub(r1_tca, r2_tca)
    v_rel_0 = _sub(v1_tca, v2_tca)

    cov1_eci = rtn_cov_to_eci(cov_primary_rtn_km2, r1_tca, v1_tca)
    cov2_eci = rtn_cov_to_eci(cov_secondary_rtn_km2, r2_tca, v2_tca)
    cov_comb_eci = _mat3_add(cov1_eci, cov2_eci)

    base = compute_collision_probability(
        r_rel_0,
        v_rel_0,
        cov_comb_eci,
        hard_body_radius_km=hard_body_radius_km,
        n_quad=n_quad,
    )
    e1_b, e2_b = _build_encounter_basis(r_rel_0, v_rel_0)
    ep_base = project_to_encounter_plane(r_rel_0, v_rel_0, cov_comb_eci)

    period_s = primary.orbital_period_s
    maneuver_required = base.pc > pc_target

    optimal_by_lead: list[CamOption] = []
    axis_comparisons: list[CamOption] = []

    cardinal_dirs: tuple[tuple[str, Vec3], ...] = (
        ("+T", (0.0, 1.0, 0.0)),
        ("-T", (0.0, -1.0, 0.0)),
        ("+R", (1.0, 0.0, 0.0)),
        ("-R", (-1.0, 0.0, 0.0)),
        ("+N", (0.0, 0.0, 1.0)),
        ("-N", (0.0, 0.0, -1.0)),
    )

    for orbit_frac in lead_orbits:
        if orbit_frac <= 0.0:
            raise ValueError("lead_orbits entries must be positive")
        lead_s = orbit_frac * period_s
        burn_t = tca_s - lead_s
        r_burn, v_burn = prop(primary, burn_t)
        rot_rtn_to_eci = rtn_to_eci_rotation(r_burn, v_burn)

        def eval_state(dv_rtn_ms: Vec3) -> tuple[float, float, float, Vec3]:
            dv_eci_kms = _mat3_mul_vec(rot_rtn_to_eci, _scale(dv_rtn_ms, 1e-3))
            v_post = _add(v_burn, dv_eci_kms)
            post_elems = eci_to_kepler(
                r_burn,
                v_post,
                epoch_s=burn_t,
                name=primary.name,
                norad_id=primary.norad_id,
            )
            r1_new, v1_new = prop(post_elems, tca_s)
            r_rel = _sub(r1_new, r2_tca)
            v_rel = _sub(v1_new, v2_tca)
            res = compute_collision_probability(
                r_rel,
                v_rel,
                cov_comb_eci,
                hard_body_radius_km=hard_body_radius_km,
                n_quad=n_quad,
            )
            return res.pc, res.miss_distance_km, res.mahalanobis_distance, r_rel

        # Central-difference sensitivity S = d(r_B)/d(dv_RTN) for optimal direction.
        eps_ms = 0.01
        cols: list[tuple[float, float]] = []
        for axis in range(3):
            d_plus = [0.0, 0.0, 0.0]
            d_minus = [0.0, 0.0, 0.0]
            d_plus[axis] = eps_ms
            d_minus[axis] = -eps_ms
            rp = eval_state(tuple(d_plus))[3]  # type: ignore[arg-type]
            rm = eval_state(tuple(d_minus))[3]  # type: ignore[arg-type]
            dr = _scale(_sub(rp, rm), 1.0 / (2.0 * eps_ms))
            cols.append((_dot(dr, e1_b), _dot(dr, e2_b)))

        sens_2x3 = (
            (cols[0][0], cols[1][0], cols[2][0]),
            (cols[0][1], cols[1][1], cols[2][1]),
        )
        miss_2d_b = (_dot(r_rel_0, e1_b), _dot(r_rel_0, e2_b))
        opt_dir = _whitened_optimal_rtn_direction(sens_2x3, ep_base.cov_2d_km2, miss_2d_b)

        candidates: list[tuple[str, Vec3]] = [("OPT", opt_dir), *cardinal_dirs]
        best_opt: CamOption | None = None
        best_cardinal: dict[str, CamOption] = {}

        for label, d_vec in candidates:
            if not maneuver_required:
                opt = CamOption(
                    lead_time_s=round(lead_s, 2),
                    lead_orbits=orbit_frac,
                    burn_time_s=round(burn_t, 2),
                    direction_label=label,
                    dv_ms=0.0,
                    dv_rtn_ms=(0.0, 0.0, 0.0),
                    post_burn_miss_km=round(base.miss_distance_km, 6),
                    post_burn_pc=base.pc,
                    post_burn_mahalanobis=round(base.mahalanobis_distance, 4),
                )
            else:
                def eval_pc(mag_ms: float, d: Vec3 = d_vec) -> tuple[float, float, float, Vec3]:
                    return eval_state(_scale(d, mag_ms))

                dv_mag = _solve_dv_along_direction(eval_pc, pc_target=pc_target, max_dv_ms=max_dv_ms)
                if dv_mag is None:
                    continue
                dv_rtn = _scale(d_vec, dv_mag)
                post_pc, post_miss, post_dm, _ = eval_state(dv_rtn)
                opt = CamOption(
                    lead_time_s=round(lead_s, 2),
                    lead_orbits=orbit_frac,
                    burn_time_s=round(burn_t, 2),
                    direction_label=label,
                    dv_ms=round(dv_mag, 5),
                    dv_rtn_ms=tuple(round(v, 5) for v in dv_rtn),  # type: ignore[arg-type]
                    post_burn_miss_km=round(post_miss, 6),
                    post_burn_pc=post_pc,
                    post_burn_mahalanobis=round(post_dm, 4),
                )

            if label != "OPT":
                axis_key = label[1]
                if axis_key not in best_cardinal or opt.dv_ms < best_cardinal[axis_key].dv_ms:
                    best_cardinal[axis_key] = opt

            if best_opt is None or opt.dv_ms < best_opt.dv_ms:
                best_opt = opt

        if best_opt is not None:
            optimal_by_lead.append(best_opt)
        for axis_key in ("T", "R", "N"):
            if axis_key in best_cardinal:
                axis_comparisons.append(best_cardinal[axis_key])

    return CamTradeSpaceReport(
        primary_id=primary.norad_id,
        secondary_id=secondary.norad_id,
        tca_s=round(tca_s, 4),
        use_j2=use_j2,
        hard_body_radius_km=hard_body_radius_km,
        pc_target=pc_target,
        baseline_miss_km=round(base.miss_distance_km, 6),
        baseline_rel_vel_kms=round(_norm(v_rel_0), 4),
        baseline_pc=base.pc,
        baseline_pc_max=base.pc_max,
        baseline_mahalanobis=round(base.mahalanobis_distance, 4),
        sigma_x_km=round(base.sigma_x_km, 6),
        sigma_y_km=round(base.sigma_y_km, 6),
        maneuver_required=maneuver_required,
        optimal_by_lead=optimal_by_lead,
        axis_comparisons=axis_comparisons,
    )


def format_cam_report(report: CamTradeSpaceReport) -> str:
    """Render a CAM trade-space report as a concise Markdown summary."""
    model = "J2-Secular" if report.use_j2 else "Two-Body Kepler"
    req = "YES" if report.maneuver_required else "NO"
    lines = [
        f"## Collision Probability & CAM Trade Space (`{report.primary_id}` vs `{report.secondary_id}`)",
        "",
        f"- **Propagator:** {model} | **TCA:** {report.tca_s:.2f} s | "
        f"**HBR:** {report.hard_body_radius_km * 1000:.1f} m",
        f"- **Baseline Miss:** {report.baseline_miss_km:.4f} km | "
        f"**Rel. Vel:** {report.baseline_rel_vel_kms:.3f} km/s | "
        f"**B-Plane 1-Sigma:** ({report.sigma_x_km:.4f}, {report.sigma_y_km:.4f}) km",
        f"- **Baseline Pc:** `{report.baseline_pc:.3e}` | "
        f"**Alfano Pc_max:** `{report.baseline_pc_max:.3e}` | "
        f"**Target Pc:** `{report.pc_target:.1e}` | **CAM Required:** **{req}**",
        "",
        "### Optimal Minimum Delta-V Maneuvers by Lead Time",
        "",
        "| Lead (orbits) | Lead (s) | Dir | Delta-V (m/s) | RTN (m/s) | Post Miss (km) | Post Pc |",
        "| ---: | ---: | :---: | ---: | :--- | ---: | ---: |",
    ]
    for opt in report.optimal_by_lead:
        rtn_str = f"({opt.dv_rtn_ms[0]:+.4f}, {opt.dv_rtn_ms[1]:+.4f}, {opt.dv_rtn_ms[2]:+.4f})"
        lines.append(
            f"| {opt.lead_orbits:.2f} | {opt.lead_time_s:.1f} | `{opt.direction_label}` | "
            f"{opt.dv_ms:.4f} | `{rtn_str}` | {opt.post_burn_miss_km:.4f} | {opt.post_burn_pc:.3e} |"
        )

    if report.axis_comparisons:
        lines.extend([
            "",
            "### Pure-Axis Burn Comparison (Best Sign per RTN Axis)",
            "",
            "| Lead (orbits) | Axis Dir | Delta-V (m/s) | Post Miss (km) | Post Pc |",
            "| ---: | :---: | ---: | ---: | ---: |",
        ])
        for opt in report.axis_comparisons:
            lines.append(
                f"| {opt.lead_orbits:.2f} | `{opt.direction_label}` | "
                f"{opt.dv_ms:.4f} | {opt.post_burn_miss_km:.4f} | {opt.post_burn_pc:.3e} |"
            )

    return "\n".join(lines)
