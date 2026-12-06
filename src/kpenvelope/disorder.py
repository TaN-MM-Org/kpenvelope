"""Low-temperature transport of a two-dimensional hole gas: what scatters
the holes, and the quantum corrections near g ~ 1 (new in v0.39.0).

A sheet of holes at a nitride interface conducts with the dimensionless
sheet conductance g = (h / e^2) / R_sh. For one band g = k_F l, and near
g ~ 1 a gas crosses from metallic to insulating behavior. This module
collects the tools used to read such gases:

Scattering, solved exactly rather than in the Born approximation:

* `phase_shifts_2d`: the partial-wave phase shifts of a hole in a plane
  scattered by any circularly symmetric potential V(rho), from the
  radial equation integrated outward and matched to Bessel functions;
  `cross_sections_2d` turns them into the total, transport and
  spin-flip cross sections. In two dimensions sigma_tr =
  (2/k) sum over all m of sin^2(delta_m - delta_(m+1)); an isotropic
  scatterer (m = 0 only) can reach at most 4/k, so it deflects holes at
  most at the rate 4 hbar / m per centre and unit area, the quantum limit
  (`quantum_limit_conductance`).
* `profile_potential`: the in-plane potential that a three-dimensional
  centre at height z0 presents to holes with the profile |psi(z)|^2.
* `NEUTRAL_ACCEPTOR_WELLS`, `neutral_acceptor_scattering`: a neutral
  acceptor scatters a slow hole as a hydrogen atom scatters an electron,
  with a singlet and a triplet channel; here each channel is a spherical
  well (Supplemental Material of the letter cited below), scaled to the
  acceptor radius. Spin averaged 1/4 singlet, 3/4 triplet; the spin-flip
  cross section of an unpolarized target is (1/2k) sum sin^2(delta_t -
  delta_s).
* `erginsoy_rate`, `neutral_impurity_conductance`: Erginsoy's rate
  1/tau = 20 N a_B hbar / m (Phys. Rev. 79, 1013 (1950)) and the design
  rule g = pi p / (10 a_B N) for one band of sheet density p.
* `alloy_scattering_rate`: Bastard's rate for random alloys (Appl. Phys.
  Lett. 43, 591 (1983)), 1/tau = m Omega U^2 x(1 - x) int |psi|^4 dz /
  hbar^3.

Quantum corrections (conductance in units of e^2 / h, both spins):

* `interference_correction`: the zero-field form of Hikami, Larkin and
  Nagaoka (Prog. Theor. Phys. 63, 707 (1980)),
  delta g = (1/pi)[(3/2) ln(x + 4y/3 + 2r/3) - (1/2) ln(x + 2r)], with
  x = tau / tau_phi, y = tau / tau_so and r = tau / tau_s the rate of
  spin flips on paramagnetic centres, which add 2/tau_s to the singlet
  and 2/(3 tau_s) to the triplet decay rate.
* `dephasing_rate`: phase breaking by carrier-carrier collisions,
  hbar / tau_phi = k_B T ln(1 + g/2) / g (the Altshuler-Aronov-
  Khmelnitsky rate k_B T ln(g/2) / g kept finite near g = 1).
* `interaction_correction`: the correction from the carrier-carrier
  interaction for short-range disorder in the two limits of Zala,
  Narozhny and Aleiner (Phys. Rev. B 64, 214204 (2001)): the ballistic
  limit K g_D k_B T / E_F with K = 1 + 3F/(1 + F) (x = k_B T tau /
  hbar >> 1), and the diffusive logarithm
  -(1/pi)[1 + 3(1 - ln(1 + F)/F)] ln(E_F / k_B T) (x << 1).
  `critical_fermi_liquid_constant` is the F (about -0.4545) below which
  the logarithm makes a gas more conductive on cooling. Since 0.41.0
  also the full form at any x (limit="full"), with the crossover
  functions f(x) and t(x; F) of that paper (`zna_f`, `zna_t`, Eqs.
  (3.35) and (3.43)) computed by fixed-node quadrature to about 1e-15,
  and `interaction_hall_correction`, the change of the Hall coefficient
  at any x (Phys. Rev. B 64, 201201(R) (2001), Eqs. (18) to (20)).
* `mobility_edge_conductance`: Mott's picture of an insulating gas:
  holes with k l below (kl)_c are localized and those above conduct at
  the Drude rate, at fixed density; and `edge_thermopower`.
* `fit_scaling_law`: the joint fit ln R = ln R_c + A_i T^(-1/z nu) to
  several curves, with R_c and z nu shared.

Numbers and Hall effect:

* `hole_gas_numbers`: Fermi energy pi hbar^2 p / m, effective Bohr
  radius, r_s, the screening length a_B / 2.
* `two_band_hall_ratio`, `parallel_path_hall_ratio`,
  `patchy_hall_ratio`: why a Hall density can differ from the true one.
* `poole_frenkel_lowering`: how much a field lowers the level of a
  bound hole, sqrt(e^3 E / (pi eps0 eps_r)).

Source of the methods and of the numbers in the tests: the letter
"Mg-capped GaN hole gases sit among neutral Mg at the two-dimensional
metal-insulator crossover" and its Supplemental Material (T. M. Mahim,
manuscript, 2026).

Units: nm, eV, kelvin, masses in m0, sheet densities in nm^-2 (use
`sheet_density_from_cm2`). NumPy only: the Bessel functions are computed
here from their integral representations and checked in the tests.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .hamiltonian import HBAR2_OVER_2M0

__all__ = ["phase_shifts_2d", "cross_sections_2d", "profile_potential",
           "NEUTRAL_ACCEPTOR_WELLS", "acceptor_radius",
           "acceptor_radius_from_level", "neutral_acceptor_scattering",
           "erginsoy_rate", "neutral_impurity_conductance",
           "quantum_limit_conductance", "conductance_from_rate",
           "alloy_scattering_rate", "interference_correction",
           "dephasing_rate", "spin_orbit_ratio", "interaction_correction",
           "zna_f", "zna_t", "interaction_hall_correction",
           "fermi_liquid_K", "critical_fermi_liquid_constant",
           "mobility_edge_conductance", "edge_thermopower",
           "ScalingFit", "fit_scaling_law", "hole_gas_numbers",
           "two_band_hall_ratio", "parallel_path_hall_ratio",
           "patchy_hall_ratio", "poole_frenkel_lowering",
           "bessel_j", "bessel_y"]

# CODATA 2018 / exact SI values
_HBAR = 1.054571817e-34          # J s
_E = 1.602176634e-19             # C
_M0 = 9.1093837015e-31           # kg
_EPS0 = 8.8541878128e-12         # F/m
_KB_EV = 8.617333262e-5          # eV/K
_A0_NM = 0.0529177210903         # Bohr radius, nm
_H_OVER_E2 = 6.62607015e-34 / _E ** 2   # ohm, 25812.807...
_EULER = 0.5772156649015329


# --------------------------------------------------------------------
# Bessel functions of integer order, NumPy only
# --------------------------------------------------------------------

def _check_order(m):
    if isinstance(m, bool) or int(m) != m or m < 0:
        raise ValueError("the order must be a whole number >= 0")
    return int(m)


def bessel_j(m, x):
    """J_m(x) for integer m >= 0 and real x >= 0, from Bessel's integral
    (1/2pi) int_0^2pi cos(m t - x sin t) dt by the trapezoid rule on the
    full period, which converges exponentially. Scalar or array."""
    m = _check_order(m)
    xv = np.asarray(x, dtype=float)
    if np.any(xv < 0) or not np.all(np.isfinite(xv)):
        raise ValueError("x must be finite and >= 0")
    flat = xv.ravel()
    n = int(2 * (np.max(flat, initial=0.0) + m)) + 96
    t = 2.0 * np.pi * np.arange(n) / n
    out = np.mean(np.cos(m * t[:, None] - flat[None, :]
                         * np.sin(t[:, None])), axis=0)
    # where J_m is small (x below about m/2, or x <= 2) the integral keeps
    # only absolute precision: use the power series, which keeps the
    # relative precision there (its terms fall fast, without cancellation)
    small = (flat <= 2.0) | (flat < 0.5 * m)
    if np.any(small):
        xs = flat[small] / 2.0
        term = xs ** m / math.factorial(m)
        acc = term.copy()
        for k in range(1, 200):
            term = -term * xs * xs / (k * (k + m))
            acc = acc + term
            if np.all(np.abs(term) <= 1e-17 * np.abs(acc)):
                break
        out[small] = acc
    out = out.reshape(xv.shape)
    return float(out) if out.ndim == 0 else out


_GL_CACHE = {}


def _gl(a, b, n):
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    s, w = _GL_CACHE[n]
    return 0.5 * (b - a) * s + 0.5 * (b + a), 0.5 * (b - a) * w


def _y_all(m_top, x):
    """Y_0 .. Y_m_top at one x > 0 (one integral pair, then recurrence)."""
    y0, y1 = _y01(float(x))
    out = [y0, y1]
    for n in range(1, m_top):
        out.append(2.0 * n / x * out[-1] - out[-2])
    return out[:m_top + 1]


def _y01(x):
    """Y_0 and Y_1 at one x > 0 from the integral representation
    Y_n(x) = (1/pi) int_0^pi sin(x sin t - n t) dt
             - (1/pi) int_0^inf (e^(nt) + (-1)^n e^(-nt)) e^(-x sinh t) dt
    (NIST DLMF 10.9.7), each integral by Gauss-Legendre."""
    n1 = int(x) + 80
    out = []
    for n in (0, 1):
        t, w = _gl(0.0, math.pi, 2 * n1)
        first = np.sum(w * np.sin(x * np.sin(t) - n * t)) / math.pi
        # the second integrand is below e^-60 of its peak beyond tmax
        tmax = math.asinh((60.0 + n * 50.0) / x) + 2.0
        pieces = np.linspace(0.0, tmax, int(math.ceil(tmax / 0.5)) + 1)
        second = 0.0
        for a, b in zip(pieces[:-1], pieces[1:]):
            tt, ww = _gl(a, b, 40)
            second += np.sum(ww * (np.exp(n * tt) + (-1) ** n
                                   * np.exp(-n * tt))
                             * np.exp(-x * np.sinh(tt)))
        out.append(first - second / math.pi)
    return out


def bessel_y(m, x):
    """Y_m(x) for integer m >= 0 and x > 0: Y_0 and Y_1 from their
    integral representations (DLMF 10.9.7), then the upward recurrence
    Y_(n+1) = (2n/x) Y_n - Y_(n-1), which is stable for Y. Scalar or
    array."""
    m = _check_order(m)
    xv = np.asarray(x, dtype=float)
    if np.any(xv <= 0) or not np.all(np.isfinite(xv)):
        raise ValueError("x must be finite and > 0")
    flat = xv.ravel()
    res = np.empty_like(flat)
    for i, xi in enumerate(flat):
        y0, y1 = _y01(float(xi))
        if m == 0:
            res[i] = y0
            continue
        for n in range(1, m):
            y0, y1 = y1, 2.0 * n / xi * y1 - y0
        res[i] = y1
    out = res.reshape(xv.shape)
    return float(out) if out.ndim == 0 else out


# --------------------------------------------------------------------
# exact two-dimensional partial waves
# --------------------------------------------------------------------

def _grid(rho_max, breakpoints, n):
    pts = sorted({0.0, float(rho_max)} | {float(b) for b in breakpoints
                                          if 0.0 < float(b) < rho_max})
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(8, int(round(n * (b - a) / rho_max)))
        segs.append(np.linspace(a, b, k + 1)[:-1])
    return np.concatenate(segs + [np.array([float(rho_max)])])


def _shifts_on_grid(potential, k, mass, m_max, rmax, breakpoints, n_steps,
                    jy):
    """All partial waves 0 .. m_max at once on one grid (vectorized RK4)."""
    grid = _grid(rmax, breakpoints, int(n_steps))[1:]
    r0 = grid[0]
    mids = 0.5 * (grid[:-1] + grid[1:])
    c = mass / HBAR2_OVER_2M0
    # each step sees V from inside its own interval, so a jump at a
    # breakpoint is taken on the correct side
    eps = 1e-9 * np.diff(grid)
    u_left = c * np.asarray(potential(grid[:-1] + eps), dtype=float)
    u_right = c * np.asarray(potential(grid[1:] - eps), dtype=float)
    u_mid = c * np.asarray(potential(mids), dtype=float)
    if not (u_left.shape == u_right.shape == u_mid.shape == mids.shape) \
            or not (np.all(np.isfinite(u_left))
                    and np.all(np.isfinite(u_right))
                    and np.all(np.isfinite(u_mid))):
        raise ValueError("potential must return one finite value per radius")
    ms = np.arange(m_max + 1, dtype=float)
    a = 2.0 * ms + 1.0
    q0 = c * float(np.asarray(potential(np.array([0.5 * r0])))[0]) - k * k
    a1 = q0 / (4.0 * (ms + 1.0))
    a2 = q0 * a1 / (8.0 * (ms + 2.0))
    # The equation is linear, so each RK4 step is a 2x2 matrix acting on
    # (S, S'). All step matrices of all partial waves are built at once
    # and multiplied together pairwise (log2 of the steps rounds of
    # batched products), instead of a Python loop over the steps.
    S0 = 1.0 + a1 * r0 ** 2 + a2 * r0 ** 4
    P0 = 2.0 * a1 * r0 + 4.0 * a2 * r0 ** 3
    r = grid[:-1][:, None]
    h = np.diff(grid)[:, None]
    am = a[None, :]
    k2 = k * k

    def A(u, rr):
        # [[0, 1], [u - k^2, -a/rr]] for every step and m
        out = np.zeros(np.broadcast(u, am).shape + (2, 2))
        out[..., 0, 1] = 1.0
        out[..., 1, 0] = (u - k2) + 0.0 * am
        out[..., 1, 1] = -am / rr
        return out
    A1 = A(u_left[:, None], r)
    A2 = A(u_mid[:, None], r + 0.5 * h)
    A3 = A(u_right[:, None], r + h)
    eye = np.eye(2)
    hh = h[:, :, None, None]
    K1 = A1
    K2 = A2 @ (eye + 0.5 * hh * K1)
    K3 = A2 @ (eye + 0.5 * hh * K2)
    K4 = A3 @ (eye + hh * K3)
    M = eye + hh / 6.0 * (K1 + 2.0 * K2 + 2.0 * K3 + K4)   # (steps, m, 2, 2)
    while M.shape[0] > 1:
        if M.shape[0] % 2:
            M = np.concatenate([M, np.broadcast_to(eye, (1,) + M.shape[1:])])
        M = M[1::2] @ M[0::2]
        # only the ratio S'/S is used: rescale to stay in range
        M = M / np.max(np.abs(M), axis=(-2, -1), keepdims=True)
    fin = M[0] @ np.stack([S0, P0], axis=-1)[..., None]
    S, P = fin[:, 0, 0], fin[:, 1, 0]
    L = ms / rmax + P / S
    x = k * rmax
    jm, ym = jy
    out = np.empty(m_max + 1)
    for m in range(m_max + 1):
        # J_m' = (m/x) J_m - J_(m+1), and the same for Y
        jp = m / x * jm[m] - jm[m + 1]
        yp = m / x * ym[m] - ym[m + 1]
        d = math.atan2(k * jp - L[m] * jm[m], k * yp - L[m] * ym[m])
        # bring to (-pi/2, pi/2]
        d = d - math.pi * math.floor(d / math.pi + 0.5)
        if d <= -math.pi / 2:
            d += math.pi
        out[m] = d
    return out


def phase_shifts_2d(potential, k, mass, m_max=6, rho_max=None,
                    breakpoints=(), n_steps=4000, tolerance=None):
    """Partial-wave phase shifts delta_m (m = 0 .. m_max) of a particle in
    a plane scattered by a circularly symmetric potential.

    potential : callable rho (nm, array) -> V (eV); it must vanish (or be
        negligible) beyond rho_max.
    k : wave number (nm^-1); mass : in m0.
    m_max : the highest partial wave, or "auto" (since 0.40.0): add
        partial waves until sin^2 of the last two is below 1e-12 (at
        most 60).
    rho_max : where the radial solution is matched to the free one (nm);
        by default 3 / k, which suits potentials much shorter than that.
    breakpoints : radii where V jumps, so the grid has a node there (the
        integration keeps its fourth order).
    n_steps : fourth-order Runge-Kutta steps.
    tolerance : if given (since 0.40.0), the steps are doubled until two
        successive results agree within it (in radians, every partial
        wave), starting from n_steps, at most six doublings; a
        RuntimeError says so if they never agree.

    The regular radial solution R = rho^m S is integrated outward
    (S'' + ((2m + 1)/rho) S' = (U - k^2) S, U = 2 m V / hbar^2), all
    partial waves at once, and its logarithmic derivative L at rho_max
    gives tan delta_m = (k J_m' - L J_m) / (k Y_m' - L Y_m) at k rho_max.
    Returned in (-pi/2, pi/2]: each shift is defined modulo pi, which
    leaves every cross section unchanged. delta > 0 for attraction.
    """
    k = float(k)
    if not (np.isfinite(k) and k > 0):
        raise ValueError("k must be positive (nm^-1)")
    mass = float(mass)
    if not (np.isfinite(mass) and mass > 0):
        raise ValueError("mass must be positive (in m0)")
    auto = isinstance(m_max, str)
    if auto and m_max != "auto":
        raise ValueError("m_max must be a whole number or 'auto'")
    mm = 8 if auto else _check_order(m_max)
    rmax = 3.0 / k if rho_max is None else float(rho_max)
    if not (np.isfinite(rmax) and rmax > 0):
        raise ValueError("rho_max must be positive (nm)")
    if int(n_steps) < 100:
        raise ValueError("n_steps must be at least 100")
    if tolerance is not None and not (float(tolerance) > 0):
        raise ValueError("tolerance must be positive (radians)")
    u_end = mass / HBAR2_OVER_2M0 * float(
        np.asarray(potential(np.array([rmax])))[0])
    if abs(u_end) * rmax ** 2 > 1e-6:
        raise ValueError(
            "the potential is not negligible at rho_max "
            f"(2mV/hbar^2 rho_max^2 = {u_end * rmax ** 2:.2g}); "
            "raise rho_max")
    x = k * rmax

    def solve(m_top, steps):
        jy = ([bessel_j(m, x) for m in range(m_top + 2)],
              _y_all(m_top + 1, x))
        return _shifts_on_grid(potential, k, mass, m_top, rmax,
                               breakpoints, steps, jy)

    def converged_in_m(d):
        return np.max(np.sin(d[-2:]) ** 2) < 1e-12

    steps = int(n_steps)
    out = solve(mm, steps)
    while auto and not converged_in_m(out):
        if mm >= 60:
            raise RuntimeError("the partial waves do not die out by m = 60:"
                               " the potential reaches too far for this k")
        mm = min(60, 2 * mm)
        out = solve(mm, steps)
    if tolerance is not None:
        for _ in range(6):
            steps *= 2
            finer = solve(mm, steps)
            if np.max(np.abs(np.sin(finer - out))) <= float(tolerance):
                out = finer
                break
            out = finer
        else:
            raise RuntimeError(
                f"the phase shifts did not settle within {tolerance:g} rad "
                f"after doubling the steps six times (to {steps}); check "
                "breakpoints at the jumps of the potential")
    if auto:
        last = int(np.max(np.nonzero(np.sin(out) ** 2 >= 1e-12)[0],
                          initial=0))
        out = out[:max(last + 2, 1)]
    elif mm >= 2 and abs(math.sin(out[-1])) > 1e-3:
        import warnings
        warnings.warn(f"delta_{mm} = {out[-1]:.3g} is not small: the "
                      "cross sections may need more partial waves "
                      "(raise m_max, or use m_max='auto')", stacklevel=2)
    return out


def cross_sections_2d(k, shifts, shifts_other=None):
    """Cross sections (nm, per unit length in the plane) from the phase
    shifts delta_0 .. delta_M of `phase_shifts_2d` (delta_-m = delta_m):

    total = (4/k) sum_m sin^2 delta_m,
    transport = (2/k) sum over all m of sin^2(delta_m - delta_(m+1)),
    and, if shifts_other (a second spin channel) is given,
    flip = (1/(2k)) sum over all m of sin^2(delta_m - other_m), the
    spin-flip cross section of an unpolarized spin-1/2 target.

    Returns a dict. An isotropic scatterer has transport <= 4/k."""
    k = float(k)
    if not (np.isfinite(k) and k > 0):
        raise ValueError("k must be positive (nm^-1)")
    d = np.asarray(shifts, dtype=float).ravel()
    full = np.concatenate([d[:0:-1], d, [0.0]])   # m = -M .. M, M+1
    tot = 4.0 / k * (np.sin(d[0]) ** 2 + 2.0 * np.sum(np.sin(d[1:]) ** 2))
    # over all m from -M-1 to M: pairs (m, m+1)
    ext = np.concatenate([[0.0], full])
    tr = 2.0 / k * np.sum(np.sin(ext[:-1] - ext[1:]) ** 2)
    out = {"total": float(tot), "transport": float(tr)}
    if shifts_other is not None:
        o = np.asarray(shifts_other, dtype=float).ravel()
        if o.size != d.size:
            raise ValueError("both channels need the same number of shifts")
        s2 = np.sin(d - o) ** 2
        out["flip"] = float((s2[0] + 2.0 * np.sum(s2[1:])) / (2.0 * k))
    return out


def profile_potential(rho, z, weight, z0, v3):
    """The in-plane potential (eV) that a centre at height z0 presents to
    carriers with the profile `weight` = |psi(z)|^2 on the grid z (nm):
    V2(rho) = int |psi(z)|^2 V3(sqrt(rho^2 + (z - z0)^2)) dz, with the
    profile normalized here. v3 : callable r (nm, array) -> V (eV)."""
    z = np.asarray(z, dtype=float)
    w = np.asarray(weight, dtype=float)
    if z.ndim != 1 or w.shape != z.shape or z.size < 3 \
            or np.any(np.diff(z) <= 0):
        raise ValueError("z must be increasing and weight one value per z")
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weight must be >= 0 and not all zero")
    w = w / _trap(w, z)
    rho = np.asarray(rho, dtype=float)
    r = np.sqrt(rho.ravel()[:, None] ** 2 + (z[None, :] - float(z0)) ** 2)
    vals = np.asarray(v3(r), dtype=float)
    out = _trap(vals * w[None, :], z, axis=1).reshape(rho.shape)
    return float(out) if out.ndim == 0 else out


def _trap(y, x, axis=-1):
    y = np.asarray(y, dtype=float)
    dx = np.diff(x)
    sl1 = [slice(None)] * y.ndim
    sl2 = [slice(None)] * y.ndim
    sl1[axis] = slice(1, None)
    sl2[axis] = slice(None, -1)
    shape = [1] * y.ndim
    shape[axis] = dx.size
    return np.sum(dx.reshape(shape) * (y[tuple(sl1)] + y[tuple(sl2)]) / 2.0,
                  axis=axis)


# --------------------------------------------------------------------
# the neutral acceptor
# --------------------------------------------------------------------

NEUTRAL_ACCEPTOR_WELLS = {
    "singlet": {"depth": 0.204, "radius": 3.23},
    "triplet": {"depth": -0.80, "radius": 2.90},
    "units": "depth in Ha* = hbar^2 / (m a*^2), positive for attraction; "
             "radius in a*, the acceptor radius",
    "reference": "Mg-capped GaN hole gases (T. M. Mahim, Supplemental "
                 "Material, 2026): spherical wells fitted to the s-wave "
                 "phase shifts of electrons on hydrogen for k a0 <= 0.5 "
                 "(Schwartz, Phys. Rev. 124, 1468 (1961); Servais and "
                 "Dohet-Eraly, arXiv:2404.04191) and to their scattering "
                 "lengths",
}


def acceptor_radius(mass, eps_r):
    """Hydrogenic acceptor radius a* = eps_r a0 m0 / m (nm)."""
    m, e = float(mass), float(eps_r)
    if not (m > 0 and e > 0 and np.isfinite(m) and np.isfinite(e)):
        raise ValueError("mass and eps_r must be positive")
    return e * _A0_NM / m


def acceptor_radius_from_level(level_ev, eps_r):
    """Acceptor radius from a measured binding energy E_A:
    a* = e^2 / (8 pi eps0 eps_r E_A) (nm)."""
    ea, e = float(level_ev), float(eps_r)
    if not (ea > 0 and e > 0 and np.isfinite(ea) and np.isfinite(e)):
        raise ValueError("level and eps_r must be positive")
    return _E / (8.0 * math.pi * _EPS0 * e * ea) * 1e9


def neutral_acceptor_scattering(k, mass, radius, z=None, weight=None,
                                z0=0.0, m_max=6, wells=None, n_steps=3000):
    """Scattering of a hole of wave number k (nm^-1) and mass `mass` (m0)
    by one neutral acceptor of radius `radius` (nm), as the two spin
    channels of `NEUTRAL_ACCEPTOR_WELLS` (or your own `wells`).

    Without a profile the gas has no thickness and sits in the plane of
    the acceptor (V2(rho) = V3(rho)); with z and weight = |psi(z)|^2 the
    acceptor at height z0 is seen through the profile
    (`profile_potential`).

    Returns a dict: the cross sections (nm) of each channel, the
    spin-averaged transport cross section (1/4 singlet + 3/4 triplet),
    the spin-flip cross section, the fraction of the quantum limit 4/k
    that the average reaches, and the energy unit Ha* (eV).
    """
    wells = NEUTRAL_ACCEPTOR_WELLS if wells is None else wells
    a = float(radius)
    if not (np.isfinite(a) and a > 0):
        raise ValueError("radius must be positive (nm)")
    ha = 2.0 * HBAR2_OVER_2M0 / (float(mass) * a * a)
    res = {}
    shifts = {}
    for ch in ("singlet", "triplet"):
        depth = float(wells[ch]["depth"]) * ha
        R = float(wells[ch]["radius"]) * a

        def v3(r, depth=depth, R=R):
            return np.where(np.asarray(r) < R, -depth, 0.0)
        if z is None:
            pot = v3
            bps = (R,)
            rmax = max(3.0 / k, 1.5 * R)
        else:
            zz = np.asarray(z, dtype=float)
            ww = np.asarray(weight, dtype=float)

            def pot(rho, v3=v3, zz=zz, ww=ww):
                return profile_potential(rho, zz, ww, z0, v3)
            bps = ()
            rmax = max(3.0 / k, 1.5 * R)
        d = phase_shifts_2d(pot, k, mass, m_max=m_max, rho_max=rmax,
                            breakpoints=bps, n_steps=n_steps)
        shifts[ch] = d
        res[ch] = cross_sections_2d(k, d)
    flip = cross_sections_2d(k, shifts["triplet"], shifts["singlet"])["flip"]
    tr = 0.25 * res["singlet"]["transport"] + 0.75 * res["triplet"][
        "transport"]
    res.update({"transport": tr, "flip": flip,
                "quantum_limit_fraction": tr * k / 4.0, "hartree_ev": ha,
                "shifts": shifts})
    return res


# --------------------------------------------------------------------
# rates and conductances
# --------------------------------------------------------------------

def _pos(name, v):
    v = float(v)
    if not (np.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be positive")
    return v


def erginsoy_rate(density_nm3, mass, eps_r):
    """Erginsoy's neutral-impurity rate 1/tau = 20 N a_B hbar / m (1/s),
    for N centres per nm^3, with a_B = eps_r a0 m0 / m."""
    N = _pos("density", density_nm3)
    m = _pos("mass", mass)
    aB = acceptor_radius(m, eps_r) * 1e-9
    return 20.0 * N * 1e27 * aB * _HBAR / (m * _M0)


def conductance_from_rate(sheet_density_nm2, mass, rate_per_s):
    """g = (h/e^2) sigma = 2 pi hbar p tau / m for one band of sheet
    density p (nm^-2) and scattering rate 1/tau (1/s)."""
    p = _pos("sheet density", sheet_density_nm2) * 1e18
    m = _pos("mass", mass) * _M0
    r = _pos("rate", rate_per_s)
    return 2.0 * math.pi * _HBAR * p / (m * r)


def neutral_impurity_conductance(sheet_density_nm2, density_nm3, mass,
                                 eps_r):
    """The design rule g = pi p / (10 a_B N): Erginsoy's rate for N
    neutral centres per nm^3 in one band of sheet density p (nm^-2)."""
    p = _pos("sheet density", sheet_density_nm2)
    N = _pos("density", density_nm3)
    return math.pi * p / (10.0 * acceptor_radius(mass, eps_r) * N)


def quantum_limit_conductance(sheet_density_nm2, centres_nm2):
    """g = pi p / (2 n) when each of n centres per nm^2 deflects holes at
    the quantum limit 4 hbar / m, and the mobility that this allows,
    e / (4 hbar n) (cm^2/Vs), whatever the mass. Returns (g, mobility)."""
    p = _pos("sheet density", sheet_density_nm2)
    n = _pos("centre density", centres_nm2)
    mu = _E / (4.0 * _HBAR * n * 1e18) * 1e4
    return math.pi * p / (2.0 * n), mu


def alloy_scattering_rate(mass, x, offset_ev, a_nm, c_nm, z, weight,
                          alloy_mask):
    """Alloy-disorder rate (1/s), Bastard's form
    1/tau = m Omega U^2 x(1 - x) int_alloy |psi|^4 dz / hbar^3, with
    Omega = sqrt(3) a^2 c / 4 the volume per cation of wurtzite, U the
    band offset of the two binaries (eV) and |psi|^2 = weight on the grid
    z (nm), normalized here; alloy_mask marks the alloy layer."""
    m = _pos("mass", mass) * _M0
    x = float(x)
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must lie in [0, 1]")
    U = float(offset_ev) * _E
    om = math.sqrt(3.0) * _pos("a", a_nm) ** 2 * _pos("c", c_nm) / 4.0 * 1e-27
    z = np.asarray(z, dtype=float)
    w = np.asarray(weight, dtype=float)
    mask = np.asarray(alloy_mask, dtype=bool)
    if w.shape != z.shape or mask.shape != z.shape:
        raise ValueError("weight and alloy_mask need one value per z")
    w = w / _trap(w, z)                      # nm^-1
    integral = _trap(np.where(mask, w * w, 0.0), z) * 1e9   # m^-1
    return m * om * U * U * x * (1.0 - x) * integral / _HBAR ** 3


# --------------------------------------------------------------------
# quantum corrections
# --------------------------------------------------------------------

def interference_correction(tau_over_tauphi, tau_over_tauso=0.0,
                            tau_over_taus=0.0, cutoff=False):
    """Zero-field interference correction to g (units of e^2/h, both
    spins): (1/pi)[(3/2) ln(x + 4y/3 + 2r/3) - (1/2) ln(x + 2r)], with
    x = tau/tau_phi, y = tau/tau_so, r = tau/tau_s (spin flips on
    paramagnetic centres). It holds only for x + 2r well below 1 (since
    0.40.0 a warning says so otherwise). Without spin-orbit coupling and
    flips it is
    the weak-localization result (1/pi) ln(tau/tau_phi) < 0; with strong
    spin-orbit coupling it turns positive (antilocalization)."""
    x = np.asarray(tau_over_tauphi, dtype=float)
    y = np.asarray(tau_over_tauso, dtype=float)
    r = np.asarray(tau_over_taus, dtype=float)
    if np.any(x <= 0) or np.any(y < 0) or np.any(r < 0):
        raise ValueError("tau/tau_phi must be > 0, the others >= 0")
    if cutoff:
        out = -(1.5 * np.log1p(1.0 / (x + 4.0 * y / 3.0 + 2.0 * r / 3.0))
                - 0.5 * np.log1p(1.0 / (x + 2.0 * r))) / math.pi
        return float(out) if out.ndim == 0 else out
    if np.any(x + 2.0 * r >= 1.0):
        import warnings
        warnings.warn("tau/tau_phi + 2 tau/tau_s reaches 1: the zero-field "
                      "interference form holds only when phase breaking is "
                      "much slower than momentum scattering", stacklevel=2)
    out = (1.5 * np.log(x + 4.0 * y / 3.0 + 2.0 * r / 3.0)
           - 0.5 * np.log(x + 2.0 * r)) / math.pi
    return float(out) if out.ndim == 0 else out


def dephasing_rate(temperature_K, g, prefactor=1.0):
    """hbar / tau_phi (eV) from carrier-carrier collisions:
    prefactor k_B T ln(1 + g/2) / g."""
    T = np.asarray(temperature_K, dtype=float)
    g = np.asarray(g, dtype=float)
    if np.any(T <= 0) or np.any(g <= 0):
        raise ValueError("temperature and g must be positive")
    out = float(prefactor) * _KB_EV * T * np.log1p(g / 2.0) / g
    return float(out) if out.ndim == 0 else out


def spin_orbit_ratio(alpha_evnm, kf_nm, hbar_over_tau_ev):
    """tau_so / tau = (hbar / (tau Delta E))^2 for a Rashba splitting
    Delta E = 2 alpha k_F (D'yakonov-Perel', motional narrowing)."""
    dE = 2.0 * abs(float(alpha_evnm)) * _pos("k_F", kf_nm)
    if dE == 0:
        return math.inf
    return (_pos("hbar/tau", hbar_over_tau_ev) / dE) ** 2


def fermi_liquid_K(F):
    """K = 1 + 3F / (1 + F), the coefficient of the ballistic interaction
    correction K g_D k_B T / E_F (F > -1)."""
    F = float(F)
    if not F > -1.0:
        raise ValueError("F must exceed -1")
    return 1.0 + 3.0 * F / (1.0 + F)


def _log_coeff(F):
    F = float(F)
    if not F > -1.0:
        raise ValueError("F must exceed -1")
    ratio = 1.0 if F == 0.0 else math.log1p(F) / F
    return 1.0 + 3.0 * (1.0 - ratio)


# --------------------------------------------------------------------
# the interaction correction at any k_B T tau / hbar (new in 0.41.0)
# --------------------------------------------------------------------
#
# Zala, Narozhny and Aleiner, Phys. Rev. B 64, 214204 (2001), Eq. (3.35)
# for f(x) and Eqs. (3.41b) to (3.41f) and (3.43) for t(x; F):
#
#   f(x) = (8/3) int_0^inf dz [d/dz (z coth z) - 1] B(2 x z),
#
# with B the bracket of Eq. (3.35), and t(x; F) the same integral with the
# bracket of Eq. (3.43), which adds h_1 ... h_5 (functions of 2 x z and F
# through Ht(u; y) = 1 / ((1 + y)^2 + (u y)^2) and H(u) = Ht(u; 1)).
#
# The integral is done on fixed Gauss-Legendre nodes in ln z, 40 panels
# of 12 nodes from z = 1e-16 to z = 60 (the kernel falls as z exp(-2z)).
# Checked against 30-digit adaptive quadrature (mpmath) for x from 1e-8
# to 1e5 and F from -0.95 to 5: agreement to 1e-15.

_ZNA_ZMIN, _ZNA_ZMAX = 1e-16, 60.0
_ZNA_NODES = None


def _zna_nodes():
    global _ZNA_NODES
    if _ZNA_NODES is None:
        a, b = math.log(_ZNA_ZMIN), math.log(_ZNA_ZMAX)
        t, w = np.polynomial.legendre.leggauss(12)
        edges = np.linspace(a, b, 41)
        half = 0.5 * (edges[1:] - edges[:-1])
        mid = 0.5 * (edges[1:] + edges[:-1])
        s = (half[:, None] * t[None, :] + mid[:, None]).ravel()
        ws = (half[:, None] * w[None, :]).ravel()
        z = np.exp(s)
        _ZNA_NODES = (z, _zna_kernel(z) * ws * z)
    return _ZNA_NODES


def _zna_kernel(z):
    # d/dz (z coth z) - 1 = coth z - z / sinh^2 z - 1, written without
    # cancellation: a series below z = 0.05, exponentials above
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    s = z < 0.05
    zs = z[s]
    z2 = zs * zs
    out[s] = zs * (2.0 / 3.0 + z2 * (-4.0 / 45.0 + z2 * (
        12.0 / 945.0 - z2 * 8.0 / 4725.0))) - 1.0
    zl = z[~s]
    e = np.exp(-2.0 * zl)
    d = -np.expm1(-2.0 * zl)
    out[~s] = 2.0 * e / d - 4.0 * zl * e / (d * d)
    return out


def _ln1p_over(F):
    # ln(1 + F) / F, also at and near F = 0
    F = np.asarray(F, dtype=float)
    small = np.abs(F) < 1e-4
    safe = np.where(small, 1.0, F)
    series = 1.0 - F / 2.0 + F * F / 3.0 - F ** 3 / 4.0
    return np.where(small, series, np.log1p(safe) / safe)


def _zna_bracket(u, F=None, reading="integral"):
    xz = 0.5 * u
    H = 1.0 / (4.0 + u * u)
    at1 = np.arctan(1.0 / u)
    lg = np.log1p(1.0 / (u * u))
    tail = (2.0 / math.pi) * np.arctan(u) - 1.0
    if F is None:
        return ((xz / math.pi) * H * math.log(2.0) + (1.0 + H) * at1 / math.pi
                + (xz / (2.0 * math.pi)) * (0.5 + H) * lg + tail)
    Ha = 1.0 / ((2.0 + 2.0 * F) ** 2 + (u * (1.0 + 2.0 * F)) ** 2)
    Hb = 1.0 / ((1.0 + F) ** 2 + (u * F) ** 2)
    L = _ln1p_over(F)
    u2 = u * u
    h1 = Ha * (5.0 + 6.0 * F - 4.0 * (2.0 + 3.0 * F) * H)
    h2 = h1 + Hb * (-0.5 * (1.0 + F) + F * u2 * (0.5 - (1.0 + F) * Hb))
    h3 = (Ha * (-1.0 - 2.0 * F + (2.0 + 3.0 * F) * H)
          + 0.5 * F * Hb * (1.0 + F * u2 * Hb))
    c = (0.5 - 2.0 * F) if reading == "integral" else (0.5 - 0.5 * F)
    h5 = (2.0 * F - 1.0) * Ha + Hb * Hb * (
        c * (1.0 + F) ** 2 - F * F * u2 * (0.5 + 2.0 * F))
    h4 = Hb * (0.5 * (5.0 * F - 3.0) + (1.0 - F * F) * L) + h5 * (1.0 + F) * L
    return ((xz / math.pi) * ((H + h1) * math.log(2.0) + h4)
            + (1.0 + H + u2 * h3) * at1 / math.pi
            + (xz / (2.0 * math.pi)) * (0.5 + H + h2) * lg + tail)


def _zna_x(x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1e8):
        raise ValueError("x = k_B T tau / hbar must lie in [0, 1e8]")
    return x


def zna_f(x):
    """The crossover function f(x) of Zala, Narozhny and Aleiner (Phys.
    Rev. B 64, 214204 (2001), Eq. (3.35)), x = k_B T tau / hbar: the
    singlet (charge) channel of the interaction correction at any x.
    f(0) = 1; for small x, f = 1 - gamma_1 x + (pi/6) x ln x with
    gamma_1 = -zeta'(2)/pi + (pi/6)(C + ln(2)/3) = 0.7216 (their
    Eq. (2.17b)); for large x it falls as ln(x)/x (Eq. (2.17a)). Scalar
    or array; exact to about 1e-15 (see the comment above)."""
    x = _zna_x(x)
    z, kw = _zna_nodes()
    pos = np.where(x > 0, x, 1.0)
    u = 2.0 * pos[..., None] * z
    out = (8.0 / 3.0) * np.sum(kw * _zna_bracket(u), axis=-1)
    out = np.where(x > 0, out, 1.0)
    return float(out) if out.ndim == 0 else out


def zna_t(x, F, reading="integral"):
    """The triplet crossover function t(x; F) of Zala, Narozhny and Aleiner
    (Phys. Rev. B 64, 214204 (2001), Eqs. (3.41b-f) and (3.43)),
    x = k_B T tau / hbar, F = F_0^sigma > -1. t(0; F) = 1.

    reading : "integral" (default) is the integral as printed. Its small-x
        slope differs from the printed small-x limit, Eq. (2.18), by
        exactly (pi/3) ln(1 + F)/(1 + F) (checked here to 1e-6 for F from
        -0.6 to 1; the x ln x term agrees). "limit" reads the coefficient
        (1/2 - 2F)(1 + F)^2 of h_5 as (1/2 - F/2)(1 + F)^2, which makes
        the integral agree with the printed limit (also to 1e-6). Which
        printed formula holds the misprint is not settled; the letter
        cited in the module docstring uses "integral" and reports both.
    Scalar or array (x and F broadcast)."""
    if reading not in ("integral", "limit"):
        raise ValueError("reading must be 'integral' or 'limit'")
    x = _zna_x(x)
    F = np.asarray(F, dtype=float)
    if not np.all(np.isfinite(F)) or np.any(F <= -1.0):
        raise ValueError("F must exceed -1")
    x, F = np.broadcast_arrays(x, F)
    z, kw = _zna_nodes()
    pos = np.where(x > 0, x, 1.0)
    u = 2.0 * pos[..., None] * z
    out = (8.0 / 3.0) * np.sum(kw * _zna_bracket(u, F[..., None], reading),
                               axis=-1)
    out = np.where(x > 0, out, 1.0)
    return float(out) if out.ndim == 0 else out


def interaction_correction(gD, temperature_K, fermi_energy_ev, F,
                           limit="ballistic", t_reading="integral",
                           smeared=None):
    """The interaction correction to g (units of e^2/h) for short-range
    disorder, from Zala, Narozhny and Aleiner (Phys. Rev. B 64, 214204
    (2001), Eqs. (2.16)), with x = k_B T tau / hbar = g_D k_B T / (2 E_F)
    for one band:

    limit="full" (since 0.41.0, any x):
        2x[1 - (3/8) f(x)] + (6F/(1 + F)) x[1 - (3/8) t(x; F)]
        - (1/pi)[1 + 3(1 - ln(1 + F)/F)] ln(E_F / k_B T);
    limit="ballistic" (x >> 1): K g_D k_B T / E_F, K = 1 + 3F/(1 + F);
    limit="diffusive" (x << 1):
        -(1/pi)[1 + 3(1 - ln(1 + F)/F)] ln(E_F / k_B T).

    gD : Drude conductance; F : the Fermi-liquid constant (F_0^sigma).
    For "full" only: t_reading picks t(x; F) ("integral" or "limit", see
    `zna_t`, or "singlet" for t = f, its F -> infinity form); smeared, if
    given, replaces k_B T / E_F in the prefactor of the two linear terms
    (not in x), for a thermally smeared density ripple. gD, the
    temperature and smeared may be arrays (broadcast)."""
    T = np.asarray(temperature_K, dtype=float)
    ef = _pos("Fermi energy", fermi_energy_ev)
    if np.any(T <= 0):
        raise ValueError("temperature must be positive")
    kt = _KB_EV * T
    if limit == "ballistic":
        out = fermi_liquid_K(F) * np.asarray(gD, dtype=float) * kt / ef
    elif limit == "diffusive":
        out = -_log_coeff(F) / math.pi * np.log(ef / kt)
    elif limit == "full":
        g = np.asarray(gD, dtype=float)
        if np.any(g <= 0) or not np.all(np.isfinite(g)):
            raise ValueError("gD must be positive")
        if t_reading not in ("integral", "limit", "singlet"):
            raise ValueError("t_reading must be 'integral', 'limit' or "
                             "'singlet'")
        Fv = float(F)
        x = g * kt / (2.0 * ef)
        xs = x if smeared is None else g * np.asarray(smeared, float) / 2.0
        fx = zna_f(x)
        tx = fx if t_reading == "singlet" else zna_t(x, Fv, t_reading)
        out = (2.0 * xs * (1.0 - 0.375 * fx)
               + 6.0 * Fv / (1.0 + Fv) * xs * (1.0 - 0.375 * tx)
               - _log_coeff(Fv) / math.pi * np.log(ef / kt))
    else:
        raise ValueError("limit must be 'full', 'ballistic' or 'diffusive'")
    out = np.asarray(out)
    return float(out) if out.ndim == 0 else out


def _fj_series(F, j):
    # f_j(F) = F^-j (ln(1 + F) + sum_{n=1}^{j} (-F)^n / n)
    #        = sum_{m>=1} (-1)^(j+m+1) F^m / (j + m), for |F| < 0.3
    m = np.arange(1, 60)
    return np.sum(((-1.0) ** (j + m + 1)) * F[..., None] ** m / (j + m),
                  axis=-1)


def _hall_lng(F):
    # ln G(F) of the Hall interpolation formula
    F = np.asarray(F, dtype=float)
    small = np.abs(F) < 0.3
    Fs = np.where(small, F, 0.0)
    Fl = np.where(small, 0.5, F)
    fj = []
    for j in range(4):
        direct = (np.log1p(Fl) + sum((-Fl) ** n / n for n in range(1, j + 1))
                  ) / Fl ** j
        fj.append(np.where(small, _fj_series(Fs, j), direct))
    return 4.0 / 11.0 * (-5.0 * fj[3] - 12.0 * fj[2] - 3.0 * fj[1]
                         + 4.0 * fj[0])


def interaction_hall_correction(gD, temperature_K, fermi_energy_ev, F):
    """The relative change of the Hall resistivity from the interaction,
    delta rho_xy / rho_xy, at any x = k_B T tau / hbar = g_D k_B T /
    (2 E_F) (new in 0.41.0): the interpolation formulas of Zala,
    Narozhny and Aleiner, Phys. Rev. B 64, 201201(R) (2001), Eqs. (18)
    to (20), singlet plus triplet, with g_D in units of e^2/h:

        (2 / (pi g_D)) [1 + 3 h] ln(1 + (11 pi / 192) / x),
        h = 1 - (1/F) ln[(1 + F + x G(F)) / (1 + x)],
        ln G(F) = (4/11)[-5 f_3 - 12 f_2 - 3 f_1 + 4 f_0](F),
        f_j(F) = F^-j (ln(1 + F) + sum_{n=1}^{j} (-F)^n / n).

    G(F) = 1 + F + (3/22) F^2 + ... (as printed). Interference leaves the
    Hall coefficient unchanged, so this is the whole quantum correction to
    it. The Hall density reads p (1 - delta rho_xy / rho_xy) to first
    order. gD and the temperature may be arrays."""
    g = np.asarray(gD, dtype=float)
    T = np.asarray(temperature_K, dtype=float)
    ef = _pos("Fermi energy", fermi_energy_ev)
    if np.any(T <= 0) or np.any(g <= 0):
        raise ValueError("temperature and gD must be positive")
    Fv = float(F)
    if not Fv > -1.0:
        raise ValueError("F must exceed -1")
    x = g * _KB_EV * T / (2.0 * ef)
    if Fv == 0.0:
        h = np.zeros_like(x)
    else:
        gm1 = math.expm1(float(_hall_lng(Fv)))      # G - 1, kept exact
        h = 1.0 - np.log1p((Fv + x * gm1) / (1.0 + x)) / Fv
    out = 2.0 / (math.pi * g) * (1.0 + 3.0 * h) * np.log1p(
        11.0 * math.pi / 192.0 / x)
    return float(out) if np.ndim(out) == 0 else out


def critical_fermi_liquid_constant():
    """The F at which the diffusive logarithm changes sign,
    ln(1 + F)/F = 4/3 (about -0.4545): for F below it the interaction
    makes the gas more conductive on cooling."""
    lo, hi = -0.99, -1e-9           # coefficient: < 0 at lo, > 0 at hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _log_coeff(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------
# Mott's mobility edge
# --------------------------------------------------------------------

def _mu_fixed_density(ef, kt):
    # 2D, parabolic: p = D kT ln(1 + e^(mu/kT)) = D E_F
    a = ef / kt
    return kt * (a + np.log(-np.expm1(-a))) if a < 700 else ef


def _fermi(e, mu, kt):
    return 0.5 * (1.0 - np.tanh(0.5 * (e - mu) / kt))


def mobility_edge_conductance(temperature_K, fermi_energy_ev, gD, klc):
    """Mott's picture of a gas below k l ~ 1: holes with k l below
    (kl)_c are localized, those above conduct at the Drude rate. For
    energy-independent scattering k l = g_D E / E_F, so the edge sits at
    E_c = (kl)_c E_F / g_D and, at fixed density,
    g(T) = (g_D / E_F) int_Ec^inf E (-df/dE) dE
         = (g_D / E_F) [E_c f(E_c) + k_B T ln(1 + e^((mu - E_c)/k_B T))],
    with mu(T) = k_B T ln(e^(E_F/k_B T) - 1) (2D, parabolic). Hopping
    below the edge is left out. With klc = 0 it returns g_D at any T."""
    ef = _pos("Fermi energy", fermi_energy_ev)
    gD = _pos("gD", gD)
    klc = float(klc)
    if not (np.isfinite(klc) and klc >= 0):
        raise ValueError("klc must be >= 0")
    T = np.atleast_1d(np.asarray(temperature_K, dtype=float))
    if np.any(T <= 0):
        raise ValueError("temperature must be positive")
    ec = klc * ef / gD
    out = np.empty_like(T)
    for i, t in enumerate(T):
        kt = _KB_EV * t
        mu = _mu_fixed_density(ef, kt)
        tail = kt * np.logaddexp(0.0, (mu - ec) / kt)
        out[i] = gD / ef * (ec * _fermi(ec, mu, kt) + tail)
    out = out.reshape(np.shape(temperature_K))
    return float(out) if out.ndim == 0 else out


def edge_thermopower(temperature_K, fermi_energy_ev, gD, klc,
                     n_points=4001):
    """Thermopower S = <E - mu> / (e T) (V/K) of the holes above the edge
    of `mobility_edge_conductance`, each weighted by its share of the
    current, E (-df/dE). Energies measured into the band, so S > 0 for
    holes. Numerical integral over 60 k_B T above the edge."""
    ef = _pos("Fermi energy", fermi_energy_ev)
    gD = _pos("gD", gD)
    ec = float(klc) * ef / gD
    T = np.atleast_1d(np.asarray(temperature_K, dtype=float))
    out = np.empty_like(T)
    for i, t in enumerate(T):
        kt = _KB_EV * t
        mu = _mu_fixed_density(ef, kt)
        top = max(ec, mu) + 60.0 * kt
        e = np.linspace(ec, top, n_points)
        w = e * 0.25 / kt / np.cosh(0.5 * (e - mu) / kt) ** 2
        out[i] = _trap(w * (e - mu), e) / _trap(w, e) / t
    out = out.reshape(np.shape(temperature_K))
    return float(out) if out.ndim == 0 else out


# --------------------------------------------------------------------
# the scaling law
# --------------------------------------------------------------------

@dataclasses.dataclass
class ScalingFit:
    """Result of `fit_scaling_law`."""

    Rc: float                 # ohm
    znu: float
    A: np.ndarray             # one per curve
    gc: float                 # (h/e^2) / Rc
    rms: float                # of ln R
    sigma: dict               # 1-sigma errors from the scatter
    n_points: int


def fit_scaling_law(curves, Rc0=None, znu0=1.5):
    """Joint fit of ln R = ln R_c + A_i T^(-1/z nu) to several curves of
    sheet resistance against temperature, R_c and z nu shared and one A_i
    per curve (the form used near two-dimensional metal-insulator
    transitions, e.g. Kravchenko et al., Phys. Rev. B 51, 7038 (1995)).

    curves : list of (T_K array, R_ohm array).
    Returns a `ScalingFit`; errors from the scatter of ln R."""
    from .fitting import fit_least_squares
    if len(curves) < 2:
        raise ValueError("give at least two curves")
    rows, ys = [], []
    for i, (T, R) in enumerate(curves):
        T = np.asarray(T, dtype=float).ravel()
        R = np.asarray(R, dtype=float).ravel()
        if T.shape != R.shape or T.size < 2 or np.any(T <= 0) \
                or np.any(R <= 0):
            raise ValueError("each curve needs >= 2 positive T and R")
        rows += [(i, t) for t in T]
        ys += list(np.log(R))
    rows = np.array(rows, dtype=float)
    ys = np.array(ys)
    nc = len(curves)
    lnrc0 = float(np.median(ys)) if Rc0 is None else math.log(Rc0)

    def model(th, row):
        return th[0] + th[2 + int(row[0])] * row[1] ** (-1.0 / th[1])
    # starting A from each curve alone, with the start values of Rc, znu
    a0 = []
    for i in range(nc):
        sel = rows[:, 0] == i
        u = rows[sel, 1] ** (-1.0 / znu0)
        a0.append(float(np.sum(u * (ys[sel] - lnrc0)) / np.sum(u * u)))
    th0 = np.array([lnrc0, float(znu0)] + a0)
    names = ["lnRc", "znu"] + [f"A{i}" for i in range(nc)]
    res = fit_least_squares(model, rows, ys, th0, names=names)
    resid = ys - np.array([model(res.theta, r) for r in rows])
    Rc = math.exp(res.theta[0])
    return ScalingFit(Rc=Rc, znu=float(res.theta[1]),
                      A=np.array(res.theta[2:]), gc=_H_OVER_E2 / Rc,
                      rms=float(np.sqrt(np.mean(resid ** 2))),
                      sigma=dict(zip(names, res.sigma)),
                      n_points=int(ys.size))


# --------------------------------------------------------------------
# numbers of a hole gas, Hall effect, field-lowered levels
# --------------------------------------------------------------------

def hole_gas_numbers(sheet_density_nm2, mass, eps_r):
    """Fermi energy E_F = pi hbar^2 p / m (eV, two spins), k_F
    (nm^-1), the effective Bohr radius a_B (nm), r_s = 1 / (a_B
    sqrt(pi p)) and the Thomas-Fermi screening length a_B / 2 (nm)."""
    p = _pos("sheet density", sheet_density_nm2)
    m = _pos("mass", mass)
    aB = acceptor_radius(m, eps_r)
    return {"fermi_energy_ev": 2.0 * math.pi * HBAR2_OVER_2M0 * p / m,
            "kf_nm": math.sqrt(2.0 * math.pi * p),
            "bohr_radius_nm": aB, "rs": 1.0 / (aB * math.sqrt(math.pi * p)),
            "screening_length_nm": aB / 2.0}


def two_band_hall_ratio(light_share, mobility_ratio):
    """p_Hall / p = (1 - eta + eta r)^2 / (1 - eta + eta r^2) for two
    bands with density shares 1 - eta and eta and mobility ratio r =
    mu_light / mu_heavy (low field)."""
    eta = float(light_share)
    r = float(mobility_ratio)
    if not (0.0 <= eta <= 1.0 and r > 0):
        raise ValueError("light_share in [0, 1], mobility_ratio > 0")
    return (1.0 - eta + eta * r) ** 2 / (1.0 - eta + eta * r * r)


def parallel_path_hall_ratio(path_conductance, total_conductance):
    """p_Hall / p = (1 + x)^2, x = s / (sigma - s), for a parallel path of
    sheet conductance s that carries no Hall voltage beside a gas, with
    sigma the measured total."""
    s = float(path_conductance)
    sig = _pos("total conductance", total_conductance)
    if not 0.0 <= s < sig:
        raise ValueError("need 0 <= path conductance < total")
    x = s / (sig - s)
    return (1.0 + x) ** 2


def patchy_hall_ratio(rms_fraction, beta):
    """p_Hall / <p> = 1 + (beta - 1) s^2 for a density varying by a small
    rms fraction s over distances longer than the mean free path, with
    beta = d ln g / d ln p."""
    s = float(rms_fraction)
    if not 0.0 <= s < 1.0:
        raise ValueError("rms_fraction must lie in [0, 1)")
    return 1.0 + (float(beta) - 1.0) * s * s


def poole_frenkel_lowering(field_V_per_m, eps_r):
    """Lowering of the level of a hole bound to a charged centre by a field
    E: sqrt(e^3 E / (pi eps0 eps_r)) (eV)."""
    E = np.asarray(field_V_per_m, dtype=float)
    if np.any(E < 0):
        raise ValueError("field must be >= 0")
    out = np.sqrt(_E ** 3 * E / (math.pi * _EPS0 * _pos("eps_r", eps_r))) \
        / _E
    return float(out) if out.ndim == 0 else out
