"""Checks of the features new in 0.39.0 (kpenvelope.disorder): exact
two-dimensional partial waves, the neutral acceptor, quantum corrections,
Mott's mobility edge, the scaling law and the numbers of a hole gas.

Paper numbers are from the letter "Mg-capped GaN hole gases sit among
neutral Mg at the two-dimensional metal-insulator crossover" and its
Supplemental Material (T. M. Mahim, manuscript, 2026)."""

import math

import numpy as np
import pytest

import kpenvelope as kp
from kpenvelope import disorder as d

HB = kp.HBAR2_OVER_2M0


# --------------------------------------------------------------------
# Bessel functions (NumPy only) against SciPy and printed values
# --------------------------------------------------------------------

def test_bessel_printed_values_and_wronskian():
    # A&S Table 9.1: J0(1), J1(1), Y0(1), Y1(1)
    assert d.bessel_j(0, 1.0) == pytest.approx(0.7651976865579666, abs=1e-15)
    assert d.bessel_j(1, 1.0) == pytest.approx(0.4400505857449335, abs=1e-15)
    assert d.bessel_y(0, 1.0) == pytest.approx(0.08825696421567696, abs=1e-13)
    assert d.bessel_y(1, 1.0) == pytest.approx(-0.7812128213002887, abs=1e-13)
    # J_(m+1) Y_m - J_m Y_(m+1) = 2 / (pi x), an exact identity
    x = np.array([0.05, 0.7, 2.5, 3.0, 12.0, 35.0])
    for m in range(6):
        w = d.bessel_j(m + 1, x) * d.bessel_y(m, x) \
            - d.bessel_j(m, x) * d.bessel_y(m + 1, x)
        assert w == pytest.approx(2.0 / (np.pi * x), rel=1e-11)


def test_bessel_against_scipy():
    sp = pytest.importorskip("scipy.special")
    x = np.array([1e-3, 0.01, 0.3, 1.0, 2.5, 7.0, 15.0, 40.0])
    for m in range(9):
        assert d.bessel_j(m, x) == pytest.approx(sp.jv(m, x), abs=1e-14)
        # relative precision where J_m is tiny too (small x, high order)
        assert d.bessel_j(m, x[:3]) == pytest.approx(sp.jv(m, x[:3]),
                                                     rel=1e-13)
        assert d.bessel_y(m, x) == pytest.approx(sp.yv(m, x), rel=1e-12)


# --------------------------------------------------------------------
# exact phase shifts
# --------------------------------------------------------------------

def _step_exact(m, k, a, U0):
    # a disk of constant U0 = 2 m V / hbar^2 (nm^-2), matched exactly
    sp = pytest.importorskip("scipy.special")
    q2 = k * k - U0
    if q2 > 0:
        q = math.sqrt(q2)
        L = q * sp.jvp(m, q * a) / sp.jv(m, q * a)
    else:
        kap = math.sqrt(-q2)
        L = kap * sp.ivp(m, kap * a) / sp.iv(m, kap * a)
    num = k * sp.jvp(m, k * a) - L * sp.jv(m, k * a)
    den = k * sp.yvp(m, k * a) - L * sp.yv(m, k * a)
    return math.atan2(num, den)


@pytest.mark.parametrize("V0", [-0.05, 0.03, 0.2])
def test_step_well_matches_exact_solution(V0):
    k, a, mass = 0.7, 1.3, 1.9
    got = d.phase_shifts_2d(lambda r: np.where(r < a, V0, 0.0), k, mass,
                            m_max=5, rho_max=6.0, breakpoints=(a,))
    U0 = mass / HB * V0
    ex = np.array([_step_exact(m, k, a, U0) for m in range(6)])
    # each shift is defined modulo pi
    assert np.max(np.abs(np.sin(got - ex))) < 1e-11       # 1.3e-13
    # attraction gives positive shifts, repulsion negative
    assert np.sign(got[0]) == (1.0 if V0 < 0 else -1.0)


def test_hard_disk_and_born_limit():
    # a high wall: tan delta_m -> J_m(ka) / Y_m(ka)
    k, a = 0.5, 1.0
    got = d.phase_shifts_2d(lambda r: np.where(r < a, 2e4, 0.0), k, 1.0,
                            m_max=3, rho_max=6.0, breakpoints=(a,),
                            n_steps=20000)
    ex = [math.atan(d.bessel_j(m, k * a) / d.bessel_y(m, k * a))
          for m in range(4)]
    assert np.max(np.abs(np.sin(got - ex))) < 2e-3        # finite wall
    # a weak Gaussian: delta_m -> -(pi/2) int rho U J_m^2 (Born)
    mass, V = 1.0, 1e-5

    def pot(r):
        return V * np.exp(-r ** 2)
    got = d.phase_shifts_2d(pot, k, mass, m_max=2, rho_max=8.0)
    r = np.linspace(0, 8, 20001)
    for m in range(3):
        born = -np.pi / 2 * np.trapezoid(
            r * mass / HB * pot(r) * d.bessel_j(m, k * r) ** 2, r) \
            if hasattr(np, "trapezoid") else -np.pi / 2 * np.trapz(
                r * mass / HB * pot(r) * d.bessel_j(m, k * r) ** 2, r)
        assert got[m] == pytest.approx(born, rel=1e-3)


def test_cross_sections_identities():
    k = 0.8
    # isotropic (m = 0 only): transport = total = 4 sin^2(delta_0) / k
    cs = d.cross_sections_2d(k, [np.pi / 2, 0, 0])
    assert cs["transport"] == pytest.approx(4.0 / k)
    assert cs["total"] == pytest.approx(4.0 / k)
    # direct angular integral of |f|^2 (1 - cos theta)
    delta = np.array([0.7, -0.3, 0.2, 0.05])
    th = np.linspace(0, 2 * np.pi, 20001)
    amp = sum(np.exp(1j * delta[abs(m)]) * np.sin(delta[abs(m)])
              * np.exp(1j * m * th) for m in range(-3, 4))
    dsig = 2.0 / (np.pi * k) * np.abs(amp) ** 2
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    cs = d.cross_sections_2d(k, delta)
    assert cs["total"] == pytest.approx(trap(dsig, th), rel=1e-9)
    assert cs["transport"] == pytest.approx(trap(dsig * (1 - np.cos(th)),
                                                 th), rel=1e-9)
    # spin flip of identical channels vanishes
    assert d.cross_sections_2d(k, delta, delta)["flip"] == 0.0


def test_profile_potential():
    z = np.linspace(-2, 2, 4001)
    # a narrow profile at z0 gives back V3 in the plane
    w = np.exp(-(z / 0.01) ** 2)

    def v3(r):
        return np.exp(-r ** 2)
    rho = np.array([0.0, 0.5, 1.0])
    assert d.profile_potential(rho, z, w, 0.0, v3) == pytest.approx(
        v3(rho), rel=1e-4)
    # a Gaussian profile through a Gaussian centre: closed form
    s = 0.6
    w = np.exp(-z ** 2 / (2 * s * s))
    ex = np.exp(-rho ** 2) / np.sqrt(1 + 2 * s * s)
    zz = np.linspace(-8, 8, 8001)
    assert d.profile_potential(rho, zz, np.exp(-zz ** 2 / (2 * s * s)), 0.0,
                               v3) == pytest.approx(ex, rel=1e-8)


# --------------------------------------------------------------------
# the neutral acceptor
# --------------------------------------------------------------------

def test_acceptor_radii_and_wells():
    # 0.29 nm hydrogenic (m = 1.9, eps 10.4), 0.41 nm from the 0.17 eV
    # level (Supplement S3)
    assert d.acceptor_radius(1.9, 10.4) == pytest.approx(0.29, abs=5e-3)
    assert d.acceptor_radius_from_level(0.17, 10.4) == pytest.approx(
        0.41, abs=5e-3)
    # the singlet well binds one state at 0.0253 Ha* (3D, s wave):
    # K cot(K R) = -kappa
    w = d.NEUTRAL_ACCEPTOR_WELLS["singlet"]
    V0, R = w["depth"], w["radius"]

    def f(E):
        K = math.sqrt(2 * (V0 - E))
        return K / math.tan(K * R) + math.sqrt(2 * E)
    lo, hi = 0.01, 0.05
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
    eb = 0.5 * (lo + hi)
    assert eb == pytest.approx(0.0253, abs=5e-5)          # 0.02532
    # in meV for the two radii (0.2896 and 0.4072 nm): 12.1 and 6.1 meV
    # (revised Supplement S3, "6.1 to 12.1 meV in bulk")
    for a, mev in ((d.acceptor_radius(1.9, 10.4), 12.1),
                   (d.acceptor_radius_from_level(0.17, 10.4), 6.1)):
        ha = 2 * HB / (1.9 * a * a)
        assert eb * ha * 1e3 == pytest.approx(mev, abs=0.05)
    # only one bound state: K R between pi/2 and 3 pi/2
    assert math.pi / 2 < math.sqrt(2 * V0) * R < 1.5 * math.pi


def test_neutral_acceptor_scattering_bounds():
    p = kp.sheet_density_from_cm2(1.2e13)
    kf = d.hole_gas_numbers(p, 1.9, 10.4)["kf_nm"]
    z = np.linspace(-3, 6, 241)
    w = np.exp(-((z - 0.7) / 0.8) ** 2)
    for a in (0.29, 0.41):
        r = d.neutral_acceptor_scattering(kf, 1.9, a, z=z, weight=w, z0=0.5)
        # a centre the size of the acceptor stays below the quantum limit
        # of isotropic scattering, as in Fig. 3(b) of the letter
        assert 0.3 < r["quantum_limit_fraction"] < 1.0
        assert 0 < r["flip"] < r["transport"]
        # flat in z: a centre far outside the gas scatters little
        far = d.neutral_acceptor_scattering(kf, 1.9, a, z=z, weight=w,
                                            z0=5.5)
        assert far["transport"] < 0.2 * r["transport"]


# --------------------------------------------------------------------
# rates, design rule and quantum limit
# --------------------------------------------------------------------

def test_hole_gas_numbers_of_the_letter():
    p = kp.sheet_density_from_cm2(1e13)
    n = d.hole_gas_numbers(p, 1.9, 10.4)
    assert n["fermi_energy_ev"] * 1e3 == pytest.approx(12.6, abs=0.05)
    assert n["bohr_radius_nm"] == pytest.approx(0.29, abs=5e-3)
    # a_B / 2 = 0.1448 nm, printed as 0.14
    assert n["screening_length_nm"] == n["bohr_radius_nm"] / 2
    assert n["screening_length_nm"] == pytest.approx(0.145, abs=1e-3)
    assert n["rs"] == pytest.approx(6.0, abs=0.2)                 # 6.16
    n3 = d.hole_gas_numbers(kp.sheet_density_from_cm2(3e12), 1.9, 10.4)
    assert n3["rs"] == pytest.approx(11.0, abs=0.3)               # 11.2


def test_quantum_limit_and_design_rule():
    # n = 1e13 cm^-2 centres at the limit allow at most 38 cm^2/Vs
    g, mu = d.quantum_limit_conductance(kp.sheet_density_from_cm2(1e13),
                                        kp.sheet_density_from_cm2(1e13))
    assert mu == pytest.approx(38.0, abs=0.05)
    assert g == pytest.approx(math.pi / 2)
    # the same limit through conductance_from_rate: 1/tau = 4 hbar n / m
    hbar, m0 = 1.054571817e-34, 9.1093837015e-31
    p, n, m = kp.sheet_density_from_cm2(9e12), kp.sheet_density_from_cm2(
        5e12), 1.9
    rate = 4 * hbar * n * 1e18 / (m * m0)
    assert d.conductance_from_rate(p, m, rate) == pytest.approx(
        d.quantum_limit_conductance(p, n)[0], rel=1e-12)
    # Eq. (1) of the letter is Erginsoy's rate in one band
    N = 1e-2                                          # 1e19 cm^-3
    r = d.erginsoy_rate(N, 1.9, 10.4)
    assert d.conductance_from_rate(p, 1.9, r) == pytest.approx(
        d.neutral_impurity_conductance(p, N, 1.9, 10.4), rel=1e-12)


def test_alloy_rate_scales():
    z = np.linspace(-5, 5, 2001)
    w = np.exp(-z ** 2)
    mask = z < 0
    r1 = d.alloy_scattering_rate(1.9, 0.25, 0.7, 0.3189, 0.5185, z, w, mask)
    # x(1 - x), U^2 and the mass enter as factors
    assert d.alloy_scattering_rate(1.9, 0.5, 0.7, 0.3189, 0.5185, z, w,
                                   mask) == pytest.approx(
        r1 * 0.25 / (0.25 * 0.75), rel=1e-12)
    assert d.alloy_scattering_rate(0.95, 0.25, 1.4, 0.3189, 0.5185, z, w,
                                   mask) == pytest.approx(2 * r1, rel=1e-12)
    # half of a symmetric |psi|^4 lies in the alloy
    full = d.alloy_scattering_rate(1.9, 0.25, 0.7, 0.3189, 0.5185, z, w,
                                   np.ones_like(mask))
    assert r1 == pytest.approx(full / 2, rel=5e-3)


# --------------------------------------------------------------------
# quantum corrections
# --------------------------------------------------------------------

def test_interference_limits():
    # weak localization: (1/pi) ln(tau / tau_phi); 5 to 20 collisions per
    # phase time give 0.51 to 0.95 (Supplement S3)
    assert -d.interference_correction(1 / 5) == pytest.approx(0.51, abs=5e-3)
    assert -d.interference_correction(1 / 20) == pytest.approx(0.95,
                                                               abs=5e-3)
    # strong spin-orbit coupling: antilocalization, -1/2 of the above
    x = 1e-3
    assert d.interference_correction(x, 1e3) == pytest.approx(
        -0.5 * math.log(x) / math.pi + 1.5 * math.log(4e3 / 3) / math.pi)
    # spin flips cut the interference: a smaller correction
    assert abs(d.interference_correction(1e-3, 0.0, 0.05)) < abs(
        d.interference_correction(1e-3))
    # and the singlet and triplet rates are x + 2r and x + 4y/3 + 2r/3
    x, y, r = 0.01, 0.2, 0.05
    assert d.interference_correction(x, y, r) == pytest.approx(
        (1.5 * math.log(x + 4 * y / 3 + 2 * r / 3)
         - 0.5 * math.log(x + 2 * r)) / math.pi)


def test_interaction_correction_limits():
    assert d.fermi_liquid_K(0.0) == 1.0
    assert d.fermi_liquid_K(-0.45) == pytest.approx(1 - 1.35 / 0.55)
    # the diffusive coefficient changes sign at F = -0.4544 (the letter:
    # "F > -0.455 less conductive on cooling")
    fc = d.critical_fermi_liquid_constant()
    assert fc == pytest.approx(-0.4544, abs=1e-4)
    assert math.log1p(fc) / fc == pytest.approx(4 / 3, rel=1e-12)
    # F = 0: the charge channel alone, -(1/pi) ln(E_F / k_B T)
    T, ef = 20.0, 0.012
    kt = 8.617333262e-5 * T
    assert d.interaction_correction(1.5, T, ef, 0.0, "diffusive") == \
        pytest.approx(-math.log(ef / kt) / math.pi)
    # ballistic: K g_D k_B T / E_F
    assert d.interaction_correction(2.0, T, ef, -0.45) == pytest.approx(
        d.fermi_liquid_K(-0.45) * 2.0 * kt / ef)
    # below F_c the gas grows more conductive on cooling (dg/dT < 0)
    lo = d.interaction_correction(2.0, [5.0, 10.0], ef, -0.6, "diffusive")
    assert lo[0] > lo[1]


def test_dephasing_and_spin_orbit():
    # the AAK rate at large g, k_B T ln(g/2) / g
    g = 1e6
    assert d.dephasing_rate(10.0, g) == pytest.approx(
        8.617333262e-5 * 10 * math.log(g / 2) / g, rel=1e-5)
    assert d.dephasing_rate(10.0, 1.0, prefactor=4.0) == pytest.approx(
        4 * 8.617333262e-5 * 10 * math.log(1.5))
    # tau_so / tau = (hbar/tau / (2 alpha k_F))^2
    assert d.spin_orbit_ratio(5e-4, 0.8, 4e-3) == pytest.approx(25.0)


# --------------------------------------------------------------------
# Mott's mobility edge and the thermopower above it
# --------------------------------------------------------------------

def test_mobility_edge():
    ef, gD = 0.0066, 0.8
    T = np.array([5.0, 20.0, 80.0, 300.0])
    # no edge: g_D at any temperature (fixed density)
    assert d.mobility_edge_conductance(T, ef, gD, 0.0) == pytest.approx(
        gD, rel=1e-12)
    # an edge above E_F: g vanishes as T -> 0, rises on warming
    g = d.mobility_edge_conductance(T, ef, gD, 1.2)
    assert g[0] < 1e-3 * gD and np.all(np.diff(g) > 0) and g[-1] < gD
    # against a direct numerical integral of E (-df/dE) above the edge
    t = 40.0
    kt = 8.617333262e-5 * t
    mu = kt * math.log(math.exp(ef / kt) - 1)
    ec = 1.2 * ef / gD
    e = np.linspace(ec, ec + 80 * kt, 200001)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    direct = gD / ef * trap(e * 0.25 / kt / np.cosh((e - mu) / (2 * kt)) ** 2,
                            e)
    assert d.mobility_edge_conductance(t, ef, gD, 1.2) == pytest.approx(
        direct, rel=1e-8)


def test_edge_thermopower_degenerate_limit():
    # no edge, degenerate gas with sigma(E) proportional to E: Mott's
    # formula S = (pi^2 / 3)(k_B^2 T / e) d ln sigma / dE = (pi^2 / 3)
    # k_B^2 T / (e E_F)
    ef, T = 0.05, 4.0
    kb = 8.617333262e-5
    S = d.edge_thermopower(T, ef, 5.0, 0.0)
    assert S == pytest.approx(np.pi ** 2 / 3 * kb * kb * T / ef, rel=2e-3)


# --------------------------------------------------------------------
# the scaling law
# --------------------------------------------------------------------

def test_scaling_law_recovers_parameters():
    rng = np.random.default_rng(3)
    Rc, znu = 17.2e3, 1.52
    A = [2.0, 1.1, 0.4, -0.3, -0.9]
    curves = []
    for a in A:
        T = np.linspace(20, 70, 11)
        lnR = math.log(Rc) + a * T ** (-1 / znu) + 1e-3 * rng.standard_normal(
            T.size)
        curves.append((T, np.exp(lnR)))
    f = d.fit_scaling_law(curves)
    assert f.Rc == pytest.approx(Rc, rel=0.02)
    assert f.znu == pytest.approx(znu, rel=0.03)
    assert f.A == pytest.approx(A, rel=0.05, abs=0.03)
    assert f.gc == pytest.approx(25812.807 / f.Rc, rel=1e-6)
    assert f.rms < 2e-3 and f.n_points == 55


# --------------------------------------------------------------------
# Hall effect and the field-lowered level
# --------------------------------------------------------------------

def test_hall_ratios():
    # sample E: light-hole share 0.115, mobility ratio 5.2 -> 0.55
    assert d.two_band_hall_ratio(0.115, 5.2) == pytest.approx(0.55, abs=5e-3)
    assert d.two_band_hall_ratio(0.3, 1.0) == 1.0
    # direct two-band Hall from conductivities, R_H = sum p mu^2 / (sum p mu)^2
    p, eta, r = 1.0, 0.2, 3.0
    s1, s2 = (1 - eta) * 1.0, eta * r
    rh = ((1 - eta) * 1.0 + eta * r * r) / (s1 + s2) ** 2
    assert d.two_band_hall_ratio(eta, r) == pytest.approx(1 / (rh * p))
    assert d.parallel_path_hall_ratio(0.0, 1.0) == 1.0
    assert d.parallel_path_hall_ratio(0.5, 1.0) == pytest.approx(4.0)
    assert d.patchy_hall_ratio(0.2, 1.0) == 1.0
    assert d.patchy_hall_ratio(0.2, 3.0) == pytest.approx(1.08)


def test_poole_frenkel_of_the_letter():
    # sample E: 1.3 MV/cm in Al0.25Ga0.75N (eps_r = 10.4 - 0.3 x) lowers
    # the Mg level by 0.27 eV
    eps = 10.4 - 0.3 * 0.25
    assert d.poole_frenkel_lowering(1.3e8, eps) == pytest.approx(0.27,
                                                                 abs=5e-3)
    assert d.poole_frenkel_lowering(4 * 1.3e8, eps) == pytest.approx(
        2 * d.poole_frenkel_lowering(1.3e8, eps))


def test_input_checks():
    with pytest.raises(ValueError):
        d.phase_shifts_2d(lambda r: 0 * r, -1.0, 1.0)
    with pytest.raises(ValueError, match="not negligible"):
        d.phase_shifts_2d(lambda r: 0 * r + 1.0, 1.0, 1.0, rho_max=5.0)
    with pytest.raises(ValueError):
        d.fermi_liquid_K(-1.0)
    with pytest.raises(ValueError):
        d.interaction_correction(1.0, 10.0, 0.01, -0.4, "both")
    with pytest.raises(ValueError):
        d.two_band_hall_ratio(1.5, 2.0)
    with pytest.raises(ValueError):
        d.bessel_y(1, 0.0)


def test_edge_prediction_for_the_gas_of_pardon():
    # Supplement S3: with (kl)_c = 1.24 and 1.63 (fitted to B and C), the
    # gas of Pardon et al. (g = 0.50 at 77 K, E_F about 6.8 meV) should
    # rise 5.7 to 12 times by 20 K and show 0.23 to 0.31 mV/K from 65 to
    # 300 K; without an edge the thermopower would rise 1.8 times. Here,
    # with E_F set to exactly 6.8 meV: 5.5 and 11.5 times, 0.231 to
    # 0.300 mV/K, 1.83 times (the paper's stored run gives 5.67 and 11.8
    # with its own inputs).
    ef = 6.8e-3
    rises, S = [], []
    for klc in (1.24, 1.63):
        lo, hi = 0.5, 50.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if d.mobility_edge_conductance(77.0, ef, mid, klc) < 0.5:
                lo = mid
            else:
                hi = mid
        gD = 0.5 * (lo + hi)
        rises.append(d.mobility_edge_conductance(77.0, ef, gD, klc)
                     / d.mobility_edge_conductance(20.0, ef, gD, klc))
        S += [d.edge_thermopower(T, ef, gD, klc) * 1e3 for T in (65.0, 300.0)]
    assert rises[0] == pytest.approx(5.7, abs=0.25)
    assert rises[1] == pytest.approx(12.0, abs=0.6)
    assert 0.225 <= min(S) and max(S) <= 0.31
    ratio = d.edge_thermopower(300.0, ef, 1.0, 0.0) / d.edge_thermopower(
        65.0, ef, 1.0, 0.0)
    assert ratio == pytest.approx(1.8, abs=0.05)


# --------------------------------------------------------------------
# 0.40.0: the batched solver, automatic partial waves, step control
# --------------------------------------------------------------------

def _reference_shifts(potential, k, mass, m_max, rho_max, n):
    # a plain step-by-step RK4 of the radial equation for each m, written
    # separately from the batched step matrices of the package
    grid = np.linspace(0.0, rho_max, n + 1)[1:]
    c = mass / HB
    out = []
    for m in range(m_max + 1):
        a = 2 * m + 1
        q0 = c * potential(np.array([grid[0] / 2]))[0] - k * k
        # the same series start as the package: S = 1 + a1 r^2 + a2 r^4
        a1 = q0 / (4 * (m + 1))
        a2 = q0 * a1 / (8 * (m + 2))
        r0 = grid[0]
        s = np.array([1 + a1 * r0 ** 2 + a2 * r0 ** 4,
                      2 * a1 * r0 + 4 * a2 * r0 ** 3])

        def f(r, st):
            u = c * potential(np.array([r]))[0] - k * k
            return np.array([st[1], u * st[0] - a / r * st[1]])
        for r, h in zip(grid[:-1], np.diff(grid)):
            k1 = f(r, s)
            k2 = f(r + h / 2, s + h / 2 * k1)
            k3 = f(r + h / 2, s + h / 2 * k2)
            k4 = f(r + h, s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        L = m / rho_max + s[1] / s[0]
        x = k * rho_max
        jm, jn = d.bessel_j(m, x), d.bessel_j(m + 1, x)
        ym, yn = d.bessel_y(m, x), d.bessel_y(m + 1, x)
        out.append(math.atan2(k * (m / x * jm - jn) - L * jm,
                              k * (m / x * ym - yn) - L * ym))
    return np.array(out)


def test_batched_solver_equals_plain_rk4():
    def pot(r):
        return -0.08 * np.exp(-(r / 0.7) ** 2) + 0.02 * np.exp(-(r / 0.4) ** 2)
    got = d.phase_shifts_2d(pot, 0.9, 1.9, m_max=4, rho_max=6.0,
                            n_steps=600)
    ref = _reference_shifts(pot, 0.9, 1.9, 4, 6.0, 600)
    assert np.max(np.abs(np.sin(got - ref))) < 1e-10


def test_automatic_partial_waves_and_step_control():
    k, a, mass = 0.7, 1.3, 1.9

    def well(r):
        return np.where(r < a, -0.05, 0.0)
    auto = d.phase_shifts_2d(well, k, mass, m_max="auto", rho_max=6.0,
                             breakpoints=(a,))
    full = d.phase_shifts_2d(well, k, mass, m_max=20, rho_max=6.0,
                             breakpoints=(a,))
    n = auto.size
    assert 3 <= n < 20
    assert auto == pytest.approx(full[:n], abs=1e-12)
    assert np.all(np.sin(full[n:]) ** 2 < 1e-12)
    assert d.cross_sections_2d(k, auto)["transport"] == pytest.approx(
        d.cross_sections_2d(k, full)["transport"], rel=1e-10)
    # step control: a smooth potential settles from a coarse grid
    def smooth(r):
        return -0.08 * np.exp(-(r / 0.7) ** 2)
    fine = d.phase_shifts_2d(smooth, k, mass, m_max=3, rho_max=6.0,
                             n_steps=20000)
    ctl = d.phase_shifts_2d(smooth, k, mass, m_max=3, rho_max=6.0,
                            n_steps=100, tolerance=1e-9)
    assert np.max(np.abs(np.sin(ctl - fine))) < 1e-8
    with pytest.raises(ValueError):
        d.phase_shifts_2d(smooth, k, mass, m_max="many")
    with pytest.raises(ValueError):
        d.phase_shifts_2d(smooth, k, mass, tolerance=0.0)


def test_interference_warns_outside_its_range():
    with pytest.warns(UserWarning, match="tau_phi"):
        d.interference_correction(2.0)
