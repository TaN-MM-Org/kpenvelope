"""v0.43 anchors: the upgraded misfit paper.

T. M. Mahim, R. Rahad, A. S. M. Mohsin, T. Hasan and M. M. Rahman,
"Relaxed nitride interfaces measure the charge of misfit dislocations, not
the polarization reference" (2026, manuscript), with its code and data in
nitride-misfit-polarization v1.32.0 (all versions
doi:10.5281/zenodo.24297966), a separate code (SciPy, its own loops).
Numbers are copied from its archived results with all their digits:

* results/line_exact.json: Born and exact rates of the relaxed Shen sample
  (77 K) against the line charge, the Born check, the full-reflection
  limit, and the line charges read from the mobility (Sec. S10).
* results/trapped_limit.json: the repulsion u, level depths and gate
  shares (Sec. S9), stored to three significant figures.
* results/crack_spacing.json: crack spacings (Sec. S12).
* results/mondal_relaxation.json: relaxation factors for AlN on GaN.
* results/line_aniso.json: the mobility limits with the strain of each
  dislocation (only their published values, in PUBLISHED_CONSTRAINTS).
* Table S4 of the Supplemental Material, as printed (two decimals).

Closed forms: the reflection of a rectangular barrier and well, and Eq. S4.
"""
import math

import numpy as np
import pytest

from kpenvelope import (PUBLISHED_CONSTRAINTS, WITHDRAWN_CONSTRAINTS,
                        LineCharge, StackLayer, algan, combine_line_charge,
                        crack_relief, crack_spacing_for_relief,
                        eta_from_line_charge, gate_share_on_lines,
                        interface_charges, line_charge_from_eta,
                        line_charge_from_mobility_drop, line_charge_limits,
                        line_charge_mobility_bound, line_potential_energy,
                        line_reflection, line_scattering_rate,
                        line_scattering_rate_exact,
                        line_scattering_rate_limit, misfit_line_density,
                        mobility_from_rate, relaxation_for_line_charge,
                        trap_depth_for_charge, trap_repulsion_energy,
                        trapped_charge_at_depth,
                        zinc_blende_formal_polarization)
from kpenvelope.electrons import HBAR, M0, QE

# results/line_exact.json (relaxed Shen sample, 77 K)
NS = 6449999999999.999 * 1e-14          # nm^-2
LA = 262636.5817813589 * 1e-7           # nm^-1
M, EPS = 0.2, 10.4
ROWS = [  # Lambda (e/nm, size of a negative line), peak (eV), Born, exact (1/s)
    (0.1, 0.01242645815460067, 48611161060.09218, 72275023616.11229),
    (0.25, 0.03106614538650167, 303819756625.57605, 542441641686.8103),
    (0.5, 0.06213229077300334, 1215279026502.3042, 2837343406318.3955),
    (0.75, 0.09319843615950502, 2734377809630.184, 6598945575614.408),
    (1.0, 0.12426458154600668, 4861116106009.217, 8018595277611.023),
    (1.25, 0.15533072693250835, 7595493915639.402, 8193902465945.594),
    (1.5, 0.18639687231901003, 10937511238520.736, 8212437291675.846),
    (2.0, 0.24852916309201337, 19444464424036.867, 8214833537214.334),
]
RATE_MAX = 8214876485593.512
MU_MAX = 1070.5091025145775
TOTAL = 7936913406011.565
EXTRA = [4712087570345.699, 4903419079050.262, 5023995203341.537,
         4693055031293.448]
STRICT = 0.9856158403927779
FROM_DROP = [0.6245974507438518, 0.637313542191952, 0.6453271570603368,
             0.6233325283653236]
REFS = [2727.0, 2899.0, 3019.0, 2711.0]


def _exact(lam, **kw):
    return line_scattering_rate_exact(NS, -lam, LA, M, EPS, **kw)


@pytest.fixture(scope="module")
def exact_rows():
    return [_exact(r[0]) for r in ROWS]


# ----------------------------------------------------- exact line scattering
def test_potential_peak_and_sign_match_the_archived_values():
    for lam, peak, _, _ in ROWS:
        x, U = line_potential_energy(NS, -lam, M, EPS)
        assert U.max() == pytest.approx(peak, rel=1e-12)
        assert U.argmax() == len(x) // 2 and x[len(x) // 2] == pytest.approx(0.0, abs=1e-12)
    x, U = line_potential_energy(NS, 0.5, M, EPS)
    assert U.min() == pytest.approx(-ROWS[2][1], rel=1e-12)      # attracts


def test_exact_and_born_rates_match_run_line_exact(exact_rows):
    for (lam, _, born, exact), mine in zip(ROWS, exact_rows):
        assert mine == pytest.approx(exact, rel=1e-12)
        b = _exact(lam, born=True, n_angle=400)
        assert b == pytest.approx(born, rel=1e-12)


def test_born_reflection_picture_is_the_born_formula():
    """Sec. S10: with the Born R the orientation average equals the formula
    of Sec. S4 to 3e-7 (results/line_exact.json, born_check)."""
    a = line_scattering_rate_exact(NS, -1.0, LA, M, EPS, born=True, n_angle=4000)
    b = line_scattering_rate(NS, -1.0, LA, M, EPS, n_theta=20000)
    assert a == pytest.approx(4860925220760.264, rel=1e-12)
    assert b == pytest.approx(4860923601040.061, rel=1e-12)
    assert abs(a / b - 1) < 4e-7


def test_full_reflection_limit_and_saturation(exact_rows):
    r = line_scattering_rate_limit(NS, LA, M)
    assert r == pytest.approx(RATE_MAX, rel=1e-12)
    assert mobility_from_rate(r, M) == pytest.approx(MU_MAX, rel=1e-12)
    kF = math.sqrt(2 * math.pi * NS * 1e18)
    assert r == pytest.approx(8 / (3 * math.pi) * HBAR * kF / (M * M0) * LA * 1e9, rel=1e-14)
    # the exact rate rises with the charge, never passes the limit, and is
    # within 0.1 percent of it from 1.5 e/nm on (saturated above 1.25)
    assert all(np.diff(exact_rows) > 0)
    assert all(e <= r for e in exact_rows)
    assert all(e > 0.999 * r for (lam, *_), e in zip(ROWS, exact_rows) if lam >= 1.5)
    # bare ends alone: about 1070 cm^2/Vs against 1108 measured
    bare = abs(line_charge_limits(algan(0.22, 77.0),
                                  (algan(0.0).a - algan(0.22).a) / algan(0.22).a)["bare"])
    mu = mobility_from_rate(_exact(bare), M)
    assert 1070.0 < mu < 1071.0
    # with the strained samples' scattering (Matthiessen): 768 to 790
    with_ref = [1 / (1 / mu + 1 / m) for m in REFS]
    assert min(with_ref) == pytest.approx(767.5, abs=0.5)
    assert max(with_ref) == pytest.approx(790.3, abs=0.5)


def test_exact_over_born_and_the_sign(exact_rows):
    # 2.3 times Born at 0.5 e/nm; Born four times too strong for bare ends
    assert exact_rows[2] / ROWS[2][2] == pytest.approx(2.3347, abs=1e-3)
    born_bare = line_scattering_rate(NS, -2.645081574331336, LA, M, EPS)
    assert born_bare / _exact(2.645081574331336) > 4.0
    # attracting lines scatter far less than repelling ones
    for i in (2, 4):
        lam = ROWS[i][0]
        att = line_scattering_rate_exact(NS, lam, LA, M, EPS)
        assert exact_rows[i] / att > 140.0


def test_line_charges_from_the_mobility(exact_rows):
    """The archived values interpolate linearly between the grid rows; the
    same interpolation of these rates gives them back. Root finding gives
    the precise crossing, 0.004 to 0.025 e/nm lower."""
    lam = np.array([r[0] for r in ROWS])
    rt = np.array(exact_rows)

    def cross(t):
        i = int(np.argmax(rt >= t))
        return float(np.interp(t, rt[i - 1:i + 1], lam[i - 1:i + 1]))
    assert cross(TOTAL) == pytest.approx(STRICT, rel=1e-10)
    for e, f in zip(EXTRA, FROM_DROP):
        assert cross(e) == pytest.approx(f, rel=1e-10)
    strict = line_charge_mobility_bound(NS, 1108.0, LA, M, EPS)
    assert _exact(strict) == pytest.approx(TOTAL, rel=1e-8)
    assert STRICT - 0.03 < strict < STRICT
    for m, f in zip(REFS, FROM_DROP):
        d = line_charge_from_mobility_drop(m, 1108.0, NS, LA, M, EPS)
        assert f - 0.01 < d < f
        extra = QE / (M * M0) * (1 / (1108.0e-4) - 1 / (m * 1e-4))
        assert _exact(d) == pytest.approx(extra, rel=1e-8)
    # below the full-reflection mobility nothing is excluded
    assert line_charge_mobility_bound(NS, 1000.0, LA, M, EPS) == math.inf
    # the Born result is still there
    assert line_charge_mobility_bound(NS, 1108.0, LA, M, EPS, method="born") == \
        pytest.approx(1.277806399828856, rel=1e-12)
    with pytest.raises(ValueError):
        line_charge_mobility_bound(NS, 1108.0, LA, M, EPS, method="nope")


def _rect_R(k, kap2, a):
    """Reflection of a rectangular step of width a; kap2 = k^2 - 2 m V0 / hbar^2."""
    if kap2 < 0:
        q = math.sqrt(-kap2)
        s = math.sinh(q * a) ** 2
        return (k * k + q * q) ** 2 * s / ((k * k + q * q) ** 2 * s + 4 * k * k * q * q)
    q = math.sqrt(kap2)
    s = math.sin(q * a) ** 2
    return (k * k - q * q) ** 2 * s / ((k * k - q * q) ** 2 * s + 4 * k * k * q * q)


@pytest.mark.parametrize("V0", [0.1, 0.03, -0.1])
def test_transfer_matrix_reproduces_rectangular_barriers_and_wells(V0):
    x = np.linspace(-10.0, 10.0, 401)                     # 0.05 nm cells
    U = np.where((x >= -1.0 - 1e-9) & (x < 1.0 - 1e-9), V0, 0.0)
    a = U.astype(bool).sum() * (x[1] - x[0]) * 1e-9
    k = np.array([0.2, 0.5, 0.9, 1.4])                   # 1/nm
    R = line_reflection(k, x, U, M)
    for kk, r in zip(k * 1e9, R):
        kap2 = kk * kk - 2 * M * M0 * V0 * QE / HBAR ** 2
        assert r == pytest.approx(_rect_R(kk, kap2, a), abs=1e-10)
    assert np.all(line_reflection(k, x, np.zeros_like(x), M) < 1e-20)


def test_exact_scattering_refusals():
    with pytest.raises(ValueError):
        line_scattering_rate_exact(-1.0, -1.0, LA, M, EPS)
    with pytest.raises(ValueError):
        line_scattering_rate_exact(NS, math.nan, LA, M, EPS)
    with pytest.raises(ValueError):
        line_reflection([0.5], [0.0, 0.1, 0.3], [0.0, 0.0, 0.0], M)
    assert line_scattering_rate_exact(NS, 0.0, LA, M, EPS) == 0.0


# ------------------------------------------------------- trapped electrons
# results/trapped_limit.json: core radius -> (u, depth central, -1 sd, +1 sd,
# gate share, dE per 1e12 cm^-2 in meV), three significant figures
TRAP = {0.15: (1.23, 1.03, 0.37, 1.69, 0.0643, 32.2),
        0.25: (1.09, 0.913, 0.326, 1.5, 0.0721, 32.2),
        0.5: (0.898, 0.752, 0.266, 1.23, 0.0861, 32.2)}


def _r3(v):
    return float("%.3g" % v)


def test_trap_filling_matches_run_trapped_limit():
    lam, sd = 0.8448566143029012, 0.5323733875570534
    a = 0.22 * 0.3112 + 0.78 * 0.3189                     # nm, as in the script
    ef = (0.3189 - a) / a
    la = 2 * 0.78 * ef / a
    assert _r3(la * 1e7) == 263000.0
    for r0, (u_, dc, dm, dp, share_, de_) in TRAP.items():
        u = trap_repulsion_energy(0.0645, r0, M, EPS)
        assert _r3(u) == u_
        D = [trap_depth_for_charge(q, u, 77.0, a) for q in (lam, lam - sd, lam + sd)]
        assert [_r3(d) for d in D] == [dc, dm, dp]
        share, de = gate_share_on_lines(0.0645, la, u, M, EPS)
        assert (_r3(share), _r3(de)) == (share_, de_)
        assert trapped_charge_at_depth(D[0], u, 77.0, a) == pytest.approx(lam, rel=1e-12)
        assert 0.06 < share < 0.09                        # "6 to 9 percent"
    with pytest.raises(ValueError):
        trap_depth_for_charge(4.0, 1.0, 77.0, 0.3172)     # more than one per site


# ----------------------------------------------------- Eq. S4 and readings
def test_eta_interpolates_between_bare_and_electron_counting():
    g, b = algan(0.0), algan(0.22)
    eps = (g.a - b.a) / b.a
    lim = line_charge_limits(b, eps)
    assert line_charge_from_eta(b, eps, 0.0) == lim["bare"]
    assert line_charge_from_eta(b, eps, 1.0) == pytest.approx(lim["electron-counting"], rel=1e-14)
    assert round(abs(lim["bare"]), 2) == 2.65 and round(abs(lim["electron-counting"]), 2) == 0.09
    pf = zinc_blende_formal_polarization(b.a)
    for eta in (0.0, 0.3, 0.659, 1.0):
        lam = line_charge_from_eta(b, eps, eta)
        expect = -(b.P_H - eta * pf) * (b.a * 1e-9) / QE * 1e-9
        assert lam == pytest.approx(expect, rel=1e-12)
        assert eta_from_line_charge(b, eps, lam) == pytest.approx(eta, abs=1e-12)
    assert eta_from_line_charge(b, eps, "neutral") == pytest.approx(b.P_H / pf, rel=1e-12)
    # compression flips the sign
    assert line_charge_from_eta(b, -eps, 0.4) == -line_charge_from_eta(b, eps, 0.4)


# results/mondal_relaxation.json, factor (three significant figures)
MONDAL = {"pbesol-mahim2026": {"neutral": 2.15, "electron-counting": 2.35, "shen": 1.58},
          "hse-dreyer2016": {"neutral": 2.17, "electron-counting": 2.34, "shen": 1.74}}
F_SHEN = {"pbesol-mahim2026": 0.31325546873917676,
          "hse-dreyer2016": 0.2104741823844428}


def test_mondal_relaxations_for_other_line_charges():
    for pol, fac in MONDAL.items():
        g, a = algan(0.0, polarization=pol), algan(1.0, polarization=pol)
        eps = (g.a - a.a) / a.a
        specs = {"neutral": "neutral", "electron-counting": "electron-counting",
                 "shen": LineCharge(bound_fraction=F_SHEN[pol])}
        for k, spec in specs.items():
            assert _r3(relaxation_for_line_charge(1.0, a, eps, spec)) == fac[k]
        assert relaxation_for_line_charge(0.428, a, eps, "bare") == pytest.approx(0.428)
    g, a = algan(0.0), algan(1.0)
    with pytest.raises(ValueError):
        relaxation_for_line_charge(0.3, a, (g.a - a.a) / a.a, 10.0)   # wrong direction


# Table S4 as printed: eps_c, strained, change per unit r (bare, bound,
# neutral, trapped), relaxed with the Shen charge bound (1e13 cm^-2)
TABLE_S4 = {
    ("GaN on AlN", "pbesol-mahim2026"): (-0.0241, -6.15, 5.91, 3.14, 1.88, 0.62, -3.01),
    ("GaN on AlN", "hse-dreyer2016"): (-0.0241, -3.92, 6.36, 3.24, 2.40, 1.57, -0.69),
    ("AlN on GaN", "pbesol-mahim2026"): (0.0247, 7.94, -7.70, -4.88, -3.59, -4.88, 3.07),
    ("AlN on GaN", "hse-dreyer2016"): (0.0247, 5.29, -7.73, -4.43, -3.55, -4.43, 0.86),
    ("Al0.30 on GaN", "pbesol-mahim2026"): (0.0073, 1.99, -1.92, -1.09, -0.70, -1.09, 0.91),
    ("Al0.30 on GaN", "hse-dreyer2016"): (0.0073, 1.29, -2.02, -1.07, -0.82, -1.07, 0.22),
    ("Al0.22 on GaN", "pbesol-mahim2026"): (0.0053, 1.43, -1.38, -0.77, -0.49, -0.77, 0.66),
    ("Al0.22 on GaN", "hse-dreyer2016"): (0.0053, 0.92, -1.46, -0.76, -0.58, -0.76, 0.16),
    ("Al0.30 held at AlN", "pbesol-mahim2026"): (-0.0170, 1.50, 4.48, 2.53, 1.64, 0.75, 4.03),
    ("Al0.30 held at AlN", "hse-dreyer2016"): (-0.0170, 0.91, 4.72, 2.50, 1.91, 1.31, 3.41),
}


def test_interface_charges_reproduce_the_printed_table_S4():
    for (case, pol), row in TABLE_S4.items():
        g, a = algan(0.0, polarization=pol), algan(1.0, polarization=pol)
        mats = {"GaN on AlN": [a, g], "AlN on GaN": [g, a],
                "Al0.30 on GaN": [g, algan(0.3, polarization=pol)],
                "Al0.22 on GaN": [g, algan(0.22, polarization=pol)],
                "Al0.30 held at AlN": [a, g, algan(0.3, polarization=pol)]}[case]

        def top(r, lc, mats=mats):
            L = [StackLayer(mats[0], 100.0)] + [StackLayer(m, 10.0) for m in mats[1:-1]] \
                + [StackLayer(mats[-1], 20.0, relaxation=r)]
            return interface_charges(L, line_charge=lc)[-1]
        c0 = top(0.0, None)
        film = mats[-1]
        q = F_SHEN[pol] * abs(line_charge_limits(film, c0.eps_c)["bare"])
        specs = ["bare", LineCharge(bound_fraction=F_SHEN[pol]), "neutral",
                 LineCharge(trapped=q)]
        got = [c0.eps_c, c0.sigma_cm2 / 1e13]
        got += [(top(1.0, s).sigma_cm2 - c0.sigma_cm2) / 1e13 for s in specs]
        got += [top(1.0, specs[1]).sigma_cm2 / 1e13]
        assert got[0] == pytest.approx(row[0], abs=5e-5), case
        for v, w in zip(got[1:], row[1:]):
            assert v == pytest.approx(w, abs=0.005 + 1e-9), (case, pol)


# ------------------------------------------------------------------ cracks
# results/crack_spacing.json: crack share of r -> spacing (um), one and
# three families, 103 nm film, nu from results/core_width.json
NU = 0.25814603005718845
CRACKS = [(0.18000000000000005, 2.8509540640081252, 4.276438349475591),
          (0.3047775081523395, 1.6828834624349485, 2.5256209579920554),
          (0.34292962988913406, 1.4944723609120247, 2.2445810477557986)]


def test_crack_spacings_match_run_crack_spacing():
    for dr, one, three in CRACKS:
        assert crack_spacing_for_relief(dr, 103.0, NU) / 1000 == pytest.approx(one, rel=1e-9)
        assert crack_spacing_for_relief(dr, 103.0, NU, families=3) / 1000 == \
            pytest.approx(three, rel=1e-9)
        h = crack_spacing_for_relief(dr, 103.0, NU)
        assert crack_relief(h, 103.0, NU) == pytest.approx(dr, rel=1e-9)
    # dilute limit 2 (1 + nu) 1.98 h / H; dense limit (1 + nu)
    assert crack_relief(1e9, 103.0, NU) * 1e9 == pytest.approx(2 * (1 + NU) * 1.98 * 103.0, rel=1e-12)
    assert crack_relief(1e-3, 103.0, NU) == pytest.approx(1 + NU, rel=1e-9)
    with pytest.raises(ValueError):
        crack_relief(1000.0, 103.0, NU, families=4)
    with pytest.raises(ValueError):
        crack_spacing_for_relief(1.5, 103.0, NU)


# ------------------------------------------------------------ constraints
def test_withdrawn_constraints_say_why():
    assert set(WITHDRAWN_CONSTRAINTS) == {"shen-mobility", "elwaradi-mobility"}
    assert not set(WITHDRAWN_CONSTRAINTS) & set(PUBLISHED_CONSTRAINTS)
    with pytest.raises(ValueError, match="Born"):
        combine_line_charge(["shen-density-pbesol", "shen-mobility"])
    with pytest.raises(ValueError, match="370 to 390"):
        combine_line_charge(["shen-density-pbesol", "elwaradi-mobility"])
    # the limits as fractions of the bare end, as quoted in the Letter
    bare = 2.645081574331336
    assert round(PUBLISHED_CONSTRAINTS["shen-mobility-a+c"].value / bare, 2) == 0.45
    assert round(PUBLISHED_CONSTRAINTS["shen-mobility-any-kind"].value / bare, 2) == 0.69
    # the density estimate is 0.32 +- 0.20 of the bare end (abstract)
    c = PUBLISHED_CONSTRAINTS["shen-density-pbesol"]
    assert (round(-c.value / bare, 2), round(c.sigma / bare, 2)) == (0.32, 0.20)


def test_line_density_used_here_is_eq_1():
    g, b = algan(0.0, 77.0), algan(0.22, 77.0)
    assert misfit_line_density(0.78, (g.a - b.a) / b.a, b.a) == pytest.approx(LA, rel=1e-12)
