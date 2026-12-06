"""Tests for 0.41.0: the interaction correction of Zala, Narozhny and
Aleiner at any k_B T tau / hbar, its Hall counterpart, and the six-gas fit
of the letter that uses them (F = -0.453 in its code). The inputs of that
fit, tests/data/six_hole_gases.json, were written out by the letter's code;
their "_source" entry names the code, its version and the papers the
curves come from."""
import json
import math
import os
import warnings

import numpy as np
import pytest

import kpenvelope as kp

HERE = os.path.dirname(os.path.abspath(__file__))
C_EULER = 0.5772156649015329
ZETA2_PRIME = -0.9375482543158437          # zeta'(2)

# f(x) and t(x; F) from 30-digit adaptive quadrature (mpmath.quad, split
# at z = 1/(2x)) of Eqs. (3.35) and (3.43), written independently of the
# package code; t as (reading "integral", reading "limit")
F_REF = {
    0.001: 0.995661874318237,
    0.03: 0.923665990727895,
    0.3: 0.626252704602487,
    1.0: 0.377855159345017,
    3.0: 0.198393339258157,
    30.0: 0.036574374394867,
}
T_REF = {
    (0.01, -0.6): (1.001476085913275, 1.025338001736074),
    (0.01, -0.453): (0.971398125857146, 0.982929350658140),
    (0.01, 0.3): (0.961662232241310, 0.959549058655045),
    (0.3, -0.6): (1.270074336136126, 1.473061528746589),
    (0.3, -0.453): (0.912375861768617, 1.088708698434216),
    (0.3, 0.3): (0.562510314694108, 0.505087402648199),
    (3.0, -0.6): (0.602166437803651, 0.650351704234327),
    (3.0, -0.453): (0.524855348683355, 0.594451661152481),
    (3.0, 0.3): (0.099846239098545, -0.002723496836096),
}
# f_cross and t_cross of the letter's code (scripts/zna_full.py of
# mg-capped-hole-gas 1.30.0; trapezoid rule on 8200 points)
PAPER = {
    (0.05, -0.453): (0.886616446, 0.928747068),
    (0.5, -0.453): (0.520296652, 0.888026047),
    (2.0, -0.2): (0.255928362, 0.452874895),
}


def _gamma1():
    return -ZETA2_PRIME / math.pi + math.pi / 6 * (C_EULER + math.log(2) / 3)


def _gamma2(F):
    # printed under Eq. (2.18) of Phys. Rev. B 64, 214204 (2001)
    a = 1.0 / (1.0 + F)
    g3 = 1 - (5 * F - 3) / (1 + F) - (2.5 - 2 * F) * math.log1p(F) / F
    return (-ZETA2_PRIME / (3 * math.pi) * (3 + a)
            - math.pi * g3 / (9 * (1 + F))
            + math.pi / 18 * (C_EULER * (3 + a) + math.log(2) * (1 + 3 * a)))


def _small_x_slope(fun, xlnx_coeff):
    # lim (fun(x) - 1 - c x ln x) / x, with the next terms x ln^2 x,
    # x ln x and x fitted out on x = 1e-9 to 1e-6
    xs = np.geomspace(1e-9, 1e-6, 12)
    y = (fun(xs) - 1.0 - xlnx_coeff * xs * np.log(xs)) / xs
    lx = np.log(xs)
    A = np.vstack([np.ones_like(xs), xs * lx ** 2, xs * lx, xs]).T
    return np.linalg.lstsq(A, y, rcond=None)[0][0]


def test_f_and_t_match_high_precision_quadrature():
    for x, v in F_REF.items():
        assert abs(kp.zna_f(x) - v) < 1e-13
    for (x, F), (vi, vl) in T_REF.items():
        assert abs(kp.zna_t(x, F) - vi) < 1e-13
        assert abs(kp.zna_t(x, F, reading="limit") - vl) < 1e-13
    # arrays broadcast; the letter's code agrees within its grid error
    xs = np.array([k[0] for k in PAPER])
    Fs = np.array([k[1] for k in PAPER])
    f = kp.zna_f(xs)
    t = kp.zna_t(xs, Fs)
    for i, (fv, tv) in enumerate(PAPER.values()):
        assert abs(f[i] - fv) < 1e-6 and abs(t[i] - tv) < 1e-6
    assert kp.zna_f(0.0) == 1.0 and kp.zna_t(0.0, -0.4) == 1.0


def test_f_reproduces_its_printed_limits():
    # Eq. (2.17b): f = 1 - gamma_1 x + (pi/6) x ln x, gamma_1 = 0.7216
    g1 = _gamma1()
    assert abs(g1 - 0.7216) < 5e-5
    assert abs(_small_x_slope(kp.zna_f, math.pi / 6) + g1) < 1e-5
    # Eq. (2.17a): f = -(1/(3 pi x))[2(ln x - 1) ln 2 - (7/2) ln(2x)].
    # Its ln(x)/x term is matched exactly: x (f - printed) tends to a
    # constant (about -0.0717, so the printed constant inside the bracket
    # is short by about 0.676), and the ratio creeps to 1 as 1/ln x
    def printed(x):
        return -(2 * (math.log(x) - 1) * math.log(2)
                 - 3.5 * math.log(2 * x)) / (3 * math.pi * x)
    d = [x * (kp.zna_f(x) - printed(x)) for x in (1e4, 1e6, 1e8)]
    assert abs(d[1] - d[2]) < 1e-6 and abs(d[0] - d[2]) < 1e-4
    assert abs(d[2] + 0.0717) < 1e-4
    assert abs(kp.zna_f(1e8) / printed(1e8) - 1) < 0.02


def test_t_small_x_limit_and_the_two_readings():
    # Eq. (2.18): t = 1 - gamma_2 x + (pi/18)[3 + 1/(1 + F)] x ln x. The
    # integral as printed has the printed x ln x term but a slope that
    # differs from -gamma_2 by exactly (pi/3) ln(1 + F)/(1 + F); the
    # reading "limit" of h_5 has the printed slope.
    for F in (-0.6, -0.453, -0.3, 0.3, 1.0):
        c = math.pi / 18 * (3 + 1 / (1 + F))
        g2 = _gamma2(F)
        s_int = _small_x_slope(lambda x: kp.zna_t(x, F), c)
        s_lim = _small_x_slope(lambda x: kp.zna_t(x, F, "limit"), c)
        assert abs(s_int + g2 - math.pi / 3 * math.log1p(F) / (1 + F)) < 1e-5
        assert abs(s_lim + g2) < 1e-5
        # and the x ln x term itself
        xs = np.array([1e-7, 2e-7])
        d = (kp.zna_t(xs, F) - 1 + g2 * xs
             - math.pi / 3 * math.log1p(F) / (1 + F) * xs) / (xs * np.log(xs))
        assert np.all(np.abs(d - c) < 0.02)
    # F -> 0 is smooth (ln(1 + F)/F taken by its series)
    assert abs(kp.zna_t(0.3, 0.0) - kp.zna_t(0.3, 1e-7)) < 1e-7
    with pytest.raises(ValueError):
        kp.zna_t(0.3, -1.0)
    with pytest.raises(ValueError):
        kp.zna_t(0.3, -0.4, reading="other")
    with pytest.raises(ValueError):
        kp.zna_f(-0.1)


def test_full_interaction_correction_and_its_limits():
    ef, gD, F = 0.010, 2.5, -0.4
    kb = 8.617333262e-5
    # large x: the linear terms become K g_D k T/E_F
    T = 200.0 * 2 * ef / (gD * kb)                     # x = 200
    full = kp.interaction_correction(gD, T, ef, F, limit="full")
    log = kp.interaction_correction(gD, T, ef, F, limit="diffusive")
    ball = kp.interaction_correction(gD, T, ef, F)
    assert abs((full - log) / ball - 1) < 0.02
    # small x: the diffusive logarithm with a vanishing linear part
    T = 1e-5 * 2 * ef / (gD * kb)
    full = kp.interaction_correction(gD, T, ef, F, limit="full")
    log = kp.interaction_correction(gD, T, ef, F, limit="diffusive")
    assert abs(full - log) < 1e-4
    # t = f gives the singlet form; smeared replaces k T/E_F in the linear
    # terms only
    T = np.array([10.0, 30.0, 70.0])
    a = kp.interaction_correction(gD, T, ef, F, limit="full",
                                  t_reading="singlet")
    x = gD * kb * T / (2 * ef)
    f = kp.zna_f(x)
    lin = 2 * x * (1 - 0.375 * f) * (1 + 3 * F / (1 + F))
    assert np.allclose(a, lin + kp.interaction_correction(
        gD, T, ef, F, limit="diffusive"), rtol=0, atol=1e-13)
    S = np.array([0.1, 0.2, 0.3])
    b = kp.interaction_correction(gD, T, ef, F, limit="full", smeared=S)
    c = kp.interaction_correction(gD, T, ef, F, limit="full")
    t = kp.zna_t(x, F)
    lin_s = (S - kb * T / ef) * gD / 2 * (2 * (1 - 0.375 * f)
                                          + 6 * F / (1 + F) * (1 - 0.375 * t))
    assert np.allclose(b - c, lin_s, rtol=0, atol=1e-13)
    with pytest.raises(ValueError):
        kp.interaction_correction(gD, 20.0, ef, F, limit="full",
                                  t_reading="x")


def test_interaction_hall_correction():
    from kpenvelope.disorder import _hall_lng
    # G(F) = 1 + F + (3/22) F^2 + ... (printed after Eq. (20)), and its
    # series and closed form join at |F| = 0.3
    for F in (-1e-3, 1e-3, -0.02, 0.02):
        assert abs(math.exp(_hall_lng(F)) - (1 + F + 3 * F * F / 22)) \
            < 3 * abs(F) ** 3
    for F in (-0.3, 0.3):
        a = math.exp(_hall_lng(F * (1 - 1e-12)))
        b = math.exp(_hall_lng(F * (1 + 1e-12)))
        assert abs(a - b) < 1e-11
    # G -> exp(-70/33) as F -> -1 (printed)
    assert abs(math.exp(_hall_lng(-1 + 1e-9)) - math.exp(-70 / 33)) < 1e-6
    ef, gD = 0.010, 2.5
    kb = 8.617333262e-5
    # F = 0: the triplet term vanishes; the singlet term is
    # (2/(pi g_D)) ln(1 + (11 pi/192)/x)
    T = 20.0
    x = gD * kb * T / (2 * ef)
    s = 2 / (math.pi * gD) * math.log1p(11 * math.pi / 192 / x)
    assert abs(kp.interaction_hall_correction(gD, T, ef, 0.0) - s) < 1e-15
    assert abs(kp.interaction_hall_correction(gD, T, ef, 1e-9) - s) < 1e-9
    # ballistic: h -> 1 - ln G / F and the 1/T fall of (11 pi/192)/x
    T = 1e5 * 2 * ef / (gD * kb)
    F = -0.45
    h = 1 - _hall_lng(F) / F
    big = 2 / (math.pi * gD) * (1 + 3 * h) * 11 * math.pi / 192 / 1e5
    assert abs(kp.interaction_hall_correction(gD, T, ef, F) / big - 1) < 1e-4
    # value of the letter's code (zna_full.hall_rel(k T = 1.7234666 meV,
    # E_F = 10 meV, g_D = 2.5, F = -0.45)), same formula
    assert abs(kp.interaction_hall_correction(2.5, 20.0, 0.010, -0.45)
               - 0.011611477010035511) < 1e-9


def test_interference_cutoff_form():
    x, y, r = 0.05, 0.02, 0.01
    a = kp.interference_correction(x, y, r, cutoff=True)
    b = -(1.5 * math.log1p(1 / (x + 4 * y / 3 + 2 * r / 3))
          - 0.5 * math.log1p(1 / (x + 2 * r))) / math.pi
    assert abs(a - b) < 1e-15
    # the two forms agree when phase breaking is slow
    assert abs(kp.interference_correction(1e-6, 1e-7, cutoff=True)
               - kp.interference_correction(1e-6, 1e-7)) < 1e-5
    # the cutoff form fades to zero when tau_phi < tau, with no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert abs(kp.interference_correction(1e3, cutoff=True)) < 1e-3


def test_speed_of_the_crossover_functions():
    import time
    x = np.geomspace(1e-3, 100.0, 1000)
    t0 = time.perf_counter()
    kp.zna_t(x, -0.45)
    kp.zna_f(x)
    assert time.perf_counter() - t0 < 2.0


# --------------------------------------------------------------------
# the six-gas fit of the letter, rebuilt on kpenvelope
# --------------------------------------------------------------------

KB_MEV = 8.617333e-2               # meV/K, as in the letter's code
H_E2 = 25812.807
Z3, Z4 = 1.2020569031595942, math.pi ** 4 / 90.0
_LG = np.linspace(math.log(1e-12), math.log(200.0), 6000)
_I = 1.0 / np.log1p(2.0 / (math.pi * np.exp(_LG)))
_S = np.concatenate([[0.0],
                     np.cumsum(0.5 * (_I[1:] + _I[:-1]) * np.diff(_LG))])


def _flow(g0, x):
    # strong-localization flow d ln g / d ln L = -ln(1 + 2/(pi g)),
    # s(g) = int dg / (g ln(1 + 2/(pi g)))
    s0 = np.interp(np.log(np.maximum(g0, 1e-12)), _LG, _S)
    return np.exp(np.interp(s0 - x, _S, _LG))


def _model_R(gas, gD, F, alpha, n_E=3000, n_it=80):
    """The letter's model (run_full_interaction.g_full, mode 'full'), all
    temperatures of one gas at once: Drude g_D E/E_F averaged over the
    thermal window at fixed density; the cutoff interference form with
    D'yakonov-Perel' spin relaxation, the four-loop factor 1 + 6 zeta(3)
    t^3 - (27/4) zeta(4) t^4 (t = 1/(pi g)) and the flow below g = 0.5;
    collision dephasing at the running g; the full interaction correction
    with the smeared ripple; and the phonon resistance."""
    T = np.asarray(gas["T_K"], float)
    ef = gas["fermi_energy_meV"]
    kT = KB_MEV * T
    so = max(((2.0 * ef / gD) / (2.0 * alpha * gas["kf_per_nm"])) ** 2, 1.01)
    a = ef / kT
    mu = np.where(a < 600, kT * np.log(np.expm1(np.minimum(a, 600.0))), ef)
    E = np.linspace(1e-4, ef + 40.0 * kT, n_E, axis=-1)
    xx = np.clip((E - mu[:, None]) / kT[:, None], -300, 300)
    mdf = np.exp(xx) / (kT[:, None] * (1.0 + np.exp(xx)) ** 2)
    dE = E[:, 1] - E[:, 0]

    def trap(y):
        return dE * (np.sum(y, axis=-1) - 0.5 * (y[:, 0] + y[:, -1]))
    mdf = mdf / trap(mdf)[:, None]
    g0E = gD * E / ef
    dint = kp.interaction_correction(
        gD, T, ef * 1e-3, F, limit="full",
        smeared=np.asarray(gas["smeared_kT_over_EF"]))
    g = np.full(T.shape, float(gD))
    gn = g.copy()
    done = np.zeros(T.shape, bool)
    for _ in range(n_it):
        gg = np.maximum(g, 1e-9)
        tphi_tau = np.maximum(
            (2.0 * ef / gD) / (kT * np.log1p(gg / 2.0) / gg), 1.0)
        corr = kp.interference_correction(1.0 / tphi_tau, 1.0 / so,
                                          cutoff=True)
        t = 1.0 / (math.pi * np.maximum(gg, 0.6))
        c = (corr * (1.0 + 6.0 * Z3 * t ** 3 - 6.75 * Z4 * t ** 4))[:, None]
        gE = np.where(g0E + c > 0.5, g0E + c,
                      _flow(g0E, np.maximum(-c * math.pi / 2, 0.0)))
        new = np.maximum(trap(gE * mdf) + dint, 1e-9)
        gn = np.where(done, gn, new)
        done = done | (np.abs(new - g) < 1e-9 * g)
        if done.all():
            break
        g = np.where(done, g, 0.5 * (g + new))
    return H_E2 / gn + np.asarray(gas["R_phonon_ohm"])


def _six():
    with open(os.path.join(HERE, "data", "six_hole_gases.json")) as fh:
        return json.load(fh)


def test_six_gas_misfit_at_the_stored_parameters():
    d = _six()
    s = d["stored_fit"]
    r = np.concatenate([
        np.log(_model_R(d["gases"][n], s["g_D"][n], s["F"], s["alpha_meV_nm"])
               / np.asarray(d["gases"][n]["R_ohm"])) for n in d["gases"]])
    assert r.size == s["n_points"] == 50
    assert abs(math.sqrt(np.mean(r ** 2)) - s["rms_lnR"]) < 0.001


def test_six_gas_fit_reproduces_F():
    """The fit of the letter's Supplement (F = -0.453 +- 0.006, rms 0.053
    in ln R), redone from its data with kpenvelope's exact f and t and the
    solver settings of the letter's code (first start): F = -0.455.

    The misfit of this model has small steps (about 4e-5 of its value)
    where holes cross the switch to the strong-localization flow at
    g = 0.5, so the fit stops in slightly different places from different
    starts: F from -0.448 to -0.458 in our runs, all within the printed
    error of -0.453; the window below allows for that."""
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    d = _six()
    gases = d["gases"]
    names = list(gases)
    Rm = {n: np.asarray(gases[n]["R_ohm"]) for n in names}

    def resid(p):
        return np.concatenate([
            np.log(_model_R(gases[n], math.exp(p[2 + i]), p[0],
                            math.exp(p[1])) / Rm[n])
            for i, n in enumerate(names)])
    p0 = [-0.35, math.log(0.6)] + [
        math.log(max(1.2 * H_E2 / Rm[n].min(), 0.4)) for n in names]
    lb = [-0.74, math.log(0.01)] + [math.log(0.05)] * len(names)
    ub = [0.29, math.log(50.0)] + [math.log(30.0)] * len(names)
    res = least_squares(resid, p0, bounds=(lb, ub), diff_step=1e-3)
    F = res.x[0]
    rms = math.sqrt(np.mean(res.fun ** 2))
    s = d["stored_fit"]
    assert abs(F - s["F"]) < 0.008
    assert abs(rms - s["rms_lnR"]) < 0.001
    assert 0.2 < math.exp(res.x[1]) < 1.0               # alpha, meV nm
    for i, n in enumerate(names):
        assert abs(math.exp(res.x[2 + i]) / s["g_D"][n] - 1) < 0.02
