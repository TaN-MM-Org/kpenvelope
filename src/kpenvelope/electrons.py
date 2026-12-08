"""Electron gases at c-plane nitride interfaces: a one-dimensional
Schroedinger-Poisson solver driven by the interface charges of
`kpenvelope.interfaces` (new in v0.17.0).

The holes of a GaN/AlN hole gas need the six-band model of the rest of the
package. Electrons near the conduction-band minimum of GaN and AlGaN do not:
a single band with the mass along c is the standard description, and it is
what this module solves.

Geometry. z runs along [0001] from the bottom of the stack (z = 0, inside
the bottom layer) to the free surface (z = sum of the thicknesses). Layers
are `StackLayer` objects, bottom first; the fixed charge of every interface
comes from `interface_charges`, so relaxed layers and their misfit-line
charge enter exactly as there. Extra fixed sheets (for example a
calibration charge) can be added at any interface.

Boundary conditions:

* top surface: the conduction-band edge sits phi_B above the Fermi level
  (surface Fermi-level pinning; the surface-state charge adjusts freely);
* bottom: zero electric field (a thick, neutral buffer).

The Fermi level is E_F = 0. Inside the quantum window the electrons fill
the eigenstates of -hbar^2/2 d/dz (1/m) d/dz + E_c (BenDaniel-Duke form,
finite differences) with two-dimensional Fermi-Dirac occupation and the
state-averaged in-plane mass. Outside it (only with classical_outside=True)
they form a classical three-dimensional Fermi gas,
n = N_c F_1/2((E_F - E_c)/kT), N_c = 2 (m kT / 2 pi hbar^2)^(3/2). Donors are
fully ionized unless the layer gives a donor depth E_d; then
N_d+ = N_d / (1 + 2 exp((E_F - E_c + E_d)/kT)).

Self-consistency follows the predictor-corrector scheme of A. Trellakis,
A. T. Galick, A. Pacelli and U. Ravaioli, J. Appl. Phys. 81, 7880 (1997): with
the eigenstates held fixed, the Poisson equation is solved by Newton
iteration with each subband shifted by the local change of the potential;
the eigenstates are then recomputed, until the potential changes by less
than `tol` (V).

This is a NumPy-only re-implementation of src/nmp/sp1d.py of
T. M. Mahim, nitride-misfit-polarization (v1.3.1, doi:10.5281/zenodo.24315036;
the file is unchanged in v1.32.0, all versions doi:10.5281/zenodo.24297966);
the tests check it against that code's archived numbers for the
Al0.22Ga0.78N/GaN series of Shen et al., Appl. Phys. Lett. 76, 2746 (2000).

Also here: the two-carrier Hall relations, to separate a parallel channel
from the electron sheet; the scattering of the sheet by charged misfit
lines, in the Born approximation and, since 0.43.0, exactly (each line a
barrier or well across the path of the electrons, by transfer matrices),
which bounds the line charge from a measured mobility; and the filling of
trap levels on the lines (Read's picture) with the share of gate-induced
electrons that would go onto them. The exact scattering and the trap
filling follow T. M. Mahim, R. Rahad, A. S. M. Mohsin, T. Hasan and
M. M. Rahman, "Relaxed nitride interfaces measure the charge of misfit
dislocations, not the polarization reference" (2026, manuscript;
Secs. S9 and S10), code nitride-misfit-polarization v1.32.0.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .interfaces import InterfaceCharge, StackLayer, interface_charges
from .nitride import E_PER_NM2_PER_C_M2, QE

__all__ = ["solve_electrons", "ElectronResult", "fermi_dirac_half",
           "two_carrier_hall", "split_two_carrier",
           "line_scattering_rate", "line_charge_mobility_bound",
           "line_charge_from_mobility_drop", "line_potential_energy",
           "line_reflection", "line_scattering_rate_exact",
           "line_scattering_rate_limit", "mobility_from_rate",
           "trap_repulsion_energy", "trap_depth_for_charge",
           "trapped_charge_at_depth", "gate_share_on_lines"]

HBAR = 1.054571817e-34
M0 = 9.1093837015e-31
EPS0 = 8.8541878128e-12
KB = 8.617333262e-5          # eV/K


# ----------------------------------------------------------------- F_1/2
_TAB = None


_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _fd_tables():
    """F_1/2 and F_-1/2 (normalized, 2/sqrt(pi) prefactor) on -40..40, step
    0.02, by the trapezoid rule in t = sqrt(x) (smooth, decaying integrand:
    the rule converges faster than any power of the step). Returns the
    grid, log F_1/2 and its derivative F_-1/2 / F_1/2."""
    eta = np.linspace(-40.0, 40.0, 4001)
    F = np.empty_like(eta)
    Fm = np.empty_like(eta)
    c = 2.0 / math.sqrt(math.pi)
    for j, e in enumerate(eta):
        t = np.linspace(0.0, math.sqrt(max(e, 0.0) + 70.0), 6001)
        ex = np.exp(np.minimum(t * t - e, 700.0))
        occ = 1.0 / (1.0 + ex)
        F[j] = c * _trapezoid(2.0 * t * t * occ, t)
        Fm[j] = c * _trapezoid(2.0 * t * t * ex * occ * occ, t)
    return eta, np.log(F), Fm / F


def fermi_dirac_half(eta):
    """F_1/2(eta) = (2/sqrt(pi)) int_0^inf sqrt(x)/(1 + exp(x - eta)) dx and
    its derivative F_-1/2(eta), for scalars or arrays.

    Tabulated on -40 <= eta <= 40 and interpolated with cubic Hermite
    polynomials in log F (relative error below 1e-8); exp(eta) below the
    table and the degenerate limit (4/(3 sqrt(pi))) eta^1.5 above it.
    """
    global _TAB
    if _TAB is None:
        _TAB = _fd_tables()
    E, LF, DLF = _TAB
    eta = np.asarray(eta, dtype=float)
    e = np.clip(eta, E[0], E[-1])
    h = E[1] - E[0]
    i = np.clip(((e - E[0]) / h).astype(int), 0, len(E) - 2)
    s = (e - E[i]) / h
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    lf = h00 * LF[i] + h10 * h * DLF[i] + h01 * LF[i + 1] + h11 * h * DLF[i + 1]
    d00 = (6 * s**2 - 6 * s) / h
    d10 = 3 * s**2 - 4 * s + 1
    d01 = (-6 * s**2 + 6 * s) / h
    d11 = 3 * s**2 - 2 * s
    dlf = d00 * LF[i] + d10 * DLF[i] + d01 * LF[i + 1] + d11 * DLF[i + 1]
    F = np.exp(lf)
    dF = F * dlf
    lo = eta < E[0]
    hi = eta > E[-1]
    ex = np.exp(np.minimum(eta, E[0]))
    F = np.where(lo, ex, F)
    dF = np.where(lo, ex, dF)
    F = np.where(hi, 4.0 / (3.0 * math.sqrt(math.pi)) * np.abs(eta) ** 1.5, F)
    dF = np.where(hi, 2.0 / math.sqrt(math.pi) * np.abs(eta) ** 0.5, dF)
    if F.ndim == 0:
        return float(F), float(dF)
    return F, dF


def _thomas(a, b, c, d):
    """Solve a tridiagonal system: sub-diagonal a (n-1), diagonal b (n),
    super-diagonal c (n-1), right side d (n)."""
    n = len(b)
    cp = np.empty(n - 1)
    dp = np.empty(n)
    bb = b[0]
    cp[0] = c[0] / bb
    dp[0] = d[0] / bb
    for k in range(1, n):
        m = b[k] - a[k - 1] * cp[k - 1]
        if k < n - 1:
            cp[k] = c[k] / m
        dp[k] = (d[k] - a[k - 1] * dp[k - 1]) / m
    x = np.empty(n)
    x[-1] = dp[-1]
    for k in range(n - 2, -1, -1):
        x[k] = dp[k] - cp[k] * x[k + 1]
    return x


@dataclasses.dataclass
class ElectronResult:
    """Self-consistent electron solution (lengths nm, energies eV, E_F = 0).

    z, ec : grid and conduction-band edge.
    n, n_quantum, n_classical, donors_ionized : volume densities (nm^-3).
    sheet_quantum, sheet_classical : sheet densities (nm^-2) of the quantum
        electrons (the 2DEG, inside the window) and of the classical ones
        (for example the undepleted part of a doped barrier).
    subband_energies : eigenvalues inside the window (eV, relative to E_F).
    interfaces : the `InterfaceCharge` list used; extra_sheet : the extra
        fixed sheets added (e per nm^2, by interface index).
    converged, iterations, last_change : of the outer loop (V).
    """

    z: np.ndarray
    ec: np.ndarray
    n: np.ndarray
    n_quantum: np.ndarray
    n_classical: np.ndarray
    donors_ionized: np.ndarray
    sheet_quantum: float
    sheet_classical: float
    subband_energies: np.ndarray
    interfaces: list
    extra_sheet: dict
    converged: bool
    iterations: int
    last_change: float

    @property
    def sheet_quantum_cm2(self):
        return self.sheet_quantum * 1e14

    @property
    def sheet_classical_cm2(self):
        return self.sheet_classical * 1e14


def _need(v, what, label):
    if not (isinstance(v, (int, float)) and math.isfinite(v)):
        raise ValueError(f"layer {label!r} has no {what} (NaN); the electron "
                         "solver needs a cited value for it")
    return v


def solve_electrons(layers, phi_B: float, temperature_K: float = 300.0,
                    line_charge=None, reference: str = "H",
                    extra_sheet: dict = None, interfaces=None,
                    dz: float = 0.1, quantum_window=None, n_states: int = 40,
                    classical_outside: bool = False, tol: float = 1e-6,
                    max_outer: int = 200) -> ElectronResult:
    """Self-consistent electrons in a c-plane nitride stack.

    layers : `StackLayer` list, bottom first (the materials need ec, me and
        eps_r: `algan` provides them).
    phi_B : surface barrier (eV), E_c at the surface minus E_F.
    line_charge, reference : passed to `interface_charges` (a relaxed layer
        needs line_charge). Or pass precomputed `interfaces`.
    extra_sheet : {interface index: extra fixed charge in e per nm^2}, added
        to the polarization charge there (for example a calibration charge).
    dz : grid step (nm). quantum_window : (z_min, z_max) in nm of the
        quantum region (default: the whole stack). n_states : number of
        eigenstates kept. classical_outside : classical electrons outside
        the window.
    """
    for L in layers:
        if not isinstance(L, StackLayer):
            raise ValueError("layers must be StackLayer objects, bottom first")
        if L.acceptors > 0.0:
            raise ValueError(f"layer {L.label!r} has acceptors; this solver "
                             "has no holes. Use solve_drift_diffusion, which "
                             "has both carriers.")
    if not (math.isfinite(phi_B)):
        raise ValueError("phi_B must be finite (eV)")
    if not (math.isfinite(temperature_K) and temperature_K > 0.0):
        raise ValueError("temperature_K must be finite and positive")
    if not (math.isfinite(dz) and dz > 0.0):
        raise ValueError("dz must be finite and positive")
    if not (isinstance(n_states, int) and n_states >= 1):
        raise ValueError("n_states must be an integer >= 1")
    if interfaces is None:
        interfaces = interface_charges(layers, line_charge=line_charge,
                                       reference=reference)
    if len(interfaces) != len(layers) - 1 or not all(
            isinstance(c, InterfaceCharge) for c in interfaces):
        raise ValueError("interfaces must be the interface_charges list of "
                         "these layers")
    extra = dict(extra_sheet or {})
    for k, v in extra.items():
        if not (isinstance(k, int) and 0 <= k < len(layers) - 1):
            raise ValueError(f"extra_sheet key {k!r} is not an interface index")
        if not math.isfinite(v):
            raise ValueError("extra_sheet values must be finite (e/nm^2)")
    T = float(temperature_K)
    eps_r = [_need(L.material.eps_r, "eps_r", L.label) for L in layers]
    ec_l = [_need(L.material.ec, "conduction-band edge ec", L.label) for L in layers]
    me_l = [_need(L.material.me, "electron mass me", L.label) for L in layers]

    edges = np.cumsum([0.0] + [L.thickness for L in layers])
    Ltot = edges[-1]
    n = int(round(Ltot / dz)) + 1
    z = np.linspace(0.0, Ltot, n)
    dzn = z[1] - z[0]
    idx = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, len(layers) - 1)
    eps = np.array([eps_r[i] for i in idx]) * EPS0
    Ec0 = np.array([ec_l[i] for i in idx])
    me = np.array([me_l[i] for i in idx])
    Nd = np.array([layers[i].donors for i in idx]) * 1e27            # m^-3
    Ed = np.array([np.nan if layers[i].donor_depth is None else layers[i].donor_depth
                   for i in idx])
    incomplete = ~np.isnan(Ed)
    Nc = 2.0 * (me * M0 * KB * T * QE / (2 * np.pi * HBAR ** 2)) ** 1.5
    sheet = np.zeros(n)
    for c in interfaces:
        s = c.sigma + extra.get(c.index, 0.0) / E_PER_NM2_PER_C_M2
        sheet[int(round(edges[c.index + 1] / dzn))] += s
    qw = quantum_window or (0.0, Ltot)
    if not (len(qw) == 2 and qw[0] < qw[1]):
        raise ValueError("quantum_window must be (z_min, z_max) with z_min < z_max")
    inq = (z >= qw[0] - 1e-9) & (z <= qw[1] + 1e-9)
    kT = KB * T
    dzm = dzn * 1e-9

    # Poisson operator -d/dz(eps d/dz): zero field at the bottom (half cell),
    # Dirichlet at the top.
    em = 0.5 * (eps[1:] + eps[:-1]) / dzm ** 2
    diag = np.zeros(n)
    diag[:-1] += em
    diag[1:] += em
    off = -em.copy()
    A_lo = off.copy()          # sub-diagonal (row k+1, col k)
    A_up = off.copy()          # super-diagonal (row k, col k+1)
    diag[-1] = 1.0
    A_lo[-1] = 0.0
    half = np.ones(n)
    half[0] = 0.5

    def matvec(phi):
        y = diag * phi
        y[:-1] += A_up * phi[1:]
        y[1:] += A_lo * phi[:-1]
        return y

    def classical(phi):
        nn = np.zeros(n)
        dn = np.zeros(n)
        if classical_outside:
            out = ~inq
            eta = -(Ec0[out] - phi[out]) / kT
            F, dF = fermi_dirac_half(eta)
            nn[out] = Nc[out] * F
            dn[out] = Nc[out] * dF / kT
        ndp = Nd.copy()
        dndp = np.zeros(n)
        m = incomplete & (Nd > 0)
        if m.any():
            x = (-(Ec0[m] - phi[m]) + Ed[m]) / kT
            occ = np.exp(-np.logaddexp(0.0, x + math.log(2.0)))   # 1/(1 + 2 e^x)
            ndp[m] = Nd[m] * occ
            dndp[m] = -Nd[m] * occ * (1 - occ) / kT
        return nn, dn, ndp, dndp

    def subbands(U):
        sel = inq
        if sel.sum() < 3:
            return np.zeros(0), np.zeros((sel.sum(), 0)), np.zeros(0)
        Us = U[sel]
        m = me[sel] * M0
        mh = 0.5 * (m[1:] + m[:-1])
        t = HBAR ** 2 / (2 * dzm ** 2) / QE
        dg = Us + t * (np.r_[1 / mh, 1 / mh[-1]] + np.r_[1 / mh[0], 1 / mh])
        od = -t / mh
        H = np.diag(dg) + np.diag(od, 1) + np.diag(od, -1)
        w, v = np.linalg.eigh(H)
        k = min(n_states, len(dg) - 1)
        w, v = w[:k], v[:, :k]
        v = v / np.sqrt(dzm)
        md = (m[:, None] * v ** 2).sum(0) / (v ** 2).sum(0)
        g = md / (np.pi * HBAR ** 2) * QE
        return w, v ** 2, g

    def carriers(states, dphi):
        w, v2, g = states
        d = dphi[inq]
        nn = np.zeros(n)
        dn = np.zeros(n)
        for j in range(len(w)):
            x = (w[j] - d) / kT
            nn[inq] += g[j] * kT * np.logaddexp(0.0, -x) * v2[:, j]
            dn[inq] += g[j] * (0.5 * (1 - np.tanh(0.5 * x))) * v2[:, j]
        return nn, dn

    sheet_rho = sheet / dzm
    phi_top = Ec0[-1] - phi_B

    def fixed(phi):
        _, _, ndp, dndp = classical(phi)
        return sheet_rho + QE * ndp, QE * dndp

    rho0, _ = fixed(np.zeros(n))
    b = rho0 * half
    b[-1] = phi_top
    phi = _thomas(A_lo, diag, A_up, b)
    hist = []
    for _ in range(max_outer):
        se = subbands(Ec0 - phi)
        phi_k = phi.copy()
        for _inner in range(200):
            dphi = phi - phi_k
            nq, dnq = carriers(se, dphi)
            nc, dnc, _, _ = classical(phi)
            rf, drf = fixed(phi)
            rho = (rf - QE * (nq + nc)) * half
            R = matvec(phi) - rho
            R[-1] = phi[-1] - phi_top
            jd = (QE * (dnq + dnc) - drf) * half
            dg = diag.copy()
            dg[:-1] += jd[:-1]
            step = _thomas(A_lo, dg, A_up, -R)
            step = np.clip(step, -0.2, 0.2)
            phi = phi + step
            if np.max(np.abs(step)) < 1e-9:
                break
        d = float(np.max(np.abs(phi - phi_k)))
        hist.append(d)
        if d < tol:
            break
    se = subbands(Ec0 - phi)
    zero = np.zeros(n)
    nq, _ = carriers(se, zero)
    nc, _, ndp, _ = classical(phi)
    return ElectronResult(
        z=z, ec=Ec0 - phi, n=(nq + nc) * 1e-27, n_quantum=nq * 1e-27,
        n_classical=nc * 1e-27, donors_ionized=ndp * 1e-27,
        sheet_quantum=float(nq.sum() * dzm * 1e-18),
        sheet_classical=float(nc.sum() * dzm * 1e-18),
        subband_energies=se[0], interfaces=list(interfaces), extra_sheet=extra,
        converged=bool(hist and hist[-1] < tol), iterations=len(hist),
        last_change=hist[-1] if hist else 0.0)


# ------------------------------------------------------------ Hall relations
def two_carrier_hall(n1, mu1, n2, mu2):
    """Single-field Hall density and mobility of two parallel channels:
    n_H = (n1 mu1 + n2 mu2)^2 / (n1 mu1^2 + n2 mu2^2),
    mu_H = (n1 mu1^2 + n2 mu2^2) / (n1 mu1 + n2 mu2). Any consistent units."""
    s = n1 * mu1 + n2 * mu2
    s2 = n1 * mu1 ** 2 + n2 * mu2 ** 2
    if not s > 0:
        raise ValueError("the two channels carry no current")
    return s * s / s2, s2 / s


def split_two_carrier(n_hall, mu_hall, n2, mu2):
    """The channel (n1, mu1) behind a measured Hall pair, given the parallel
    channel (n2, mu2): the exact inverse of `two_carrier_hall`. Refuses a
    parallel channel that alone would carry more than the measurement."""
    A = n_hall * mu_hall - n2 * mu2
    B = n_hall * mu_hall ** 2 - n2 * mu2 ** 2
    if not (A > 0 and B > 0):
        raise ValueError("the given parallel channel carries more than the "
                         "measured pair allows")
    return A * A / B, B / A


# --------------------------------------------------- scattering by the lines
def _fang_howard_b(ns_m2, m_rel, eps_r, ndepl_m2=0.0):
    m = m_rel * M0
    eps = eps_r * EPS0
    return (33 * m * QE ** 2 * (ndepl_m2 + 11 * ns_m2 / 32)
            / (8 * eps * HBAR ** 2)) ** (1 / 3)


def line_scattering_rate(sheet_nm2, line_charge_e_per_nm, line_density_nm,
                         mass, eps_r, depletion_nm2=0.0, n_theta=2000):
    """Transport scattering rate (1/s) of a 2D electron gas by randomly
    oriented charged lines lying in the interface plane.

    A line of charge lambda per length has the in-plane transform
    lambda e / (2 eps q); for lines of total length L_A per area the
    orientation average gives W(q) = L_A (lambda e/(2 eps q))^2 (2/q) F(q)^2,
    F(q) = (b/(b+q))^3 (Fang-Howard), screened in the Thomas-Fermi
    approximation with the Fang-Howard screening factor
    G(q) = (8b^3 + 9b^2 q + 3 b q^2)/(8 (b+q)^3) (T. Ando, A. B. Fowler and
    F. Stern, Rev. Mod. Phys. 54, 437 (1982)); the kernel of T. M. Mahim,
    A. S. M. Mohsin and M. M. Rahman, Phys. Rev. B 114, L291304 (2026).

    This is the Born approximation: the rate grows as Lambda^2 without
    limit, while no line scatters more than one that reflects every
    electron. It holds for weak lines only; for the misfit lines of a
    relaxed AlGaN/GaN barrier use `line_scattering_rate_exact`.
    """
    for v, w in ((sheet_nm2, "sheet_nm2"), (line_density_nm, "line_density_nm"),
                 (mass, "mass"), (eps_r, "eps_r")):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{w} must be finite and positive")
    ns = sheet_nm2 * 1e18
    lam = line_charge_e_per_nm * QE * 1e9
    LA = line_density_nm * 1e9
    m = mass * M0
    eps = eps_r * EPS0
    kF = math.sqrt(2 * math.pi * ns)
    b = _fang_howard_b(ns, mass, eps_r, depletion_nm2 * 1e18)
    th = (np.arange(n_theta) + 0.5) * (2 * math.pi / n_theta)
    q = 2 * kF * np.sin(th / 2)
    F = (b / (b + q)) ** 3
    G = (8 * b ** 3 + 9 * b ** 2 * q + 3 * b * q ** 2) / (8 * (b + q) ** 3)
    qtf = m * QE ** 2 / (2 * math.pi * eps * HBAR ** 2)
    epsq = 1 + qtf / q * G
    W = LA * (lam * QE / (2 * eps * q)) ** 2 * (2 / q) * F ** 2
    integrand = W / epsq ** 2 * (1 - np.cos(th))
    return float(m / (2 * math.pi * HBAR ** 3) * integrand.sum()
                 * (2 * math.pi / n_theta))


def _check_positive(**kw):
    for w, v in kw.items():
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0):
            raise ValueError(f"{w} must be finite and positive")


def _screened_transform(q, ns, m_rel, eps_r, ndepl):
    """V(q) per unit line charge (J m per C/m): e F(q) / (2 eps (q + q_TF G(q)))."""
    eps = eps_r * EPS0
    b = _fang_howard_b(ns, m_rel, eps_r, ndepl)
    F = (b / (b + q)) ** 3
    G = (8 * b ** 3 + 9 * b ** 2 * q + 3 * b * q ** 2) / (8 * (b + q) ** 3)
    qtf = m_rel * M0 * QE ** 2 / (2 * math.pi * eps * HBAR ** 2)
    return QE * F / (2 * eps * (q + qtf * G))


_POT_CACHE = {}


def _line_potential_unit(ns, m_rel, eps_r, ndepl, x_max_nm, n_x):
    """x (m) and V(x) per unit line charge (J per C/m),
    (1/pi) int_0^inf V(q) cos(q x) dq, on the grid of the misfit analysis
    (q from 1e3 to 1e12 1/m, 200000 linear then 60001 logarithmic points)."""
    key = (ns, m_rel, eps_r, ndepl, x_max_nm, n_x)
    if key in _POT_CACHE:
        return _POT_CACHE[key]
    x = np.linspace(-x_max_nm * 1e-9, x_max_nm * 1e-9, n_x)
    q = np.concatenate([np.linspace(1e3, 1e9, 200001)[:-1],
                        np.logspace(9, 12, 60001)])
    Vq = _screened_transform(q, ns, m_rel, eps_r, ndepl)
    out = np.empty(n_x)
    for i0 in range(0, n_x, 16):
        xi = x[i0:i0 + 16, None]
        out[i0:i0 + 16] = _trapezoid(Vq * np.cos(q * xi), q, axis=1) / math.pi
    if len(_POT_CACHE) > 16:
        _POT_CACHE.clear()
    _POT_CACHE[key] = (x, out)
    return x, out


def line_potential_energy(sheet_nm2, line_charge_e_per_nm, mass, eps_r,
                          depletion_nm2=0.0, x_max_nm=40.0, n_x=1601):
    """Screened potential energy (eV) of an electron of the sheet across a
    straight charged line in the interface plane: (x_nm, U_eV).

    The in-plane transform of the screened line is the one of
    `line_scattering_rate` (Fang-Howard form factor, Thomas-Fermi screening
    with the Fang-Howard screening factor); U(x) is its cosine transform.
    A negative line (electrons trapped, or the bare end of a film under
    tension) repels electrons (U > 0); a positive one attracts them.
    """
    _check_positive(sheet_nm2=sheet_nm2, mass=mass, eps_r=eps_r,
                    x_max_nm=x_max_nm)
    if not math.isfinite(line_charge_e_per_nm):
        raise ValueError("line_charge_e_per_nm must be finite")
    if not (int(n_x) == n_x and n_x >= 11):
        raise ValueError("n_x must be an integer >= 11")
    x, v = _line_potential_unit(sheet_nm2 * 1e18, mass, eps_r,
                                depletion_nm2 * 1e18, x_max_nm, int(n_x))
    lam = line_charge_e_per_nm * QE * 1e9
    return x * 1e9, -v * lam / QE


def line_reflection(k_perp_per_nm, x_nm, potential_eV, mass):
    """Exact reflection probability of a plane wave with wave number
    k_perp (1/nm, the part normal to the line) on the potential energy
    U(x) (eV), taken as constant in each cell of the uniform grid x, by
    transfer matrices (the momentum along the line is conserved, so the
    problem is one-dimensional). Accepts an array of k_perp."""
    _check_positive(mass=mass)
    k0 = np.atleast_1d(np.asarray(k_perp_per_nm, dtype=float)) * 1e9
    if not (np.all(np.isfinite(k0)) and np.all(k0 > 0)):
        raise ValueError("k_perp_per_nm must be finite and positive")
    x = np.asarray(x_nm, dtype=float) * 1e-9
    U = np.asarray(potential_eV, dtype=float) * QE
    if x.ndim != 1 or x.shape != U.shape or len(x) < 2:
        raise ValueError("x_nm and potential_eV must be 1D arrays of one length")
    dx = x[1] - x[0]
    if not (dx > 0 and np.allclose(np.diff(x), dx, rtol=1e-9, atol=0)):
        raise ValueError("x_nm must be a uniform, increasing grid")
    m = mass * M0
    E = HBAR ** 2 * k0 ** 2 / (2 * m)
    nk = len(k0)
    Mt = np.zeros((nk, 2, 2), dtype=complex)
    Mt[:, 0, 0] = Mt[:, 1, 1] = 1.0
    kl = k0.astype(complex)
    for j in range(len(x)):
        kj = np.sqrt(2 * m * (E - U[j] + 0j)) / HBAR
        kj = np.where(np.abs(kj) < 1e-6, 1e-6, kj)
        rr = kj / kl
        D = 0.5 * np.array([[1 + rr, 1 - rr], [1 - rr, 1 + rr]]).transpose(2, 0, 1)
        ep = np.exp(1j * kj * dx)
        P = np.zeros((nk, 2, 2), dtype=complex)
        P[:, 0, 0] = ep
        P[:, 1, 1] = 1.0 / ep
        Mt = Mt @ D @ P
        kl = kj
    rr = k0 / kl
    D = 0.5 * np.array([[1 + rr, 1 - rr], [1 - rr, 1 + rr]]).transpose(2, 0, 1)
    Mt = Mt @ D
    t = 1.0 / Mt[:, 0, 0]
    r = Mt[:, 1, 0] * t
    return np.minimum(np.abs(r) ** 2, 1.0)


def line_scattering_rate_limit(sheet_nm2, line_density_nm, mass):
    """Largest transport rate (1/s) randomly oriented lines can give: every
    electron reflected, 1/tau_max = (8 / 3 pi) v_F L_A."""
    _check_positive(sheet_nm2=sheet_nm2, line_density_nm=line_density_nm,
                    mass=mass)
    kF = math.sqrt(2 * math.pi * sheet_nm2 * 1e18)
    return 8.0 / (3 * math.pi) * HBAR * kF / (mass * M0) * line_density_nm * 1e9


def _orientation_rate(kF, vF, LA, R_of_kperp, n_angle):
    al = (np.arange(n_angle) + 0.5) * (math.pi / 2 / n_angle)
    c = np.cos(al)
    R = R_of_kperp(kF * c)
    return float(vF * LA * 4 * np.sum(c * R * 2 * c ** 2) * (math.pi / 2 / n_angle)
                 / (2 * math.pi))


def line_scattering_rate_exact(sheet_nm2, line_charge_e_per_nm, line_density_nm,
                               mass, eps_r, depletion_nm2=0.0, n_angle=120,
                               x_max_nm=40.0, n_x=1601, born=False):
    """Transport scattering rate (1/s) of a 2D electron gas by randomly
    oriented charged lines, each treated exactly as a barrier (or well)
    across the path of the electrons.

    An electron of speed v_F meeting lines at angle alpha to their normal
    is reflected with probability R(k_F cos alpha) and turned by
    pi - 2 alpha, so

        1/tau = v_F L_A < |cos alpha| R(k_F cos alpha) 2 cos^2 alpha >_alpha.

    R comes from the screened potential of `line_potential_energy` by the
    transfer matrices of `line_reflection`; R <= 1 caps the rate at
    `line_scattering_rate_limit`. With born=True the Born reflection
    R_B = (m V(2 k) / (hbar^2 k))^2 is used instead, and the rate equals
    `line_scattering_rate` (to about 3e-7 with n_angle = 4000).

    Unlike Born, the result depends on the sign of the line charge: a
    negative line repels electrons and scatters far more than a positive
    one of the same size. Linear screening at zero temperature; the misfit
    paper finds nonlinear screening and the 77 K energy spread move the
    line charge read from a mobility by about 0.02 e/nm.

    This is scripts/run_line_exact.py of nitride-misfit-polarization
    v1.32.0 (T. M. Mahim et al., "Relaxed nitride interfaces measure the
    charge of misfit dislocations, not the polarization reference",
    Sec. S10), re-implemented; the tests check it against that code's
    archived results.
    """
    _check_positive(sheet_nm2=sheet_nm2, line_density_nm=line_density_nm,
                    mass=mass, eps_r=eps_r)
    if not math.isfinite(line_charge_e_per_nm):
        raise ValueError("line_charge_e_per_nm must be finite")
    if not (int(n_angle) == n_angle and n_angle >= 4):
        raise ValueError("n_angle must be an integer >= 4")
    if line_charge_e_per_nm == 0.0:
        return 0.0
    ns = sheet_nm2 * 1e18
    m = mass * M0
    kF = math.sqrt(2 * math.pi * ns)
    vF = HBAR * kF / m
    LA = line_density_nm * 1e9
    if born:
        lam = line_charge_e_per_nm * QE * 1e9
        nd = depletion_nm2 * 1e18

        def Rf(kp):
            return (m * lam * _screened_transform(2 * kp, ns, mass, eps_r, nd)
                    / (HBAR ** 2 * kp)) ** 2
    else:
        x, U = line_potential_energy(sheet_nm2, line_charge_e_per_nm, mass, eps_r,
                                     depletion_nm2, x_max_nm, n_x)

        def Rf(kp):
            return line_reflection(kp * 1e-9, x, U, mass)
    return _orientation_rate(kF, vF, LA, Rf, int(n_angle))


def mobility_from_rate(rate_per_s, mass):
    """Mobility (cm^2/Vs) e tau / m for a transport rate 1/tau (1/s)."""
    _check_positive(rate_per_s=rate_per_s, mass=mass)
    return QE / (mass * M0 * rate_per_s) * 1e4


def _exact_inverse(target, sheet_nm2, line_density_nm, mass, eps_r, repulsive,
                   lambda_max, n_scan, **kw):
    """Smallest |Lambda| whose exact rate reaches `target`, or inf."""
    sgn = -1.0 if repulsive else 1.0
    f = lambda L: line_scattering_rate_exact(sheet_nm2, sgn * L, line_density_nm,
                                             mass, eps_r, **kw) - target
    grid = np.linspace(0.0, lambda_max, n_scan + 1)
    prev_L, prev_v = 0.0, -target
    for L in grid[1:]:
        v = f(L)
        if v >= 0.0:
            a, fa, b, fb = prev_L, prev_v, L, v
            for _ in range(60):                     # Illinois regula falsi
                c = b - fb * (b - a) / (fb - fa)
                fc = f(c)
                if abs(fc) <= 1e-10 * target or abs(b - a) < 1e-9:
                    return float(c)
                if fc * fb < 0:
                    a, fa = b, fb
                else:
                    fa *= 0.5
                b, fb = c, fc
            return float(b)
        prev_L, prev_v = L, v
    return math.inf


def line_charge_mobility_bound(sheet_nm2, mobility_cm2Vs, line_density_nm,
                               mass, eps_r, method="exact", repulsive=True,
                               lambda_max=5.0, n_scan=20, **kw):
    """Largest |Lambda| (e/nm) the measured mobility allows if every
    scattering event came from the lines.

    method="exact" (the default since 0.43.0) treats each line exactly
    (`line_scattering_rate_exact`). Lines that reflect every electron give
    a finite rate, so if the measured mobility is at or below the mobility
    of fully reflecting lines, no line charge is excluded and the bound is
    math.inf. repulsive=True for negative lines (the case next to an
    electron gas under a film in tension); the answer is the smallest
    |Lambda| up to lambda_max whose rate reaches the measured one, found
    on a scan of n_scan steps and refined by regula falsi.

    method="born" gives the earlier Born result. The Born rate grows as
    Lambda^2 without limit; the misfit paper (Sec. S10) shows it is not
    valid for strong lines, so a Born bound is not a reliable limit.
    """
    if not (math.isfinite(mobility_cm2Vs) and mobility_cm2Vs > 0.0):
        raise ValueError("mobility_cm2Vs must be finite and positive")
    total = QE / (mass * M0) / (mobility_cm2Vs * 1e-4)
    if method == "born":
        unit = line_scattering_rate(sheet_nm2, 1.0, line_density_nm, mass, eps_r)
        return math.sqrt(total / unit)
    if method != "exact":
        raise ValueError("method must be 'exact' or 'born'")
    return _exact_inverse(total, sheet_nm2, line_density_nm, mass, eps_r,
                          repulsive, lambda_max, n_scan, **kw)


def line_charge_from_mobility_drop(mu_reference_cm2Vs, mu_relaxed_cm2Vs,
                                   sheet_nm2, line_density_nm, mass, eps_r,
                                   method="exact", repulsive=True,
                                   lambda_max=5.0, n_scan=20, **kw):
    """|Lambda| (e/nm) whose scattering, added to that of a reference sample
    (Matthiessen's rule), lowers the mobility to the relaxed sample's.

    method="exact" (the default since 0.43.0) or "born", as in
    `line_charge_mobility_bound`; math.inf if even fully reflecting lines
    cannot account for the drop.
    """
    if not (mu_reference_cm2Vs > mu_relaxed_cm2Vs > 0.0):
        raise ValueError("need mu_reference > mu_relaxed > 0")
    extra = QE / (mass * M0) * (1 / (mu_relaxed_cm2Vs * 1e-4)
                                - 1 / (mu_reference_cm2Vs * 1e-4))
    if method == "born":
        unit = line_scattering_rate(sheet_nm2, 1.0, line_density_nm, mass, eps_r)
        return math.sqrt(extra / unit)
    if method != "exact":
        raise ValueError("method must be 'exact' or 'born'")
    return _exact_inverse(extra, sheet_nm2, line_density_nm, mass, eps_r,
                          repulsive, lambda_max, n_scan, **kw)


# ------------------------------------------- electrons trapped on the lines
def trap_repulsion_energy(sheet_nm2, core_radius_nm, mass, eps_r,
                          depletion_nm2=0.0):
    """u (eV per e/nm): energy of one electron trapped on a line, per unit
    line charge, for a line in the interface plane screened by the sheet.

    phi(q) = lam / (2 eps q) [1 - (q_TF F(q)^2 / q) / (1 + q_TF G(q) / q)],
    averaged over a Gaussian core of radius r0 (factor exp(-q^2 r0^2 / 2)),
    u = (1/pi) int_0^inf phi(q) exp(-q^2 r0^2/2) dq for lam = 1 e/nm
    (scripts/run_trapped_limit.py of nitride-misfit-polarization v1.32.0;
    0.9 to 1.2 eV per e/nm for the relaxed Shen sample, r0 = 0.15 to 0.5 nm).
    """
    _check_positive(sheet_nm2=sheet_nm2, core_radius_nm=core_radius_nm,
                    mass=mass, eps_r=eps_r)
    ns = sheet_nm2 * 1e18
    m, eps = mass * M0, eps_r * EPS0
    b = _fang_howard_b(ns, mass, eps_r, depletion_nm2 * 1e18)
    qtf = m * QE ** 2 / (2 * math.pi * eps * HBAR ** 2)
    q = np.logspace(4, 12, 400001)
    F = (b / (b + q)) ** 3
    G = (8 * b ** 3 + 9 * b ** 2 * q + 3 * b * q ** 2) / (8 * (b + q) ** 3)
    lam = QE / 1e-9
    phi = lam / (2 * eps * q) * (1 - (qtf * F ** 2 / q) / (1 + qtf * G / q))
    r0 = core_radius_nm * 1e-9
    return float(_trapezoid(phi * np.exp(-(q * r0) ** 2 / 2), q) / math.pi)


def trap_depth_for_charge(trapped_e_per_nm, u_eV_per_e_per_nm, temperature_K,
                          site_spacing_nm):
    """Depth D (eV below the Fermi level, at zero line charge) a level on
    the line needs to hold q trapped electrons per nm (Read's picture):

        D = q u + k T ln[f / (1 - f)],   f = q d (occupied share of the
        sites, one per site spacing d).
    """
    _check_positive(trapped_e_per_nm=trapped_e_per_nm,
                    u_eV_per_e_per_nm=u_eV_per_e_per_nm,
                    temperature_K=temperature_K, site_spacing_nm=site_spacing_nm)
    f = trapped_e_per_nm * site_spacing_nm
    if not f < 1.0:
        raise ValueError("more trapped electrons than sites (q d >= 1)")
    return trapped_e_per_nm * u_eV_per_e_per_nm \
        + KB * temperature_K * math.log(f / (1.0 - f))


def trapped_charge_at_depth(depth_eV, u_eV_per_e_per_nm, temperature_K,
                            site_spacing_nm):
    """Inverse of `trap_depth_for_charge`: trapped electrons per nm (e/nm)
    for a level D below the Fermi level (D may be negative: above it)."""
    _check_positive(u_eV_per_e_per_nm=u_eV_per_e_per_nm,
                    temperature_K=temperature_K, site_spacing_nm=site_spacing_nm)
    if not math.isfinite(depth_eV):
        raise ValueError("depth_eV must be finite")
    lo, hi = 0.0, 1.0 / site_spacing_nm
    for _ in range(200):                        # D(q) increases with q
        mid = 0.5 * (lo + hi)
        if trap_depth_for_charge(mid, u_eV_per_e_per_nm, temperature_K,
                                 site_spacing_nm) < depth_eV:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gate_share_on_lines(sheet_nm2, line_density_nm, u_eV_per_e_per_nm, mass,
                        eps_r):
    """Largest share of the electrons a gate adds that go onto lines whose
    trapped charge follows the Fermi level.

    A gate changing the sheet density by dn moves the Fermi level against
    the band edge at the interface by dE = (pi hbar^2 / m + dE0/dn) dn,
    E0 = (9 pi hbar e^2 n / (8 eps sqrt(8 m)))^(2/3) the lowest level of the
    triangular well; trapped charge follows with dq = dE / u, so the share
    on the lines is L_A dq / (dn + L_A dq). For levels spread in energy
    dq/dE = 1/(u + 1/g) <= 1/u, so this is an upper limit; bound charge
    gives none. Returns (share, dE/dn in meV per 1e12 cm^-2).
    """
    _check_positive(sheet_nm2=sheet_nm2, line_density_nm=line_density_nm,
                    u_eV_per_e_per_nm=u_eV_per_e_per_nm, mass=mass, eps_r=eps_r)
    n = sheet_nm2 * 1e18
    m, eps = mass * M0, eps_r * EPS0
    C = 9 * math.pi * HBAR * QE ** 2 / (8 * eps * math.sqrt(8 * m))
    dE_dn = ((2.0 / 3.0) * C ** (2.0 / 3.0) * n ** (-1.0 / 3.0)
             + math.pi * HBAR ** 2 / m) / QE          # eV m^2
    dq_dn = dE_dn / u_eV_per_e_per_nm                # (e/nm) m^2
    a = line_density_nm * 1e9 * dq_dn * 1e9
    return a / (1 + a), dE_dn * 1e16 * 1e3
