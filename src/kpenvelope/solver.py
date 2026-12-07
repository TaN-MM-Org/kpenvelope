"""Eigen-solution of the assembled envelope Hamiltonian.

How the top states are found (new in v0.14.0). The assembled 6N x 6N
matrix is never changed, but it is diagonalized in independent pieces
whenever it falls apart into them, which is exact in exact arithmetic:

* At k_t = 0 (no in-plane momentum) the six components split into
  groups that no matrix element connects, for example (HH up),
  (HH down), (LH up, CH down) and (LH down, CH up) without strain.
  The groups are read off the zero pattern of the assembled matrix
  itself, so any strain or profile that couples them simply joins the
  groups. Each group is diagonalized on its own, as a real matrix when
  its elements are real. When the time-reversal partner of a group
  (components 1 <-> 4, 2 <-> 5, 3 <-> 6) gives exactly the same
  matrix, element for element, its eigenvalues and eigenvectors are
  reused, so the two members of a Kramers pair have bit-for-bit equal
  energies and come out in a fixed order: first the member that lives
  on the group holding the lowest component number.
* At k_t > 0 the Chuang-Chang block diagonalization (Phys. Rev. B 54,
  2491 (1996), the 3 x 3 "upper" and "lower" blocks of their Eq. (45))
  is applied: at in-plane angle phi = atan2(ky, kx), the operator
  Q = [[0, W], [W^H, 0]] with W = diag(-i e^{-3 i phi}, -i e^{i phi},
  i e^{-i phi}) commutes with every k-dependent block of every
  material, so the matrix splits into two 3N x 3N blocks
  (Q = +1 and Q = -1). The splitting is used only after checking that
  the coupling it neglects is at rounding level (at most 1e-14 times
  the largest matrix element); a strain that breaks in-plane isotropy
  makes the coupling large, and the full matrix is then diagonalized
  as before.
* Since v0.15.0 each of the two blocks is made real before it is
  diagonalized: one phase factor per component (the same at every grid
  point) turns it into a real symmetric matrix, whose diagonalization
  is about three times faster than that of the complex one. The phases
  are read off the block and accepted only if what is left of the
  imaginary part is at rounding level (at most 1e-14 times the largest
  element); otherwise the complex block is diagonalized as in v0.14.0.

Only the top states, by shift-invert Lanczos (new in v0.42.0, the
option ``method="sparse"`` of `solve_subbands`, `subband_energies` and
`top_eigenpairs`, or for every solve at once `set_eigensolver`). The
assembled matrix is banded: its finite differences couple only
neighboring grid points. A dense diagonalization finds all 6N states
at a cost that grows as N^3; the holes need only the top few. With
``"sparse"`` each piece above is handed to ARPACK's Lanczos method
(scipy.sparse.linalg.eigsh) in shift-invert mode about a shift just
above the top of its spectrum (its Gershgorin bound), which finds the
eigenvalues nearest the shift, the top ones, with one sparse LU
factorization of the banded matrix (cost growing about as N). Each
piece returns two states more than asked for, and every eigenpair is
checked by its residual |H x - E x| (at most 1e-9 of the largest
matrix element); a piece that fails the check, or is too small for the
method (fewer than 60 rows, or fewer than 4 times the states asked
for), is diagonalized densely instead. The energies agree with the
dense path to about 1e-13 eV but not bit for bit, so the default stays
``"dense"`` and every earlier result is unchanged.

The test suite checks the energies against the dense diagonalization
of the full matrix (the pre-0.14 path), and the real blocks against
the complex ones of v0.14.0, and the eigenvectors through the
projector onto each degenerate level, which does not depend on the
arbitrary basis inside a Kramers pair.
"""
from __future__ import annotations

import numpy as np

from .hamiltonian import assemble_hamiltonian, check_grid, check_n_states

# time reversal maps component c to _TR[c] (Chuang-Chang ordering:
# 1 <-> 4, 2 <-> 5, 3 <-> 6, counting from 0 here)
_TR = (3, 4, 5, 0, 1, 2)

# largest neglected U/L coupling, relative to the largest element
_SPLIT_TOL = 1e-14

# the eigensolver used when none is named (new in v0.42.0)
_DEFAULT = {"method": "dense"}
_METHODS = ("dense", "sparse")


def set_eigensolver(method: str = "dense") -> str:
    """Choose how every solve finds the top states, also inside the
    self-consistent loops and the other tools that call the solver (new
    in v0.42.0): "dense" (the default; all states, as in earlier
    versions) or "sparse" (shift-invert Lanczos for the top states only;
    see the module docstring). Returns the previous choice, so that it
    can be restored."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}; got "
                         f"{method!r}")
    if method == "sparse":
        _need_scipy()
    old = _DEFAULT["method"]
    _DEFAULT["method"] = method
    return old


def get_eigensolver() -> str:
    """The eigensolver in use when none is named (see
    `set_eigensolver`)."""
    return _DEFAULT["method"]


def _need_scipy():
    try:
        import scipy.sparse.linalg  # noqa: F401
    except ImportError:
        raise ImportError('method="sparse" needs SciPy (pip install '
                          '"kpenvelope[device]"); the default "dense" '
                          "needs only NumPy") from None


def _method(method):
    if method is None:
        method = _DEFAULT["method"]
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}; got "
                         f"{method!r}")
    if method == "sparse":
        _need_scipy()
    return method


def _top_sparse(M, top, vectors):
    """The top eigenpairs of a Hermitian matrix by shift-invert Lanczos
    (module docstring), descending; None when the matrix is too small
    for the method or an eigenpair fails its residual check."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    size = M.shape[0]
    k = top + 2
    if size < 60 or size < 4 * k:
        return None
    A = sp.csc_matrix(M)
    d = np.real(A.diagonal())
    rad = np.asarray(abs(A).sum(axis=1)).ravel() - np.abs(d)
    scale = float(np.abs(M).max())
    ub = float(np.max(d + rad))
    sigma = ub + 1e-3 * max(1.0, abs(ub), scale)
    # a fixed starting vector: the same matrix gives the same bits on
    # every call (ARPACK's own random start differs from call to call)
    v0 = np.random.default_rng(12345).standard_normal(size)
    if np.iscomplexobj(M):
        v0 = v0.astype(complex)
    try:
        w, v = eigsh(A, k=k, sigma=sigma, which="LM", tol=0.0, v0=v0)
    except Exception:                          # pragma: no cover
        return None
    res = np.abs(A @ v - v * w[None, :]).max(axis=0)
    if not np.all(np.isfinite(w)) or float(res.max()) > 1e-9 * max(scale,
                                                                   1e-300):
        return None
    order = np.argsort(-w, kind="stable")
    return w[order], (v[:, order] if vectors else None)


def _groups(H, n):
    """Connected groups of the six components: two components are in
    one group when any element of H joins them (at any grid points)."""
    nz = (H.reshape(n, 6, n, 6) != 0).any(axis=(0, 2))
    nz = nz | nz.T
    parent = list(range(6))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(6):
        for b in range(a + 1, 6):
            if nz[a, b]:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    out = {}
    for c in range(6):
        out.setdefault(find(c), []).append(c)
    return [out[r] for r in sorted(out)]


def _eig(M, vectors, top=None):
    # eigh also when only the eigenvalues are wanted: eigvalsh takes a
    # different LAPACK path whose eigenvalues differ in the last bits,
    # and the energies-only helpers must equal solve_subbands exactly
    if not np.iscomplexobj(M) or not M.imag.any():
        M = M.real
    if top is not None:                        # method="sparse"
        r = _top_sparse(M, top, True)
        if r is not None:
            return r[0], (r[1] if vectors else None)
    vals, vecs = np.linalg.eigh(M)
    return vals, (vecs if vectors else None)


def _split_groups(H, n, groups, vectors, top=None):
    """Diagonalize each component group on its own. Returns a list of
    (eigenvalues, eigenvectors or None, index array into the 6n
    space)."""
    done = {}
    pieces = []
    keys = {tuple(sorted(g)) for g in groups}
    for g in groups:
        key = tuple(sorted(g))
        if key in done:
            continue
        twin = [_TR[c] for c in g]
        tkey = tuple(sorted(twin))
        # the twin is listed right after its group, in the component
        # order time reversal maps it to, if it is a group of its own
        both = (g, twin) if (tkey != key and tkey in keys) else (g,)
        for comps in both:
            if tuple(sorted(comps)) in done:
                continue
            idx = (6 * np.arange(n)[:, None]
                   + np.asarray(comps)[None, :]).ravel()
            pieces.append(idx)
            done[tuple(sorted(comps))] = len(pieces) - 1
    results = []
    cache = []
    for idx in pieces:
        M = H[np.ix_(idx, idx)]
        hit = None
        for (M0, vals0, vecs0) in cache:
            if M0.shape == M.shape:
                if np.array_equal(M0, M):
                    hit = (vals0, vecs0)
                    break
                if np.array_equal(np.conj(M0), M):
                    hit = (vals0, None if vecs0 is None else np.conj(vecs0))
                    break
        if hit is None:
            vals, vecs = _eig(M, vectors, top)
            cache.append((M, vals, vecs))
        else:
            vals, vecs = hit
        results.append((vals, vecs, idx))
    return results


def _omega(kx, ky):
    phi = np.arctan2(ky, kx)
    return np.array([-1j * np.exp(-3j * phi), -1j * np.exp(1j * phi),
                     1j * np.exp(-1j * phi)])


def _split_upper_lower(H, n, kx, ky):
    """The Chuang-Chang upper and lower blocks (3n x 3n each) and the
    largest element of the coupling between them."""
    w = _omega(kx, ky)
    H4 = H.reshape(n, 2, 3, n, 2, 3)
    aa, ab = H4[:, 0, :, :, 0, :], H4[:, 0, :, :, 1, :]
    ba, bb = H4[:, 1, :, :, 0, :], H4[:, 1, :, :, 1, :]
    wl = w[None, :, None, None]
    wr = np.conj(w)[None, None, None, :]
    p = ab * wr
    q = wl * ba
    r = wl * bb * wr
    up = 0.5 * (aa + p + q + r)
    lo = 0.5 * (aa - p - q + r)
    coupling = float(np.abs(0.5 * (aa - p + q - r)).max())
    up = up.reshape(3 * n, 3 * n)
    lo = lo.reshape(3 * n, 3 * n)
    up = 0.5 * (up + up.conj().T)
    lo = 0.5 * (lo + lo.conj().T)
    return up, lo, coupling, w


def _real_gauge(M, n):
    """Diagonal phases that make a Chuang-Chang block real (new in
    v0.15.0). Returns (d, R) with M = diag(d) R diag(d)^H and R real
    symmetric up to rounding, or None when no such phases exist.

    One phase per component (the same at every grid point) is read off
    the largest element of each coupling between two components; the
    result is accepted only if the imaginary part left over is at
    rounding level (at most _SPLIT_TOL times the largest element), so
    a block that cannot be made real is never treated as real."""
    B = M.reshape(n, 3, n, 3)
    scale = float(np.abs(M).max())
    if scale == 0.0:
        return None
    chi = [0.0, None, None]
    for _ in range(2):
        for a in range(3):
            for b in range(3):
                if a == b or chi[a] is None or chi[b] is not None:
                    continue
                blk = B[:, a, :, b]
                mag = np.abs(blk)
                k = int(np.argmax(mag))
                if mag.flat[k] > 0.0:
                    # e^{-i chi_a} M_ab e^{i chi_b} real
                    chi[b] = chi[a] - float(np.angle(blk.flat[k]))
    chi = [0.0 if c is None else c for c in chi]
    d = np.tile(np.exp(1j * np.asarray(chi)), n)
    Mg = (np.conj(d)[:, None] * M) * d[None, :]
    if float(np.abs(Mg.imag).max()) > _SPLIT_TOL * scale:
        return None
    return d, Mg.real


def _eig_block(M, n, vectors, top=None):
    """Eigenpairs of one Chuang-Chang block: as a real symmetric
    matrix after the diagonal phase change of `_real_gauge` when one
    exists (about three times faster than the complex
    diagonalization; new in v0.15.0), otherwise as before."""
    g = _real_gauge(M, n)
    if g is not None:
        d, R = g
        r = _top_sparse(R, top, True) if top is not None else None
        if r is not None:
            vals, vecs = r
        else:
            vals, vecs = np.linalg.eigh(R)
        return vals, (d[:, None] * vecs if vectors else None)
    return _eig(M, vectors, top)


def top_eigenpairs(H, n: int, n_states: int, kx: float = 0.0,
                   ky: float = 0.0, vectors: bool = True,
                   method: str | None = None) -> tuple:
    """The n_states highest eigenvalues (descending) of the assembled
    6n x 6n Hermitian matrix H, and, with ``vectors``, their
    eigenvectors as the columns of a (6n, n_states) array.

    Exact block structure is used where it exists (module docstring);
    otherwise this is the dense diagonalization of earlier versions.
    method : "dense", "sparse" or None (the choice of `set_eigensolver`;
        new in v0.42.0, see the module docstring).
    """
    top = n_states if _method(method) == "sparse" else None
    groups = _groups(H, n)
    if len(groups) > 1:
        res = _split_groups(H, n, groups, vectors, top)
        vals = np.concatenate([r[0] for r in res])
        order = np.argsort(-vals, kind="stable")[:n_states]
        if not vectors:
            return vals[order], None
        out = np.zeros((6 * n, order.size),
                       dtype=complex)
        starts = np.cumsum([0] + [r[0].size for r in res])
        for col, o in enumerate(order):
            k = int(np.searchsorted(starts, o, side="right") - 1)
            vals_k, vecs_k, idx = res[k]
            out[idx, col] = vecs_k[:, o - starts[k]]
        return vals[order], out
    if kx != 0.0 or ky != 0.0:
        up, lo, coupling, w = _split_upper_lower(H, n, kx, ky)
        if coupling <= _SPLIT_TOL * float(np.abs(H).max()):
            vu, xu = _eig_block(up, n, vectors, top)
            vl, xl = _eig_block(lo, n, vectors, top)
            vals = np.concatenate([vu, vl])
            order = np.argsort(-vals, kind="stable")[:n_states]
            if not vectors:
                return vals[order], None
            out = np.zeros((n, 6, order.size), dtype=complex)
            s = 1.0 / np.sqrt(2.0)
            for col, o in enumerate(order):
                if o < vu.size:
                    u, sign = xu[:, o].reshape(n, 3), 1.0
                else:
                    u, sign = xl[:, o - vu.size].reshape(n, 3), -1.0
                out[:, :3, col] = s * u
                out[:, 3:, col] = sign * s * np.conj(w)[None, :] * u
            return vals[order], out.reshape(6 * n, order.size)
    if top is not None:
        r = _top_sparse(H, top, vectors)
        if r is not None:
            vals, vecs = r
            return vals[:n_states], (vecs[:, :n_states] if vectors
                                     else None)
    # dense: exactly the path of earlier versions
    vals, vecs = np.linalg.eigh(H)
    order = np.argsort(vals)[::-1][:n_states]
    return vals[order], (vecs[:, order] if vectors else None)


def envelopes_from_vectors(vecs, n, dz):
    """(6n, m) eigenvectors -> (m, 6, n) envelopes normalized so that
    sum_m integral |F_m|^2 dz = 1.

    The squared norm is summed from the real and imaginary parts,
    re^2 + im^2 (new in v0.16.0). Before, it was summed from
    numpy.abs(v)^2. On NumPy 1.22 with AVX-512 the absolute value of a
    complex array has two inner loops (a vector loop and the scalar
    hypot) that can differ in the last bit, and which one runs depends
    on the stride of the array and on where the allocator places the
    result. The same eigenvector could then be normalized differently
    in two calls, by about 1e-16 (the cause of a test that failed now
    and then in the oldest-dependencies CI job). Squares and sums give
    the same bits on every code path."""
    m = vecs.shape[1]
    envelopes = np.empty((m, 6, n), dtype=complex)
    for j in range(m):
        v = vecs[:, j].reshape(n, 6).T  # (6, N)
        norm = np.sqrt((v.real ** 2 + v.imag ** 2).sum() * dz)
        envelopes[j] = v / norm
    return envelopes


def solve_subbands(p, z, kx: float = 0.0, ky: float = 0.0,
                   potential=None, n_states: int = 8,
                   strain=None, method: str | None = None) -> tuple:
    """Solve for the top valence states (the ones holes occupy).

    Returns (energies, envelopes):
      energies : (n_states,) eV, sorted descending (highest first).
      envelopes : (n_states, 6, N) complex envelope functions, normalized
          such that sum_m integral |F_m|^2 dz = 1.
    strain : optional symmetric 3 x 3 tensor, passed to the assembly
        (requires cited D1..D6 on the parameter set).
    method : "dense" (all states), "sparse" (shift-invert Lanczos for
        the top states, much faster on fine grids; new in v0.42.0) or
        None, the choice of `set_eigensolver` ("dense" unless changed).

    Since v0.14.0 the matrix is diagonalized in exact independent blocks
    where it has them (see the module docstring): the energies agree
    with the full diagonalization of earlier versions to rounding
    (1e-12 eV is asserted in the tests), several times faster. At
    k_t = 0 the two members of each Kramers pair now have exactly equal
    energies, and each lies on one spin group (the first on the group
    with the lowest component number), on every computer. Which
    combination of a pair you get is a convention, as before: only
    quantities summed over a pair are fixed by the physics.
    """
    z = check_grid(z)
    n_states = check_n_states(n_states, z.size)
    H = assemble_hamiltonian(p, z, kx, ky, potential, strain=strain)
    # method passed only when named, so that code replacing
    # top_eigenpairs with a function of the earlier signature still works
    kw = {} if method is None else {"method": method}
    vals, vecs = top_eigenpairs(H, z.size, n_states, kx, ky, **kw)
    return vals, envelopes_from_vectors(vecs, z.size, z[1] - z[0])


def subband_energies(p, z, kx: float = 0.0, ky: float = 0.0,
                     potential=None, n_states: int = 8,
                     strain=None, method: str | None = None) -> np.ndarray:
    """The energies of `solve_subbands` (bit for bit, with the same
    `method`) without building the envelopes (new in v0.14.0).
    Descending, eV."""
    z = check_grid(z)
    n_states = check_n_states(n_states, z.size)
    H = assemble_hamiltonian(p, z, kx, ky, potential, strain=strain)
    kw = {} if method is None else {"method": method}
    return top_eigenpairs(H, z.size, n_states, kx, ky, vectors=False,
                          **kw)[0]
