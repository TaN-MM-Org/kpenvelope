"""Tests for 0.42.0: the top states by shift-invert Lanczos
(`method="sparse"`, `set_eigensolver`)."""
import numpy as np
import pytest

import kpenvelope

pytest.importorskip("scipy")

from kpenvelope import (gan_rinke2008, get_eigensolver, set_eigensolver,  # noqa: E402
                        solve_subbands, subband_energies)
from kpenvelope.solver import top_eigenpairs  # noqa: E402


def _projector_error(z, E, Fa, Fb):
    """Largest difference of the projectors onto each level (a Kramers
    pair or a single state), which do not depend on the basis inside a
    degenerate level."""
    dz = z[1] - z[0]
    err, i = 0.0, 0
    while i < E.size:
        j = i + 1
        while j < E.size and abs(E[j] - E[i]) < 1e-9:
            j += 1
        if j < E.size or i == 0:
            idx = list(range(i, j))
            Pa = Fa[idx].reshape(len(idx), -1)
            Pb = Fb[idx].reshape(len(idx), -1)
            err = max(err, float(np.abs(Pa.T @ Pa.conj()
                                        - Pb.T @ Pb.conj()).max() * dz))
        i = j
    return err


@pytest.mark.parametrize("n", [101, 401])
@pytest.mark.parametrize("k", [(0.0, 0.0), (0.3, 0.1)])
def test_sparse_equals_dense(n, k):
    p = gan_rinke2008()
    z = np.linspace(0.0, 20.0, n)
    v = 0.03 * z
    Ed, Fd = solve_subbands(p, z, *k, potential=v, n_states=8)
    Es, Fs = solve_subbands(p, z, *k, potential=v, n_states=8,
                            method="sparse")
    assert np.max(np.abs(Ed - Es)) < 1e-11
    # the last state may be the first of a pair whose partner was not
    # asked for; compare the projectors of the complete levels
    assert _projector_error(z, Ed[:6], Fd[:6], Fs[:6]) < 1e-9
    E2 = subband_energies(p, z, *k, potential=v, n_states=8,
                          method="sparse")
    assert np.array_equal(E2, Es)               # bit for bit
    Es2, _ = solve_subbands(p, z, *k, potential=v, n_states=8,
                            method="sparse")
    assert np.array_equal(Es2, Es)              # the same on every call


def test_unstructured_matrix_takes_the_full_path():
    """A random banded Hermitian matrix with no block structure: the
    sparse path on the whole matrix, against numpy's eigh."""
    rng = np.random.default_rng(1)
    n = 80
    N = 6 * n
    H = np.zeros((N, N), complex)
    for d in range(0, 9):
        band = rng.normal(size=N - d) + 1j * rng.normal(size=N - d)
        H += np.diag(band, -d)
    H = H + H.conj().T
    vals, vecs = top_eigenpairs(H, n, 5, method="sparse")
    ref = np.sort(np.linalg.eigvalsh(H))[::-1][:5]
    assert np.max(np.abs(vals - ref)) < 1e-10
    assert np.abs(H @ vecs - vecs * vals).max() < 1e-9


def test_small_pieces_fall_back_to_dense():
    p = gan_rinke2008()
    z = np.linspace(0.0, 5.0, 11)               # pieces of 11 to 33 rows
    Ed, _ = solve_subbands(p, z, n_states=4)
    Es, _ = solve_subbands(p, z, n_states=4, method="sparse")
    assert np.array_equal(Ed, Es)


def test_global_choice():
    p = gan_rinke2008()
    z = np.linspace(0.0, 20.0, 201)
    assert get_eigensolver() == "dense"
    ref = subband_energies(p, z, n_states=4, method="sparse")
    old = set_eigensolver("sparse")
    try:
        assert old == "dense" and get_eigensolver() == "sparse"
        assert np.array_equal(subband_energies(p, z, n_states=4), ref)
    finally:
        set_eigensolver(old)
    assert get_eigensolver() == "dense"
    with pytest.raises(ValueError, match="method"):
        set_eigensolver("lanczos")
    with pytest.raises(ValueError, match="method"):
        solve_subbands(p, z, method="arpack")
    # the version itself is checked against pyproject.toml in test_v013
    assert tuple(map(int, kpenvelope.__version__.split("."))) >= (0, 42, 0)
