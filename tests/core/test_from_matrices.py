"""Tests for ElecData.from_matrices (orbital matrices of a tight-binding code) and the non-JDFTx ElecData path.

A water-like system with random but valid matrices: S symmetric positive definite with unit diagonal, H symmetric, bands
from the generalized eigenproblem H c = S c e, the lowest 4 of 6 filled.
"""

import numpy as np
import pytest
import scipy.linalg as sl
from pymatgen.core import Lattice, Structure

from crawfish.core.elecdata import ElecData
from crawfish.funcs.pcohp import get_ipcohp

LABELS = {"H": ["s"], "O": ["s", "py", "pz", "px"]}


def _water(species=("H", "H", "O")):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6)) * 0.15
    s = np.eye(6) + (a + a.T) / 2
    s = s / np.sqrt(np.outer(np.diag(s), np.diag(s)))
    h = rng.normal(size=(6, 6))
    h = (h + h.T) / 2
    e, c = sl.eigh(h, s)
    occ = (np.arange(6) < 4).astype(float)
    xyz = {"H": [[0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]], "O": [[0.0, 0.0, 0.0]]}
    coords = [xyz["H"][0], xyz["H"][1], xyz["O"][0]] if species == ("H", "H", "O") else [xyz["H"][0], xyz["O"][0], xyz["H"][1]]
    st = Structure(Lattice.cubic(10.0), list(species), np.array(coords) + 5.0, coords_are_cartesian=True)
    return st, s, h, c, e, occ


def _edata(**kw):
    st, s, h, c, e, occ = _water()
    return ElecData.from_matrices(st, LABELS, s[None], h[None], c[None], e[None], occ[None], **kw), (s, h, c, e, occ)


def test_as_empty_is_non_jdftx():
    edata = ElecData.as_empty()
    assert not edata.jdftx and edata.cache_dir.parent == edata.calc_dir


def test_bare_basis_reproduces_the_input_matrices():
    edata, (s, h, c, e, occ) = _edata()
    edata.los_orbs = False  # also runs alloc_elec_data on non-JDFTx data
    assert edata.ao_matrices_used
    np.testing.assert_allclose(edata.h_t_uv[0], h, atol=2e-5)
    np.testing.assert_allclose(edata.s_t_uv[0], s, atol=2e-5)
    np.testing.assert_allclose(edata.d_t_uv[0], (c * occ) @ c.T, atol=2e-5)


def test_lowdin_basis_and_ipcohp():
    edata, (s, h, c, e, occ) = _edata()
    x = sl.fractional_matrix_power(s, -0.5).real
    np.testing.assert_allclose(edata.h_t_uv[0], x @ h @ x, atol=2e-5)
    np.testing.assert_allclose(edata.s_t_uv[0], np.eye(6), atol=2e-5)
    # ipCOHP(O, both H) = sum_t w_t sum_{u in O, v in H} d_uv h_vu, with d the Löwdin density matrix
    xi = sl.fractional_matrix_power(s, 0.5).real
    d = xi @ (c * occ) @ c.T @ xi
    o, hs = [2, 3, 4, 5], [0, 1]
    expected = 2 * np.sum(d[np.ix_(o, hs)] * (x @ h @ x)[np.ix_(o, hs)])
    _, ip = get_ipcohp(edata, idcs1=[2], idcs2=[0, 1], use_cache=False)
    assert np.ravel(ip)[-1] == pytest.approx(expected, abs=1e-4)


def test_rejects_hamiltonian_of_other_bands():
    st, s, h, c, e, occ = _water()
    with pytest.raises(ValueError, match="h c != s c"):
        ElecData.from_matrices(st, LABELS, s[None], h[None] + 0.1 * s[None], c[None], e[None], occ[None])


def test_rejects_non_contiguous_species():
    st, s, h, c, e, occ = _water(species=("H", "O", "H"))
    with pytest.raises(ValueError, match="contiguous"):
        ElecData.from_matrices(st, LABELS, s[None], h[None], c[None], e[None], occ[None])
