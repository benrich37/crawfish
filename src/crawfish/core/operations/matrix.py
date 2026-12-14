r"""Module for common matrix operations.

Module for common methods yielding matrices/tensors
r"""

from __future__ import annotations
import numpy as np
from numba import jit
from crawfish.utils.typing import REAL_DTYPE, COMPLEX_DTYPE


def get_s_tj_uu(proj_tju: np.ndarray[COMPLEX_DTYPE]) -> np.ndarray[REAL_DTYPE]:
    r"""Get the legacy (pre-F2, unsigned) overlap tensor S_{t,j,u,v} = (Re[T_{t,j,u}^* T_{t,j,v}])^2.

    The real part of the projection product is taken first and then squared, so the tensor carries no sign
    (README, "Legacy formalism"). Kept as a test reference for `get_h_p_s_t_uu_and_uu`.

    Parameters
    ----------
    proj_tju : np.ndarray
        The projection tensor T_{t,j,u} = <u | O | \psi_{t,j}>
    r"""
    t, j, u = np.shape(proj_tju)
    s_tj_uu = np.zeros([t, j, u, u], dtype=COMPLEX_DTYPE)
    s_tj_uu = get_overlap_tjuv(proj_tju)
    s_tj_uu = np.abs(s_tj_uu) ** 2
    s_tj_uu = np.array(np.real(s_tj_uu), dtype=REAL_DTYPE)
    return s_tj_uu


def get_p_tj_uu(
    s_tj_uu: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    sys_consistent: bool = True,
) -> np.ndarray[REAL_DTYPE]:
    r"""Get the legacy (pre-F2, unsigned) population tensor P_{t,j,u,v} = S_{t,j,u,v} occ_{t,j} w_{t}.

    With sys_consistent=True (ElecData.p_uu_consistent), each band's S is first divided by sum_{u,v} S_{t,j,u,v},
    so that sum_{u,v} P_{t,j,u,v} = occ_{t,j} * wk_{t}. Kept as a test reference (README, "Legacy formalism").

    Parameters
    ----------
    s_tj_uu : np.ndarray
        The legacy overlap tensor S_{t,j,u,v} = (Re[T_{t,j,u}^* T_{t,j,v}])^2 from `get_s_tj_uu`
    occ_tj : np.ndarray
        The occupations f_{t,j}
    wk_t : np.ndarray
        The k-point weights w_{t}
    r"""
    t, j, u, _ = np.shape(s_tj_uu)
    p_tj_uu = np.zeros([t, j, u, u], dtype=REAL_DTYPE)
    if sys_consistent:
        p_tj_uu = get_p_tj_uu_sys_consistent(p_tj_uu, occ_tj, wk_t, s_tj_uu)
    else:
        p_tj_uu = get_p_tj_uu_direct(p_tj_uu, occ_tj, wk_t, s_tj_uu)
    return p_tj_uu

def get_p_tj_uu_sys_consistent(
    p_tj_uu: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    s_tj_uu: np.ndarray[REAL_DTYPE],
    ):
    _t, _j, _u, _ = np.shape(p_tj_uu)
    for t in range(_t):
        for j in range(_j):
            p_tj_uu[t, j, :, :] = np.abs(s_tj_uu[t, j, :, :]) * (
                occ_tj[t, j] * wk_t[t] / np.sum(np.abs(s_tj_uu[t, j, :, :]), axis=(0, 1))
            )
    return p_tj_uu


def get_p_tj_uu_direct(
    p_tj_uu: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    s_tj_uu: np.ndarray[REAL_DTYPE],
    ):
    p_tj_uu += (occ_tj[:, :, np.newaxis, np.newaxis] * wk_t[:, np.newaxis, np.newaxis, np.newaxis]) * np.abs(
            s_tj_uu
        )
    return p_tj_uu



def get_h_tj_uu(p_tj_uu: np.ndarray[REAL_DTYPE], e_tj: np.ndarray[REAL_DTYPE]) -> np.ndarray[REAL_DTYPE]:
    r"""Get the Hamiltonian tensor H_{t,j,u,u} = P_{t,j,u,u} * E_{t,j}.

    Get the Hamiltonian tensor H_{t,j,u,u} = P_{t,j,u,u} * E_{t,j}.
    Assumes P_{t,j,u,u} is created with electron count preserved for each state/band (j/t).

    Parameters
    ----------
    p_tj_uu : np.ndarray
        The projected density of states tensor P_{t,j,u,u} = Sum_{u} |T_{t,j,u}|^2 w_{t}
    e_tj : np.ndarray
        The planewave eigenvalue tensor E_{t,j} = <\phi_{t,j} | \hat{H} | \phi_{t,j}>
    r"""
    t, j, u, _ = np.shape(p_tj_uu)
    h_tj_uu = np.zeros([t, j, u, u], dtype=REAL_DTYPE)
    h_tj_uu = get_h_tj_uu_helper(h_tj_uu, p_tj_uu, e_tj)
    return h_tj_uu

@jit(nopython=True)
def get_h_tj_uu_helper(h_tj_uu, p_tj_uu, e_tj):
    h_tj_uu += p_tj_uu
    _t, _j = np.shape(e_tj)
    for t in range(_t):
        for j in range(_j):
            h_tj_uu[t, j, :, :] *= e_tj[t, j]
    return h_tj_uu


def get_h_tj_uu_p_tj_uu_s_tj_uu(
    proj_tju: np.ndarray[COMPLEX_DTYPE],
    e_tj: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    p_sc: bool = True,
    norm_eigs_for_h: bool = True,
    mu: float | None = None
):
    r"""Get the Hamiltonian, Population, and Overlap band/state tensors.

    Parameters
    ----------
    proj_tju : np.ndarray
        The projection tensor T_{t,j,u} = <\phi_{t,j} | u>
    e_tj : np.ndarray
        The planewave eigenvalue tensor E_{t,j} = <\phi_{t,j} | \hat{H} | \phi_{t,j}>
    occ_tj : np.ndarray
        The occupation tensor occ_{t,j} = <\phi_{t,j} | \phi_{t,j}>
    wk_t : np.ndarray
        The k-point weights w_{t}
    r"""
    s_tj_uu = get_s_tj_uu(proj_tju)
    p_tj_uu = get_p_tj_uu(s_tj_uu, occ_tj, wk_t, sys_consistent=p_sc)
    if norm_eigs_for_h:
        h_tj_uu = get_h_tj_uu(p_tj_uu, e_tj - mu)
    else:
        h_tj_uu = get_h_tj_uu(p_tj_uu, e_tj)
    return h_tj_uu, p_tj_uu, s_tj_uu

def get_h_t_uu_p_t_uu_s_t_uu(
    proj_tju: np.ndarray[COMPLEX_DTYPE],
    e_tj: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    p_sc: bool = True,
    norm_eigs_for_h: bool = True,
    mu: float | None = None
):
    r"""Get the Hamiltonian, Population, and Overlap state tensors.

    Parameters
    ----------
    proj_tju : np.ndarray
        The projection tensor T_{t,j,u} = <\phi_{t,j} | u>
    e_tj : np.ndarray
        The planewave eigenvalue tensor E_{t,j} = <\phi_{t,j} | \hat{H} | \phi_{t,j}>
    occ_tj : np.ndarray
        The occupation tensor occ_{t,j} = <\phi_{t,j} | \phi_{t,j}>
    wk_t : np.ndarray
        The k-point weights w_{t}
    r"""
    h_t_uu, p_t_uu, s_t_uu, _, _, _ = get_h_p_s_t_uu_and_uu(
        proj_tju, e_tj, occ_tj, wk_t, p_sc=p_sc, mu=mu, norm_eigs_for_h=norm_eigs_for_h
    )
    return h_t_uu, p_t_uu, s_t_uu

def get_h_uu_p_uu_s_uu(
    proj_tju: np.ndarray[COMPLEX_DTYPE],
    e_tj: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    p_sc: bool = True,
    norm_eigs_for_h: bool = True,
    mu: float | None = None
):
    r"""Get the Hamiltonian, Population, and Overlap matrices.

    Get the Hamiltonian tensor H_{u,u} = Sum_{t,j} P_{t,j,u,u} * E_{t,j}.
    Assumes P_{t,j,u,u} is created with electron count preserved for each state/band (j/t).

    Parameters
    ----------
    proj_tju : np.ndarray
        The projection tensor T_{t,j,u} = <\phi_{t,j} | u>
    e_tj : np.ndarray
        The planewave eigenvalue tensor E_{t,j} = <\phi_{t,j} | \hat{H} | \phi_{t,j}>
    occ_tj : np.ndarray
        The occupation tensor occ_{t,j} = <\phi_{t,j} | \phi_{t,j}>
    wk_t : np.ndarray
        The k-point weights w_{t}
    r"""
    _, _, _, h_uu, p_uu, s_uu = get_h_p_s_t_uu_and_uu(
        proj_tju, e_tj, occ_tj, wk_t, p_sc=p_sc, norm_eigs_for_h=norm_eigs_for_h, mu=mu
    )
    return h_uu, p_uu, s_uu


def get_h_p_s_t_uu_and_uu(
    proj_tju: np.ndarray[COMPLEX_DTYPE],
    e_tj: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    p_sc: bool = True,
    norm_eigs_for_h: bool = True,
    mu: float | None = None
):
    r"""Get the state-resolved and total Hamiltonian, Population, and Overlap matrices in one pass.

    Legacy (pre-F2) construction, used only when ElecData.legacy_matrices is True. These matrices are built from
    squares of Re[T*_u T_v], so they carry no sign (notes/theory_audit.md, finding F2). The signed replacements are
    `get_coef_tju` and `get_h_s_d_t_uv`.

    Equivalent to summing the output of `get_h_tj_uu_p_tj_uu_s_tj_uu` over j (for the *_t_uu matrices)
    and over t and j (for the *_uu matrices), but without ever building the (t, j, u, u) tensors.
    Peak memory is the three (t, u, u) outputs plus O(u^2) scratch.

    Parameters
    ----------
    proj_tju : np.ndarray
        The projection tensor T_{t,j,u} = <\phi_{t,j} | u>
    e_tj : np.ndarray
        The planewave eigenvalue tensor E_{t,j} = <\phi_{t,j} | \hat{H} | \phi_{t,j}>
    occ_tj : np.ndarray
        The occupation tensor occ_{t,j} = <\phi_{t,j} | \phi_{t,j}>
    wk_t : np.ndarray
        The k-point weights w_{t}
    r"""
    t, _, u = np.shape(proj_tju)
    if norm_eigs_for_h:
        e_tj = e_tj - mu
    h_t_uu = np.zeros([t, u, u], dtype=REAL_DTYPE)
    p_t_uu = np.zeros([t, u, u], dtype=REAL_DTYPE)
    s_t_uu = np.zeros([t, u, u], dtype=REAL_DTYPE)
    h_uu = np.zeros([u, u], dtype=REAL_DTYPE)
    p_uu = np.zeros([u, u], dtype=REAL_DTYPE)
    s_uu = np.zeros([u, u], dtype=REAL_DTYPE)
    _get_h_p_s_t_uu_and_uu_jit(h_t_uu, p_t_uu, s_t_uu, h_uu, p_uu, s_uu, proj_tju, e_tj, occ_tj, wk_t, p_sc)
    return h_t_uu, p_t_uu, s_t_uu, h_uu, p_uu, s_uu


# error_model="numpy" so a band with zero projections gives nan (as the numpy version does) instead of raising
@jit(nopython=True, error_model="numpy")
def _get_h_p_s_t_uu_and_uu_jit(h_t_uu, p_t_uu, s_t_uu, h_uu, p_uu, s_uu, proj_tju, e_tj, occ_tj, wk_t, p_sc):
    _t, _j, _u = np.shape(proj_tju)
    s_tj_uu = np.zeros((_u, _u), dtype=REAL_DTYPE)
    h_acc_uu = np.zeros((_u, _u), dtype=REAL_DTYPE)
    p_acc_uu = np.zeros((_u, _u), dtype=REAL_DTYPE)
    s_acc_uu = np.zeros((_u, _u), dtype=REAL_DTYPE)
    for t in range(_t):
        h_acc_uu[:, :] = 0.0
        p_acc_uu[:, :] = 0.0
        s_acc_uu[:, :] = 0.0
        for j in range(_j):
            # Only the upper triangle is filled and accumulated - s_tj_uu is symmetric
            s_sum = REAL_DTYPE(0)
            for u in range(_u):
                for v in range(u, _u):
                    # Matches get_s_tj_uu: the real part of the overlap is taken before squaring
                    x = REAL_DTYPE((np.conj(proj_tju[t, j, u]) * proj_tju[t, j, v]).real)
                    s_tj_uu[u, v] = x * x
                    s_sum += s_tj_uu[u, v] if u == v else REAL_DTYPE(2) * s_tj_uu[u, v]
            p_coef = REAL_DTYPE(occ_tj[t, j]) * REAL_DTYPE(wk_t[t])
            if p_sc:
                p_coef /= s_sum
            h_coef = p_coef * REAL_DTYPE(e_tj[t, j])
            for u in range(_u):
                for v in range(u, _u):
                    s_acc_uu[u, v] += s_tj_uu[u, v]
                    p_acc_uu[u, v] += p_coef * s_tj_uu[u, v]
                    h_acc_uu[u, v] += h_coef * s_tj_uu[u, v]
        for u in range(_u):
            for v in range(u, _u):
                h_t_uu[t, u, v] = h_acc_uu[u, v]
                h_t_uu[t, v, u] = h_acc_uu[u, v]
                p_t_uu[t, u, v] = p_acc_uu[u, v]
                p_t_uu[t, v, u] = p_acc_uu[u, v]
                s_t_uu[t, u, v] = s_acc_uu[u, v]
                s_t_uu[t, v, u] = s_acc_uu[u, v]
                h_uu[u, v] += h_acc_uu[u, v]
                p_uu[u, v] += p_acc_uu[u, v]
                s_uu[u, v] += s_acc_uu[u, v]
    for u in range(_u):
        for v in range(u + 1, _u):
            h_uu[v, u] = h_uu[u, v]
            p_uu[v, u] = p_uu[u, v]
            s_uu[v, u] = s_uu[u, v]


def _get_gen_tj_coef_uu(
    proj_tju: np.ndarray[COMPLEX_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    coef_uu: np.ndarray[REAL_DTYPE],
    orbs_u: list[int],
    orbs_v: list[int],
) -> np.ndarray:
    r"""Get gen_{t,j} = Sum_{u!=v} coef_{u,v} w_{t} Re(T_{t,j,u}^* T_{t,j,v}).

    Legacy (pre-F2) weight kernel, used only when ElecData.legacy_matrices is True. See `_get_gen_tj_coef_tuv`.

    Computes only the requested (u, v) overlaps directly from the projections, so the
    (t, j, u, u) weighted overlap tensor is never built.
    r"""
    t, j, _ = np.shape(proj_tju)
    gen_tj = np.zeros([t, j], dtype=REAL_DTYPE)
    _get_gen_tj_coef_uu_jit(
        gen_tj, coef_uu, proj_tju, wk_t, np.asarray(orbs_u, dtype=np.int64), np.asarray(orbs_v, dtype=np.int64)
    )
    return gen_tj


@jit(nopython=True)
def _get_gen_tj_coef_uu_jit(gen_tj, coef_uu, proj_tju, wk_t, orbs_u, orbs_v):
    _t, _j, _ = np.shape(proj_tju)
    for t in range(_t):
        for j in range(_j):
            val = REAL_DTYPE(0)
            for u in orbs_u:
                for v in orbs_v:
                    if not u == v:
                        val += REAL_DTYPE(coef_uu[u, v]) * REAL_DTYPE((np.conj(proj_tju[t, j, u]) * proj_tju[t, j, v]).real)
            gen_tj[t, j] += val * REAL_DTYPE(wk_t[t])


def get_weighted_overlap_tjuv(proj_tju, wk_t):
    """Get the full (t, j, u, u) weighted overlap tensor.

    Not used by the spectrum functions (which compute only the overlaps they need via
    `_get_gen_tj_coef_uu`/`_get_gen_tj_coef_tuu`) as its size is nstates*nbands*nproj^2.
    """
    t, j, u = np.shape(proj_tju)
    wk_cw_tj_uu = np.zeros([t, j, u, u], dtype=COMPLEX_DTYPE)
    return np.array(np.real(_get_weighted_overlap_tjuv_jit(wk_cw_tj_uu, proj_tju, wk_t)), dtype=REAL_DTYPE)


@jit(nopython=True)
def _get_weighted_overlap_tjuv_jit(wk_cw_tj_uv, proj_tju, wk_t):
    _t, _j, _u = np.shape(proj_tju)
    for t in range(_t):
        for j in range(_j):
            for u in range(_u):
                for v in range(u, _u):
                    val = np.conj(proj_tju[t, j, u]) * proj_tju[t, j, v] * wk_t[t]
                    wk_cw_tj_uv[t, j, u, v] = val
                    wk_cw_tj_uv[t, j, v, u] = np.conj(val)
    return wk_cw_tj_uv

def get_overlap_tjuv(proj_tju):
    t, j, u = np.shape(proj_tju)
    wk_cw_tj_uu = np.zeros([t, j, u, u], dtype=COMPLEX_DTYPE)
    return np.array(np.real(_get_overlap_tjuv_jit(wk_cw_tj_uu, proj_tju)), dtype=REAL_DTYPE)


@jit(nopython=True)
def _get_overlap_tjuv_jit(wk_cw_tj_uv, proj_tju):
    _t, _j, _u = np.shape(proj_tju)
    for t in range(_t):
        for j in range(_j):
            for u in range(_u):
                for v in range(u, _u):
                    val = np.conj(proj_tju[t, j, u]) * proj_tju[t, j, v]
                    wk_cw_tj_uv[t, j, u, v] = val
                    wk_cw_tj_uv[t, j, v, u] = np.conj(val)
    return wk_cw_tj_uv



def _get_gen_tj_coef_tuu(
    proj_tju: np.ndarray[COMPLEX_DTYPE],
    coef_tuu: np.ndarray[REAL_DTYPE],
    orbs_u: list[int],
    orbs_v: list[int],
) -> np.ndarray:
    r"""Get gen_{t,j} = Sum_{u!=v} coef_{t,u,v} Re(T_{t,j,u}^* T_{t,j,v}).

    Legacy (pre-F2) weight kernel, used only when ElecData.legacy_matrices is True. See `_get_gen_tj_coef_tuv`.

    No k-point weight is applied, so coef_tuu should already carry it (as h_t_uu, p_t_uu and s_t_uu do).
    r"""
    t, j, _ = np.shape(proj_tju)
    gen_tj = np.zeros([t, j], dtype=REAL_DTYPE)
    _get_gen_tj_coef_tuu_jit(
        gen_tj, coef_tuu, proj_tju, np.asarray(orbs_u, dtype=np.int64), np.asarray(orbs_v, dtype=np.int64)
    )
    return gen_tj


@jit(nopython=True)
def _get_gen_tj_coef_tuu_jit(gen_tj, coef_tuu, proj_tju, orbs_u, orbs_v):
    _t, _j, _ = np.shape(proj_tju)
    for t in range(_t):
        for j in range(_j):
            val = REAL_DTYPE(0)
            for u in orbs_u:
                for v in orbs_v:
                    if not u == v:
                        val += REAL_DTYPE(coef_tuu[t, u, v]) * REAL_DTYPE((np.conj(proj_tju[t, j, u]) * proj_tju[t, j, v]).real)
            gen_tj[t, j] += val


# ---- Signed projected matrices (notes/theory_audit.md, finding F2 and section 2.3) ----
#
# With P[t,j,u] = <phi_u|O|psi_tj> (O = the USPP overlap operator, which JDFTx applies), the band-projected
# orbitals chi_u = sum_j psi_j <psi_j|O|phi_u> have overlap S_t = P^T conj(P) and Hamiltonian
# H_t = P^T e conj(P), because H = sum_j O|psi_j> e_j <psi_j|O| in the generalized (USPP) eigenproblem.
# Bands expand as psi_tj = sum_u C[t,j,u] chi_u, and the pair weights are w_t Re[conj(C_u) M_uv C_v].


def get_coef_tju(proj_tju: np.ndarray[COMPLEX_DTYPE], orthonormal: bool) -> np.ndarray[COMPLEX_DTYPE]:
    r"""Get the expansion coefficients C[t,j,u] of each band in the band-projected orbitals.

    Parameters
    ----------
    proj_tju : np.ndarray
        The projection tensor P[t,j,u] = <phi_u|O|psi_tj>
    orthonormal : bool
        True if proj_tju has already been Löwdin-orthonormalized (`los_projs_for_orbs`). The orbitals are then
        orthonormal and C = proj_tju. Otherwise C_t = P_t pinv(P_t^dag P_t), i.e. C = S^-1 T in the
        band-projected (non-orthogonal) basis, as a least-squares fit.
    r"""
    if orthonormal:
        return proj_tju
    coef_tju = np.zeros_like(proj_tju, dtype=COMPLEX_DTYPE)
    for t in range(np.shape(proj_tju)[0]):
        p_ju = np.asarray(proj_tju[t], dtype=np.complex128)
        # Relative cutoff suited to complex64 input: orbitals the bands barely represent are dropped, not amplified
        coef_tju[t] = p_ju @ np.linalg.pinv(p_ju.conj().T @ p_ju, rtol=1e-6, hermitian=True)
    return coef_tju


def get_h_s_d_t_uv(
    proj_tju: np.ndarray[COMPLEX_DTYPE],
    coef_tju: np.ndarray[COMPLEX_DTYPE],
    e_tj: np.ndarray[REAL_DTYPE],
    occ_tj: np.ndarray[REAL_DTYPE],
) -> tuple[np.ndarray[COMPLEX_DTYPE], np.ndarray[COMPLEX_DTYPE], np.ndarray[COMPLEX_DTYPE]]:
    r"""Get the signed, state-resolved Hamiltonian, overlap and density matrices of the band-projected orbitals.

    H_t[u,v] = sum_j P[t,j,u] e[t,j] conj(P[t,j,v])     (= <chi_u|H|chi_v>)
    S_t[u,v] = sum_j P[t,j,u] conj(P[t,j,v])            (= <chi_u|O|chi_v>; identity after Löwdin)
    D_t[u,v] = sum_j f[t,j] C[t,j,u] conj(C[t,j,v])     (density matrix at state t)

    All three are complex Hermitian, in shape (nstates, nproj, nproj). No k-point weight is applied.
    Peak memory is the three outputs plus O(nproj^2) scratch.

    Parameters
    ----------
    proj_tju : np.ndarray
        The projection tensor P[t,j,u] = <phi_u|O|psi_tj> (Löwdin-orthonormalized or not)
    coef_tju : np.ndarray
        The expansion coefficients from `get_coef_tju`
    e_tj : np.ndarray
        The eigenvalues (already shifted, if a different energy zero is wanted)
    occ_tj : np.ndarray
        The occupations
    r"""
    t, _, u = np.shape(proj_tju)
    h_t_uv = np.zeros([t, u, u], dtype=COMPLEX_DTYPE)
    s_t_uv = np.zeros([t, u, u], dtype=COMPLEX_DTYPE)
    d_t_uv = np.zeros([t, u, u], dtype=COMPLEX_DTYPE)
    _get_h_s_d_t_uv_jit(h_t_uv, s_t_uv, d_t_uv, proj_tju, coef_tju, e_tj, occ_tj)
    return h_t_uv, s_t_uv, d_t_uv


@jit(nopython=True)
def _get_h_s_d_t_uv_jit(h_t_uv, s_t_uv, d_t_uv, proj_tju, coef_tju, e_tj, occ_tj):
    _t, _j, _u = np.shape(proj_tju)
    # Accumulate in double precision; only the upper triangle is accumulated (the matrices are Hermitian)
    h_acc_uv = np.zeros((_u, _u), dtype=np.complex128)
    s_acc_uv = np.zeros((_u, _u), dtype=np.complex128)
    d_acc_uv = np.zeros((_u, _u), dtype=np.complex128)
    for t in range(_t):
        h_acc_uv[:, :] = 0.0
        s_acc_uv[:, :] = 0.0
        d_acc_uv[:, :] = 0.0
        for j in range(_j):
            e = np.float64(e_tj[t, j])
            f = np.float64(occ_tj[t, j])
            for u in range(_u):
                for v in range(u, _u):
                    x = proj_tju[t, j, u] * np.conj(proj_tju[t, j, v])
                    s_acc_uv[u, v] += x
                    h_acc_uv[u, v] += e * x
                    d_acc_uv[u, v] += f * (coef_tju[t, j, u] * np.conj(coef_tju[t, j, v]))
        for u in range(_u):
            for v in range(u, _u):
                h_t_uv[t, u, v] = h_acc_uv[u, v]
                h_t_uv[t, v, u] = np.conj(h_acc_uv[u, v])
                s_t_uv[t, u, v] = s_acc_uv[u, v]
                s_t_uv[t, v, u] = np.conj(s_acc_uv[u, v])
                d_t_uv[t, u, v] = d_acc_uv[u, v]
                d_t_uv[t, v, u] = np.conj(d_acc_uv[u, v])


def get_r0_suv(mat_t_uv: np.ndarray[COMPLEX_DTYPE], wk_t: np.ndarray[REAL_DTYPE], nspin: int) -> np.ndarray[COMPLEX_DTYPE]:
    r"""Get the R=0 (same-cell) real-space element of a state-resolved matrix, per spin channel.

    M_s(R=0) = sum_{t in s} w_t M_t / sum_{t in s} w_t, with states ordered spin-major. This is the interaction
    between orbital u and the copy of orbital v in the same cell, as placed by the atom positions JDFTx used.
    It assumes the k-points cover the full mesh (see notes/theory_audit.md, findings F3 and F5).

    Returns
    -------
    np.ndarray
        Shape (nspin, nproj, nproj)
    r"""
    t, u, _ = np.shape(mat_t_uv)
    nk = t // nspin
    mat_suv = np.zeros([nspin, u, u], dtype=COMPLEX_DTYPE)
    for s in range(nspin):
        w_k = np.asarray(wk_t[s * nk : (s + 1) * nk], dtype=np.float64)
        mat_suv[s] = np.tensordot(w_k, mat_t_uv[s * nk : (s + 1) * nk], axes=1) / np.sum(w_k)
    return mat_suv


def get_mat_r_suv(
    mat_t_uv: np.ndarray[COMPLEX_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    ks_t: np.ndarray[REAL_DTYPE],
    nspin: int,
    R,
) -> np.ndarray[COMPLEX_DTYPE]:
    r"""Get the real-space element M_uv(R) = <chi_u,0|M|chi_v,R> of a state-resolved matrix, per spin channel.

    M_s(R) = sum_{t in s} w_t M_t exp(-2 pi i k_t.R) / sum_{t in s} w_t, the inverse of the Bloch sum
    M(k) = sum_R e^{2 pi i k.R} M(R) (JDFTx convention, see crawfish.utils.lattice). k_t is in reciprocal-lattice
    coordinates and R in lattice vectors. The k-points must cover the full mesh. An N1 x N2 x N3 mesh cannot
    separate R from R + (N1 n1, N2 n2, N3 n3), so M(R) includes those far images too (aliasing).

    Returns
    -------
    np.ndarray
        Shape (nspin, nproj, nproj)
    r"""
    t, u, _ = np.shape(mat_t_uv)
    nk = t // nspin
    phase_t = np.exp(-2j * np.pi * (np.asarray(ks_t, dtype=np.float64) @ np.asarray(R, dtype=np.float64)))
    mat_suv = np.zeros([nspin, u, u], dtype=COMPLEX_DTYPE)
    for s in range(nspin):
        sl = slice(s * nk, (s + 1) * nk)
        w_k = np.asarray(wk_t[sl], dtype=np.float64)
        mat_suv[s] = np.tensordot(w_k * phase_t[sl], mat_t_uv[sl], axes=1) / np.sum(w_k)
    return mat_suv


def _get_gen_tj_block(
    coef_tju: np.ndarray[COMPLEX_DTYPE],
    mat_t_ab: np.ndarray[COMPLEX_DTYPE],
    wk_t: np.ndarray[REAL_DTYPE],
    orbs_u: list[int],
    orbs_v: list[int],
    include_ab: np.ndarray[bool] | None = None,
) -> np.ndarray[REAL_DTYPE]:
    r"""Get gen_{t,j} = w_t Sum_{a,b; include_ab[a,b]} Re[conj(C[t,j,orbs_u[a]]) M[t,a,b] C[t,j,orbs_v[b]]].

    `mat_t_ab` is the effective matrix restricted to the requested orbitals, shape (nstates, len(orbs_u),
    len(orbs_v)). It is either the state-resolved block (all lattice images) or M_ab(R_ab) e^{2 pi i k_t.R_ab}
    for one chosen image per atom pair.
    `include_ab` (shape (len(orbs_u), len(orbs_v))) selects the terms. The default, orbs_u[a] != orbs_v[b], leaves
    out an orbital paired with itself, which within one cell is its on-site energy, not a pair interaction. An
    orbital paired with its own image in another cell (R != 0) is a pair interaction between two atoms, and the
    caller includes it (`funcs.pcohp._compute_signed_tj`; finding F19).
    r"""
    t, j, _ = np.shape(coef_tju)
    orbs_u = np.asarray(orbs_u, dtype=np.int64)
    orbs_v = np.asarray(orbs_v, dtype=np.int64)
    if include_ab is None:
        include_ab = orbs_u[:, None] != orbs_v[None, :]
    gen_tj = np.zeros([t, j], dtype=REAL_DTYPE)
    _get_gen_tj_block_jit(
        gen_tj,
        coef_tju,
        np.asarray(mat_t_ab, dtype=COMPLEX_DTYPE),
        wk_t,
        orbs_u,
        orbs_v,
        np.asarray(include_ab, dtype=np.bool_),
    )
    return gen_tj


@jit(nopython=True)
def _get_gen_tj_block_jit(gen_tj, coef_tju, mat_t_ab, wk_t, orbs_u, orbs_v, include_ab):
    _t, _j, _ = np.shape(coef_tju)
    for t in range(_t):
        for j in range(_j):
            val = 0.0
            for a in range(len(orbs_u)):
                cu = np.conj(coef_tju[t, j, orbs_u[a]])
                for b in range(len(orbs_v)):
                    if include_ab[a, b]:
                        val += (cu * mat_t_ab[t, a, b] * coef_tju[t, j, orbs_v[b]]).real
            gen_tj[t, j] = REAL_DTYPE(val * wk_t[t])


def get_spin_idx_t(nstates: int, nspin: int) -> np.ndarray[int]:
    """Spin channel of each state (states are ordered spin-major)."""
    return np.arange(nstates, dtype=np.int64) // (nstates // nspin)


def _get_gen_tj_coef_tuv(
    coef_tju: np.ndarray[COMPLEX_DTYPE],
    mat_muv: np.ndarray[COMPLEX_DTYPE],
    m_t: np.ndarray[int],
    wk_t: np.ndarray[REAL_DTYPE],
    orbs_u: list[int],
    orbs_v: list[int],
) -> np.ndarray[REAL_DTYPE]:
    r"""Get gen_{t,j} = w_t Sum_{u in orbs_u, v in orbs_v, u!=v} Re[conj(C[t,j,u]) M[m_t[t],u,v] C[t,j,v]].

    `mat_muv` holds one matrix per index m, and m_t picks the matrix used at state t. Use the state-resolved
    M_t with m_t = arange(nstates) (interaction summed over all lattice images), or the per-spin R=0 matrices
    from `get_r0_suv` with m_t = `get_spin_idx_t(...)`.
    r"""
    t, j, _ = np.shape(coef_tju)
    gen_tj = np.zeros([t, j], dtype=REAL_DTYPE)
    _get_gen_tj_coef_tuv_jit(
        gen_tj,
        coef_tju,
        np.asarray(mat_muv, dtype=COMPLEX_DTYPE),
        np.asarray(m_t, dtype=np.int64),
        wk_t,
        np.asarray(orbs_u, dtype=np.int64),
        np.asarray(orbs_v, dtype=np.int64),
    )
    return gen_tj


@jit(nopython=True)
def _get_gen_tj_coef_tuv_jit(gen_tj, coef_tju, mat_muv, m_t, wk_t, orbs_u, orbs_v):
    _t, _j, _ = np.shape(coef_tju)
    for t in range(_t):
        m = m_t[t]
        for j in range(_j):
            val = 0.0
            for u in orbs_u:
                cu = np.conj(coef_tju[t, j, u])
                for v in orbs_v:
                    if not u == v:
                        val += (cu * mat_muv[m, u, v] * coef_tju[t, j, v]).real
            gen_tj[t, j] = REAL_DTYPE(val * wk_t[t])


def mod_weights_for_ebounds(
    weights_sabcj: np.ndarray[REAL_DTYPE], e_sabcj: np.ndarray[REAL_DTYPE], ebounds: list[REAL_DTYPE]
) -> np.ndarray:
    r"""Modify the weights array for the energy bounds of interest.

    Modify the weights array for the energy bounds of interest. Entries within the weights array
    are set to zero if the corresponding energy is not within the bounds.

    All arrays must be real (REAL_DTYPE).

    Parameters
    ----------
    weights_sabcj : np.ndarray
        The set of weights for the energies of interest
    e_sabcj : np.ndarray
        The set of energies for the system of interest
    ebounds : list[float]
        The energy bounds of interest
    r"""
    shape = np.shape(weights_sabcj)
    bool_arr = get_ebound_arr(ebounds, e_sabcj)
    weights_sabcj = _mod_weights_for_ebounds_jit(weights_sabcj, shape, bool_arr)
    return weights_sabcj


@jit(nopython=True)
def _mod_weights_for_ebounds_jit(
    _weights_sabcj: np.ndarray[REAL_DTYPE],
    sabcj_shape: list[int] | tuple[int, int, int, int, int],
    bool_arr: np.ndarray[bool],
) -> np.ndarray:
    for s in range(sabcj_shape[0]):
        for a in range(sabcj_shape[1]):
            for b in range(sabcj_shape[2]):
                for c in range(sabcj_shape[3]):
                    for j in range(sabcj_shape[4]):
                        if not bool_arr[s, a, b, c, j]:
                            _weights_sabcj[s, a, b, c, j] *= 0
    return _weights_sabcj


def get_ebound_arr(ebounds: list[REAL_DTYPE], arr: np.ndarray[REAL_DTYPE]) -> np.ndarray[bool]:
    r"""Return a boolean array for the energy bounds of interest.

    Return a boolean array for the energy bounds of interest. Entries within the boolean
    array are True if the corresponding argument entry is within the bounds, and False otherwise.

    Ebounds must even length (such that the boundaries are paired).
    Ebounds and arr must be real (REAL_DTYPE)

    Parameters
    ----------
    ebounds : list[float]
        The energy bounds of interest
    arr : np.ndarray
        The array to evaluate
    r"""
    if not len(ebounds) % 2 == 0:
        raise ValueError("The ebounds list must have an even number of elements.")
    nlows = ebounds[::2]
    nhighs = ebounds[1::2]

    vec = arr.flatten()
    min_low = np.min(nlows)
    max_high = np.max(nhighs)

    bools = np.zeros(len(vec), dtype=int)
    valid_mask = (vec >= min_low) & (vec <= max_high)

    valid_nums = vec[valid_mask]

    if valid_nums.size > 0:
        lb_indices = _get_lb_idx_vec(valid_nums, nlows)
        ub_indices = _get_ub_idx_vec(valid_nums, nhighs)
        within_ebound = lb_indices == ub_indices
        bools[valid_mask] = within_ebound.astype(int)

    bool_arr = bools.reshape(arr.shape)
    return bool_arr


def _get_lb_idx(num, lb_list):
    idcs = np.argsort(lb_list)
    for i, idx in enumerate(idcs):
        if lb_list[idx] > num:
            return idcs[i - 1]
    return None


def _get_ub_idx(num, ub_list):
    idcs = np.argsort(ub_list)[::-1]
    for i, idx in enumerate(idcs):
        if ub_list[idx] < num:
            return idcs[i - 1]
    return None


def _get_lb_idx_vec(nums, lb_list):
    lb_array = np.array(lb_list)
    sorted_indices = np.argsort(lb_array)
    sorted_lb = lb_array[sorted_indices]
    idxs = np.searchsorted(sorted_lb, nums, side="right") - 1
    return sorted_indices[idxs]


def _get_ub_idx_vec(nums, ub_list):
    ub_array = np.array(ub_list)
    sorted_indices = np.argsort(ub_array)
    sorted_ub = ub_array[sorted_indices]
    idxs = np.searchsorted(sorted_ub, nums, side="right")
    return sorted_indices[idxs]


def _add_kweights(weights_sabcj: np.ndarray[REAL_DTYPE], wk_sabc: np.ndarray[REAL_DTYPE]) -> np.ndarray[REAL_DTYPE]:
    r"""Add k-point weights to the weights array.

    Add k-point weights to the weights array. The weights array is multiplied by the k-point weights.

    Parameters
    ----------
    weights_sabcj : np.ndarray
        The set of weights for the energies of interest
    wk_sabc : np.ndarray
        The set of k-point weights for the system of interest
    r"""
    wk_sabcj = np.moveaxis(np.array([wk_sabc] * np.shape(weights_sabcj)[-1]), 0, -1)
    return weights_sabcj * wk_sabcj


def apply_jdftx_orbital_phase(proj_tju: np.ndarray[COMPLEX_DTYPE], l_u: np.ndarray[int]) -> np.ndarray[COMPLEX_DTYPE]:
    r"""Convert JDFTx band projections to the real-orbital convention by multiplying orbital u by i^{l_u}.

    JDFTx builds atomic orbitals in reciprocal space as Ylm(k+G) f_l(|k+G|) (SpeciesInfo_internal.h::Vnl_calc)
    with no i^l factor. By the plane-wave expansion e^{iG.r} = 4pi sum_l i^l j_l(Gr) sum_m Ylm(G)Ylm(r), the
    real-space orbital is then i^l times the real orbital, so the dumped projections are
    T_raw = <i^l phi_real|O|psi> = (-i)^l T_real, and T_real = i^l T_raw. JDFTx's own Wannier code applies
    the same phase (`lPhase = cis(0.5*M_PI*l)` in wannier/WannierMinimizer.cpp), but dumpProjections does not.

    Without this, Re[T*_u T_v] is ~0 for orbital pairs with odd l_u - l_v (s-p, p-d), so those interactions
    vanish from pCOMO/pCOOP/pCOHP/pCOBI. |T|^2 (pDOS) is unaffected. See notes/theory_audit.md, finding F1.

    Parameters
    ----------
    proj_tju : np.ndarray[COMPLEX_DTYPE]
        Projections in shape (nstates, nbands, nproj), as dumped by JDFTx.
    l_u : np.ndarray[int]
        Angular momentum of each orbital, in shape (nproj,).
    """
    # Exact powers of i (avoids floating-point noise from 1j**l)
    phase_u = np.array([1, 1j, -1, -1j], dtype=COMPLEX_DTYPE)[np.asarray(l_u) % 4]
    return np.asarray(proj_tju * phase_u[np.newaxis, np.newaxis, :], dtype=COMPLEX_DTYPE)


def get_inv_sqrt_t_uv(s_t_uv: np.ndarray[COMPLEX_DTYPE]) -> np.ndarray[np.complex128]:
    """Return S_t^(-1/2) for each state's Hermitian positive-definite S_t, in float64, shape (nstates, n, n).

    No eigenvalue cutoff, as in JDFTx's ortho projections (`invsqrt(psi ^ O(psi))` in dumpProjections), so it suits
    the exact orbital overlap from `dump End AOmatrices` (ElecData.ao_s_t_uv), not band-space overlaps (los_projs_for_orbs).
    """
    eigs_tu, vecs_tuv = np.linalg.eigh(np.asarray(s_t_uv, dtype=np.complex128))
    return (vecs_tuv / np.sqrt(eigs_tu)[:, None, :]) @ vecs_tuv.conj().transpose(0, 2, 1)


# Overlap eigenvalues below this fraction of the largest are dropped by the Löwdin step (as in get_coef_tju)
LOWDIN_RTOL = 1e-6


def los_projs_for_orbs(
    proj_tju: np.ndarray[COMPLEX_DTYPE], legacy: bool = False, return_ndropped: bool = False
) -> np.ndarray[COMPLEX_DTYPE] | tuple[np.ndarray[COMPLEX_DTYPE], np.ndarray[int]]:
    """Perform LOS on projections for projection orthogonality.

    Perform Lowdin symmetric orthogonalization on projections for orbital projection orthogonality:
    P'_t = P_t S_t^{-1/2}, with S_t = P_t^dag P_t the overlap of the band-projected orbitals at state t.

    Directions of S_t with an eigenvalue below LOWDIN_RTOL times the largest are orbital combinations the bands
    don't span. They are dropped (their projections become zero), because 1/sqrt(eigenvalue) would otherwise blow
    float32 noise up to unit weight. This is done in float64. Before finding F10 (notes/theory_audit.md), the
    cutoff was an absolute 1e-15 in float32, so whether such a direction was dropped or amplified depended on
    the sign of the noise in its eigenvalue; legacy=True restores that.

    Parameters
    ----------
    proj_tju : np.ndarray[COMPLEX_DTYPE]
        Projections in shape (nstates, nbands, nproj).
    legacy : bool
        Use the pre-F10 float32 version with the absolute cutoff.
    return_ndropped : bool
        Also return the number of dropped directions per state, in shape (nstates,).
    """
    if legacy:
        low_proj_tju, ndropped_t = _los_projs_for_orbs_legacy(proj_tju)
    else:
        nstates = np.shape(proj_tju)[0]
        low_proj_tju = np.zeros_like(proj_tju)
        ndropped_t = np.zeros(nstates, dtype=int)
        for t in range(nstates):
            p_ju = np.asarray(proj_tju[t], dtype=np.complex128)
            eigs, low_u = np.linalg.eigh(p_ju.conj().T @ p_ju)
            idx = eigs > LOWDIN_RTOL * eigs.max()
            ndropped_t[t] = np.sum(~idx)
            low_proj_tju[t] = p_ju @ (low_u[:, idx] / np.sqrt(eigs[idx])) @ low_u[:, idx].conj().T
    if return_ndropped:
        return low_proj_tju, ndropped_t
    return low_proj_tju


def _los_projs_for_orbs_legacy(proj_tju: np.ndarray[COMPLEX_DTYPE]) -> tuple[np.ndarray[COMPLEX_DTYPE], np.ndarray[int]]:
    """Pre-F10 Löwdin step (float32, absolute eigenvalue cutoff 1e-15). See `los_projs_for_orbs`."""
    ndropped_t = np.zeros(np.shape(proj_tju)[0], dtype=int)
    low_proj_tju = np.zeros_like(proj_tju)
    nstates = np.shape(proj_tju)[0]
    for t in range(nstates):
        s_uu = np.tensordot(proj_tju[t].conj().T, proj_tju[t], axes=([1], [0]))
        eigs, low_u = np.linalg.eigh(s_uu)
        # TODO: The following two lines were stolen from pyscf. Figure out if pyscf should just be a dependency,
        # and dispatch orthogonalization to it.
        idx = eigs > 1e-15
        ndropped_t[t] = np.sum(~idx)
        low_s_uu = np.dot(low_u[:,idx]/np.sqrt(eigs[idx]), low_u[:,idx].conj().T)
        low_proj_tju[t, :, :] += np.tensordot(proj_tju[t], low_s_uu, axes=([1], [0]))
    return low_proj_tju, ndropped_t


# def los_projs_for_bands(proj_tju: np.ndarray[COMPLEX_DTYPE]) -> np.ndarray[COMPLEX_DTYPE]:
#     """Perform LOS on projections for band orthogonality.

#     Perform Lowdin symmetric orthogonalization on projections for band orthogonality.

#     Parameters
#     ----------
#     proj_sabcju : np.ndarray[COMPLEX_DTYPE]
#         Projections in shape (nstates, nbands, nproj).
#     """
#     low_proj_tju = np.zeros_like(proj_tju)
#     nstates = np.shape(proj_tju)[0]
#     for t in range(nstates):
#         s_uu = np.tensordot(proj_tju[t].conj().T, proj_tju[t], axes=([0], [1]))
#         eigs, low_u = np.linalg.eigh(s_uu)
#         # nsqrt_ss_uu = np.eye(len(eigs)) * (eigs ** (-0.5))
#         # low_s_uu = np.dot(low_u, np.dot(nsqrt_ss_uu, low_u.T.conj()))
#         # TODO: The following two lines were stolen from pyscf. Figure out if pyscf should just be a dependency,
#         # and dispatch orthogonalization to it.
#         idx = eigs > 1e-15
#         low_s_uu = np.dot(low_u[:,idx]/np.sqrt(eigs[idx]), low_u[:,idx].conj().T)
#         low_proj_tju[t, :, :] += np.tensordot(proj_tju[t], low_s_uu, axes=([0], [1]))
#     return low_proj_tju


# def get_t1_loss(proj_tju, nStates):
#     v = np.sum(np.sum(np.sum(np.abs(proj_tju) ** 2, axis=-1), axis=0) - nStates)
#     return v


# def get_t2_loss(proj_tju, nStates):
#     v = np.sum(np.sum(np.sum(np.abs(proj_tju) ** 2, axis=0), axis=1) - nStates)
#     return v


# def get_t3_loss(proj_tju, nStates):
#     v2 = np.sum(np.sum(np.sum(np.abs(proj_tju) ** 2, axis=0), axis=1) - nStates)
#     v1 = np.sum(np.sum(np.sum(np.abs(proj_tju) ** 2, axis=-1), axis=0) - nStates)
#     return abs(v1) + abs(v2)


def normalize_square_proj_tju(proj_tju: np.ndarray[COMPLEX_DTYPE], nloops=1000, conv=0.01):
    """Normalize projection matrices proj_tju.

    Normalize projection matrices proj_tju. Requires nproj == nbands. Performs the following:
    1. For each state t:
        1.a. For each band j:
            1.a.i. Sums proj_tju[t,j,u]^*proj_tju[t,j,u] for a given j and all u to "asum"
            1.a.ii. Divides proj_tju[t,j,:] by 1/(asum**0.5)
            1.b.iii. Adds |1-asum| to loss metric for state t
        1.b. For each projection u:
            1.b.i. Sums proj_tju[t,:,u]^*proj_tju[t,:,u] for a given u and all j to "asum"
            1.b.ii. Divides proj_tju[t,:,u] by 1/(asum**0.5)
            1.b.iii. Adds |1-asum| to loss metric for state t
        1.c. If loss metric for state t exceeds the "conv" threshold and 1.a/1.b have been
                performed for less than nloops, reset the loss metric and repeat 1.a/1.b for state t.
                Otherwise, move to the next state.
    2. Return the normalized proj_tju and the losses at each loop for each state.

    Parameters
    ----------
    proj_tju : np.ndarray[COMPLEX_DTYPE]
        Projection matrices in shape (nstates, nbands, nproj).
    nloops : int, optional
        Maximum number of loops to perform normalization, by default 1000.
    conv : float, optional
        Convergence threshold for loss metric, by default 0.01.
    """
    proj_tju_norm = np.array(proj_tju.copy(), dtype=COMPLEX_DTYPE)
    nproj: np.int64 = np.shape(proj_tju)[2]
    nstates: np.int64 = np.shape(proj_tju)[0]
    nbands: np.int64 = np.shape(proj_tju)[1]
    losses = np.zeros([nstates, nloops], dtype=REAL_DTYPE)
    return _normalize_square_proj_tju(proj_tju_norm, nloops, conv, losses, nstates, nproj, nbands)[0]


@jit(nopython=True)
def _normalize_square_proj_tju(
    proj_tju_norm: np.ndarray[COMPLEX_DTYPE],
    nloops: int,
    conv: REAL_DTYPE,
    losses: np.ndarray[REAL_DTYPE],
    nstates: int,
    nproj: int,
    nbands,
) -> tuple[np.ndarray[COMPLEX_DTYPE], np.ndarray[REAL_DTYPE]]:
    asum: REAL_DTYPE = 0
    for t in range(nstates):
        for i in range(nloops):
            for j in range(nbands):
                asum *= 0
                for u in range(nproj):
                    asum += np.real(np.conj(proj_tju_norm[t, j, u]) * proj_tju_norm[t, j, u])
                proj_tju_norm[t, j, :] *= 1 / (asum**0.5)
                losses[t, i] += np.abs(1 - asum)
            for u in range(nproj):
                asum *= 0
                for j in range(nbands):
                    asum += np.real(np.conj(proj_tju_norm[t, j, u]) * proj_tju_norm[t, j, u])
                proj_tju_norm[t, :, u] *= 1 / (asum**0.5)
                losses[t, i] += np.abs(1 - asum)
            if losses[t, i] < conv:
                break
    return proj_tju_norm, losses


@jit(nopython=True)
def _norm_projs_for_bands_jit_helper_1(nProj, nStates, nBands, proj_tju, j_sums):
    for u in range(nProj):
        for t in range(nStates):
            for j in range(nBands):
                j_sums[j] += abs(np.conj(proj_tju[t, j, u]) * proj_tju[t, j, u])
    for j in range(nBands):
        proj_tju[:, j, :] *= 1 / np.sqrt(j_sums[j])
    # proj_tju *= np.sqrt(nStates)
    return proj_tju


@jit(nopython=True)
def _mute_xs_bands(nProj, nBands, proj_tju):
    for j in range(nProj, nBands):
        proj_tju[:, j, :] *= 0
    return proj_tju


def _norm_projs_for_bands(proj_tju, nStates, nBands, nProj, restrict_band_norm_to_nproj=False):
    j_sums = np.zeros(nBands)
    proj_tju = _norm_projs_for_bands_jit_helper_1(nProj, nStates, nBands, proj_tju, j_sums)
    if restrict_band_norm_to_nproj:
        proj_tju = _mute_xs_bands(nProj, nBands, proj_tju)
    return proj_tju


@jit(nopython=True)
def _norm_projs_for_orbs_jit_helper(nProj, nStates, nBands, proj_tju, u_sums):
    for u in range(nProj):
        for t in range(nStates):
            for j in range(nBands):
                u_sums[u] += abs(np.conj(proj_tju[t, j, u]) * proj_tju[t, j, u])
    for u in range(nProj):
        proj_tju[:, :, u] *= 1 / np.sqrt(u_sums[u])
    # proj_tju *= np.sqrt(nStates)
    # proj_tju *= np.sqrt(2)
    # proj_tju *= np.sqrt(nStates*nBands/nProj)
    return proj_tju


def _norm_projs_for_orbs(proj_tju, nStates, nBands, nProj, mute_excess_bands=False):
    if mute_excess_bands:
        proj_tju = _mute_xs_bands(nProj, nBands, proj_tju)
    u_sums = np.zeros(nProj)
    # TODO: Identify the error types raised by division by zero within a jitted function
    # (if certain orbitals are only represented by bands above nProj, this error should
    # be clarified to the user)
    proj_tju = _norm_projs_for_orbs_jit_helper(nProj, nStates, nBands, proj_tju, u_sums)
    return proj_tju
