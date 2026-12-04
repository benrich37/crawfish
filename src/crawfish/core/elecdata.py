"""Module for handling electronic data from JDFTx calculations.

This module contains the ElecData class, which is used to store and manipulate
electronic data from JDFTx calculations.
"""

from __future__ import annotations
import numpy as np
from crawfish.core.operations.matrix import (
    get_h_p_s_t_uu_and_uu,
    normalize_square_proj_tju,
    los_projs_for_orbs,
    LOWDIN_RTOL,
    get_weighted_overlap_tjuv,
    apply_jdftx_orbital_phase,
    get_coef_tju,
    get_h_s_d_t_uv,
    get_r0_suv,
    get_mat_r_suv,
    get_inv_sqrt_t_uv,
)
from crawfish.io.data_parsing import (
    get_mu_from_outfile_filepath,
    get_nstates_from_bandfile_filepath,
    get_nbands_from_bandfile_filepath,
    get_nproj_from_bandfile_filepath,
    get_norbsperatom_from_bandfile_filepath,
    get_orb_l_u_from_bandfile_filepath,
    get_orb_shell_u_from_bandfile_filepath,
    parse_kptsfrom_bandfile_header,
    get_kpoint_offset_from_outfile_filepath,
    get_kmesh_unfolding,
    get_symmetries_from_outfile_filepath,
    parse_symfile,
    get_kfolding_from_outfile_filepath,
    get_e_tj_helper,
    get_proj_tju_from_file,
    is_complex_bandfile_filepath,
    _get_lti_allowed,
    get_kfolding,
    get_ks_t,
    get_wk_t,
    get_nspecies_from_bandfile_filepath,
    get_norbsperatom_from_edata,
    save_bandfile_header,
    check_spintype_supported,
    get_spintype_from_outfile_filepath,
    get_ao_mat_tuv_from_file,
)
from crawfish.utils.caching import CachedFunction, validate_cache_dir
from crawfish.utils.typing import REAL_DTYPE, COMPLEX_DTYPE
from crawfish.utils.indexing import get_kmap_from_edata, get_atom_orb_labels_dict
from crawfish.utils.lattice import get_orb_atom_idx_u
from crawfish.utils.symmetry import get_orbital_transform, apply_orbital_transform
from pymatgen.electronic_structure.bandstructure import BandStructure
from pymatgen.io.jdftx.inputs import JDFTXInfile
from pymatgen.io.jdftx.outputs import JDFTXOutfile
from pymatgen.io.ase import AseAtomsAdaptor
from ase.visualize import view
from pymatgen.core.structure import Structure
from pathlib import Path
from numba.core.errors import NumbaDeprecationWarning, NumbaPendingDeprecationWarning
import warnings
from scipy.special import erfc
from crawfish.io.general import safe_load, read_file
import shutil
import tempfile

warnings.simplefilter("ignore", category=NumbaDeprecationWarning)
warnings.simplefilter("ignore", category=NumbaPendingDeprecationWarning)


# ElecData warns when the band-space overlap S_t has an eigenvalue below this fraction of its largest at any state:
# an orbital combination is then essentially missing from the bands (notes/theory_audit.md, finding F11)
SPAN_WARN_RTOL = 1e-4
# Signed (F2) state-resolved matrices, cached as <name>.npy in the settings sub-directory
signed_mat_names = ["h_t_uv", "s_t_uv", "d_t_uv"]
cache_mats = ["pcohp_tj", "pcoop_tj", "pcobi_tj", "tsep_pcohp_tj", "tsep_pcoop_tj", "tsep_pcobi_tj", "pcomo_tj", "pdos_tj"]
# Output files read during analysis - changes to any of these invalidate the cache (Gvectors/wfns are located but never read)
source_filetypes = ["band", "eig", "out", "kpts", "fillings", "sym", "aooverlap", "aohamiltonian"]

edata_setting_key_shorthand_dict = {
    "legacy_orbital_phase": "lgph",
    "legacy_matrices": "lgmt",
    "legacy_lattice_image": "lgri",
    "legacy_fillings": "lgfl",
    "legacy_reduced_kmesh": "lgkm",
    "unfold_time_reversal": "utr",
    "unfold_point_group": "upg",
    "legacy_normalization": "lgnm",
    "legacy_lowdin_cutoff": "lglw",
    "legacy_ortho_coefs": "lgoc",
    "legacy_cobi_scale": "lgcb",
    "trim_excess_bands": "trimj",
    "los_orbs": "lou",
    "p_uu_consistent": "p-c",
    "norm_eigs_for_h": "h-en",
    "use_ao_matrices": "aom",
}

def get_edata_settings_str(edata: ElecData) -> str:
    """Return the ElecData settings string.

    Return the ElecData settings string. Gives portion of file name that encodes
    parts of the ElecData settings that would effect the character of the spectra.
    """
    parts_dict = {
        "legacy_orbital_phase": edata.legacy_orbital_phase,
        "legacy_matrices": edata.legacy_matrices,
        "legacy_lattice_image": edata.legacy_lattice_image,
        "legacy_fillings": edata.legacy_fillings,
        "legacy_reduced_kmesh": edata.legacy_reduced_kmesh,
        "unfold_time_reversal": edata.unfold_time_reversal,
        "unfold_point_group": edata.unfold_point_group,
        "legacy_normalization": edata.legacy_normalization,
        "legacy_lowdin_cutoff": edata.legacy_lowdin_cutoff,
        "legacy_ortho_coefs": edata.legacy_ortho_coefs,
        "legacy_cobi_scale": edata.legacy_cobi_scale,
        "trim_excess_bands": edata.trim_excess_bands,
        "los_orbs": edata.los_orbs,
        "p_uu_consistent": edata.p_uu_consistent,
        "norm_eigs_for_h": edata.norm_eigs_for_h,
        "use_ao_matrices": edata.use_ao_matrices,
    }
    # Sort the keys by alphabetical order
    sorted_keys = sorted(parts_dict.keys())
    # Sort the values by the sorted keys
    sorted_vals = [str(parts_dict[key]) for key in sorted_keys]
    # Join the sorted keys and values into a string
    parts_str = "_".join([f"{edata_setting_key_shorthand_dict[key]}_{val}" for key, val in zip(sorted_keys, sorted_vals)])
    return parts_str

class ElecData:
    """Class for handling electronic data from JDFTx calculations.

    The ElecData class is used to store and manipulate electronic data from JDFTx
    calculations.
    """

    jdftx: bool = True
    fprefix: str = ""
    ##
    bandfile_suffix: str = "bandProjections"
    kptsfile_suffix: str = "kPts"
    eigfile_suffix: str = "eigenvals"
    fillingsfile_suffix: str = "fillings"
    outfile_suffix: str = "out"
    gvecfile_suffix: str = "Gvectors"
    wfnfile_suffix: str = "wfns"
    symfile_suffix: str = "sym"
    aooverlapfile_suffix: str = "aoOverlap"
    aohamiltonianfile_suffix: str = "aoHamiltonian"
    #
    bandfile_filepath: Path | None = None
    kptsfile_filepath: Path | None = None
    eigfile_filepath: Path | None = None
    fillingsfile_filepath: Path | None = None
    outfile_filepath: Path | None = None
    gvecfile_filepath: Path | None = None
    wfnfile_filepath: Path | None = None
    symfile_filepath: Path | None = None
    aooverlapfile_filepath: Path | None = None
    aohamiltonianfile_filepath: Path | None = None
    ##
    proj_tju_filename: str = "proj_tju.npy"
    bandfile_header_filename: str = "bandProjections_header"
    #
    proj_tju_filepath: Path | None = None
    bandfile_header_filepath: Path | None = None
    ##
    _outfile: JDFTXOutfile | None = None
    _infile: JDFTXInfile | None = None
    ##
    _nstates: int | None = None
    _nbands: int | None = None
    _nproj: int | None = None
    _nspin: int | None = None
    _e_tj: np.ndarray[REAL_DTYPE] | None = None
    _proj_tju: np.ndarray[REAL_DTYPE] | np.ndarray[COMPLEX_DTYPE] | None = None
    _weighted_overlap_tjuv: np.ndarray[REAL_DTYPE] | None = None
    _p_uu: np.ndarray[REAL_DTYPE] | None = None
    _h_uu: np.ndarray[REAL_DTYPE] | None = None
    _s_uu: np.ndarray[REAL_DTYPE] | None = None
    _p_t_uu: np.ndarray[REAL_DTYPE] | None = None
    _s_t_uu: np.ndarray[REAL_DTYPE] | None = None
    _h_t_uu: np.ndarray[REAL_DTYPE] | None = None
    _coef_tju: np.ndarray[COMPLEX_DTYPE] | None = None
    _h_t_uv: np.ndarray[COMPLEX_DTYPE] | None = None
    _s_t_uv: np.ndarray[COMPLEX_DTYPE] | None = None
    _d_t_uv: np.ndarray[COMPLEX_DTYPE] | None = None
    _ao_s_t_uv: np.ndarray[COMPLEX_DTYPE] | None = None
    _ao_h_t_uv: np.ndarray[COMPLEX_DTYPE] | None = None
    _occ_tj: np.ndarray[REAL_DTYPE] | None = None
    _mu: REAL_DTYPE | None = None
    _norbsperatom: list[int] | None = None
    _orb_l_u: np.ndarray[int] | None = None
    _orbs_idx_dict: dict | None = None
    _kmap: list[str] | None = None
    _complex_bandprojs: bool | None = None
    _norm: int | None = None
    #
    _wk_t: np.ndarray[REAL_DTYPE] | None = None
    _ks_t: np.ndarray[REAL_DTYPE] | None = None
    _kfolding: list[int] | None = None
    _lti_allowed: bool | None = None
    #
    norm_idx: int | None = None
    #
    _atom_orb_labels_dict: dict | None = None
    _nspecies: int | None = None
    _user_proj_tju: np.ndarray[REAL_DTYPE] | np.ndarray[COMPLEX_DTYPE] | None = None
    _broadening: REAL_DTYPE = 0.01
    _broadening_type: str = "Fermi"
    #
    use_cache_default: bool | None = None
    pcohp_tj_cache: CachedFunction = CachedFunction()
    pcoop_tj_cache: CachedFunction = CachedFunction()
    pcobi_tj_cache: CachedFunction = CachedFunction()
    tsep_pcohp_tj_cache: CachedFunction = CachedFunction()
    tsep_pcoop_tj_cache: CachedFunction = CachedFunction()
    tsep_pcobi_tj_cache: CachedFunction = CachedFunction()
    pcomo_tj_cache: CachedFunction = CachedFunction()
    pdos_tj_cache: CachedFunction = CachedFunction()
    """
    Picture adjustments
    -------------------
    trim_excess_bands: If True, selects the "top" nproj bands with the highest projection sums
    (implying these bands are the most representative of a LCAO picture of the calculation).
    When True, the projection vector (proj_tju) can be normalized at each state (t)
    for both bands and orbitals.
    Making the projection vector at each state square also enables techniques requiring
    dual spaces of bands and orbitals (not yet implemented)
    Deprecated (notes/theory_audit.md, finding F10): the bands are ranked by the sum of |T| over all k-points, so
    every k keeps the same band indices, and the Sinkhorn rescaling of |T|^2 isn't unitary. Setting it warns.
    """

    def view_structure(self, **kwargs):
        """View structure using ASE's view method.

        View structure using ASE's view method.
        """
        atoms = AseAtomsAdaptor.get_atoms(self.structure)
        view(atoms, **kwargs)

    """
    legacy_orbital_phase: If False (default), JDFTx band projections are multiplied by i^l for each orbital of
    angular momentum l on load, converting them from JDFTx's convention (real-space orbitals are i^l times a
    real orbital, as JDFTx omits the i^l of the plane-wave expansion) to real orbitals. If True, the raw dumped
    projections are used: Re[T*_u T_v] is then ~0 for orbital pairs with odd l_u - l_v (s-p, p-d) and has the
    wrong sign for l_u - l_v = +/-2 (s-d). With the signed matrices (legacy_matrices False, the default), pCOHP,
    pCOOP and pCOBI don't depend on a phase per orbital, so this setting alone only changes pCOMO. Together with
    legacy_matrices=True it reproduces crawfish results from before this fix, where those interactions were
    missing from (or had the wrong sign in) every pair spectrum.
    Kept so the effect of the fix can be measured without checking out old code.
    Only applies to complex JDFTx projections (never to user_proj_tju). pDOS is unaffected either way.
    See notes/theory_audit.md, finding F1.
    """

    @property
    def legacy_orbital_phase(self) -> bool:
        return self._legacy_orbital_phase

    @legacy_orbital_phase.setter
    def legacy_orbital_phase(self, value: bool):
        if value != self._legacy_orbital_phase:
            self._legacy_orbital_phase = value
            self._ao_s_t_uv = self._ao_h_t_uv = None  # read in the phase convention of proj_tju
            # Caches first, so re-evaluated matrices are saved to (and loaded from) the new settings directory
            self._init_caches()
            self.alloc_elec_data()

    _legacy_orbital_phase: bool = False

    """
    legacy_matrices: If False (default), pair spectra use signed matrices of the band-projected orbitals
    (H_t = P^T e conj(P), S_t = P^T conj(P), density matrix D_t; see h_t_uv/s_t_uv/d_t_uv) and weights
    w_t Re[conj(C_u) M_uv C_v], with C the expansion coefficients (coef_tju). If True, the pre-fix matrices are used
    (h_uu/p_uu/s_uu and their _t_ versions). Those are built from squares of Re[T*_u T_v], so they carry no sign,
    and the bonding/antibonding call is wrong whenever the true matrix element is positive (e.g. p-p sigma).
    Kept so the effect of the fix can be measured without checking out old code.
    See notes/theory_audit.md, finding F2.
    """

    @property
    def legacy_matrices(self) -> bool:
        return self._legacy_matrices

    @legacy_matrices.setter
    def legacy_matrices(self, value: bool):
        if value != self._legacy_matrices:
            self._legacy_matrices = value
            self._init_caches()
            self.alloc_elec_data()

    _legacy_matrices: bool = False

    """
    legacy_lattice_image: If False (default), pair spectra with image="nearest" (the default) use, for each atom
    pair, the periodic image of the second atom nearest to the first: M_uv(R) e^{2 pi i k.R}, with R chosen by
    distance from the positions JDFTx used. If True, "nearest" means R = (0,0,0) for every pair (the copy of the
    second atom in the same cell, whatever its distance), which is what crawfish did before. That depends on how
    the input happened to wrap the atoms into the cell. Explicit lattice vectors and image="all" behave the same
    either way. Kept so the effect of the fix can be measured without checking out old code.
    See notes/theory_audit.md, finding F3.
    """

    @property
    def legacy_lattice_image(self) -> bool:
        return self._legacy_lattice_image

    @legacy_lattice_image.setter
    def legacy_lattice_image(self, value: bool):
        if value != self._legacy_lattice_image:
            self._legacy_lattice_image = value
            # Only the choice of image changes (no matrices), but the weight and spectrum caches are per setting
            self._init_caches()

    _legacy_lattice_image: bool = False

    """
    legacy_fillings: If False (default), occupations read from a JDFTx `fillings` file are divided by JDFTx's spin
    weight (2 for spintype no-spin, 1 otherwise). JDFTx writes fillings in [0, 2] for no-spin calculations
    (Dump.cpp multiplies its internal [0, 1] fillings by 2 before writing), while the k-point weights already carry
    the factor 2, so the raw file double-counts electrons. Occupations computed from mu and the smearing are
    already in [0, 1]. Integrated spectra (get_i*) then weight states by these occupations directly. If True, the
    raw file values are used, and integrated spectra divide occupations by their maximum (the pre-fix behaviour,
    which hid the factor 2 for integrated spectra but not for the density matrix).
    Kept so the effect of the fix can be measured without checking out old code.
    See notes/theory_audit.md, finding F4.
    """

    @property
    def legacy_fillings(self) -> bool:
        return self._legacy_fillings

    @legacy_fillings.setter
    def legacy_fillings(self, value: bool):
        if value != self._legacy_fillings:
            self._legacy_fillings = value
            # Reload occupations (and the band-dependent arrays trimming may have cut) before re-processing
            self._occ_tj = None
            self._e_tj = None
            self._nbands = None
            self._init_caches()
            self.alloc_elec_data()

    _legacy_fillings: bool = False

    """
    legacy_reduced_kmesh: If False (default), k-point weights are JDFTx's own (from kPts, or from the
    bandProjections header when kPts is missing), and calculations whose k-points were reduced by symmetry
    (JDFTx 'symmetries automatic', the default) are guarded. On such a mesh, a single atom, bond or m-orbital is
    averaged over its symmetry-equivalent copies: pair spectra for one lattice image (image="nearest" or a lattice
    vector, including (0,0,0)) raise, and image="all" pair spectra and atom/orbital-subset pDOS warn. Those are
    exact only for selections the point group maps onto themselves (complete orbital shells, complete sets of
    equivalent atoms). If True, the pre-fix behaviour is restored: for spin-polarized reduced meshes the kPts
    weights were discarded for uniform ones (a length check compared nspin*nk weights with nk), and nothing was
    guarded. Kept so the effect of the fix can be measured without checking out old code.
    See notes/theory_audit.md, finding F5.
    """

    @property
    def legacy_reduced_kmesh(self) -> bool:
        return self._legacy_reduced_kmesh

    @legacy_reduced_kmesh.setter
    def legacy_reduced_kmesh(self, value: bool):
        if value != self._legacy_reduced_kmesh:
            self._legacy_reduced_kmesh = value
            self._reset_kpoint_arrays()
            self._init_caches()
            self.alloc_elec_data()

    _legacy_reduced_kmesh: bool = False

    """
    unfold_time_reversal: If True (default), a k-mesh that JDFTx reduced only by time reversal (k <-> -k: JDFTx's
    default `kpoint-reduce-inversion yes` with no other symmetry, e.g. `symmetries manual` with only the identity
    matrix) is unfolded onto the full Monkhorst-Pack mesh. Each -k partner gets the conjugated projections,
    T(-k) = T(k)*, and the eigenvalues and occupations of k. Each pair's JDFTx weight is split between k and -k.
    This is exact for collinear calculations (no-spin, z-spin), whose Hamiltonian is real in each spin channel.
    Single bonds, chosen lattice images, m-resolved results and LTI then all work as on a full mesh. Meshes
    reduced by a point group also need unfold_point_group (and JDFTx's operations); otherwise they stay guarded.
    Not applied when legacy_reduced_kmesh is True. See notes/theory_audit.md, finding F5.
    """

    @property
    def unfold_time_reversal(self) -> bool:
        return self._unfold_time_reversal

    @unfold_time_reversal.setter
    def unfold_time_reversal(self, value: bool):
        if value != self._unfold_time_reversal:
            self._unfold_time_reversal = value
            self._reset_kpoint_arrays()
            self._init_caches()
            self.alloc_elec_data()

    _unfold_time_reversal: bool = True

    """
    unfold_point_group: If True (default), a k-mesh that JDFTx reduced by its space group (`symmetries
    automatic`, or `symmetries manual` with several matrices) is unfolded onto the full Monkhorst-Pack mesh, using
    JDFTx's own operations: the `sym` file written by `dump End Symmetries`, or the matrices echoed for `symmetries
    manual`. Each full-mesh state is rebuilt from the computed state its k-point is a symmetry image of: the
    operation permutes the atoms, rotates each orbital shell (real spherical harmonics in JDFTx's convention), and
    multiplies by the Bloch phase of the lattice vector a mapped atom moves by; time reversal (unfold_time_reversal)
    conjugates where needed. Eigenvalues and occupations are those of the source state. Single bonds, chosen
    lattice images, m-resolved results and LTI then work as on a full mesh. Without the operations (a reduced run
    without `dump End Symmetries`) the mesh stays reduced and guarded, as when this is False. Only for complex
    projections of collinear calculations; not applied when legacy_reduced_kmesh is True.
    See notes/theory_audit.md, finding F12.
    """

    @property
    def unfold_point_group(self) -> bool:
        return self._unfold_point_group

    @unfold_point_group.setter
    def unfold_point_group(self, value: bool):
        if value != self._unfold_point_group:
            self._unfold_point_group = value
            self._reset_kpoint_arrays()
            self._init_caches()
            self.alloc_elec_data()

    _unfold_point_group: bool = True

    """
    legacy_normalization: If False (default), smeared spectra are densities that integrate to the state count:
    the Gaussian kernel exp(-(E - e)^2 / sig) is divided by sqrt(pi * sig), and LTI weights are multiplied by
    N_k, because libtetrabz weights already include the 1/N_k of the Brillouin-zone average. Gaussian and LTI
    spectra are then on the same scale, in states (or weight units) per Hartree. If True, the pre-fix scales
    are restored: the Gaussian integrated to sqrt(pi * sig) per state, and LTI to 1/N_k per state, so the two
    methods disagreed. Peak shapes, `sig` and norm_max/norm_intg results are unchanged.
    Kept so the effect of the fix can be measured without checking out old code.
    See notes/theory_audit.md, finding F6.
    """

    @property
    def legacy_normalization(self) -> bool:
        return self._legacy_normalization

    @legacy_normalization.setter
    def legacy_normalization(self, value: bool):
        if value != self._legacy_normalization:
            self._legacy_normalization = value
            # Only smeared spectra change; their caches live in the settings sub-directory
            self._init_caches()

    _legacy_normalization: bool = False

    """
    legacy_lowdin_cutoff: If False (default), the Löwdin step (los_orbs) runs in float64 and drops overlap
    eigen-directions below LOWDIN_RTOL (1e-6) times the largest eigenvalue at that state, warning when it does. Such
    directions are orbital combinations the bands don't span. If True, the pre-fix step is used: float32 with an
    absolute cutoff of 1e-15, which kept eigenvalues of order 1e-8 (float32 noise) and scaled them up to unit
    weight, or dropped them when the noise happened to be negative. Results only differ where the bands
    leave orbitals unspanned (e.g. graphene with 8 bands), apart from float32 rounding.
    Kept so the effect of the fix can be measured without checking out old code.
    See notes/theory_audit.md, finding F10.
    """

    @property
    def legacy_lowdin_cutoff(self) -> bool:
        return self._legacy_lowdin_cutoff

    @legacy_lowdin_cutoff.setter
    def legacy_lowdin_cutoff(self, value: bool):
        if value != self._legacy_lowdin_cutoff:
            self._legacy_lowdin_cutoff = value
            self._init_caches()
            self.alloc_elec_data()

    _legacy_lowdin_cutoff: bool = False

    """
    legacy_ortho_coefs: If False (default), projections JDFTx already made onto orthonormalized orbitals
    ('band-projection-params yes ...') are used as the band coefficients, C = T, also when los_orbs is off (it is
    forced off when elec-n-bands < number of orbitals). The density matrix D = sum_j f_j T_j T_j^dag then holds only
    occupied bands, so D and ipCOBI no longer depend on the empty bands. If True, the pre-fix least-squares fit
    C_t = T_t pinv(T_t^dag T_t) is used: with fewer bands than orbitals it makes D, ipCOBI and ipCOHP depend on the
    empty bands, so they jump between calculations of the same geometry (bias scans, 2026-11-27).
    Also changes results when los_orbs=False is set by hand with bands >= orbitals (N2 ipCOBI -9 %), and pCOOP/pCOMO.
    ipCOHP still depends on the band count through the band-sum H (F14), and on the energy zero, since S is the
    band-space overlap (F15). The band-energy and electron-count sum rules are then no longer exact (0.96-0.98 on the
    test systems; the least-squares fit kept them exact but over-counted Tr D by 7-11 %).
    See notes/theory_audit.md, finding F21.
    """

    @property
    def legacy_ortho_coefs(self) -> bool:
        return self._legacy_ortho_coefs

    @legacy_ortho_coefs.setter
    def legacy_ortho_coefs(self, value: bool):
        if value != self._legacy_ortho_coefs:
            self._legacy_ortho_coefs = value
            self._init_caches()
            self.alloc_elec_data()

    _legacy_ortho_coefs: bool = False

    """
    legacy_cobi_scale: If False (default), pCOBI weights are 2 w_t Re[conj(C_u) D_uv C_v], with D the density matrix
    of one spin channel (occupations in [0, 1]; d_t_uv). Integrated over the occupied states and summed over the
    orbitals of two atoms, that is the Wiberg bond index (sum P_uv^2 with the spin-summed P = 2D, closed shells) or
    its open-shell form, the Mayer index (2 sum_s |D^s_uv|^2), on which COBI is built (Müller, Ertural, Hempelmann,
    Dronskowski, J. Phys. Chem. C 125, 7959 (2021)): a single bond gives about 1. If True, the factor 2 is left out,
    which is what crawfish did before: half the bond index (W_s |D^s_uv|^2 summed over spin channels s, with
    W_s = sum_{t in s} w_t = 2 for no-spin and 1 per channel for z-spin). Only the signed matrices are affected
    (legacy_matrices False). Kept so the effect of the fix can be measured without checking out old code.
    See finding F16.
    """

    @property
    def legacy_cobi_scale(self) -> bool:
        return self._legacy_cobi_scale

    @legacy_cobi_scale.setter
    def legacy_cobi_scale(self, value: bool):
        if value != self._legacy_cobi_scale:
            self._legacy_cobi_scale = value
            # Only pCOBI weights are scaled (no matrices change), but the weight and spectrum caches are per setting
            self._init_caches()

    _legacy_cobi_scale: bool = False
    _kmesh_unfolding: dict | bool | None = None
    # (e_tj, occ_tj, nbands) from before trim_excess_bands cut them, so a later alloc_elec_data can restore them
    _untrimmed_bands: tuple | None = None

    def _reset_kpoint_arrays(self) -> None:
        """Drop every array indexed by state, so they are rebuilt for the current k-point settings."""
        for name in ["_proj_tju", "_e_tj", "_occ_tj", "_wk_t", "_ks_t", "_kfolding", "_lti_allowed", "_nstates",
                     "_nbands", "_kmesh_unfolding", "_coef_tju", "_h_t_uv", "_s_t_uv", "_d_t_uv", "_orbital_span_t",
                     "_ao_s_t_uv", "_ao_h_t_uv"]:
            setattr(self, name, None)

    def _get_unfolding_ops(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the operations the k-mesh may be unfolded with, as (rot, a) pairs (see kmesh_unfolding)."""
        identity = [(np.eye(3, dtype=np.int64), np.zeros(3))]
        if not self.unfold_point_group or not self.bandprojfile_is_complex:
            return identity  # |T|^2 projections can't be rotated
        if self.symfile_filepath is not None:
            return parse_symfile(self.symfile_filepath)
        _, ops = get_symmetries_from_outfile_filepath(self.outfile_filepath)
        return ops if ops else identity

    @property
    def kmesh_unfolding(self) -> dict | None:
        """Return the map from the computed states onto the full k-mesh, or None if the mesh isn't unfolded.

        The dict from get_kmesh_unfolding ("src_t", "op_t", "conj_t", "ks_t", "wfactor_t"), plus "w_raw" (JDFTx's
        weights) and "ops" (the operations as (rot, a) pairs, indexed by "op_t"). The operations are JDFTx's own
        (see unfold_point_group), or the identity alone when there are none, which unfolds a mesh reduced by time
        reversal only (unfold_time_reversal). See notes/theory_audit.md, findings F5 and F12.
        """
        if self._kmesh_unfolding is None:
            self._kmesh_unfolding = False
            if (self.jdftx and not self.legacy_reduced_kmesh and self.outfile.spintype in ("no-spin", "z-spin")
                    and (self.unfold_time_reversal or self.unfold_point_group)):
                ops = self._get_unfolding_ops()
                wk, ks, _ = parse_kptsfrom_bandfile_header(self.bandfile_header_filepath)
                unfolding = get_kmesh_unfolding(
                    ks, wk, self.nspin, get_kfolding_from_outfile_filepath(self.outfile_filepath),
                    get_kpoint_offset_from_outfile_filepath(self.outfile_filepath),
                    rots=[rot for rot, _ in ops], time_reversal=self.unfold_time_reversal,
                )
                if unfolding is not None:
                    unfolding["w_raw"] = np.asarray(wk, dtype=np.float64)
                    unfolding["ops"] = ops
                    self._kmesh_unfolding = unfolding
        return self._kmesh_unfolding or None

    @property
    def tr_unfolding(self) -> dict | None:
        """Return kmesh_unfolding (the name from finding F5, when only time reversal was unfolded)."""
        return self.kmesh_unfolding

    @property
    def kmesh_unfolded(self) -> bool:
        """Return True if JDFTx reduced the k-mesh by symmetry and it has been unfolded to the full mesh."""
        return self.kmesh_unfolding is not None

    @property
    def time_reversal_unfolded(self) -> bool:
        """Return True if the k-mesh was reduced by time reversal only and has been unfolded to the full mesh."""
        unfolding = self.kmesh_unfolding
        if unfolding is None:
            return False
        return all(self._is_identity_op(unfolding["ops"][int(op)]) for op in np.unique(unfolding["op_t"]))

    @property
    def point_group_unfolded(self) -> bool:
        """Return True if the k-mesh was unfolded with space-group operations other than the identity (F12)."""
        return self.kmesh_unfolded and not self.time_reversal_unfolded

    @staticmethod
    def _is_identity_op(op: tuple[np.ndarray, np.ndarray]) -> bool:
        rot, a = op
        return bool(np.array_equal(rot, np.eye(3)) and np.allclose(a, 0.0))

    @property
    def nstates_file(self) -> int:
        """Return the number of states JDFTx computed (before any unfolding of a reduced k-mesh)."""
        return get_nstates_from_bandfile_filepath(self.bandfile_header_filepath)

    def _unfold_states(self, arr: np.ndarray) -> np.ndarray:
        """Index a per-state array (states first) onto the unfolded full mesh. Identity if not unfolded."""
        unfolding = self.kmesh_unfolding
        return arr if unfolding is None else arr[unfolding["src_t"]]

    def _get_orbital_transforms(self) -> dict[int, dict | None]:
        """Return, per operation used by kmesh_unfolding, how it maps the projections (None for the identity)."""
        unfolding = self.kmesh_unfolding
        if "transforms" not in unfolding:
            st = self.structure
            atom_u = get_orb_atom_idx_u(self)
            species = [str(sp) for sp in st.species]
            transforms = {}
            for op in np.unique(unfolding["op_t"]):
                rot, a = unfolding["ops"][int(op)]
                transforms[int(op)] = None if self._is_identity_op((rot, a)) else get_orbital_transform(
                    rot, a, st.lattice.matrix, st.frac_coords, species, atom_u, self.orb_l_u, self.orb_shell_u
                )
            unfolding["transforms"] = transforms
        return unfolding["transforms"]

    def _unfold_proj(self, proj_tju: np.ndarray, raw_phase: bool) -> np.ndarray:
        """Return the projections of every full-mesh state from those JDFTx computed (see kmesh_unfolding).

        raw_phase: whether proj_tju is in JDFTx's raw orbital convention (i^l times real orbitals; F1), where time
        reversal gives T(-k) = (-1)^l T(k)* instead of T(k)*. Rotations act within an l shell, so they don't care.
        """
        unfolding = self.kmesh_unfolding
        if unfolding is None:
            return proj_tju
        transforms = self._get_orbital_transforms() if np.iscomplexobj(proj_tju) else {}
        tr_factor_u = ((-1.0) ** self.orb_l_u)[None, :] if raw_phase and np.iscomplexobj(proj_tju) else None
        out = np.empty((len(unfolding["src_t"]),) + np.shape(proj_tju)[1:], dtype=np.asarray(proj_tju).dtype)
        for t, (src, op, conj) in enumerate(zip(unfolding["src_t"], unfolding["op_t"], unfolding["conj_t"])):
            p_ju = proj_tju[src]
            if conj:
                p_ju = np.conj(p_ju) if tr_factor_u is None else np.conj(p_ju) * tr_factor_u
            transform = transforms.get(int(op))
            if transform is not None:
                p_ju = apply_orbital_transform(p_ju, transform, unfolding["ks_t"][t])
            out[t] = p_ju
        return out

    def _unfold_mat(self, m_tuv: np.ndarray, raw_phase: bool) -> np.ndarray:
        """Return an orbital matrix <phi_u|M|phi_v> of every full-mesh state from the computed states' ones.

        _unfold_proj maps each band's projections as T' = A_t op(T), op being conj where time reversal is used, so
        the orbitals' own matrix maps as M' = A_t op(M) A_t^dag. A_t is read off by unfolding identity projections.
        """
        unfolding = self.kmesh_unfolding
        if unfolding is None:
            return m_tuv
        eye_tuv = np.broadcast_to(np.eye(np.shape(m_tuv)[-1], dtype=COMPLEX_DTYPE), np.shape(m_tuv))
        a_tuv = self._unfold_proj(eye_tuv, raw_phase=raw_phase).transpose(0, 2, 1)
        m_tuv = m_tuv[unfolding["src_t"]]
        m_tuv[unfolding["conj_t"]] = m_tuv[unfolding["conj_t"]].conj()
        return a_tuv @ m_tuv @ a_tuv.conj().transpose(0, 2, 1)

    @property
    def kmesh_is_reduced(self) -> bool:
        """Return True if JDFTx reduced the k-point mesh by symmetry (fewer states than nspin * prod(kpoint-folding))."""
        return bool(self.jdftx and not self.lti_allowed)

    @property
    def orb_shell_u(self) -> np.ndarray[int]:
        """Return a shell index per orbital (same atom, l and shell n share an index), in shape (nproj,)."""
        if self.jdftx:
            return get_orb_shell_u_from_bandfile_filepath(self.bandfile_header_filepath)
        raise RuntimeError("orb_shell_u is only available for JDFTx calculations")

    @property
    def spin_weight(self) -> int:
        """Return JDFTx's spinWeight: 2 for spintype no-spin (states hold both spins), 1 otherwise."""
        if self.jdftx:
            return 2 if self.outfile.spintype == "no-spin" else 1
        return 2 if self.nspin == 1 else 1

    @property
    def trim_excess_bands(self) -> bool:
        return self._trim_excess_bands

    @trim_excess_bands.setter
    def trim_excess_bands(self, value: bool):
        if value != self._trim_excess_bands:
            if value:
                warnings.warn(
                    "trim_excess_bands is deprecated. It keeps the same nproj bands at every k-point, ranked by the "
                    "sum of |T| over all k-points, and then rescales |T|^2 to be doubly stochastic, which isn't a "
                    "unitary change of the projections. Use enough elec-n-bands and los_orbs instead "
                    "(notes/theory_audit.md, finding F10).",
                    FutureWarning,
                    stacklevel=2,
                )
            self._trim_excess_bands = value
            # Caches first, so re-evaluated matrices are saved to (and loaded from) the new settings directory
            self._init_caches()
            self.alloc_elec_data()

    _trim_excess_bands: bool = False

    """
    los_orbs: If True, performs Lowdin symmetric orthogonalization on the projections at each state. This may
    seem conterintuitive in a framework centered around how orbitals interact with each other,
    but remember that this orthogonality (<u,v>=d_{u,v}) does not eliminate overlap between orbitals
    at individual bands (<u|j><j|v> != 0), only over the sum of all bands present (sum_j <u|j><j|v> = d_{u,v}).
    This is an incredibly useful technique when trying to reformulate our calculation in a LCAO picture, as it
    ensures that for each bond, there is an equal antibond.
    It needs complex projections and at least as many bands as orbitals: alloc_elec_data switches it off, with a
    warning, for fewer bands than orbitals and for |projection|^2 files (finding F18), and this setter refuses to
    switch it on for the latter.
    """

    @property
    def los_orbs(self) -> bool:
        return self._los_orbs

    @los_orbs.setter
    def los_orbs(self, value: bool):
        if value != self._los_orbs:
            if value and self.projections_are_norms:
                raise ValueError(
                    "los_orbs can't be used with this bandProjections file: it holds |projection|^2 "
                    "(band-projection-params <ortho> yes), whose phases are lost, so the orbitals can't be "
                    "orthonormalized within the band space (finding F18)."
                )
            self._los_orbs = value
            # Caches first, so re-evaluated matrices are saved to (and loaded from) the new settings directory
            self._init_caches()
            self.alloc_elec_data()

    _los_orbs: bool = True

    """
    p_uu_consistent: If True, p_uu is first built as p_tj_uu (a population matrix at each state and band), and
    each projection matrix is normalized such that (where v signifies an independent orbital index from u) sum_{u,v} p_tj_uv = f_tj
    (ie the sum of all orbital populations at each band/state is equal to the filling at that state/band).
    This also coincidentally makes the LCAO hamiltonian matrix preserve energy conservation, as it will ensure
    sum_{u,v} h_tj_uv = e_tj * f_tj (as h_tj_uu = p_tj_uu * e_tj).
    Only used by the legacy matrices (legacy_matrices=True). The signed matrices need no such rescaling: their band
    energy sum rule holds by construction (notes/theory_audit.md, findings F2 and F10), except with ortho
    projections, fewer bands than orbitals and los_orbs off, where C = T leaves it 2-4 % short (F21).
    """

    @property
    def p_uu_consistent(self) -> bool:
        return self._p_uu_consistent

    @p_uu_consistent.setter
    def p_uu_consistent(self, value: bool):
        if value != self._p_uu_consistent:
            self._p_uu_consistent = value
            self._init_caches()
            self.alloc_elec_data()
            

    _p_uu_consistent: bool = True

    """
    norm_eigs_for_h: If True (default), eigenvalues are measured from the Fermi level (e - mu) when the Hamiltonian
    matrices are built (h_t_uv, and the legacy h_uu/h_t_uu). For the signed matrices this is H -> H - mu S. In the
    orthonormal basis (los_orbs True) S is the identity, so only diagonal elements change and pair spectra don't,
    except at states where the Löwdin step dropped an orbital direction (S is then a projector, and pair values
    depend on the energy zero). In the non-orthogonal basis (los_orbs False) it shifts pCOHP by -mu * pCOOP
    (Glassey & Hoffmann, J. Chem. Phys. 113, 1698 (2000)). Needs mu, which JDFTx only prints with elec-smearing.
    Without smearing, mu is the midpoint of the HOMO and LUMO (edata.mu_is_estimated; it warns once when used).
    Only if that doesn't exist either (no empty band) does alloc_elec_data switch this off, so the settings string
    says so, warning when that can change pair values (los_orbs False, or a Löwdin direction dropped); setting it
    to True then raises until edata.mu is set. Before finding F20, pair spectra of calculations without smearing
    raised.
    """

    @property
    def norm_eigs_for_h(self) -> bool:
        return self._norm_eigs_for_h

    @norm_eigs_for_h.setter
    def norm_eigs_for_h(self, value: bool):
        if value != self._norm_eigs_for_h:
            if value:
                self._resolve_mu()  # raises, saying how to set it, when there is no mu and none can be estimated (F20)
            self._norm_eigs_for_h = value
            self._init_caches()
            self.alloc_elec_data()
            
    _norm_eigs_for_h: bool = True

    """
    use_ao_matrices: If True (default) and the calculation directory holds JDFTx's `aoOverlap` and `aoHamiltonian`
    files (`dump End AO`), the signed matrices (h_t_uv, s_t_uv) are the exact orbital matrices <phi|O|phi> and
    <phi|H|phi> (ao_s_t_uv, ao_h_t_uv) instead of sums over the computed bands, and the bands' coefficients come from
    the exact overlap. The basis is that of the projections: the Löwdin orbitals phi S^-1/2 for 'band-projection-params
    yes ...' or with los_orbs (H = S^-1/2 H_AO S^-1/2, S = 1, coefficients = those orbitals' projections), else the
    bare orbitals (H_AO, S_AO, coefficients S^-1 T). Results then no longer depend on elec-n-bands, apart from which
    bands are listed, and need no more bands than orbitals (notes/wannier_and_adaptive_basis.md, sections 6.2 and 10;
    notes/theory_audit.md, U1 and F14). Ultrasoft non-orthogonal projections still carry F13. Only for complex
    projections; the legacy matrices (legacy_matrices=True) and the band diagnostics stay band sums.
    """

    @property
    def use_ao_matrices(self) -> bool:
        return self._use_ao_matrices

    @use_ao_matrices.setter
    def use_ao_matrices(self, value: bool):
        if value != self._use_ao_matrices:
            self._use_ao_matrices = value
            self._init_caches()
            self.alloc_elec_data()

    _use_ao_matrices: bool = True

    @property
    def ao_matrices_used(self) -> bool:
        """Return True if the signed matrices come from JDFTx's AO dumps, or from AO matrices set by from_matrices
        (see use_ao_matrices)."""
        if not self.jdftx:
            return bool(self.use_ao_matrices and self._ao_s_t_uv is not None and self._ao_h_t_uv is not None)
        return bool(
            self.jdftx and self.use_ao_matrices and self.aooverlapfile_filepath is not None
            and self.aohamiltonianfile_filepath is not None and self.bandprojfile_is_complex
        )

    @property
    def ao_s_t_uv(self) -> np.ndarray[COMPLEX_DTYPE] | None:
        """Return JDFTx's exact orbital overlap <phi_u|O|phi_v> per state (`aoOverlap`), (nstates, nproj, nproj).

        In the orbital phase of proj_tju (legacy_orbital_phase) and on every state of an unfolded k-mesh
        (kmesh_unfolding). None without the file.
        """
        if self._ao_s_t_uv is None and self.aooverlapfile_filepath is not None:
            self._ao_s_t_uv = self._read_ao_mat_tuv(self.aooverlapfile_filepath)
        return self._ao_s_t_uv

    @property
    def ao_h_t_uv(self) -> np.ndarray[COMPLEX_DTYPE] | None:
        """Return JDFTx's exact orbital Hamiltonian <phi_u|H|phi_v> per state (`aoHamiltonian`), as ao_s_t_uv.

        Not shifted by mu (norm_eigs_for_h only applies to h_t_uv). JDFTx leaves out exact exchange.
        """
        if self._ao_h_t_uv is None and self.aohamiltonianfile_filepath is not None:
            self._ao_h_t_uv = self._read_ao_mat_tuv(self.aohamiltonianfile_filepath)
        return self._ao_h_t_uv

    def _read_ao_mat_tuv(self, filepath: Path) -> np.ndarray[COMPLEX_DTYPE]:
        """Read a `dump End AO` matrix into the conventions of proj_tju: i^l phase (F1), unfolded k-mesh (F5, F12)."""
        m_tuv = get_ao_mat_tuv_from_file(filepath, self.nstates_file, self.nproj)
        if not self.legacy_orbital_phase:
            # T_real = p T_raw, with p_u = i^l_u, means phi_real = conj(p) phi_raw, so M_real = p M_raw p^dag
            phase_u = apply_jdftx_orbital_phase(np.ones((1, 1, self.nproj)), self.orb_l_u)[0, 0]
            m_tuv = phase_u[None, :, None] * m_tuv * phase_u.conj()[None, None, :]
        return self._unfold_mat(m_tuv, raw_phase=self.legacy_orbital_phase)

    @property
    def infile(self) -> JDFTXInfile | None:
        """Return JDFTx input file object from calculation.

        Return JDFTx input file object from calculation.
        """
        if self.jdftx:
            if self._infile is None:
                self._infile = JDFTXInfile.from_file(self.calc_dir / f"{self.fprefix}in")
            return self._infile

    @property
    def outfile(self) -> JDFTXOutfile | None:
        """Return JDFTx output file object from calculation.

        Return JDFTx output file object from calculation.
        """
        if self.jdftx:
            if self._outfile is None:
                self._outfile = JDFTXOutfile.from_file(self.outfile_filepath, none_slice_on_error=True)
            return self._outfile

    @property
    def bandstructure(self) -> BandStructure:
        """Return band structure object from calculation.

        Return band structure object from calculation.
        """
        raise NotImplementedError("BandStructure object not yet implemented")


    @property
    def structure(self) -> Structure:
        """Return pymatgen structure object from calculation.

        Return pymatgen structure object from calculation.
        """
        if self.jdftx:
            return self.outfile.structure
        else:
            return self._structure

    @structure.setter
    def structure(self, value: Structure):
        self._structure = value


    @property
    def nspin(self) -> int:
        """Return number of spins in calculation.

        Return number of spins in calculation.
        """
        if self._nspin is None:
            if self.jdftx:
                self._nspin = self.outfile.nspin
        return self._nspin

    @nspin.setter
    def nspin(self, value: int):
        if value > 0 and isinstance(value, int):
            self._nspin = value
        else:
            raise ValueError(f"Invalid number of spins {value} (must be positive and an integer)")

    @property
    def nstates(self) -> int:
        """Return number of states in calculation.

        Return number of states in calculation.
        """
        if self._nstates is None:
            if self.jdftx:
                unfolding = self.kmesh_unfolding
                self._nstates = self.nstates_file if unfolding is None else len(unfolding["src_t"])
        return self._nstates

    @property
    def nbands(self) -> int:
        """Return number of bands in calculation.

        Return number of bands in calculation.
        """
        if self._nbands is None:
            if self.jdftx:
                self._nbands = get_nbands_from_bandfile_filepath(self.bandfile_header_filepath)
        return self._nbands

    @property
    def nproj(self) -> int:
        """Return number of projections in calculation.

        Return number of projections in calculation.
        """
        if self._nproj is None:
            if self.jdftx:
                self._nproj = get_nproj_from_bandfile_filepath(self.bandfile_header_filepath)
        return self._nproj

    @property
    def norbsperatom(self) -> list[int]:
        """Return number of orbitals per atom in calculation.

        Return number of orbitals per atom in calculation.
        """
        if self._norbsperatom is None:
            if self.jdftx:
                self._norbsperatom = get_norbsperatom_from_bandfile_filepath(self.bandfile_header_filepath)
            else:
                self._norbsperatom = get_norbsperatom_from_edata(self)
        return self._norbsperatom

    @property
    def orb_l_u(self) -> np.ndarray[int]:
        """Return the angular momentum l of each orbital projection, in shape (nproj,)."""
        if self._orb_l_u is None:
            if self.jdftx:
                self._orb_l_u = get_orb_l_u_from_bandfile_filepath(self.bandfile_header_filepath)
            else:
                raise RuntimeError("orb_l_u is only available for JDFTx calculations")
        return self._orb_l_u

    @property
    def nspecies(self) -> list[int]:
        """Return number of unique elements in calculation.

        Return number of unique elements in calculation.
        """
        if self._nspecies is None:
            if self.jdftx:
                self._nspecies = get_nspecies_from_bandfile_filepath(self.bandfile_header_filepath)
            else:
                unique_names, _ = count_ions(self.ion_names)
                self._nspecies = len(list(self.atom_orb_labels_dict.keys()))
        return self._nspecies

    @property
    def ion_names(self) -> list[str]:
        """Return list of atom labels in calculation.

        Return list of atom labels in calculation.
        """
        return [specie.name for specie in self.structure.species]


    @property
    def mu(self) -> REAL_DTYPE:
        """Return chemical potential (Fermi level) of calculation, in Hartree.

        From the last converged `FillingsUpdate` line of the outfile, or as set by the user. JDFTx prints it only with
        elec-smearing; without smearing, crawfish uses the midpoint of the HOMO and LUMO instead (mu_is_estimated;
        see _estimate_mu_from_gap) and warns the first time it is read. Raises ValueError when neither is available.
        A value set by hand isn't part of the cache key (the settings string): matrices, weights and spectra cached
        with another mu (e.g. the estimate) are still loaded, so call reset_cache() after setting it.
        """
        mu = self._resolve_mu()
        if self._mu_is_estimated and not self._warned_estimated_mu:
            self._warned_estimated_mu = True
            homo, lumo = self._mu_gap
            note = ""
            if homo > lumo:
                note = (" The HOMO lies above the LUMO (spin channels or k-points filled separately), so these fillings "
                        "have no single Fermi level and this value is only an energy zero.")
            warnings.warn(
                f"No chemical potential in the outfile (JDFTx prints one only with elec-smearing), so edata.mu is the "
                f"midpoint of the HOMO ({homo:+.6f} Ha) and LUMO ({lumo:+.6f} Ha): {mu:+.6f} Ha.{note} To override, set edata.mu and "
                "call edata.reset_cache() (cached results don't record mu; finding F20).",
                stacklevel=2,
            )
        return mu

    @mu.setter
    def mu(self, value: REAL_DTYPE):
        if np.isreal(value):
            self._mu = value
            self._mu_is_estimated = False
        else:
            raise ValueError(f"Invalid chemical potential value {value} (must be real)")

    @property
    def mu_is_estimated(self) -> bool:
        """Return True if edata.mu is crawfish's HOMO-LUMO midpoint (no mu in the outfile, none set by the user)."""
        if not self._mu_available():
            return False
        return self._mu_is_estimated

    # Set when mu is the HOMO-LUMO midpoint, with (HOMO, LUMO), and once that has been warned about (finding F20)
    _mu_is_estimated: bool = False
    _mu_gap: tuple[float, float] | None = None
    _warned_estimated_mu: bool = False

    def _resolve_mu(self) -> REAL_DTYPE:
        """Return mu (see the mu property) without the warning about an estimated value."""
        if self._mu is None:
            if self.jdftx:
                # Read in Hartree from the outfile, not pymatgen's outfile.mu, whose fallback is in Hartree while its
                # main value is in eV (finding F10)
                mu = get_mu_from_outfile_filepath(self.outfile_filepath)
                if mu is None:
                    # JDFTx prints mu (FillingsUpdate) only with smearing; occupations don't need it (F8)
                    estimate = self._estimate_mu_from_gap()
                    if estimate is None:
                        raise ValueError(
                            "No chemical potential in the outfile, and none can be estimated: the occupations need "
                            "one (elec-smearing without a fillings file), or no band is empty (no LUMO). Set edata.mu "
                            "by hand, e.g. from the eigStats dump, or leave edata.norm_eigs_for_h False (crawfish "
                            "switches it off when there is no LUMO; finding F20)."
                        )
                    mu, homo, lumo = estimate
                    self._mu_gap = (homo, lumo)
                    self._mu_is_estimated = True
                self._mu = mu
            else:
                raise ValueError("mu (Fermi level) must be set by user for non-JDFTx calculations")
        return self._mu

    def _estimate_mu_from_gap(self) -> tuple[float, float, float] | None:
        """Return (mu, HOMO, LUMO) with mu = (HOMO + LUMO) / 2, for a calculation that printed no mu (finding F20).

        HOMO is the highest eigenvalue with occupation >= 0.5 and LUMO the lowest with occupation <= 0.5, over every
        state and band, as in JDFTx's eigStats dump (Dump.cpp; the Si test calculations' eigStats files give the same
        HOMO and LUMO). That dump's "mu" line is something else: the level that gives the electron count
        (ElecInfo::findMu), which lies elsewhere in the gap. Computed in float64 from all bands (before
        trim_excess_bands). Returns None when the occupations themselves need mu (elec-smearing without a fillings
        file), or when no band is occupied or none is empty. Spin channels or k-points filled separately (constant
        fillings with a magnetization) can put the HOMO above the LUMO; the midpoint is then only an energy zero.
        """
        btype = self.outfile.broadening_type
        if self.fillingsfile_filepath is None and btype is not None and btype.lower() != "none":
            return None  # occupations from the smearing need mu: no estimate (and no recursion)
        e_tj, occ_tj = (self.e_tj, self.occ_tj) if self._untrimmed_bands is None else self._untrimmed_bands[:2]
        e_tj, occ_tj = np.asarray(e_tj, dtype=np.float64), np.asarray(occ_tj, dtype=np.float64)
        occupied, empty = occ_tj >= 0.5, occ_tj <= 0.5
        if not occupied.any() or not empty.any():
            return None
        homo, lumo = float(e_tj[occupied].max()), float(e_tj[empty].min())
        return 0.5 * (homo + lumo), homo, lumo



    @property
    def e_tj(self) -> np.ndarray[REAL_DTYPE]:
        """Return eigenvalues of calculation.

        Return eigenvalues of calculation in shape (nstate, nbands).
        """
        if self._e_tj is None:
            if self.jdftx:
                e_tj = get_e_tj_helper(self.eigfile_filepath, self.nstates_file, self.nbands)
                self._e_tj = self._unfold_states(e_tj)
        return self._e_tj

    @e_tj.setter
    def e_tj(self, value: np.ndarray[REAL_DTYPE]):
        if None in [self.nstates, self.nbands]:
            nstates, nbands = np.shape(value)
            self._nstates = nstates
            self._nbands = nbands
            self._e_tj = value
        elif np.shape(value) == (self.nstates, self.nbands):
            self._e_tj = value
        else:
            raise ValueError(
                f"Invalid shape for eigenvalue array {np.shape(value)} (nstates set to {self.nstates}, nbands set to {self.nbands})"
            )

    @property
    def e_sabcj(self) -> np.ndarray[REAL_DTYPE]:
        """Return eigenvalues of calculation.

        Return eigenvalues of calculation in shape (nspin, kfolding[0], kfolding[1], kfolding[2], nbands).
        """
        return self.e_tj.reshape([self.nspin] + list(self.kfolding) + [self.nbands])

    @property
    def proj_tju(self) -> np.ndarray[COMPLEX_DTYPE] | np.ndarray[REAL_DTYPE]:
        """Return projections of calculation.

        Return projections of calculation in shape (nstates, nbands, nproj).
        """
        if self._proj_tju is None:
            if self.jdftx:
                #self._proj_tju = get_proj_tju_from_file(self.bandfile_filepath)
                self._set_proj_tju()
            else:
                self._proj_tju = self.user_proj_tju.copy()
        return self._proj_tju
    
    def _set_proj_tju(self) -> None:
        """ Set the _proj_tju variable.

        Set the _proj_tju variable. Loads from a precompiled binary file if available.
        Else, loads from the dumped text file and backs it up as a binary file, along
        with a stripped text file only containing the header. The backup always holds the raw
        dumped projections; the orbital phase convention (see legacy_orbital_phase) is applied after, and so is the
        square root that turns a |projection|^2 file into amplitudes |T| (see projections_are_norms).
        """
        loaded_from_bandfile = False
        proj_tju = safe_load(self.proj_tju_filepath, allow_pickle=False)
        if proj_tju is None:
            proj_tju = get_proj_tju_from_file(self.bandfile_filepath)
            loaded_from_bandfile = True
        self._proj_tju = proj_tju
        if loaded_from_bandfile:
            self._cache_proj_tju()
        self._proj_tju = self._file_proj_to_amplitude(self._proj_tju)
        if self.jdftx and not self.legacy_orbital_phase and self.bandprojfile_is_complex:
            self._proj_tju = apply_jdftx_orbital_phase(self._proj_tju, self.orb_l_u)
        if self.jdftx:
            # Rebuild every full-mesh state of a reduced k-mesh (findings F5 and F12). T(-k) = T(k)* for real
            # orbitals; in JDFTx's raw convention (legacy_orbital_phase) they are i^l times real ones, which gives
            # T(-k) = (-1)^l T(k)*.
            self._proj_tju = self._unfold_proj(
                self._proj_tju, raw_phase=self.legacy_orbital_phase and self.bandprojfile_is_complex
            )

    def _cache_proj_tju(self) -> None:
        """ Back up bandprojections file in easier to load pieces.

        Back up bandprojections file as a [nstates, nbands, nproj] complex numpy array,
        along with a truncated file only containing the bandprojections header. 
        """
        np.save(self.proj_tju_filepath, self._proj_tju)
        save_bandfile_header(self.bandfile_filepath, self.bandfile_header_filepath)

    @property
    def projections_are_norms(self) -> bool:
        """Return True if the JDFTx bandProjections file holds |projection|^2 instead of complex projections.

        JDFTx writes that with `band-projection-params <ortho> yes`, which is also its default when the command is
        absent (Dump.cpp: bandProjectionNorm(true)). Such files have no phases, so they support pDOS and DOS only:
        crawfish uses the amplitudes |T| = sqrt(file value) as a real proj_tju, skips the Löwdin step (los_orbs is
        switched off) and the band-span check, and the pair functions raise. See finding F18.
        """
        return bool(self.jdftx and not self.bandprojfile_is_complex)

    def _file_proj_to_amplitude(self, proj_tju: np.ndarray) -> np.ndarray:
        """Return the projections JDFTx wrote (or their cached copy) as amplitudes: sqrt of a |projection|^2 file.

        The cache (proj_tju.npy) keeps the raw file values, as written before finding F18, so it stays valid. Before
        F18 the raw |T|^2 was used as if it were T: pDOS squared it again and the Löwdin step ran on it.
        """
        if not self.projections_are_norms:
            return proj_tju
        return np.sqrt(np.maximum(np.asarray(proj_tju, dtype=REAL_DTYPE), REAL_DTYPE(0)))



    @property
    def user_proj_tju(self) -> np.ndarray[COMPLEX_DTYPE] | np.ndarray[REAL_DTYPE]:
        """Return user-defined projections of calculation.

        Return user-defined projections of calculation in shape (nstates, nbands, nproj).
        """
        return self._user_proj_tju

    @user_proj_tju.setter
    def user_proj_tju(self, value: np.ndarray[COMPLEX_DTYPE] | np.ndarray[REAL_DTYPE]):
        t, j, u = np.shape(value)
        self._nproj = u
        self._nbands = j
        self._nstates = t
        self._user_proj_tju = value



    @property
    def broadening(self) -> REAL_DTYPE:
        """Return broadening of calculation.

        Return broadening of calculation.
        """
        if self.jdftx:
            return self.outfile.broadening
        else:
            return self._broadening

    @broadening.setter
    def broadening(self, value: REAL_DTYPE):
        if np.isreal(value) and value >= 0:
            self._broadening = value
        else:
            raise ValueError(f"Invalid broadening value {value} (must be real and positive)")


    @property
    def broadening_type(self) -> str:
        """Return broadening type of calculation.

        Return broadening type of calculation.
        """
        if self.jdftx:
            return self.outfile.broadening_type
        else:
            return self._broadening_type

    @broadening_type.setter
    def broadening_type(self, value: str | None):
        # JDFTx spells these Fermi, Gauss, MP1 and Cold (commands/elec_fillings.cpp); None means no smearing
        if value is not None and value.lower() not in SMEARING_FUNCS and value.lower() != "none":
            raise ValueError(f"Unknown broadening type {value}")
        self._broadening_type = value

    @property
    def occ_tj(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return occupations of calculation.

        Return occupations of calculation in shape (nstates, nbands), per state in [0, 1].
        """
        if self._occ_tj is None:
            if self.fillingsfile_filepath is None:
                self._occ_tj = self._calculate_occ_tj()
            else:
                fillings = np.fromfile(self.fillingsfile_filepath)
                fillings = np.array(fillings, dtype=REAL_DTYPE)
                fillings = self._unfold_states(fillings.reshape(self.nstates_file, self.nbands))
                if not self.legacy_fillings:
                    # JDFTx writes no-spin fillings in [0, 2] (Dump.cpp), but wk_t already carries the factor 2
                    fillings = np.array(fillings / self.spin_weight, dtype=REAL_DTYPE)
                    self._check_electron_count(fillings)
                self._occ_tj = fillings
        return self._occ_tj

    def _calculate_occ_tj(self) -> np.ndarray[REAL_DTYPE]:
        """Compute occupations in [0, 1] from the eigenvalues when there is no `fillings` file (finding F8).

        With smearing this is ElecInfo.cpp::ElecInfo::smear at the outfile's mu. Without smearing, JDFTx uses
        constant fillings (FillingsConst), which don't depend on mu, and prints no mu: ElecInfo.cpp::ElecInfo::setup
        fills the lowest bands of each state with N/2 electrons for no-spin, or (N +/- M)/2 for spin up/down in
        z-spin, M being the `elec-initial-magnetization`. For non-JDFTx data without smearing, states below mu are
        filled.
        """
        if self.jdftx:
            btype, broad = self.outfile.broadening_type, self.outfile.broadening
        else:
            btype, broad = self._broadening_type, self._broadening
        e_tj = np.asarray(self.e_tj, dtype=np.float64)
        if btype is not None and btype.lower() in SMEARING_FUNCS:
            occ_tj = SMEARING_FUNCS[btype.lower()](broad, e_tj, self.mu)
        elif btype is None or btype.lower() == "none":
            if self.jdftx:
                occ_tj = calculate_fillings_constant(e_tj, self._constant_fillings_per_spin())
            else:
                occ_tj = calculate_filling_nobroad(0.0, e_tj, self.mu)
        else:
            raise ValueError(f"Unknown broadening type {btype}")
        occ_tj = np.array(occ_tj, dtype=REAL_DTYPE)
        self._check_electron_count(occ_tj)
        return occ_tj

    def _constant_fillings_per_spin(self) -> list[float]:
        """Return the electrons per state in each spin channel for JDFTx constant fillings (ElecInfo::setup)."""
        n_electrons = self.outfile.total_electrons
        infile = self.outfile.infile
        if "elec-initial-fillings" in infile:
            warnings.warn(
                "This calculation read its initial fillings from a file, which crawfish can't reproduce without "
                "the `fillings` dump. The occupations assume the lowest bands are filled.",
                stacklevel=4,
            )
        if self.nspin == 1:
            return [n_electrons / 2]
        mag = infile.get("elec-initial-magnetization")
        m = float(mag["M"]) if isinstance(mag, dict) else 0.0
        return [(n_electrons + m) / 2, (n_electrons - m) / 2]

    def _check_electron_count(self, occ_tj: np.ndarray[REAL_DTYPE]) -> None:
        """Warn if sum_t w_t sum_j f_tj differs from the electron count JDFTx reports (notes/theory_audit.md, F4)."""
        if not self.jdftx:
            return
        n_expected = getattr(self.outfile, "total_electrons", None)
        if n_expected is None:
            return
        n_found = float(np.sum(np.asarray(self.wk_t, dtype=np.float64)[:, None] * occ_tj))
        if abs(n_found - n_expected) > 1e-2 * max(1.0, abs(n_expected)):
            warnings.warn(
                f"Occupations and k-point weights give {n_found:.4f} electrons, but the outfile reports "
                f"{n_expected:.4f}. Check the spin type and k-point weights of this calculation.",
                stacklevel=3,
            )

    @occ_tj.setter
    def occ_tj(self, value: np.ndarray[REAL_DTYPE]):
        if np.shape(value) == (self.nstates, self.nbands):
            self._occ_tj = value
        else:
            raise ValueError(f"Invalid shape for occupation array {np.shape(value)}")

    def set_weighted_overlap_tjuv(self) -> None:
        if self._weighted_overlap_tjuv is None:
            self._weighted_overlap_tjuv = get_weighted_overlap_tjuv(
                self.proj_tju,
                self.wk_t,
            )

    def reval_mat_uu(self) -> None:
        """Re-evaluate the matrices for the current settings.

        Re-evaluate the matrices for the current settings. Only re-evaluate if the
        the matrices were ever evaluated in the first place.
        """
        mat_names = ["h_t_uu", "p_t_uu", "s_t_uu", "h_uu", "p_uu", "s_uu"]
        for arr_name in mat_names:
            val = getattr(self, f"_{arr_name}")
            if val is not None:
                self.set_mat_uu()
                break
        # Signed matrices (F2): coefficients depend on the projections, so they are always reset
        self._coef_tju = None
        if any(getattr(self, f"_{name}") is not None for name in signed_mat_names):
            self.set_mat_uv()

    def set_mat_uv(self) -> None:
        """Load the signed matrices h_t_uv, s_t_uv, d_t_uv from the cache, or compute and cache them."""
        # mu is read only when H is shifted (F20), and before the cache, so an estimated mu is announced either way
        mu = self.mu if self.norm_eigs_for_h else None
        arrs = {name: safe_load(self.cache_sub_dir / f"{name}.npy", allow_pickle=False) for name in signed_mat_names}
        if any(arr is None for arr in arrs.values()):
            e_tj = self.e_tj - mu if self.norm_eigs_for_h else self.e_tj
            if self.ao_matrices_used:
                # JDFTx's exact <phi|H|phi> and <phi|O|phi> in the projections' basis (see use_ao_matrices)
                h_t_uv, s_t_uv = self.ao_h_t_uv, self.ao_s_t_uv
                if self.los_orbs or self.bandprojfile_is_ortho:
                    x_tuv = get_inv_sqrt_t_uv(s_t_uv)
                    h_t_uv, s_t_uv = x_tuv @ h_t_uv @ x_tuv, np.broadcast_to(np.eye(self.nproj), np.shape(s_t_uv))
                if self.norm_eigs_for_h:
                    h_t_uv = h_t_uv - mu * s_t_uv  # the operator H - mu O, as e - mu in the band sums
                _, _, d_t_uv = get_h_s_d_t_uv(self.coef_tju, self.coef_tju, e_tj, self.occ_tj)
                h_t_uv, s_t_uv = np.asarray(h_t_uv, dtype=COMPLEX_DTYPE), np.asarray(s_t_uv, dtype=COMPLEX_DTYPE)
            else:
                h_t_uv, s_t_uv, d_t_uv = get_h_s_d_t_uv(self.proj_tju, self.coef_tju, e_tj, self.occ_tj)
            arrs = {"h_t_uv": h_t_uv, "s_t_uv": s_t_uv, "d_t_uv": d_t_uv}
            for name, arr in arrs.items():
                np.save(self.cache_sub_dir / f"{name}.npy", arr)
        for name, arr in arrs.items():
            setattr(self, f"_{name}", arr)

    @property
    def coef_tju(self) -> np.ndarray[COMPLEX_DTYPE]:
        """Return the expansion coefficients of each band in the band-projected orbitals, in shape (nstates, nbands, nproj).

        Equal to proj_tju when los_orbs is True, or when JDFTx projected onto orthonormalized orbitals (unless
        legacy_ortho_coefs; F21). Otherwise C_t = P_t pinv(P_t^dag P_t).
        See `crawfish.core.operations.matrix.get_coef_tju`. With JDFTx's AO matrices (ao_matrices_used) the overlap is
        exact: C = proj_tju in an orthonormal basis, C = S_AO^-1 T for the bare orbitals.
        """
        if self._coef_tju is None:
            if not self.ao_matrices_used:
                ortho_file = not self.legacy_ortho_coefs and self.jdftx and self.bandprojfile_is_ortho
                self._coef_tju = get_coef_tju(self.proj_tju, orthonormal=self.los_orbs or ortho_file)
            elif self.los_orbs or self.bandprojfile_is_ortho:
                self._coef_tju = self.proj_tju
            else:
                s_inv_tuv = np.linalg.inv(np.asarray(self.ao_s_t_uv, dtype=np.complex128))
                self._coef_tju = np.asarray(self.proj_tju @ s_inv_tuv.transpose(0, 2, 1), dtype=COMPLEX_DTYPE)
        return self._coef_tju

    @property
    def h_t_uv(self) -> np.ndarray[COMPLEX_DTYPE]:
        """Return the signed state-resolved Hamiltonian <chi_u|H|chi_v> of the band-projected orbitals, (nstates, nproj, nproj).

        Eigenvalues are shifted by -mu when norm_eigs_for_h is True. That only changes the diagonal when los_orbs is
        True (unless the Löwdin step dropped an orbital direction at that state, where S is a projector instead of
        the identity), but in the non-orthogonal basis it shifts the COHP by -mu * COOP. Without smearing, mu is the
        HOMO-LUMO midpoint (see the mu property).
        """
        if self._h_t_uv is None:
            self.set_mat_uv()
        return self._h_t_uv

    @property
    def s_t_uv(self) -> np.ndarray[COMPLEX_DTYPE]:
        """Return the signed state-resolved overlap <chi_u|O|chi_v> of the band-projected orbitals (identity if los_orbs)."""
        if self._s_t_uv is None:
            self.set_mat_uv()
        return self._s_t_uv

    @property
    def d_t_uv(self) -> np.ndarray[COMPLEX_DTYPE]:
        """Return the state-resolved density matrix sum_j f_tj C_tju conj(C_tjv), (nstates, nproj, nproj)."""
        if self._d_t_uv is None:
            self.set_mat_uv()
        return self._d_t_uv

    def get_mat_r0_suv(self, name: str) -> np.ndarray[COMPLEX_DTYPE]:
        """Return the R=0 (same-cell) element of signed matrix `name` ("h", "s" or "d") per spin, (nspin, nproj, nproj)."""
        return get_r0_suv(getattr(self, f"{name}_t_uv"), self.wk_t, self.nspin)

    def get_mat_r_suv(self, name: str, R) -> np.ndarray[COMPLEX_DTYPE]:
        """Return the real-space element <chi_u,0|M|chi_v,R> of signed matrix `name` ("h", "s" or "d") per spin.

        R is a lattice vector (3 ints). Needs the full k-mesh; see `crawfish.core.operations.matrix.get_mat_r_suv`.
        """
        return get_mat_r_suv(getattr(self, f"{name}_t_uv"), self.wk_t, self.ks_t, self.nspin, R)

    def set_mat_uu(self) -> None:
        # mu is read only when the eigenvalues are shifted (F20), and before the cache, as in set_mat_uv
        mu = self.mu if self.norm_eigs_for_h else None
        missing = False
        mat_names = ["h_t_uu", "p_t_uu", "s_t_uu", "h_uu", "p_uu", "s_uu"]
        for arr_name in mat_names:
            arr_cache_path = self.cache_sub_dir / f"{arr_name}.npy"
            arr = safe_load(arr_cache_path, allow_pickle=False)
            if arr is None:
                missing = True
                break
        if missing:
            h_t_uu, p_t_uu, s_t_uu, h_uu, p_uu, s_uu = get_h_p_s_t_uu_and_uu(
                self.proj_tju,
                self.e_tj,
                self.occ_tj,
                self.wk_t,
                p_sc=self.p_uu_consistent,
                norm_eigs_for_h=self.norm_eigs_for_h,
                mu=mu,
            )
            print("saving to", self.cache_sub_dir)
            np.save(self.cache_sub_dir / f"h_t_uu.npy", h_t_uu)
            np.save(self.cache_sub_dir / f"p_t_uu.npy", p_t_uu)
            np.save(self.cache_sub_dir / f"s_t_uu.npy", s_t_uu)
            np.save(self.cache_sub_dir / f"h_uu.npy", h_uu)
            np.save(self.cache_sub_dir / f"p_uu.npy", p_uu)
            np.save(self.cache_sub_dir / f"s_uu.npy", s_uu)
            self._h_t_uu = h_t_uu
            self._p_t_uu = p_t_uu
            self._s_t_uu = s_t_uu
            self._h_uu = h_uu
            self._p_uu = p_uu
            self._s_uu = s_uu
        else:
            print("loading from", self.cache_sub_dir)
            for arr_name in mat_names:
                # Not using safe_load here - corrupted or missing files were already identified.
                # If that doesn't make this process safe, an error should be raised.
                setattr(self, f"_{arr_name}", np.load(self.cache_sub_dir / f"{arr_name}.npy"))


    @property
    def h_t_uu(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return legacy (pre-F2, unsigned) state-resolved hamiltonian matrix of calculation (used when legacy_matrices is True).

        Return state-resolved hamiltonian matrix of calculation in shape (nstate, nproj, nproj).
        """
        if self._h_t_uu is None:
            self.set_mat_uu()
        return self._h_t_uu

    @property
    def p_t_uu(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return legacy (pre-F2, unsigned) state-resolved projection matrix of calculation (used when legacy_matrices is True).

        Return state-resolved projection matrix of calculation in shape (nstate, nproj, nproj).
        """
        if self._p_t_uu is None:
            self.set_mat_uu()
        return self._p_t_uu

    @property
    def s_t_uu(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return legacy (pre-F2, unsigned) state-resolved overlap matrix of calculation (used when legacy_matrices is True).

        Return state-resolved overlap matrix of calculation in shape (nstate, nproj, nproj).
        """
        if self._s_t_uu is None:
            self.set_mat_uu()
        return self._s_t_uu

    @property
    def h_uu(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return legacy (pre-F2, unsigned) hamiltonian matrix of calculation (used when legacy_matrices is True).

        Return hamiltonian matrix of calculation in shape (nproj, nproj).
        """
        if self._h_uu is None:
            self.set_mat_uu()
        return self._h_uu

    @property
    def p_uu(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return legacy (pre-F2, unsigned) projection matrix of calculation (used when legacy_matrices is True).

        Return projection matrix of calculation in shape (nproj, nproj).
        """
        if self._p_uu is None:
            self.set_mat_uu()
        return self._p_uu

    @property
    def s_uu(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return legacy (pre-F2, unsigned) overlap matrix of calculation (used when legacy_matrices is True).

        Return overlap matrix of calculation in shape (nproj, nproj).
        """
        if self._s_uu is None:
            self.set_mat_uu()
        return self._s_uu
    
    @property
    def weighted_overlap_tjuv(self) -> np.ndarray[COMPLEX_DTYPE] | None:
        """Return weighted_overlap_tjuv.

        Return weighted_overlap_tjuv in shape (nstates, nbands, nproj, nproj).
        """
        self.set_weighted_overlap_tjuv()
        return self._weighted_overlap_tjuv

    @property
    def ion_orb_u_dict(self) -> dict[str, int]:
        """Return dictionary mapping atom labels to orbital indices.

        Return dictionary mapping each atom (using key of format 'el #n' (str)) to indices
        (int) of all atomic orbital projections (in 0-based indexing) belonging to
        said atom.
        """
        return self.orbs_idx_dict

    @property
    def atom_orb_labels_dict(self) -> dict[str, int]:
        if self._atom_orb_labels_dict is None:
            if self.jdftx:
                self._atom_orb_labels_dict = get_atom_orb_labels_dict(self.bandfile_header_filepath)
            else:
                raise RuntimeError("atom_orb_labels_dict must be set by user for non-JDFTx calculations")
        return self._atom_orb_labels_dict

    @atom_orb_labels_dict.setter
    def atom_orb_labels_dict(self, value: dict[str, int]):
        self._atom_orb_labels_dict = value

    @property
    def orbs_idx_dict(self) -> dict[str, int]:
        """Return dictionary mapping orbital indices to atom labels.

        Return dictionary mapping each atom (using key of format 'el #n' (str)) to indices
        (int) of all atomic orbital projections (in 0-based indexing) belonging to
        said atom.
        """
        if self._orbs_idx_dict is None:
            unique_ion_names, ion_counts = count_ions(self.ion_names)
            self._orbs_idx_dict = orbs_idx_dict_helper(unique_ion_names, ion_counts, self.norbsperatom)
        return self._orbs_idx_dict

    @property
    def kmap(self) -> list[str]:
        """Return mapping of atom indices to atom labels.

        Return mapping of atom indices to atom labels.
        """
        if self._kmap is None:
            self._kmap = get_kmap_from_edata(self)
        return self._kmap



    @property
    def wk_t(self) -> np.ndarray[REAL_DTYPE]:
        """Return kpoint weights.

        Return kpoint weights in shape (nstates,). They carry the spin factor and sum to 2, as in JDFTx.
        """
        if self._wk_t is None:
            if self.jdftx:
                unfolding = self.kmesh_unfolding
                if unfolding is not None:
                    # Each computed k-point's weight is split evenly over the full-mesh points it stands for
                    self._wk_t = np.array(unfolding["w_raw"][unfolding["src_t"]] * unfolding["wfactor_t"], dtype=REAL_DTYPE)
                elif self.kptsfile_filepath is None and not self.legacy_reduced_kmesh:
                    # The bandProjections header lists every state's k-point and weight, like kPts
                    wk, _, _ = parse_kptsfrom_bandfile_header(self.bandfile_header_filepath)
                    self._wk_t = np.array(wk, dtype=REAL_DTYPE)
                else:
                    self._wk_t = get_wk_t(
                        self.kptsfile_filepath, self.nspin, self.kfolding, self.lti_allowed,
                        legacy=self.legacy_reduced_kmesh,
                    )
        return self._wk_t

    @wk_t.setter
    def wk_t(self, value: np.ndarray[REAL_DTYPE]):
        if len(value) == self.nstates and len(value.shape) == 1:
            self._wk_t = value
        else:
            raise ValueError(
                f"Invalid shape for kpoint weights array {np.shape(value)} (must be nspin*nkpts long and 1-dimensional)"
            )

    

    @property
    def ks_t(self) -> np.ndarray[REAL_DTYPE] | None:
        """Return kpoint coordinates.

        Return kpoint coordinates in shape (nstates, 3), in reciprocal-lattice coordinates.
        """
        if self._ks_t is None:
            if self.jdftx:
                unfolding = self.kmesh_unfolding
                if unfolding is not None:
                    self._ks_t = np.array(unfolding["ks_t"], dtype=REAL_DTYPE)
                else:
                    self._ks_t = get_ks_t(self.kptsfile_filepath, self.bandfile_header_filepath)
        return self._ks_t
    
    @ks_t.setter
    def ks_t(self, value: np.ndarray[REAL_DTYPE]):
        if value.shape == (self.nstates, 3):
            self._ks_t = value
        else:
            raise ValueError(f"Invalid shape for kpoint coordinates array {np.shape(value)} (must be nstates x 3)")


    @property
    def kfolding(self) -> list[int]:
        """Return kpoint folding.

        Return kpoint folding as a list of 3 integers.
        """
        if self._kfolding is None:
            if self.jdftx and self.kmesh_unfolded:
                self._kfolding = get_kfolding_from_outfile_filepath(self.outfile_filepath)
            else:
                self._kfolding = get_kfolding(self.lti_allowed, self.outfile_filepath, self.nspin, self.nstates)
        return self._kfolding

    @kfolding.setter
    def kfolding(self, value: list[int]):
        if len(value) == 3:
            self._kfolding = value
            if self.nspin is None and (self.nstates is not None):
                self._nspin = int(self.nstates / np.prod(value))
        else:
            raise ValueError(f"Invalid shape for kpoint folding array {np.shape(value)} (must be length 3)")


    @property
    def bandprojfile_is_complex(self) -> bool:
        """Return if band projections are complex.

        Return if band projections are complex. (required for coop/cohp analysis)
        """
        if self._complex_bandprojs is None:
            self._complex_bandprojs = is_complex_bandfile_filepath(self.bandfile_header_filepath)
        return self._complex_bandprojs

    @property
    def orbital_completeness_u(self) -> np.ndarray[REAL_DTYPE]:
        """Return how much of each orbital lies in the span of the computed bands, in shape (nproj,).

        The k-point-weighted average over states of sum_j |<phi_u|O|psi_j>|^2, from the projections JDFTx wrote.
        That is the diagonal of the band-space overlap before any Löwdin step. JDFTx normalizes each orbital so
        that <phi|O|phi> = 1, so values near 1 mean the bands represent the orbital fully, while low values mean
        too few bands (`elec-n-bands`). It is independent of crawfish's settings: |T| doesn't depend on the orbital
        phase. On a k-mesh reduced by symmetry it is taken over the unfolded mesh (kmesh_unfolding), since the point
        group mixes the m of a shell and permutes equivalent atoms. See notes/theory_audit.md, findings F7 and F11.
        A |projection|^2 file gives |T|^2 directly (finding F18; before that fix it was squared again).
        """
        if self.jdftx:
            proj = safe_load(self.proj_tju_filepath, allow_pickle=False)
            if proj is None:
                proj = get_proj_tju_from_file(self.bandfile_filepath)
            proj = self._file_proj_to_amplitude(proj)
            if self.kmesh_unfolded:
                proj, wk = self._unfold_proj(proj, raw_phase=True), self.wk_t
            else:
                wk, _, _ = parse_kptsfrom_bandfile_header(self.bandfile_header_filepath)
        else:
            proj, wk = self.user_proj_tju, self.wk_t
        wk = np.asarray(wk, dtype=np.float64)
        per_state = np.sum(np.abs(np.asarray(proj)) ** 2, axis=1)  # (t, u)
        return np.array(np.tensordot(wk, per_state, axes=1) / np.sum(wk), dtype=REAL_DTYPE)

    @property
    def orbital_span_t(self) -> np.ndarray[REAL_DTYPE]:
        """Return, per state, how well the computed bands span the orbitals, in shape (nstates,).

        The smallest eigenvalue of S_t = P_t^dag P_t over its largest, from the projections JDFTx wrote. S_t is the
        overlap of the orbitals' band-space parts at state t, which the Löwdin step (los_orbs) and the
        non-orthogonal coefficients (S^-1 T) both invert. With ortho-orbital projections ('band-projection-params
        yes ...') the true orbital overlap is the identity, so this is the fraction of the worst-represented
        orbital combination that the bands hold. With non-orthogonal projections it also includes the
        conditioning of the true orbital overlap, which isn't dumped (about 2e-3 for N2's s/p orbitals). Values
        far below that mean an orbital combination is missing from the bands at that state: crawfish then
        rebuilds it from bands that barely contain it, or drops it (see legacy_lowdin_cutoff). Independent of
        crawfish's settings, like orbital_completeness_u. See notes/theory_audit.md, finding F11.
        Unavailable for |projection|^2 files, which have no phases (finding F18).
        """
        if self._orbital_span_t is None:
            if self.projections_are_norms:
                raise ValueError(
                    "orbital_span_t is unavailable for this bandProjections file: it holds |projection|^2, and the "
                    "band-space overlap needs the phases of the projections (finding F18). "
                    "orbital_completeness_u still works."
                )
            if self.jdftx:
                proj = safe_load(self.proj_tju_filepath, allow_pickle=False)
                if proj is None:
                    proj = get_proj_tju_from_file(self.bandfile_filepath)
                # Every full-mesh state of a reduced k-mesh (the span is invariant, but which orbitals are weak isn't)
                proj = self._unfold_proj(proj, raw_phase=True)
            else:
                proj = self.user_proj_tju
            span_t = np.zeros(len(proj))
            weakest_tu = np.zeros(np.shape(proj)[::2])
            for t, p_ju in enumerate(np.asarray(proj, dtype=np.complex128)):
                eigs, vecs = np.linalg.eigh(p_ju.conj().T @ p_ju)
                span_t[t] = eigs[0] / eigs[-1]
                weakest_tu[t] = np.abs(vecs[:, 0]) ** 2
            self._orbital_span_t = np.array(span_t, dtype=REAL_DTYPE)
            self._weakest_orbital_tu = weakest_tu
        return self._orbital_span_t

    _orbital_span_t: np.ndarray | None = None
    # |eigenvector|^2 of the smallest eigenvalue behind orbital_span_t, per state, for naming the orbitals in warnings
    _weakest_orbital_tu: np.ndarray | None = None

    def _warn_if_bands_too_few(self, ndropped_t: np.ndarray | None = None) -> None:
        """Warn when the bands leave an orbital combination (nearly) unspanned at some states (finding F11).

        ndropped_t: directions the Löwdin step dropped per state (finding F10), reported in the same warning.
        """
        span_t = self.orbital_span_t
        bad_t = span_t < SPAN_WARN_RTOL
        if ndropped_t is not None and np.any(ndropped_t):
            bad_t = bad_t | (ndropped_t > 0)
        if not np.any(bad_t):
            return
        wk_t = np.asarray(self.wk_t, dtype=np.float64)
        frac = wk_t[bad_t].sum() / wk_t.sum()
        # Which orbitals the missing combinations are made of, summed over atoms of the same element
        share = {}
        for atom, idcs in self.orbs_idx_dict.items():
            labels = self.atom_orb_labels_dict[atom.split(" #")[0]]
            for label, u in zip(labels, idcs):
                key = f"{atom.split(' #')[0]} {label}"
                share[key] = share.get(key, 0.0) + float(np.sum(wk_t[bad_t] * self._weakest_orbital_tu[bad_t, u]))
        total = sum(share.values())
        names = ", ".join(k for k, v in sorted(share.items(), key=lambda kv: -kv[1]) if v >= 0.15 * total)
        dropped = ""
        if ndropped_t is not None and np.any(ndropped_t):
            # The band-space overlap is then a projector, not the identity, so H - mu S changes off-diagonal H too (F15)
            dropped = (f" The Löwdin step (los_orbs) dropped {int(np.sum(ndropped_t))} of these combination(s), "
                       f"below {LOWDIN_RTOL:g}, so they get no weight there, and pair values at those states also "
                       "depend on the energy zero of H (norm_eigs_for_h; finding F15).")
        warnings.warn(
            f"Too few bands: at {int(np.count_nonzero(bad_t))} of {len(bad_t)} states ({100 * frac:.1f}% of the "
            f"k-point weight), an orbital combination is almost missing from the bands (band-space overlap "
            f"eigenvalue below {SPAN_WARN_RTOL:g} of the largest; smallest {float(span_t.min()):.1e}), mostly "
            f"{names}.{dropped} Pair spectra (and pDOS with los_orbs) rebuild the orbitals from these bands, so they "
            "aren't converged in the number of bands, often by several percent. Increase elec-n-bands until "
            "edata.orbital_span_t has no small values (notes/theory_audit.md, findings F10 and F11).",
            stacklevel=3,
        )

    @property
    def bandprojfile_is_ortho(self) -> bool:
        """Return True if JDFTx orthonormalized the orbitals before projecting (band-projection-params yes ...).

        Always False for non-JDFTx data: user projections are onto the bare orbitals."""
        return bool(self.jdftx) and "ortho-orbital-projections" in read_file(self.bandfile_header_filepath)[0]

    @property
    def lti_allowed(self) -> bool:
        """Return if LTI is allowed.

        Return if LTI (linear tetrahedral integration) is allowed (dependent on whether jdftx calculation
        automatically reduced the k-point mesh to a non-MK pack grid, and the existence of a kpts file
        to refer to).
        """
        if self._lti_allowed is None and self.jdftx and self.kmesh_unfolded:
            self._lti_allowed = True  # the unfolded states are the full mesh
        if self._lti_allowed is None:
            with warnings.catch_warnings():
                if not self.legacy_reduced_kmesh:
                    # Reduced meshes are handled (and guarded where it matters) since F5, so the generic
                    # "internal inconsistency" warning is only kept for the legacy behaviour
                    warnings.filterwarnings("ignore", message=".*Internal inconsistency.*")
                self._lti_allowed = _get_lti_allowed(self.bandfile_header_filepath, self.outfile_filepath)
        return self._lti_allowed

    @classmethod
    def from_calc_dir(
        cls, calc_dir: Path, prefix: str | None = None, use_cache_default: bool | None = None,
        autosave_cache: bool = True) -> ElecData:
        """Create ElecData instance from JDFTx calculation directory.

        Create ElecData instance from JDFTx calculation directory.

        Parameters
        ----------
        calc_dir : Path
            Path to calculation directory.
        prefix : str, optional
            Prefix of files in calculation directory, by default None
        """
        instance = ElecData(
            calc_dir=Path(calc_dir), prefix=prefix, use_cache_default=use_cache_default, autosave_cache=autosave_cache
            )
        return instance

    @classmethod
    def from_bandstructure(
        cls,
        bandstructure: BandStructure,
        orbitals: list[str] = None,
        trim_0_orbs: bool = True,
        ) -> ElecData:
        """ Create an ElecData instance from a pymatgen BandStructure object.

        Create an ElecData instance from a pymatgen BandStructure object.

        Parameters
        ----------
        bandstructure: BandStructure
            pymatgen BandStructure object
        orbitals: list[str], optional
            List of orbital names corresponding to the order they are kept in the BandStructure
            projections attribute. If None, orbitals are assumed to be either;
                - ["s"]
                - ["s", "py", "pz", "px"]
                - ["s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2-y2"]
            following PROCAR conventions.
        trim_0_orbs: bool, optional
            If True, orbitals with all-zero projections are removed from the projection tensor.
            If False, all orbitals are kept. (False may cause a RuntimeError if the len(orbitals)*len(atoms) > nbands)
        """
        raise NotImplementedError("Construction from BandStructure not yet implemented - working on it!")
        structure = bandstructure.structure
        ion_nums = [specie.element.Z for specie in structure.species]
        ion_names = [specie.element.symbol for specie in structure.species]
        is_sorted = all(ion_names[i] <= ion_names[i + 1] for i in range(len(ion_names) - 1))
        cls._from_bandstructure_check_projections(bandstructure)
        if not is_sorted:
            raise NotImplementedError("Automatic ion sorting not yet implemented")
        norbsperatom = []
        atom_orb_labels_dict = {}
        for i, el in enumerate(ion_names):
            norbs = len()

    def _from_bandstructure_check_projections(self, bandstructure: BandStructure):
        """Check if projections of BandStructure object contain phase.

        Check if projections of BandStructure object contain phase.

        Parameters
        ----------
        bandstructure: BandStructure
            pymatgen BandStructure object
        """
        if bandstructure.projections is None:
            raise ValueError("BandStructure object must have projections attribute")
        if isinstance(bandstructure.projections, dict):
            if not len(bandstructure.projections.keys()):
                raise ValueError("BandStructure object must have non-empty projections attribute")
            else:
                imag_sum = 0
                neg_real_sum = 0
                pos_real_sum = 0
                for spin in bandstructure.projections.keys():
                    imag_sum += np.sum(np.flatten(np.abs(np.imag(bandstructure.projections[spin]))))
                    neg_real_sum += np.sum(np.flatten(np.real(bandstructure.projections[spin]) < 0))
                    pos_real_sum += np.sum(np.flatten(np.real(bandstructure.projections[spin]) > 0))
                if (imag_sum == 0) and (neg_real_sum == 0):
                    raise ValueError(
                        "BandStructure object must have projections attribute with phase (detected by"
                        "non-zero imaginary part or negative real part)"
                        )
                return True
        else:
            raise ValueError("BandStructure object must have projections attribute of type dict")

    @classmethod
    def as_empty(cls) -> ElecData:
        """Create an empty, non-JDFTx ElecData instance, caching in a new temporary directory.

        Fill it with the setters (see the README, "Creating your own ElecData"), or use from_matrices.
        """
        return cls(calc_dir=None, jdftx=False)

    @classmethod
    def from_matrices(
        cls,
        structure: Structure,
        atom_orb_labels_dict: dict[str, list[str]],
        s_tuv: np.ndarray,
        h_tuv: np.ndarray,
        c_tuj: np.ndarray,
        e_tj: np.ndarray,
        occ_tj: np.ndarray,
        nspin: int = 1,
        kfolding: list[int] | None = None,
        ks_t: np.ndarray | None = None,
        wk_t: np.ndarray | None = None,
        mu: float | None = None,
    ) -> ElecData:
        """Create an ElecData from atomic-orbital matrices, e.g. of a tight-binding code (xTB, DFTB).

        Parameters
        ----------
        structure : Structure
            The atoms, with each species contiguous (as JDFTx orders them).
        atom_orb_labels_dict : dict[str, list[str]]
            Orbital labels per element, in the order of the matrices within each atom (JDFTx's real orbitals:
            ["s", "py", "pz", "px"], then "dxy", "dyz", "dz2", "dxz", "dx2-y2"). The orbitals run atom by atom in
            the order of `structure`; they must be real (no i^l phase).
        s_tuv, h_tuv : np.ndarray, (nstates, nproj, nproj)
            <phi_u|phi_v> and <phi_u|H|phi_v> per state. H is the Hamiltonian whose eigenvectors are c_tuj (for SCC
            codes the converged Fock matrix, not a core Hamiltonian), in Hartree.
        c_tuj : np.ndarray, (nstates, nproj, nbands)
            Band coefficients, psi_j = sum_u c_uj phi_u, normalized: c^dag s c = 1 and h c = s c diag(e).
        e_tj, occ_tj : np.ndarray, (nstates, nbands)
            Eigenvalues (Hartree) and occupations per state in [0, 1] (a closed-shell code's fillings / 2).
        nspin, kfolding, ks_t, wk_t
            States run spin-major, then over the k-mesh: nstates = nspin * prod(kfolding). The defaults are one
            Gamma point; ks_t (reduced coordinates) is needed for more k-points. wk_t carries the spin factor and
            defaults to 2 / nstates (an unreduced mesh).
        mu : float, optional
            Fermi level in Hartree. Without it norm_eigs_for_h is off and H keeps the code's energy zero (in the
            Löwdin basis that only moves on-site terms).

        The matrices take the place of JDFTx's AO dumps (use_ao_matrices): exact, with the Löwdin orbitals
        phi S^-1/2 when los_orbs is True (the default) and the bare orbitals when it is False. Caches go to a new
        temporary directory, so data of different calculations can't share a cache.
        """
        s_tuv, h_tuv, c_tuj = (np.asarray(m, dtype=np.complex128) for m in (s_tuv, h_tuv, c_tuj))
        e_tj, occ_tj = np.asarray(e_tj, dtype=np.float64), np.asarray(occ_tj, dtype=np.float64)
        nstates, nproj, nbands = c_tuj.shape
        kfolding = [1, 1, 1] if kfolding is None else list(kfolding)
        names = [site.species_string for site in structure]
        if s_tuv.shape != (nstates, nproj, nproj) or h_tuv.shape != s_tuv.shape:
            raise ValueError(f"s_tuv and h_tuv must have shape {(nstates, nproj, nproj)} (from c_tuj)")
        if e_tj.shape != (nstates, nbands) or occ_tj.shape != e_tj.shape:
            raise ValueError(f"e_tj and occ_tj must have shape {(nstates, nbands)} (from c_tuj)")
        if nstates != nspin * int(np.prod(kfolding)):
            raise ValueError(f"{nstates} states, but nspin * prod(kfolding) = {nspin * int(np.prod(kfolding))}")
        if ks_t is None and int(np.prod(kfolding)) > 1:
            raise ValueError("ks_t is needed for more than one k-point")
        if sum(1 for i, n in enumerate(names) if i == 0 or n != names[i - 1]) != len(set(names)):
            raise ValueError(f"Each species must be contiguous in the structure (orbital indexing assumes it): {names}")
        if nproj != sum(len(atom_orb_labels_dict[n]) for n in names):
            raise ValueError(f"{nproj} orbitals, but atom_orb_labels_dict gives {sum(len(atom_orb_labels_dict[n]) for n in names)}")
        if occ_tj.min() < -1e-6 or occ_tj.max() > 1 + 1e-6:
            raise ValueError("occ_tj must be per state in [0, 1]; divide a closed-shell code's fillings by 2")
        # Catches a core Hamiltonian passed for the converged one (tblite's "hamiltonian-matrix") and unnormalized c
        sc_tuj = s_tuv @ c_tuj
        tol = 1e-5 * max(1.0, float(np.abs(e_tj).max()))
        if np.abs(h_tuv @ c_tuj - sc_tuj * e_tj[:, None, :]).max() > tol:
            raise ValueError("h c != s c diag(e): h_tuv is not the Hamiltonian of these bands (a core Hamiltonian?)")
        if np.abs(c_tuj.conj().transpose(0, 2, 1) @ sc_tuj - np.eye(nbands)).max() > 1e-5:
            raise ValueError("c^dag s c != 1: the band coefficients are not s-normalized")
        edata = cls.as_empty()
        edata.structure = structure
        edata.atom_orb_labels_dict = atom_orb_labels_dict
        edata.user_proj_tju = np.asarray(sc_tuj.transpose(0, 2, 1), dtype=COMPLEX_DTYPE)  # <phi_u|psi_j>, as JDFTx's
        edata.nspin = nspin
        edata.kfolding = kfolding
        edata.ks_t = np.zeros((nstates, 3), dtype=REAL_DTYPE) if ks_t is None else np.asarray(ks_t, dtype=REAL_DTYPE)
        edata.wk_t = np.full(nstates, 2 / nstates, dtype=REAL_DTYPE) if wk_t is None else np.asarray(wk_t, dtype=REAL_DTYPE)
        edata.e_tj = np.asarray(e_tj, dtype=REAL_DTYPE)
        edata.occ_tj = np.asarray(occ_tj, dtype=REAL_DTYPE)
        edata._ao_s_t_uv = np.asarray(s_tuv, dtype=COMPLEX_DTYPE)
        edata._ao_h_t_uv = np.asarray(h_tuv, dtype=COMPLEX_DTYPE)
        edata._complex_bandprojs = True
        if mu is None:
            edata._norm_eigs_for_h = False
        else:
            edata.mu = mu
        edata._init_caches()  # the settings string may have changed
        edata.alloc_elec_data()
        return edata

    def __init__(
            self, calc_dir: Path, prefix: str | None = None, jdftx: bool = True, use_cache_default: bool | None = None,
            autosave_cache: bool = True):
        """Initialize ElecData instance.

        Initialize ElecData instance.

        Parameters
        ----------
        calc_dir : Path
            Path to calculation directory.
        prefix : str, optional
            Prefix of files in calculation directory, by default None
        jdftx : bool, optional
            If True, calculation directory is a JDFTx calculation, by default True
        use_cache_default : bool, optional
            If True, cache of (state, band) matrices for computed pDOS/pCOHP plots is used by default, by default None
        autosave_cache : bool, optional
            If True, cache of (state, band) matrices for newly computed pDOS/pCOHP plots are saved automatically, by default True
        """
        if jdftx:
            self.jdftx = jdftx
            self.fprefix = self._get_fprefix(prefix)
            self.calc_dir = Path(calc_dir)
            if calc_dir is not None:
                self._set_files_paths()
                # Before the cache directory is made or pymatgen parses the outfile (finding F9)
                check_spintype_supported(get_spintype_from_outfile_filepath(self.outfile_filepath))
                self._set_backup_files_paths()
                self.alloc_elec_data()
        else:
            self.jdftx = False
            # No calculation directory to cache in: a fresh one, so no other data's cache can be picked up
            self.calc_dir = Path(tempfile.mkdtemp(prefix="crawfish_")) if calc_dir is None else Path(calc_dir)
            self.cache_dir = self.calc_dir / ".crawfish_cache"
        self.autosave_cache = autosave_cache
        self._init_caches()
        self.use_cache_default = use_cache_default

    def reset_cache(self):
        """Reset the cache of ElecData instance.

        Reset the cache of ElecData instance. Helpful when downloading updated data for a JDFTx calculation
        that has already been processed.
        """
        # Collect data needed to re-initialize the instance
        calc_dir = self.calc_dir
        autosave_cache = self.autosave_cache
        use_cache_default = self.use_cache_default
        prefix = self.fprefix.rstrip(".")
        jdftx = self.jdftx
        cache_top_dir = self.cache_dir
        # Delete cache directory recursively
        if cache_top_dir is not None and cache_top_dir.exists():
            shutil.rmtree(str(cache_top_dir), ignore_errors=True)
        # Re-initialize the instance with the collected data
        self.__init__(
            calc_dir=calc_dir,
            prefix=prefix,
            jdftx=jdftx,
            use_cache_default=use_cache_default,
            autosave_cache=autosave_cache
        )
        

    
        

    def _set_files_paths(
            self, optional_sufficies: list[str] = ["gvec", "wfn", "kpts", "fillings", "sym", "aooverlap", "aohamiltonian"]):
        if self.fprefix is None:
            raise RuntimeError("File prefix (fprefix) must be set before setting file paths")
        for filetype in ["band", "kpts", "eig", "fillings", "out", "gvec", "wfn", "sym", "aooverlap", "aohamiltonian"]:
            suffix = getattr(self, f"{filetype}file_suffix")
            filepath = self._get_filepath_generic(suffix)
            if filepath is None and filetype not in optional_sufficies:
                raise FileNotFoundError(
                    f"File not found for suffix {suffix} in calculation directory {self.calc_dir} \n hint: Make sure prefix does not contain '.'"
                )
            setattr(self, f"{filetype}file_filepath", filepath)

    def _get_filepath_generic(self, suffix: str) -> Path | None:
        filepath: Path = self.calc_dir / f"{self.fprefix}{suffix}"
        if not filepath.exists():
            return None
        return filepath
    
    def _set_backup_files_paths(self):
        self.cache_dir = self.calc_dir / ".crawfish_cache"
        self.cache_dir.mkdir(exist_ok=True)
        # Must run before anything is loaded from the cache (proj_tju.npy, matrices, weights, spectra)
        validate_cache_dir(self.cache_dir, self._get_source_filepaths())
        self._write_cache_dir_readme()
        for filetype in ["proj_tju", "bandfile_header"]:
            filename = getattr(self, f"{filetype}_filename")
            filepath = self._get_backup_filepath_generic(filename)
            setattr(self, f"{filetype}_filepath", filepath)

    def _get_source_filepaths(self) -> dict[str, Path | None]:
        """Return the output files cached data is derived from, keyed by file suffix."""
        return {
            getattr(self, f"{filetype}file_suffix"): getattr(self, f"{filetype}file_filepath")
            for filetype in source_filetypes
        }

    def _write_cache_dir_readme(self):
        cache_dir_readme_filepath = self.cache_dir / "readme.txt"
        if not cache_dir_readme_filepath.exists():
            with open(cache_dir_readme_filepath, "w") as f:
                f.write("\n".join(cache_dir_readme_lines))
            f.close()
    

    def _get_backup_filepath_generic(self, filename: str) -> Path | None:
        # The file path does not need to exist, as elecdata will write them
        filepath: Path = self.cache_dir / f"{filename}"
        return filepath
    
    # def _get_cache_filepath_generic(self, filename: str) -> Path | None:
    #     filepath: Path = self.cache_sub_dir / f"{filename}"
    #     if not filepath.exists():
    #         return None
    #     return filepath

    @staticmethod
    def _get_fprefix(prefix: str | None = None):
        if prefix is None:
            return ""
        elif isinstance(prefix, str):
            if not len(prefix) or prefix == "$VAR":
                return ""
            else:
                return f"{prefix}."
        else:
            raise ValueError("prefix must be a string or None")

    #######

    def alloc_elec_data(self):
        if self.jdftx:
            self._set_proj_tju()
        else:
            self._proj_tju = self.user_proj_tju.copy()
        if self._untrimmed_bands is not None:
            # _set_proj_tju reloaded every band, so undo an earlier trim_excess_bands. Arrays a setter reset to None
            # are re-derived instead. Before finding F10, the trimmed arrays were indexed with untrimmed band indices.
            for name, arr in zip(["_e_tj", "_occ_tj", "_nbands"], self._untrimmed_bands):
                if getattr(self, name) is not None:
                    setattr(self, name, arr)
            self._untrimmed_bands = None
        #_ = self.proj_tju
        _ = self.occ_tj
        _ = self.e_tj
        # Settings switched off here are set through their private fields, so the settings string (cache key)
        # reflects what is actually done; the caches are re-pointed below if one changed
        settings_before = get_edata_settings_str(self)
        if self.projections_are_norms and self._los_orbs:
            # |projection|^2 files have no phases: no Löwdin step, no band-span check, pDOS only (finding F18)
            self._los_orbs = False
            warnings.warn(
                "This bandProjections file holds |projection|^2 (band-projection-params <ortho> yes, JDFTx's default), "
                "so it supports DOS and pDOS only, from the amplitudes |T|: los_orbs is switched off (the orbitals "
                "can't be orthonormalized without phases), and pCOHP, pCOOP, pCOBI and pCOMO raise. For pair spectra, "
                "rerun with 'band-projection-params yes no' (or 'no no'). See finding F18.",
                stacklevel=3,
            )
        if self.nbands < self.nproj:
            self._trim_excess_bands = False
            if not self.ao_matrices_used:  # the exact AO overlap needs no band space
                if self._los_orbs:
                    warnings.warn(
                        f"This calculation has fewer bands ({self.nbands}) than orbitals ({self.nproj}), so the orbitals "
                        "can't be orthonormalized within the band space: los_orbs is switched off. Increase "
                        "elec-n-bands to use the Löwdin basis.",
                        stacklevel=3,
                    )
                self._los_orbs = False
        if self.trim_excess_bands:
            self._untrimmed_bands = (self.e_tj, self.occ_tj, self.nbands)
            bestj = get_best_bands(self.proj_tju)
            _e_tj = self.e_tj[:, bestj]
            _proj_tju = self.proj_tju[:, bestj, :]
            _occ_tj = self.occ_tj[:, bestj]
            _proj_tju = normalize_square_proj_tju(_proj_tju)
            self._e_tj = _e_tj
            self._proj_tju = _proj_tju
            self._occ_tj = _occ_tj
            self._nbands = self.nproj
        ndropped_t = None
        if self.ao_matrices_used:
            if self.los_orbs and not self.bandprojfile_is_ortho:
                # Projections onto the exact Löwdin orbitals phi S^-1/2, what 'band-projection-params yes' dumps
                x_tuv = get_inv_sqrt_t_uv(self.ao_s_t_uv)
                self._proj_tju = np.asarray(self.proj_tju @ x_tuv.transpose(0, 2, 1), dtype=COMPLEX_DTYPE)
        else:
            if self.los_orbs:
                self._proj_tju, ndropped_t = los_projs_for_orbs(
                    self.proj_tju, legacy=self.legacy_lowdin_cutoff, return_ndropped=True
                )
            if not self.projections_are_norms:
                # One warning for unspanned orbitals (F11) and the directions Löwdin dropped (F10; not counted on the
                # legacy path). The band-space overlap needs phases, so |projection|^2 files skip it (F18).
                self._warn_if_bands_too_few(None if self.legacy_lowdin_cutoff else ndropped_t)
        self._switch_off_norm_eigs_without_mu(ndropped_t)
        if getattr(self, "cache_sub_dir", None) is not None and get_edata_settings_str(self) != settings_before:
            # A setter pointed the caches at the requested settings before calling this
            self._init_caches()
        self.reval_mat_uu()

    # Set when alloc_elec_data switched norm_eigs_for_h off for lack of mu, and once that has been warned about (F20)
    _norm_eigs_off_without_mu: bool = False
    _warned_energy_zero: bool = False

    def _mu_available(self) -> bool:
        """Return True if mu is set by the user, printed in the outfile, or can be estimated (no warning)."""
        try:
            self._resolve_mu()
        except ValueError:
            return False
        return True

    def _switch_off_norm_eigs_without_mu(self, ndropped_t: np.ndarray | None) -> None:
        """Switch norm_eigs_for_h off when there is no mu at all, warning where pair values depend on it (F20).

        JDFTx prints mu only with elec-smearing; without one, mu is the HOMO-LUMO midpoint (_estimate_mu_from_gap).
        This is the fallback for calculations where that estimate doesn't exist either (no empty band, so no LUMO).
        Before finding F20, the default pair spectra of such calculations raised when the Hamiltonian was built. In
        the Löwdin basis the energy zero only changes the diagonal of H, so pair values are the same either way,
        except at states where the Löwdin step dropped an orbital direction (finding F15); in the non-orthogonal
        basis it shifts pCOHP by -mu * pCOOP. Only those cases warn, once, including when a later setting (e.g.
        los_orbs False) brings them about.
        """
        if self.jdftx and self._norm_eigs_for_h and not self._mu_available():
            self._norm_eigs_for_h = False
            self._norm_eigs_off_without_mu = True
        if not self._norm_eigs_off_without_mu or self._norm_eigs_for_h or self._warned_energy_zero:
            return
        dropped = ndropped_t is not None and bool(np.any(ndropped_t))
        if (self.los_orbs and not dropped) or self._mu_available():
            return
        self._warned_energy_zero = True
        where = (f"At the {int(np.count_nonzero(ndropped_t))} states where the Löwdin step dropped an orbital "
                 "direction" if self.los_orbs else "In the non-orthogonal basis (los_orbs False)")
        warnings.warn(
            "No chemical potential in the outfile, and none can be estimated (no empty band, so no LUMO), so "
            "norm_eigs_for_h is switched off: H is built from the eigenvalues as JDFTx printed them. "
            f"{where}, pair values depend on that energy zero. To measure from a Fermi level, set edata.mu by hand "
            "(e.g. from the eigStats dump) and then edata.norm_eigs_for_h = True (findings F15 and F20).",
            stacklevel=4,
        )

    #################

    def unnorm_projs(self) -> None:
        """Remove normalization from projections.

        Remove normalization from projections.
        """
        self._proj_tju = None
        self._coef_tju = None
        _ = self.proj_tju
        self.norm_idx = None
        return None
    
    def _init_caches(self):
        # self.cache_dir = self.calc_dir / ".crawfish_cache"
        # self.cache_dir.mkdir(exist_ok=True)
        self.cache_sub_dir = self.cache_dir / get_edata_settings_str(self)
        self.cache_sub_dir.mkdir(exist_ok=True, parents=True)
        for mat in cache_mats:
            setattr(self, f"{mat}_cache", CachedFunction(self.cache_sub_dir / f"{mat}.npz", auto_save=self.autosave_cache))
        self.load_caches()

    def backup_cache(self) -> None:
        """Backup cache of "tj" matrices.

        Backup cache of "tj" matrices.
        """
        # self.cache_dir = self.calc_dir / ".crawfish_cache"
        # self.cache_dir.mkdir(exist_ok=True)
        for mat in cache_mats:
            cached_func: CachedFunction = getattr(self, f"{mat}_cache")
            cached_func.save_cache()
        

    def load_caches(self) -> None:
        """Load caches of "tj" matrices.

        Load caches of "tj" matrices.
        """
        self.cache_dir = self.calc_dir / ".crawfish_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.cache_sub_dir = self.cache_dir / get_edata_settings_str(self)
        for mat in cache_mats:
            cached_func: CachedFunction = getattr(self, f"{mat}_cache")
            cached_func.load_cache()


def count_ions(ionnames: list[str]) -> tuple[list[str], list[int]]:
    """Count the number of each unique atom in a list of atom labels.

    Return a list of unique atom labels and a list of the number each atom type
    appears in the input list.

    Parameters
    ----------
    ionnames : list[str]
        List of atom labels.

    Returns
    -------
    ion_names : list[str]
        List of unique atom labels.
    ion_counts : list[int]
        List of number of each atom type in input list.
    """
    unique_ion_names = []
    unique_ion_counts = []
    for name in ionnames:
        if name not in unique_ion_names:
            unique_ion_names.append(name)
            unique_ion_counts.append(ionnames.count(name))
    return unique_ion_names, unique_ion_counts


def orbs_idx_dict_helper(ion_names: list[str], ion_counts: list[int], norbsperatom: list[int]) -> dict:
    """Return a dictionary mapping orbital indices to atom labels.

    Returns a dictionary mapping each atom (using key of format 'el #n' (str),
    where el is atom id, and n is number of specific atom as it appears in JDFTx
    out file using 1-based indexing) to indices (int) of all atomic orbital
    projections (in 0-based indexing) belonging to said atom.

    Parameters
    ----------
    ion_names : list[str]
        List of atom labels.
    ion_counts : list[int]
        List of atom counts.
    norbsperatom : list[int]
        List of number of orbitals per atom.

    Returns
    -------
    orbs_dict_out : dict
        Dictionary mapping atom labels to orbital indices.
    """
    orbs_dict_out = {}
    iOrb = 0
    atom = 0
    for i, count in enumerate(ion_counts):
        for atom_num in range(count):
            atom_label = ion_names[i] + " #" + str(atom_num + 1)
            norbs = norbsperatom[atom]
            orbs_dict_out[atom_label] = list(range(iOrb, iOrb + norbs))
            iOrb += norbs
            atom += 1
    return orbs_dict_out


def _get_data_and_path(data: ElecData | None, calc_dir: Path | str | None):
    if data is None and calc_dir is not None:
        if isinstance(calc_dir, str):
            calc_dir = Path(calc_dir)
        data = ElecData.from_calc_dir(calc_dir)
    elif calc_dir is None and data is not None:
        calc_dir = data.calc_dir
    elif data is not None and calc_dir is not None:
        if data.calc_dir != calc_dir:
            raise ValueError("calc_dir and data.calc_dir must be the same")
    else:
        raise ValueError("Must provide at least a calc_dir or a data=ElecData (both cannot be none)")
    return data, calc_dir


def get_best_bands(unnorm_proj_tju):
    np.shape(unnorm_proj_tju)[0]
    nbands = np.shape(unnorm_proj_tju)[1]
    nproj = np.shape(unnorm_proj_tju)[2]
    band_proj_sums = np.zeros(nbands)
    for j in range(nbands):
        band_proj_sums[j] = np.sum(np.abs(unnorm_proj_tju[:, j, :]), axis=(0, 1))
    idcs = np.argsort(band_proj_sums)[::-1]
    idcs_select = idcs[:nproj]
    idcs_sort = np.argsort(idcs_select)
    idcs_return = [idcs_select[i] for i in idcs_sort]
    return idcs_return


# Occupations in [0, 1] as in ElecInfo.cpp::ElecInfo::smear, with x = (eig - mu) / (2 * broadening). They take
# scalars or arrays (the old math.erf versions raised TypeError on arrays, finding F8)
def calculate_filling_fermi(broadening: float, eig: float | np.ndarray, efermi: float) -> float | np.ndarray:
    x = (eig - efermi) / (2.0 * broadening)
    filling = 0.5 * (1 - np.tanh(x))
    return filling


def calculate_filling_gauss(broadening: float, eig: float | np.ndarray, efermi: float) -> float | np.ndarray:
    x = (eig - efermi) / (2.0 * broadening)
    filling = 0.5 * erfc(x)
    return filling


def calculate_filling_mp1(broadening: float, eig: float | np.ndarray, efermi: float) -> float | np.ndarray:
    x = (eig - efermi) / (2.0 * broadening)
    filling = 0.5 * erfc(x) - x * np.exp(-1 * x**2) / (2 * np.pi**0.5)
    return filling


def calculate_filling_cold(broadening: float, eig: float | np.ndarray, efermi: float) -> float | np.ndarray:
    x = (eig - efermi) / (2.0 * broadening)
    filling = 0.5 * erfc(x + 0.5**0.5) + np.exp(-1 * (x + 0.5**0.5) ** 2) / (2 * np.pi) ** 0.5
    return filling


def calculate_filling_nobroad(broadening: float, eig: float | np.ndarray, efermi: float) -> float | np.ndarray:
    # Step function: 1 below mu, 0 above, 1/2 at mu. It was np.heaviside(eig, efermi), which filled every state
    # above 0 Ha regardless of mu (F8)
    filling = np.heaviside(efermi - eig, 0.5)
    return filling


SMEARING_FUNCS = {
    "fermi": calculate_filling_fermi,
    "gauss": calculate_filling_gauss,
    "mp1": calculate_filling_mp1,
    "cold": calculate_filling_cold,
}


def calculate_fillings_constant(e_tj: np.ndarray, nelec_per_state_s: list[float]) -> np.ndarray:
    """Return JDFTx's constant fillings (no smearing) in shape (nstates, nbands).

    Each state of spin s gets nelec_per_state_s[s] electrons, filling bands from the lowest up with occupation 1 and
    a fractional last band, as in ElecInfo.cpp::ElecInfo::setup. States are spin-major, as everywhere in crawfish.
    """
    nstates, nbands = np.shape(e_tj)
    nspin = len(nelec_per_state_s)
    occ_tj = np.zeros((nstates, nbands), dtype=REAL_DTYPE)
    for t in range(nstates):
        order = np.argsort(e_tj[t], kind="stable")
        remaining = nelec_per_state_s[t * nspin // nstates]
        for j in order:
            occ_tj[t, j] = min(1.0, max(0.0, remaining))
            remaining -= occ_tj[t, j]
    return occ_tj


cache_dir_readme_lines = [
    "This is the crawfish cache directory for this calculation directory.",
    "",
    "The files within this directory are stored here for faster loading in subsequent analyses.",
    "",
    "The files `proj_tju.npy` and `bandProjections_header` contain all of the data contained in",
    "the original `bandProjections` file for <50% the size, and can be parsed at <1% the time.",
    "",
    "The directories in this directory are named after the settings used for the created ElecData",
    "object. Within each of these directories are the binary files for the evaluated atomic",
    "matrices (ie h_t_uu, h_uu, p_t_uu, ...) for those particular settings, as well as ",
    "pickled weight matrices for creating pdos/pcomo/pcoop/pcohp/pcobi spectra. Use of ",
    "the latter pickled matrices can be disabled when running the spectral functions with ",
    "`use_cache`.",
    "",
    "The sub-directories of these sub-directories are named after particular energy ranges (with",
    " the syntax `erange_emin_emax_estep`). Within these sub-sub-directories are  ",
    "sub-sub-sub-directories named after spectral functions (pdos/pcomo...) and hold ",
    "binary files of evaluated spectra, named after settings used to create the spectrum ",
    "(ie the ion indices, orbitals selected, spin separation, lti parameters, ...). ",
    "These spectra are saved and loaded by default when running the spectral functions, ",
    "but can be disabled by `use_cached_spectrum` (to disable loading) and ",
    "`save_spectrum` (to disable saving). This functionality provides the most utility ",
    "for lti spectra. Gaussian spectra still get a speed-up, but it is hardly noticable.",
    "",
    "`cache_stamp.json` records the size, modification time (POSIX/UTC) and sha256 of each output",
    "file used, plus the crawfish version and commit that wrote the cache. On loading, the cache is",
    "cleared if an output file changed, or partially cleared if the cache predates an update listed",
    "in `crawfish/result_changes.py`. Files copied without preserving modification times are",
    "compared by hash instead, so caches prepared on a remote machine stay valid.",
]