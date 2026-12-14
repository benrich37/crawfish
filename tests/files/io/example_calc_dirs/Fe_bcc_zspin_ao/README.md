# Fe_bcc_zspin_ao

Made 2026-12-13 to test crawfish's reading of JDFTx's exact atomic-orbital matrices (`dump End AOmatrices`, files
`aoOverlap` and `aoHamiltonian`; see `graphene_ao_full/README.md`) for spin-polarized and ultrasoft calculations,
which the `graphene_ao_*` fixtures (no-spin, norm-conserving) don't cover. The dump comes from upstream JDFTx master
at `77f17c04` (the merge of PR #462), built in `~/Desktop/jdftx_hold/build_master` (its outfile prints the stale git
hash `19647f2f`). The run was `~/Desktop/jdftx_hold/build_master/jdftx -c 8 -i in -o out -d` (5 s).

Ferromagnetic bcc Fe (primitive cell, a = 5.42 bohr) with the GBRV ultrasoft `fe_pbe_v1.5.uspp` (13 orbitals:
3s 3p 3d 4s 4p) at 20/100 Ha, PBE, `spintype z-spin` (moment 3.45 on this coarse mesh), a 2x2x2 mesh with
`symmetries none` (16 states, spin-major: all up-spin k-points, then all down-spin), 20 bands, Fermi smearing
0.01 Ha and ortho projections (`band-projection-params yes no`, exact for ultrasoft, unlike the non-orthogonal ones;
notes/theory_audit.md, F13).

Made, with the end-to-end checks (band-count convergence, reduced meshes, an SG15 Fe and an ultrasoft graphene), by
`make_runs.sh` and `checks.py` in `~/Desktop/jdftx_hold/ao_matrices_upstream/e2e/`. The bond IpCOHP to the nearest
neighbour (image (1, 0, 0)) is -0.253838 Ha from the AO matrices; band sums of 20, 30 and 60-band runs give
-0.254751, -0.253624 and -0.253801 Ha.
