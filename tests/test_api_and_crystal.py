"""Section 2: Crystal & Off-Axis Frame Preservation (`C5`, `ISSUE-10`, `SOL_62 TRAP C5`) + Tensor Projectors."""
from __future__ import annotations

import math
from pathlib import Path
import re
import warnings

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar
import pytest
from scipy.spatial.transform import Rotation
import symresp as sr

from conftest import ALPHA_STRUCTS, MN3SN_POSCAR, POLISH_FIXTURES, SYMRESP_RUNS, make_wb_system

PRIM_CO3SN2S2_CIF_TEXT = """data_Co3Sn2S2_prim
_cell_length_a   5.35862581
_cell_length_b   5.35862581
_cell_length_c   5.35862581
_cell_angle_alpha 59.98486631
_cell_angle_beta  59.98486631
_cell_angle_gamma 59.98486631
_symmetry_space_group_name_H-M 'P 1'
_symmetry_Int_Tables_number 1
loop_
_symmetry_equiv_pos_as_xyz
 'x, y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Sn1 Sn 0.00000000 0.00000000 0.00000000
Sn2 Sn 0.50000000 0.50000000 0.50000000
Co1 Co 0.00000000 0.00000000 0.50000000
Co2 Co 0.50000000 0.00000000 0.00000000
Co3 Co 0.00000000 0.50000000 0.00000000
S1  S  0.28300000 0.28300000 0.28300000
S2  S  0.71700000 0.71700000 0.71700000
"""

PRIM_CO3SN2S2_MCIF_TEXT = """data_Co3Sn2S2_prim_mag
_cell_length_a   5.35862581
_cell_length_b   5.35862581
_cell_length_c   5.35862581
_cell_angle_alpha 59.98486631
_cell_angle_beta  59.98486631
_cell_angle_gamma 59.98486631
loop_
_space_group_symop_magn_operation.id
_space_group_symop_magn_operation.xyz
1 x,y,z,+1
2 z,x,y,+1
3 y,z,x,+1
4 -x,-y,-z,+1
5 -z,-x,-y,+1
6 -y,-z,-x,+1
7 -y,-x,-z,-1
8 -z,-y,-x,-1
9 -x,-z,-y,-1
10 y,x,z,-1
11 z,y,x,-1
12 x,z,y,-1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Sn1 Sn 0.00000000 0.00000000 0.00000000
Sn2 Sn 0.50000000 0.50000000 0.50000000
Co1 Co 0.00000000 0.00000000 0.50000000
S1  S  0.28300000 0.28300000 0.28300000
loop_
_atom_site_moment.label
_atom_site_moment.crystalaxis_x
_atom_site_moment.crystalaxis_y
_atom_site_moment.crystalaxis_z
Co1 0.1905 0.1905 0.1905
"""


def _kron_power(Q: np.ndarray, rank: int) -> np.ndarray:
    out = np.ones((1, 1), dtype=np.float64)
    for _ in range(rank):
        out = np.kron(out, Q)
    return out


def _orthoframe(L: np.ndarray) -> np.ndarray:
    ex = L[0] / np.linalg.norm(L[0])
    ez = np.cross(L[0], L[1])
    ez /= np.linalg.norm(ez)
    return np.stack((ex, np.cross(ez, ex), ez))


def test_primitive_rhombohedral_co3sn2s2_cif_off_axis_preservation(tmp_path):
    """C5 & SOL_62 TRAP C5: off-axis primitive rhombohedral 02_Co3Sn2S2.cif succeeds with mtb_lattice=None."""
    pinned_cif = ALPHA_STRUCTS / "02_Co3Sn2S2.cif"
    if pinned_cif.is_file():
        cif_path = pinned_cif
    else:
        cif_path = tmp_path / "02_Co3Sn2S2.cif"
        cif_path.write_text(PRIM_CO3SN2S2_CIF_TEXT, encoding="utf-8")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cr = sr.prepare_crystal(cif_path)

    assert not [
        w for w in caught if issubclass(w.category, DeprecationWarning) or "OLD_ERROR_HANDLING" in str(w.message)
    ]
    assert cr.mtb_lattice is None
    # Note: IT 166 (R-3m) Type-I colorless group is BNS 166.97; nonmagnetic .cif always has gray Type-II group 166.98 (R-3m1').
    assert cr.bns == "166.98"
    assert cr.msg_type == 2
    assert len(cr.species) == 7
    assert len(cr.mtb_ops) == 24
    assert np.allclose(cr.cart_moments, 0.0)

    # allowed_tensors works across all 19 registry entries in the off-axis frame
    allowed = sr.allowed_tensors(cr)
    assert len(allowed) == 19
    assert allowed["ahc"].n_free == 0      # nonmagnetic gray group R-3m1' forbids AHC
    assert allowed["drude"].n_free == 2    # uniaxial conductivity: in-plane vs 3-fold axis
    assert allowed["shc"].n_free > 0

    # WannierModel with matching off-axis lattice works and evaluates responses
    tau = np.zeros((4, 3), dtype=np.float64)
    tau[2:] = [0.5, 0.5, 0.5]
    blocks = {
        (0, 0, 0): np.diag([-0.6, -0.6, 0.7, 0.7]).astype(np.complex128),
        (1, 0, 0): 0.15 * np.eye(4, dtype=np.complex128),
        (-1, 0, 0): 0.15 * np.eye(4, dtype=np.complex128),
    }
    sys_r = make_wb_system(cr.lattice, tau, blocks, spin="interlaced")
    wm = sr.WannierModel(sys_r, cr, spin_order="interlaced")
    assert wm.num_wann == 4
    res = sr.compute_responses(wm, observables=("electrons", "drude", "ahc"), efermi=0.0, nk=(4, 4, 4), temp_k=300.0)
    assert np.allclose(res.values["ahc"], 0.0, atol=1e-13)
    assert np.all(np.isfinite(res.values["drude"]))

    # build_model rejects off-axis crystal cleanly with ValueError
    with pytest.raises(ValueError, match="crystallographic axes|mtb_lattice is None"):
        sr.build_model(cr, {"Co": ["d"]}, max_shell=1)

    # Contrast: hexagonal 02_Co3Sn2S2.mcif has mtb_lattice != None and BNS 166.101
    cr_hex = sr.prepare_crystal(ALPHA_STRUCTS / "02_Co3Sn2S2.mcif")
    assert cr_hex.bns == "166.101"
    assert cr_hex.mtb_lattice is not None


def test_so3_rotated_mcif_poscar_and_arrays_tensor_covariance(tmp_path):
    """SO(3)-rotated .mcif, POSCAR, and arrays preserve frame and transform allowed_tensors as R^(x r)."""
    # 1) Off-axis primitive magnetic rhombohedral .mcif (BNS 166.101, mtb_lattice is None) vs symmetric [111] arrays
    mcif_path = tmp_path / "Co3Sn2S2_prim.mcif"
    mcif_path.write_text(PRIM_CO3SN2S2_MCIF_TEXT, encoding="utf-8")
    cr_mcif = sr.prepare_crystal(mcif_path)
    assert cr_mcif.bns == "166.101"
    assert cr_mcif.msg_type == 3
    assert cr_mcif.mtb_lattice is None
    assert sr.allowed_tensors(cr_mcif, ["ahc"])["ahc"].n_free == 1

    # Compare projectors against [111]-aligned primitive cell related by exact SO(3) rotation Q
    a_r = 5.35862581
    alpha = math.radians(59.98486631)
    s_plus = a_r * math.sqrt(1.0 + 2.0 * math.cos(alpha))
    s_minus = a_r * math.sqrt(1.0 - math.cos(alpha))
    p = (s_plus + 2.0 * s_minus) / 3.0
    q = (s_plus - s_minus) / 3.0
    L_111 = np.array([[p, q, q], [q, p, q], [q, q, p]], dtype=np.float64)
    pos_prim = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.283, 0.283, 0.283],
        [0.717, 0.717, 0.717],
    ]
    sp_prim = ["Sn", "Sn", "Co", "Co", "Co", "S", "S"]
    m111 = [0.19, 0.19, 0.19]
    mag_111 = [[0, 0, 0], [0, 0, 0], m111, m111, m111, [0, 0, 0], [0, 0, 0]]
    cr_111 = sr.prepare_crystal_from_arrays(L_111, pos_prim, sp_prim, mag_111)
    assert cr_111.bns == "166.101"
    assert cr_111.mtb_lattice is not None

    Q_frame = _orthoframe(cr_mcif.lattice).T @ _orthoframe(cr_111.lattice)
    assert np.allclose(Q_frame.T @ Q_frame, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(Q_frame) - 1.0) < 1e-12
    for obs in ("ahc", "hall_vector", "drude", "shc", "spin_drude", "bcd"):
        c_a = sr.tensor_constraint(cr_111, obs)
        c_b = sr.tensor_constraint(cr_mcif, obs)
        Kr = _kron_power(Q_frame, c_a.spec.rank)
        assert c_a.n_free == c_b.n_free
        assert np.allclose(c_b.projector, Kr @ c_a.projector @ Kr.T, atol=1e-11)

    # 2) SO(3)-rotated POSCAR (27 deg around (1, 2, 3))
    s_vasp = Poscar.from_file(str(MN3SN_POSCAR), check_for_POTCAR=False).structure
    Q_rot = Rotation.from_rotvec(math.radians(27.0) * np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)).as_matrix()
    rot_struct = Structure(Lattice(s_vasp.lattice.matrix @ Q_rot.T), s_vasp.species, s_vasp.frac_coords)
    rot_poscar = tmp_path / "CONTCAR.rotated"
    Poscar(rot_struct).write_file(str(rot_poscar))

    cr_vasp_orig = sr.prepare_crystal(MN3SN_POSCAR)
    cr_vasp_rot = sr.prepare_crystal(rot_poscar)
    assert cr_vasp_rot.bns == cr_vasp_orig.bns
    assert cr_vasp_rot.msg_type == 2
    assert cr_vasp_rot.mtb_lattice is None
    assert np.allclose(cr_vasp_rot.lattice, s_vasp.lattice.matrix @ Q_rot.T, atol=1e-4)
    with pytest.raises(ValueError):
        sr.build_model(cr_vasp_rot, {"Mn": ["s"]})
    for obs in ("drude", "shc", "quantum_metric"):
        P0 = sr.tensor_constraint(cr_vasp_orig, obs).projector
        Pr = sr.tensor_constraint(cr_vasp_rot, obs).projector
        Kr = _kron_power(Q_rot, sr.TENSOR_REGISTRY[obs].rank)
        assert np.allclose(Pr, Kr @ P0 @ Kr.T, atol=1e-10)

    # 3) SO(3)-rotated magnetic arrays (RuO2 N||x, BNS 58.398)
    L_ru = np.diag([4.4968, 4.4968, 3.1049])
    frac_ru = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.30558, 0.30558, 0.0],
        [0.69442, 0.69442, 0.0],
        [0.80558, 0.19442, 0.5],
        [0.19442, 0.80558, 0.5],
    ]
    mom_ru = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * 4)
    cr_ru0 = sr.prepare_crystal_from_arrays(L_ru, frac_ru, ["Ru", "Ru", "O", "O", "O", "O"], mom_ru)
    cr_rur = sr.prepare_crystal_from_arrays(
        L_ru @ Q_rot.T, frac_ru, ["Ru", "Ru", "O", "O", "O", "O"], mom_ru @ Q_rot.T
    )
    assert cr_rur.bns == cr_ru0.bns == "58.398"
    assert cr_rur.mtb_lattice is None
    for obs in sr.TENSOR_REGISTRY:
        P0 = sr.tensor_constraint(cr_ru0, obs).projector
        Pr = sr.tensor_constraint(cr_rur, obs).projector
        Kr = _kron_power(Q_rot, sr.TENSOR_REGISTRY[obs].rank)
        assert np.allclose(Pr, Kr @ P0 @ Kr.T, atol=1e-12), obs


def test_strained_displaced_partial_occupancy_and_handedness_rejected(tmp_path):
    """SOL_62 TRAP C5: _OffAxisFrameError never swallows genuine metric, position, moment, or CIF failures."""
    Q_rot = Rotation.from_rotvec(math.radians(19.0) * np.array([2.0, -1.0, 3.0]) / math.sqrt(14.0)).as_matrix()

    # Tetragonal RuO2 with tetragonal-breaking metric strain > metric_tol (0.0008 vs metric_tol=1e-4, symprec=0.05)
    L_strained = np.diag([4.4968 * (1.0 + 8e-4), 4.4968 * (1.0 - 8e-4), 3.1049])
    frac_ru = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.30558, 0.30558, 0.0],
        [0.69442, 0.69442, 0.0],
        [0.80558, 0.19442, 0.5],
        [0.19442, 0.80558, 0.5],
    ]
    sp_ru = ["Ru", "Ru", "O", "O", "O", "O"]
    for L_test in (L_strained, L_strained @ Q_rot.T):
        with pytest.raises(ValueError, match="strains its metric"):
            sr.prepare_crystal_from_arrays(L_test, frac_ru, sp_ru, symprec=0.05, metric_tol=1e-4)

    # Displaced atom (> symprec):
    # (a) .mcif with displaced symmetry-equivalent site (> symprec) raises ValueError (both hex & off-axis rhombohedral .mcif!)
    bad_mcif_disp = tmp_path / "bad_disp.mcif"
    bad_mcif_disp.write_text(
        PRIM_CO3SN2S2_MCIF_TEXT.replace(
            "S1  S  0.28300000 0.28300000 0.28300000",
            "S1  S  0.28300000 0.28300000 0.28300000\nS2  S  0.72500000 0.71700000 0.71700000",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sr.prepare_crystal(bad_mcif_disp, symprec=1e-3)

    # (b) Direct _prepare_crystal_core pos_shift > symprec check (axis-aligned & SO(3)-rotated off-axis):
    # When spglib identifies the parent tetragonal group (e.g. via looser discovery tolerance) while an atom is
    # displaced by 0.008 A > symprec=1e-3, idealization raises ValueError('idealizing moves an atom ... > symprec'),
    # proving _OffAxisFrameError never swallows position-shift errors!
    import spglib
    frac_disp = [list(r) for r in frac_ru]
    frac_disp[2] = [0.30558 + 0.002, 0.30558, 0.0]  # ~0.009 A displacement on O1
    orig_spg = spglib.get_magnetic_symmetry_dataset
    for L_test in (np.diag([4.4968, 4.4968, 3.1049]), np.diag([4.4968, 4.4968, 3.1049]) @ Q_rot.T):
        with pytest.raises(ValueError, match="moves an atom"):
            # Force spglib discovery at loose tolerance 0.05 A while _prepare_crystal_core enforces symprec=1e-3 A
            orig_fn = sr.crystal._spglib_call
            try:
                sr.crystal._spglib_call = lambda fn, *a, **kw: (
                    orig_spg(a[0], symprec=0.05, mag_symprec=0.05) if fn is orig_spg else orig_fn(fn, *a, **kw)
                )
                sr.prepare_crystal_from_arrays(L_test, frac_disp, sp_ru, symprec=1e-3)
            finally:
                sr.crystal._spglib_call = orig_fn

    # Partial occupancy .mcif fixture (1.602_Bi4Fe5O13F.mcif) -> ValueError
    with pytest.raises(ValueError, match="occupancy|partial"):
        sr.prepare_crystal(POLISH_FIXTURES / "mag/1.602_Bi4Fe5O13F.mcif")

    # Left-handed and degenerate lattices -> ValueError (both axis-aligned and rotated)
    L_left = np.array([[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    for L_bad in (L_left, L_left @ Q_rot.T, np.zeros((3, 3))):
        with pytest.raises(ValueError, match="left-handed or degenerate"):
            sr.prepare_crystal_from_arrays(L_bad, [[0.0, 0.0, 0.0]], ["Fe"])

    # Missing required .mcif symop loop -> ValueError
    mcif_ru = (SYMRESP_RUNS / "structures/RuO2_MAGNDATA-0.607.mcif").read_text(encoding="utf-8")
    stripped = re.sub(
        r"loop_\s*\n(?:_space_group_symop_magn_operation[^\n]*\n)+(?:(?!loop_|_)[^\n]*\n)*",
        "",
        mcif_ru,
    )
    bad_symop = tmp_path / "no_symop.mcif"
    bad_symop.write_text(stripped, encoding="utf-8")
    with pytest.raises(ValueError):
        sr.prepare_crystal(bad_symop)


def test_zero_spglib_old_error_handling_deprecation_warnings():
    """ISSUE-10 & SOL_62 NIT 10/12: zero spglib OLD_ERROR_HANDLING DeprecationWarning on valid & invalid inputs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sr.prepare_crystal(ALPHA_STRUCTS / "08_RuO2_MAGNDATA_0.607.mcif")
        sr.prepare_crystal(ALPHA_STRUCTS / "10_BHZ_square.cif")
        sr.prepare_crystal_from_arrays(np.eye(3) * 3.5, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, 2.2]])
        # Coincident atoms trigger spglib error / None return
        with pytest.raises(ValueError):
            sr.prepare_crystal_from_arrays(np.eye(3) * 3.0, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], ["Fe", "Fe"])

    spglib_warns = [
        w
        for w in caught
        if "OLD_ERROR_HANDLING" in str(w.message)
        or (issubclass(w.category, DeprecationWarning) and "spglib" in (w.filename or "").lower())
    ]
    assert spglib_warns == [], [str(w.message) for w in spglib_warns]


def test_tensor_projectors_symmetry_violation_and_sampled_magndata():
    """Historical Brick 3 & Polish tensor projector invariants + batch symmetry_violation."""
    mag_dir = POLISH_FIXTURES / "mag"
    sampled = [
        "0.15_MnF2.mcif",
        "0.860_Co3Sn2S2.mcif",
        "1.143_Mn3Pt.mcif",
        "1.629_FeGe.mcif",
        "0.1001_PbMn2Ni6Te3O18.mcif",
        "3.24_CaFe3Ti4O12.mcif",
    ]
    for fname in sampled:
        cr = sr.prepare_crystal(mag_dir / fname)
        all_t = sr.allowed_tensors(cr)
        assert len(all_t) == 19
        for name, tc in all_t.items():
            P = tc.projector
            assert not P.flags.writeable and not tc.basis.flags.writeable
            assert np.allclose(P, P.T, atol=1e-13), (fname, name)
            assert np.allclose(P @ P, P, atol=1e-13), (fname, name)
            assert round(float(np.trace(P))) == tc.n_free

    cr_ru = sr.prepare_crystal(ALPHA_STRUCTS / "08_RuO2_MAGNDATA_0.607.mcif")
    forb = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert sr.symmetry_violation(cr_ru, 1e-15 * forb, "ahc", atol=1e-12) == 0.0
    assert abs(sr.symmetry_violation(cr_ru, 1e-3 * forb, "ahc", atol=1e-12) - 1.0) < 1e-15
    batch = np.stack([1e-3 * forb, 2.0 * forb, np.zeros((3, 3))])
    assert sr.symmetry_violation(cr_ru, batch, "ahc", atol=np.array([1e300, 1e300, 0.0])) == 0.0
    assert abs(sr.symmetry_violation(cr_ru, batch, "ahc", atol=np.array([1e300, 0.0, 0.0])) - 1.0) < 1e-15
    with pytest.raises(ValueError, match="cannot be evaluated"):
        m = sr.build_model(cr_ru, {"Ru": ["s"]}, max_shell=1)
        sr.compute_responses(m, {n: 0.1 for n in m.param_names}, ("polarization",))
