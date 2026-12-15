"""Comprehensive unit tests for symresp 1.0.0rc1 hardening (V1-V8, M1-M6, F1-F7)."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import textwrap
import warnings

import numpy as np
import pytest
import symresp as sr
import symresp.tb as sr_tb
import symresp.wb_bridge as sr_wb

from conftest import PAULI, RUO2_3SHELL_JX_PARAMS, SYMRESP_RUNS, make_ruo2_crystal_and_roig_params, make_wb_system


def _rot_z(deg: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_v5_exact_twofold_spin_lift_guard_48_cases():
    """V5: 48-case rotation matrix (8 crystals x 6 angles) agrees 48/48 with MagneticTB spin lift."""
    crystals = {
        "TaAs": (
            np.diag([3.463, 3.463, 11.727]),
            [
                [0.5, 0, 0.5001660047], [0.5, 0.5, 0.2501659594], [0, 0.5, 1.0001658524], [0, 0, 0.7501659553],
                [0.5, 0, 0.0824334395], [0, 0, 0.3324334165], [0, 0.5, 0.5824335004], [0.5, 0.5, 0.8324335291],
            ],
            ["Ta"] * 4 + ["As"] * 4,
            {"Ta": ["s"]},
        ),
        "P4/mmm": (np.diag([4.0, 4.0, 5.0]), [[0.0, 0.0, 0.0]], ["Fe"], {"Fe": ["s"]}),
        "MoS2": (
            np.array([[3.16, 0.0, 0.0], [-1.58, 3.16 * math.sqrt(3) / 2, 0.0], [0.0, 0.0, 12.3]]),
            [
                [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75],
                [1 / 3, 2 / 3, 0.621], [2 / 3, 1 / 3, 0.121], [2 / 3, 1 / 3, 0.379], [1 / 3, 2 / 3, 0.879],
            ],
            ["Mo", "Mo", "S", "S", "S", "S"],
            {"Mo": ["s"]},
        ),
        "Te": (
            np.array([[4.457, 0.0, 0.0], [-2.2285, 4.457 * math.sqrt(3) / 2, 0.0], [0.0, 0.0, 5.927]]),
            [[0.2633, 0.0, 0.0], [0.0, 0.2633, 1 / 3], [1 - 0.2633, 1 - 0.2633, 2 / 3]],
            ["Te", "Te", "Te"],
            {"Te": ["s"]},
        ),
        "Pmmm": (np.diag([3.5, 4.5, 5.5]), [[0.0, 0.0, 0.0]], ["Fe"], {"Fe": ["s"]}),
        "P2/m": (
            np.array([[4.0, 0.0, 0.0], [0.0, 4.5, 0.0], [1.0, 0.0, 5.0]]),
            [[0.0, 0.0, 0.0]],
            ["Fe"],
            {"Fe": ["s"]},
        ),
        "Pt_fcc": (
            np.array([[0.0, 1.96, 1.96], [1.96, 0.0, 1.96], [1.96, 1.96, 0.0]]),
            [[0.0, 0.0, 0.0]],
            ["Pt"],
            {"Pt": ["s"]},
        ),
        "SC": (np.diag([4.0, 4.0, 4.0]), [[0.0, 0.0, 0.0]], ["Fe"], {"Fe": ["s"]}),
    }
    expected = {
        "TaAs": {0: "OK", 15: "None", 30: "None", 45: "OK", 60: "None", 90: "OK"},
        "P4/mmm": {0: "OK", 15: "None", 30: "None", 45: "OK", 60: "None", 90: "OK"},
        "MoS2": {0: "OK", 15: "None", 30: "OK", 45: "None", 60: "OK", 90: "OK"},
        "Te": {0: "OK", 15: "None", 30: "OK", 45: "None", 60: "OK", 90: "OK"},
        "Pmmm": {0: "OK", 15: "None", 30: "OK", 45: "OK", 60: "OK", 90: "OK"},
        "P2/m": {0: "OK", 15: "None", 30: "OK", 45: "OK", 60: "OK", 90: "OK"},
        "Pt_fcc": {0: "OK", 15: "None", 30: "None", 45: "None", 60: "None", 90: "OK"},
        "SC": {0: "OK", 15: "None", 30: "None", 45: "None", 60: "None", 90: "OK"},
    }
    for name, (L, frac, sp, orb) in crystals.items():
        for ang, exp in expected[name].items():
            cr = sr.prepare_crystal_from_arrays(L @ _rot_z(ang), frac, sp)
            if exp == "None":
                assert cr.mtb_lattice is None, f"{name} @ {ang} deg should have mtb_lattice=None"
            else:
                assert cr.mtb_lattice is not None, f"{name} @ {ang} deg should keep mtb_lattice"
                m = sr.build_model(cr, orb, max_shell=1)
                assert m.num_wann >= 2


def test_f2_v2_win_unit_cell_exclude_bands_commas_nnkp_fallback_and_narrow_skip(tmp_path):
    """F2/V2/M4/M5: unit_cell_cart (bohr/D/no-units/exclude_bands), comma orbitals, .nnkp win_path, crystal fallback, warning on parse error."""
    L_ang = np.diag([3.8, 3.8, 5.2])
    bohr_to_ang = 0.529177210903
    L_bohr = L_ang / bohr_to_ang

    # 1) F2: _win_unit_cell_ang handles bohr, D exponents, mixed case, and comma-separated exclude_bands
    seed_b = tmp_path / "m_bohr"
    b0 = f"{L_bohr[0, 0]:.12e}".replace("e", "D")
    b1 = f"{L_bohr[1, 1]:.12e}".replace("e", "d")
    b2 = f"{L_bohr[2, 2]:.12e}".replace("e", "D")
    (tmp_path / "m_bohr.win").write_text(
        textwrap.dedent(
            f"""\
            exclude_bands = 1-4, 7, 9-12
            Begin Unit_Cell_Cart
            Bohr
            {b0} 0.0D0 0.0d0
            0.0D0 {b1} 0.0D0
            0.0d0 0.0d0 {b2}
            END unit_cell_cart
            """
        ),
        encoding="utf-8",
    )
    L_read = sr_wb._win_unit_cell_ang(str(seed_b))
    assert L_read is not None and np.allclose(L_read, L_ang, atol=1e-7)

    # 2) V2: comma-separated orbitals (Ti:s,d and s,l=2,mr=1,4) + missing atoms_frac fallback to crystal
    cr_ti = sr.prepare_crystal_from_arrays(L_ang, [[0.0, 0.0, 0.0]], ["Ti"])
    win_comma = tmp_path / "ti_comma.win"
    win_comma.write_text(
        textwrap.dedent(
            """\
            num_iter = 0
            spinors = .true.
            begin unit_cell_cart
            3.8 0.0 0.0
            0.0 3.8 0.0
            0.0 0.0 5.2
            end unit_cell_cart
            begin projections
            Ti: s,d
            end projections
            """
        ),
        encoding="utf-8",
    )
    recs_sd, ni = sr_wb._parse_win_projections(win_comma, L_ang, 12, crystal=cr_ti)
    assert ni == 0 and len(recs_sd) == 12
    assert [r[1] for r in recs_sd[::2]] == ["s", "dz2", "dxz", "dyz", "dx2-y2", "dxy"]

    win_mix = tmp_path / "ti_mix.win"
    win_mix.write_text(
        textwrap.dedent(
            """\
            num_iter = 0
            spinors = .true.
            begin projections
            Ti: s,l=2,mr=1,4
            end projections
            """
        ),
        encoding="utf-8",
    )
    recs_mix, _ = sr_wb._parse_win_projections(win_mix, L_ang, 6, crystal=cr_ti)
    assert [r[1] for r in recs_mix[::2]] == ["s", "dz2", "dx2-y2"]

    # Numbered site label Bi1 cannot match crystal fallback (element names only)
    win_num = tmp_path / "ti_num.win"
    win_num.write_text("begin projections\nTi1: s\nend projections\n", encoding="utf-8")
    with pytest.raises(ValueError, match="numbered projection site"):
        sr_wb._parse_win_projections(win_num, L_ang, 2, crystal=cr_ti)

    # 3) V2: win_path dispatched to .nnkp (both by suffix and by content) + num_iter unverified warning
    m_ti = sr.build_model(cr_ti, {"Ti": ["s", "pz"]}, max_shell=2)
    p_ti = np.linspace(-0.25, 0.35, len(m_ti.param_names))
    hr_ti, win_ti, _ = sr.export_wannier90(m_ti, p_ti, tmp_path / "ti_exp")
    # export_wannier90 writes .win with no projections block -> silent skip in load_wannier90!
    with warnings.catch_warnings(record=True) as w_clean:
        warnings.simplefilter("always")
        wm_ti = sr.load_wannier90(hr_ti, cr_ti, spin_order="interlaced", format="hr")
    assert not any("could not verify spin_order" in str(w.message) for w in w_clean)

    # Malformed projections in .win emits UserWarning instead of silent skip
    win_ti.write_text(win_ti.read_text(encoding="utf-8") + "\nbegin projections\nTi: sp3d2\nend projections\n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as w_bad:
        warnings.simplefilter("always")
        sr.load_wannier90(hr_ti, cr_ti, spin_order="interlaced", format="hr")
    assert any("could not verify spin_order" in str(w.message) for w in w_bad)

    # Build a valid .nnkp file and pass it via win_path (both .nnkp suffix and .txt suffix with spinor_projections)
    nnkp_txt = textwrap.dedent(
        """\
        begin real_lattice
        3.8 0.0 0.0
        0.0 3.8 0.0
        0.0 0.0 5.2
        end real_lattice
        begin kpoints
        1
        0.0 0.0 0.0
        end kpoints
        begin nnkpts
        1
        1 1 0 0 0
        end nnkpts
        begin spinor_projections
        4
        0.0 0.0 0.0 0 1 1
        0.0 0.0 1.0 1.0 0.0 0.0 1.0
        1 0.0 0.0 1.0
        0.0 0.0 0.0 0 1 1
        0.0 0.0 1.0 1.0 0.0 0.0 1.0
        -1 0.0 0.0 1.0
        0.0 0.0 0.0 1 1 1
        0.0 0.0 1.0 1.0 0.0 0.0 1.0
        1 0.0 0.0 1.0
        0.0 0.0 0.0 1 1 1
        0.0 0.0 1.0 1.0 0.0 0.0 1.0
        -1 0.0 0.0 1.0
        end spinor_projections
        """
    )
    for fname in ("ti_proj.nnkp", "ti_proj.txt"):
        p_nnkp = tmp_path / fname
        p_nnkp.write_text(nnkp_txt, encoding="utf-8")
        with warnings.catch_warnings(record=True) as w_ni:
            warnings.simplefilter("always")
            e_p, v_p = wm_ti.project_eigenpairs(m_ti, [[0.11, 0.23, 0.37], [0.19, 0.07, 0.41]], win_path=p_nnkp)
        assert e_p.shape == (2, 4) and v_p.shape == (2, 4, 4)
        assert any("num_iter could not be verified" in str(w.message) for w in w_ni)


def test_v1_kramers_tr_onsite_symmetry_spn_signs_and_p1_blind_spot(tmp_path):
    """V1/M6: VASP blocked passes, wrong order rejected by Kramers TR / onsite / .spn signs; P-1 d-only magnet warns."""
    # 1) Nonmagnetic single-atom Pt (s, p): VASP blocked Hamiltonian + interlaced .win
    L_pt = np.array([[0.0, 1.96, 1.96], [1.96, 0.0, 1.96], [1.96, 1.96, 0.0]])
    cr_pt = sr.prepare_crystal_from_arrays(L_pt, [[0.0, 0.0, 0.0]], ["Pt"])
    assert cr_pt.msg_type == 2
    m_pt = sr.build_model(cr_pt, {"Pt": ["s", "p"]}, max_shell=2)
    p_pt = np.linspace(-0.4, 0.55, len(m_pt.param_names))
    R_pt, H_pt_inter, tau_pt = sr_wb.hopping_blocks(m_pt, p_pt)
    n_pt = m_pt.num_wann  # 8
    M_pt = n_pt // 2      # 4
    # m_pt order is (s_up, s_dn, px_up, px_dn, py_up, py_dn, pz_up, pz_dn);
    # Wannier90 Pt: s;p order is (s, pz, px, py), so blocked order is [s, pz, px, py]_up + [s, pz, px, py]_dn:
    b_idx = [0, 6, 2, 4, 1, 7, 3, 5]
    H_pt_blk = {tuple(int(x) for x in r): blk[np.ix_(b_idx, b_idx)] for r, blk in zip(R_pt, H_pt_inter)}
    H_pt_int = {tuple(int(x) for x in r): blk for r, blk in zip(R_pt, H_pt_inter)}

    sys_blk = make_wb_system(L_pt, tau_pt[b_idx], H_pt_blk, spin=None)
    sys_int = make_wb_system(L_pt, tau_pt, H_pt_int, spin=None)

    # VASP blocked passes with blocked, rejected with interlaced!
    wm_vasp = sr.WannierModel(sys_blk, cr_pt, spin_order="blocked")
    with pytest.raises(ValueError, match="Kramers time-reversal"):
        sr.WannierModel(sys_blk, cr_pt, spin_order="interlaced")
    # QE interlaced passes with interlaced, rejected with blocked!
    wm_qe = sr.WannierModel(sys_int, cr_pt, spin_order="interlaced")
    with pytest.raises(ValueError, match="Kramers time-reversal"):
        sr.WannierModel(sys_int, cr_pt, spin_order="blocked")

    # project_eigenpairs on VASP blocked with interlaced .win recovers exact TBModel parameters!
    win_pt = tmp_path / "pt.win"
    win_pt.write_text("num_iter = 0\nspinors = true\nbegin projections\nPt: s;p\nend projections\n", encoding="utf-8")
    k_pt = np.random.default_rng(7).random((10, 3))
    e_v, v_v = wm_vasp.project_eigenpairs(m_pt, k_pt, win_path=win_pt)
    fit_v = sr.fit_eigenpairs(m_pt, k_pt, e_v, v_v)
    assert fit_v.converged and fit_v.rms_error < 1e-13

    # 2) .spn spin-sign check: VASP blocked SS with spin_order="spn" (interlaced .win) rejected!
    SS_blk = np.zeros((len(R_pt), n_pt, n_pt, 3), dtype=np.complex128)
    r0_i = next(i for i, r in enumerate(R_pt) if tuple(int(x) for x in r) == (0, 0, 0))
    for w in range(M_pt):
        SS_blk[r0_i, w, w, 2] = 1.0
        SS_blk[r0_i, w + M_pt, w + M_pt, 2] = -1.0
    sys_spn_blk = make_wb_system(L_pt, tau_pt[b_idx], H_pt_blk, extra={"SS": SS_blk}, spin=None)
    wm_spn_wrong = sr.WannierModel(sys_spn_blk, cr_pt, spin_order="spn")
    with pytest.raises(ValueError, match="ab-initio SS"):
        wm_spn_wrong.project_eigenpairs(m_pt, k_pt[:3], win_path=win_pt)

    # 3) Magnetic single-atom Fe (msg_type != 2): Kramers TR does NOT fire; onsite symmetry check catches wrong order!
    L_fe = np.diag([2.87, 2.87, 2.87])
    cr_fe = sr.prepare_crystal_from_arrays(L_fe, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, 2.2]])
    assert cr_fe.msg_type != 2
    m_fe = sr.build_model(cr_fe, {"Fe": ["d"]}, max_shell=1)
    p_fe = np.linspace(-0.5, 0.6, len(m_fe.param_names))
    R_fe, H_fe_int, tau_fe = sr_wb.hopping_blocks(m_fe, p_fe)
    # TBModel d order is (dz2, dx2-y2, dxy, dyz, dxz); W90 Fe:d order is (dz2, dxz, dyz, dx2-y2, dxy)
    d_w90 = [0, 1, 8, 9, 6, 7, 2, 3, 4, 5]
    H_fe_map = {tuple(int(x) for x in r): blk[np.ix_(d_w90, d_w90)] for r, blk in zip(R_fe, H_fe_int)}
    sys_fe = make_wb_system(L_fe, tau_fe, H_fe_map, spin=None)
    wm_fe_ok = sr.WannierModel(sys_fe, cr_fe, spin_order="interlaced")
    wm_fe_wrong = sr.WannierModel(sys_fe, cr_fe, spin_order="blocked")  # Kramers TR skipped for msg_type != 2
    win_fe = tmp_path / "fe.win"
    win_fe.write_text("num_iter = 0\nspinors = true\nbegin projections\nFe: d\nend projections\n", encoding="utf-8")
    e_ok, v_ok = wm_fe_ok.project_eigenpairs(m_fe, k_pt[:4], win_path=win_fe)
    assert e_ok.shape == (4, 10)
    with pytest.raises(ValueError, match="onsite H\\(R=0\\) symmetry residual"):
        wm_fe_wrong.project_eigenpairs(m_fe, k_pt[:4], win_path=win_fe)

    # 4) Triclinic P-1 1-atom d-only magnet without .spn -> emits UserWarning ("cannot be verified from symmetry")
    L_tri = np.array([[3.2, 0.0, 0.0], [0.4, 3.5, 0.0], [0.3, 0.5, 3.8]])
    cr_tri = sr.prepare_crystal_from_arrays(L_tri, [[0.0, 0.0, 0.0]], ["Fe"], [[0.3, 0.7, 1.5]])
    assert cr_tri.msg_type == 1
    m_tri = sr.build_model(cr_tri, {"Fe": ["d"]}, max_shell=1)
    p_tri = np.linspace(-0.2, 0.3, len(m_tri.param_names))
    R_tri, H_tri, tau_tri = sr_wb.hopping_blocks(m_tri, p_tri)
    wm_tri = sr.WannierModel(
        make_wb_system(L_tri, tau_tri, {tuple(int(x) for x in r): blk for r, blk in zip(R_tri, H_tri)}, spin=None),
        cr_tri,
        spin_order="interlaced",
    )
    with warnings.catch_warnings(record=True) as w_tri:
        warnings.simplefilter("always")
        wm_tri.project_eigenpairs(m_tri, k_pt[:2], win_path=win_fe)
    assert any("spin order cannot be verified from symmetry" in str(w.message) for w in w_tri)


def test_v4_m3_readonly_arrays_array_params_coo_validation_and_dense_parity(tmp_path):
    """V4/M3: read-only TBModel arrays, array p everywhere, check_model _coo bounds, sparse vs pre-refactor dense <= 1e-12."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)

    # Read-only arrays on TBModel
    for arr in (m3.frac_centres, m3.cart_centres, m3._R, *m3._coo):
        assert arr.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            arr.ravel()[0] = 0

    # Array p accepted everywhere (hamiltonian_k, bands, fit_bands, fit_bands_traces, export_wannier90, to_wannierberri, compute_responses)
    p_arr = np.array([RUO2_3SHELL_JX_PARAMS[nm] for nm in m3.param_names], dtype=np.float64)
    k = np.random.default_rng(9).random((8, 3))
    assert np.allclose(m3.hamiltonian_k(k, p_arr), m3.hamiltonian_k(k, RUO2_3SHELL_JX_PARAMS), atol=0.0, rtol=0.0)
    assert np.allclose(m3.bands(k, p_arr), m3.bands(k, RUO2_3SHELL_JX_PARAMS), atol=0.0, rtol=0.0)
    fb = sr.fit_bands(m3, np.random.default_rng(1).random((20, 3)), m3.bands(np.random.default_rng(1).random((20, 3)), p_arr), p_arr + 0.01)
    assert fb.converged
    files = sr.export_wannier90(m3, p_arr, tmp_path / "arr_p")
    assert len(files) == 3 and all(f.is_file() for f in files)
    sys_arr = sr.to_wannierberri(m3, p_arr)
    assert sys_arr.num_wann == m3.num_wann

    # check_model validates _coo length, bounds, and finiteness
    r, p, mi, q, v = m3._coo
    with pytest.raises(ValueError, match="5-tuple"):
        sr_wb.check_model(dataclasses.replace(m3, _coo=(r, p, mi, q)))
    with pytest.raises(ValueError, match="out of bounds"):
        bad_p = p.copy()
        bad_p[0] = len(m3.param_names)
        sr_wb.check_model(dataclasses.replace(m3, _coo=(r, bad_p, mi, q, v)))
    with pytest.raises(ValueError, match="finite"):
        bad_v = v.copy()
        bad_v[0] = np.nan
        sr_wb.check_model(dataclasses.replace(m3, _coo=(r, p, mi, q, bad_v)))
    with pytest.raises(ValueError, match="equal length"):
        sr_wb.check_model(dataclasses.replace(m3, _coo=(r[:-1], p, mi, q, v)))

    # Pre-refactor dense reference parity check (if saved in /tmp/b1_dense_ref.npz)
    dense_ref = Path("/tmp/b1_dense_ref.npz")
    if dense_ref.is_file():
        ref = np.load(dense_ref)
        m9 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=9)
        fit9 = sr.fit_eigenpairs(m9, ref["k_ruo2"], ref["E_ruo2"], ref["V_ruo2"])
        p9 = np.array([fit9.params[nm] for nm in m9.param_names])
        assert np.linalg.norm(p9 - ref["p_ruo2_9"]) / np.linalg.norm(ref["p_ruo2_9"]) <= 1e-12
        m_multi = sr.build_model(crystal, {"Ru": ["dxy"], "O": ["pz"]}, max_shell=4)
        fit_m = sr.fit_eigenpairs(m_multi, ref["k_multi"], ref["E_multi_noisy"], ref["V_multi"])
        pm = np.array([fit_m.params[nm] for nm in m_multi.param_names])
        assert np.linalg.norm(pm - ref["p_multi"]) / np.linalg.norm(ref["p_multi"]) <= 1e-12
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fit_u = sr.fit_eigenpairs(m9, ref["k_ruo2"][:1], ref["E_ruo2"][:1], ref["V_ruo2"][:1], band_indices=[0], model_band_indices=[0])
        pu = np.array([fit_u.params[nm] for nm in m9.param_names])
        assert np.linalg.norm(pu - ref["p_under"]) / np.linalg.norm(ref["p_under"]) <= 1e-12


def test_v6_system_R_full_boundary_isolation():
    """V6: mutating caller System_R or to_wannierberri(wm).set_R_mat(add=True) leaves WannierModel unchanged."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=1)
    p3 = np.linspace(-0.2, 0.3, len(m3.param_names))
    sys_ext = sr.to_wannierberri(m3, p3)
    ham_before = sys_ext.get_R_mat("Ham").copy()

    wm = sr.WannierModel(sys_ext, crystal, spin_order="interlaced")
    # 1) Caller mutates its own System_R in place across Ham, real_lattice, wannier_centers_cart
    sys_ext._XX_R["Ham"] *= 3.0
    sys_ext.real_lattice[0, 0] += 1.0
    sys_ext.wannier_centers_cart[0, 0] += 0.5
    assert np.array_equal(wm._system.get_R_mat("Ham"), ham_before)
    assert np.allclose(wm._system.real_lattice, crystal.lattice, atol=1e-12)

    # 2) Caller mutates system returned by to_wannierberri(wm) via public set_R_mat(add=True)
    out = sr.to_wannierberri(wm)
    out.set_R_mat("Ham", np.ones_like(ham_before), add=True)
    out.real_lattice[1, 1] += 2.0
    out.wannier_centers_cart[0, 1] += 0.5
    assert np.array_equal(wm._system.get_R_mat("Ham"), ham_before)
    assert np.allclose(wm._system.real_lattice, crystal.lattice, atol=1e-12)


def test_v8_broadening_warning_filter_preserves_validate_surface_check():
    """V8: forbidden Fermi-surface observable (MoS2 bcd) emits zero broadening warning, while T=eta=0 grid check stays intact."""
    a = 3.16
    L = np.array([[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, 12.3]])
    frac = [
        [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75],
        [1 / 3, 2 / 3, 0.621], [2 / 3, 1 / 3, 0.121], [2 / 3, 1 / 3, 0.379], [1 / 3, 2 / 3, 0.879],
    ]
    cr = sr.prepare_crystal_from_arrays(L, frac, ["Mo", "Mo", "S", "S", "S", "S"])
    assert sr.tensor_constraint(cr, "bcd").n_free == 0
    assert sr.tensor_constraint(cr, "drude").n_free > 0
    m = sr.build_model(cr, {"Mo": ["dz2"]}, max_shell=2)
    p = {nm: 0.3 for nm in m.param_names}

    # Coarse grid + narrow broadening: forbidden `bcd` alone -> ZERO broadening warning!
    with warnings.catch_warnings(record=True) as w_bcd:
        warnings.simplefilter("always")
        sr.compute_responses(m, p, ("bcd",), efermi=0.3, nk=(4, 4, 2), temp_k=10.0)
    assert not any("effective broadening" in str(w.message) for w in w_bcd)

    # Combined ("drude", "bcd"): warning mentions ONLY ['drude'], never 'bcd'
    with warnings.catch_warnings(record=True) as w_both:
        warnings.simplefilter("always")
        sr.compute_responses(m, p, ("drude", "bcd"), efermi=0.3, nk=(4, 4, 2), temp_k=10.0)
    b_msgs = [str(w.message) for w in w_both if "effective broadening" in str(w.message)]
    assert len(b_msgs) == 1 and "'drude'" in b_msgs[0] and "'bcd'" not in b_msgs[0]

    # Crucial B7 invariant: cfg["surface"] in _validate is UNTOUCHED (T=eta=0 single efermi still raises!)
    with pytest.raises(ValueError, match="uniform efermi grid"):
        sr.compute_responses(m, p, ("bcd",), efermi=0.3, nk=(4, 4, 2), temp_k=0.0, eta_ev=0.0)


def test_rc2_1b_in_wedge_hotspot_detection_and_zero_diff():
    """1B: use_irred_kpt=True detects hotspots with full-grid parity and emits 0 false warnings on smooth meshes."""
    crystal, p9 = make_ruo2_crystal_and_roig_params("x")
    m9 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=9)

    # 1) RuO2 16^3 unshifted: hotspot warning fires under BOTH full-grid and irreducible-wedge modes
    with warnings.catch_warnings(record=True) as w_full:
        warnings.simplefilter("always")
        r16_full = sr.compute_responses(m9, p9, ("ahc",), efermi=0.0, nk=(16, 16, 16), temp_k=116.0, use_irred_kpt=False)
    with warnings.catch_warnings(record=True) as w_irr:
        warnings.simplefilter("always")
        r16_irr = sr.compute_responses(m9, p9, ("ahc",), efermi=0.0, nk=(16, 16, 16), temp_k=116.0, use_irred_kpt=True)
    assert np.allclose(r16_irr.values["ahc"], r16_full.values["ahc"], atol=1e-12)
    h_full = [str(w.message) for w in w_full if "hotspot" in str(w.message).lower()]
    h_irr = [str(w.message) for w in w_irr if "hotspot" in str(w.message).lower()]
    assert len(h_full) == 1 and len(h_irr) == 1
    assert "4 k-point(s) carry 290%" in h_full[0]
    assert "4 k-point(s) carry 290%" in h_irr[0] and "irreducible-wedge" in h_irr[0]

    # 2) Smooth RuO2 32^3 unshifted: zero false hotspot warnings and exact full-grid parity
    with warnings.catch_warnings(record=True) as w32:
        warnings.simplefilter("always")
        r32_irr = sr.compute_responses(m9, p9, ("ahc",), efermi=0.0, nk=(32, 32, 32), temp_k=116.0, use_irred_kpt=True)
    r32_full = sr.compute_responses(m9, p9, ("ahc",), efermi=0.0, nk=(32, 32, 32), temp_k=116.0, use_irred_kpt=False)
    assert not any("hotspot" in str(w.message).lower() for w in w32)
    assert np.allclose(r32_irr.values["ahc"], r32_full.values["ahc"], atol=1e-12)

    # 3) Non-trivial tile reduction (mult > 1) sharp hotspot at (±1/4, ±1/4, ±1/4) on FM tetragonal P4/mmm M||z (g=16)
    L_c = np.diag([3.0, 3.0, 3.5])
    cr_fm = sr.prepare_crystal_from_arrays(L_c, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, 2.0]])
    s_x, s_y, s_z = PAULI[0], PAULI[1], PAULI[2]
    H_star = {
        (0, 0, 0): (0.002 + 3.0) * s_z,
        (2, 0, 0): 0.5 * s_z + (1.0 / 2j) * s_x,
        (-2, 0, 0): 0.5 * s_z - (1.0 / 2j) * s_x,
        (0, 2, 0): 0.5 * s_z + (1.0 / 2j) * s_y,
        (0, -2, 0): 0.5 * s_z - (1.0 / 2j) * s_y,
        (0, 0, 2): 0.5 * s_z,
        (0, 0, -2): 0.5 * s_z,
    }
    wm_star = sr.WannierModel(make_wb_system(L_c, np.zeros((2, 3)), H_star), cr_fm, spin_order="interlaced")
    with warnings.catch_warnings(record=True) as ws_full:
        warnings.simplefilter("always")
        rf = sr.compute_responses(wm_star, None, ("ahc",), efermi=0.0, nk=(12, 12, 12), temp_k=0.0, use_irred_kpt=False)
    with warnings.catch_warnings(record=True) as ws_irr:
        warnings.simplefilter("always")
        ri = sr.compute_responses(wm_star, None, ("ahc",), efermi=0.0, nk=(12, 12, 12), temp_k=0.0, use_irred_kpt=True)
    assert np.allclose(ri.values["ahc"], rf.values["ahc"], rtol=1e-11, atol=1e-6)
    hf = [str(w.message) for w in ws_full if "hotspot" in str(w.message).lower()]
    hi = [str(w.message) for w in ws_irr if "hotspot" in str(w.message).lower()]
    assert len(hf) == 1 and len(hi) == 1
    assert "8 k-point(s) carry 100%" in hf[0]
    assert "8 k-point(s) carry 100%" in hi[0] and "irreducible-wedge" in hi[0]


def test_rc2_2b_fit_eigenpairs_fourier_aliasing_warning():
    """2B: fit_eigenpairs warns on coarse/under-Nyquist non-exact fits, and stays silent on exact or resolved grids."""
    crystal, p9 = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)  # n_R=15, r_max=(1, 1, 1)
    m9 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=9)  # n_R=35, r_max=(1, 1, 2)
    rng = np.random.default_rng(42)

    # 1) Exact fit on 16 random k-points (< n_R=35) has band_rms ~ 1e-15 -> ZERO aliasing warning!
    k16 = rng.random((16, 3))
    E16, U16 = np.linalg.eigh(m9.hamiltonian_k(k16, p9))
    with warnings.catch_warnings(record=True) as w_exact:
        warnings.simplefilter("always")
        f_exact = sr.fit_eigenpairs(m9, k16, E16, np.swapaxes(U16, 1, 2))
    assert f_exact.converged and f_exact.rms_error < 1e-13
    assert not any("Fourier aliasing" in str(w.message) for w in w_exact)

    # 2) Truncated fit (m3 fitted to m9 eigenpairs, band_rms ~ 0.29 eV) on 4 random k-pts (< n_R=15) -> WARNS even if converged=True!
    k4 = rng.random((4, 3))
    E4, U4 = np.linalg.eigh(m9.hamiltonian_k(k4, p9))
    with warnings.catch_warnings(record=True) as w_coarse:
        warnings.simplefilter("always")
        f_coarse = sr.fit_eigenpairs(m3, k4, E4, np.swapaxes(U4, 1, 2))
    assert f_coarse.converged and f_coarse.rms_error > 1e-3
    alias_msgs = [str(w.message) for w in w_coarse if "Fourier aliasing" in str(w.message)]
    assert len(alias_msgs) == 1 and "4 active k-point(s)" in alias_msgs[0] and "max(|R|)" in alias_msgs[0]

    # 3) Truncated fit on uniform 3x3x3 MP grid (nk=27 >= n_R=15, resolves r_max=(1,1,1)) -> ZERO aliasing warning!
    mp3 = np.array([[i / 3, j / 3, l / 3] for i in range(3) for j in range(3) for l in range(3)])
    Emp3, Ump3 = np.linalg.eigh(m9.hamiltonian_k(mp3, p9))
    with warnings.catch_warnings(record=True) as w_mp3:
        warnings.simplefilter("always")
        f_mp3 = sr.fit_eigenpairs(m3, mp3, Emp3, np.swapaxes(Ump3, 1, 2))
    assert f_mp3.converged and f_mp3.rms_error > 1e-3
    assert not any("Fourier aliasing" in str(w.message) for w in w_mp3)

    # 4) Under-Nyquist MP grid with nk > n_R: m9 has r_max=(1,1,2), n_R=35; 3x3x4 has nk=36 > 35 but aliases R_z=±2 mod 4!
    mp334 = np.array([[i / 3, j / 3, l / 4] for i in range(3) for j in range(3) for l in range(4)])
    E334, U334 = np.linalg.eigh(m9.hamiltonian_k(mp334, p9))
    E334_noisy = np.sort(E334 + rng.normal(0.0, 0.01, size=E334.shape), axis=1)
    with warnings.catch_warnings(record=True) as w_nyq_bad:
        warnings.simplefilter("always")
        sr.fit_eigenpairs(m9, mp334, E334_noisy, np.swapaxes(U334, 1, 2))
    assert any("Fourier aliasing" in str(w.message) for w in w_nyq_bad)

    mp335 = np.array([[i / 3, j / 3, l / 5] for i in range(3) for j in range(3) for l in range(5)])
    E335, U335 = np.linalg.eigh(m9.hamiltonian_k(mp335, p9))
    E335_noisy = np.sort(E335 + rng.normal(0.0, 0.01, size=E335.shape), axis=1)
    with warnings.catch_warnings(record=True) as w_nyq_ok:
        warnings.simplefilter("always")
        sr.fit_eigenpairs(m9, mp335, E335_noisy, np.swapaxes(U335, 1, 2))
    assert not any("Fourier aliasing" in str(w.message) for w in w_nyq_ok)


def test_rc2_3b_project_eigenpairs_max_centre_drift_opt_in_and_midpoint_cap(tmp_path):
    """3B: project_eigenpairs default 0.45 A fails closed, opt-in max_centre_drift passes up to 0.5*d_nn, midpoint cap holds."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    L = crystal.lattice
    # Ru-Ru nearest distinct site distance in RuO2: norm([0.5, 0.5, 0.5] @ L) = 3.539 A -> 0.5 * d_nn = 1.770 A
    R_b, H_b, tau_b = sr_wb.hopping_blocks(m3, sr_tb.param_vector(m3, RUO2_3SHELL_JX_PARAMS))
    H_map = {tuple(int(x) for x in r): blk for r, blk in zip(R_b, H_b)}

    win_ruo2 = tmp_path / "ruo2.win"
    win_ruo2.write_text(
        textwrap.dedent(
            """\
            num_iter = 0
            spinors = true
            begin unit_cell_cart
            4.4968 0.0 0.0
            0.0 4.4968 0.0
            0.0 0.0 3.1049
            end unit_cell_cart
            begin atoms_frac
            Ru 0.0 0.0 0.0
            Ru 0.5 0.5 0.5
            end atoms_frac
            begin projections
            Ru: dxy
            end projections
            """
        ),
        encoding="utf-8",
    )
    k_fit = np.random.default_rng(11).random((20, 3))

    # 1) Drift 0.789 A along x on the first Ru spin pair (both up & dn moved together so spin-pair separation stays 0)
    tau_drift = tau_b.copy()
    tau_drift[0, 0] += 0.789 / L[0, 0]
    tau_drift[1, 0] += 0.789 / L[0, 0]
    wm_drift = sr.WannierModel(make_wb_system(L, tau_drift, H_map), crystal, spin_order="interlaced")

    # Default max_centre_drift=0.45 fails closed with informative message
    with pytest.raises(ValueError, match=r"max_centre_drift=0\.450 A.*0\.5 \* d_nn.*fit_bands"):
        wm_drift.project_eigenpairs(m3, k_fit, win_path=win_ruo2)

    # Opt-in max_centre_drift=1.0 passes (0.789 < min(1.0, 1.770)) and recovers exact parameters!
    e_ok, v_ok = wm_drift.project_eigenpairs(m3, k_fit, win_path=win_ruo2, max_centre_drift=1.0)
    fit_ok = sr.fit_eigenpairs(m3, k_fit, e_ok, v_ok)
    assert fit_ok.converged and fit_ok.rms_error < 1e-13

    # 2) Drift 1.85 A > 0.5 * d_nn (~1.770 A): STILL rejected by midpoint cap even with max_centre_drift=5.0!
    tau_far = tau_b.copy()
    tau_far[0, 0] += 1.85 / L[0, 0]
    tau_far[1, 0] += 1.85 / L[0, 0]
    wm_far = sr.WannierModel(make_wb_system(L, tau_far, H_map), crystal, spin_order="interlaced")
    with pytest.raises(ValueError, match=r"0\.5 \* d_nn"):
        wm_far.project_eigenpairs(m3, k_fit, win_path=win_ruo2, max_centre_drift=5.0)

    # 3) Invalid max_centre_drift rejected
    for bad in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_centre_drift"):
            wm_drift.project_eigenpairs(m3, k_fit[:2], win_path=win_ruo2, max_centre_drift=bad)


def test_rc3_n1_external_morb_prefix_cut_parity_and_shift_invariance():
    """N1 (1.0.0rc3): external_terms=True morb uses prefix-cut Morb_Hpm matching WB static.Morb to <=1e-12."""
    rng = np.random.default_rng(42)
    nb = 4
    L = np.array([[3.1, 0.2, 0.0], [0.1, 3.3, 0.15], [0.05, 0.1, 3.5]], dtype=np.float64)
    R_list = [
        (0, 0, 0),
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 1, 0), (-1, -1, 0),
    ]
    r_map = {r: i for i, r in enumerate(R_list)}
    nR = len(R_list)

    def _rand_herm_R(shape_extra, scale):
        arr = np.zeros((nR, nb, nb) + shape_extra, dtype=np.complex128)
        for i, r in enumerate(R_list):
            j = r_map[tuple(-x for x in r)]
            if i == j:
                M = (rng.normal(size=(nb, nb) + shape_extra) + 1j * rng.normal(size=(nb, nb) + shape_extra)) * scale
                arr[i] = 0.5 * (M + np.conj(np.swapaxes(M, 0, 1)))
            elif i < j:
                M = (rng.normal(size=(nb, nb) + shape_extra) + 1j * rng.normal(size=(nb, nb) + shape_extra)) * scale
                arr[i] = M
                arr[j] = np.conj(np.swapaxes(M, 0, 1))
        return arr

    Ham = _rand_herm_R((), 0.4)
    Ham[0] += np.diag(np.linspace(-2.0, 2.0, nb))
    AA = _rand_herm_R((3,), 0.25)
    CC = _rand_herm_R((3,), 0.30)
    # Non-Hermitian BB with explicit outside-band contribution (BB != H * AA)
    BB = np.zeros((nR, nb, nb, 3), dtype=np.complex128)
    for i in range(nR):
        BB[i] = np.einsum("mn,nka->mka", Ham[0], AA[i]) + (
            rng.normal(size=(nb, nb, 3)) + 1j * rng.normal(size=(nb, nb, 3))
        ) * 0.35

    tau_red = rng.uniform(-0.15, 0.15, size=(nb, 3))
    H_blocks = {r: Ham[i] for i, r in enumerate(R_list)}
    sys_R = make_wb_system(
        L, tau_red, H_blocks, extra={"AA": AA, "BB": BB, "CC": CC}, spin=None, internal_only=False
    )
    cr = sr.prepare_crystal_from_arrays(L, [[0.0, 0.0, 0.0]], ["Fe"], [[0.3, 0.7, 1.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wm = sr.WannierModel(sys_R, cr, spin_order="spinless")

    # 1) T=0 across below-all, inside, and above-all bands (tests empty out=[nb:nb] boundary too)
    efermi = np.linspace(-4.5, 4.5, 10)
    nk = (4, 4, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_ext = sr.compute_responses(wm, None, ("morb",), efermi=efermi, nk=nk, temp_k=0.0, external_terms=True, symmetry="raw")
        res_int = sr.compute_responses(wm, None, ("morb",), efermi=efermi, nk=nk, temp_k=0.0, external_terms=False, symmetry="raw")

    with sr_wb.wb_context() as wb:
        from wannierberri.calculators import static as wb_static
        from wannierberri.smoother import FermiDiracSmoother

        grid = wb.Grid(sys_R, NK=nk, NKFFT=(2, 2, 2))
        wb_res = wb.run(
            sys_R,
            grid=grid,
            calculators={
                "morb_ext": wb_static.Morb(Efermi=efermi, kwargs_formula={"external_terms": True}),
                "morb_int": wb_static.Morb(Efermi=efermi, kwargs_formula={"external_terms": False}),
            },
            use_irred_kpt=False,
            print_Kpoints=False,
        )
        wb_ext = wb_res.results["morb_ext"].data
        wb_int = wb_res.results["morb_int"].data

        # 2) Finite T=300 K matches WB FermiDiracSmoother smoothly
        ef_t = np.array([-1.5, 0.0, 1.5])
        T_k = 300.0
        ef_fine = np.linspace(-4.0, 4.0, 4001)  # dE = 0.002 eV
        sm = FermiDiracSmoother(ef_fine, T_Kelvin=T_k)
        idx = [int(round((ef - (-4.0)) / 0.002)) for ef in ef_t]
        wb_t = wb.run(
            sys_R,
            grid=grid,
            calculators={"m_t": wb_static.Morb(Efermi=ef_fine, smoother=sm, kwargs_formula={"external_terms": True})},
            use_irred_kpt=False,
            print_Kpoints=False,
        ).results["m_t"].dataSmooth[idx]

    assert float(np.max(np.abs(res_ext.values["morb"] - wb_ext))) <= 1e-12
    assert float(np.max(np.abs(res_int.values["morb"] - wb_int))) <= 1e-14

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_t = sr.compute_responses(wm, None, ("morb",), efermi=ef_t, nk=nk, temp_k=T_k, external_terms=True, symmetry="raw")
    assert float(np.max(np.abs(res_t.values["morb"] - wb_t))) < 1e-3

    # 3) Energy-origin shift invariance at T=300 K (H -> H + E0 I, B -> B + E0 A, C -> C + E0 rotAA)
    import symresp.native_engine as ne

    E0 = 17.5
    Ham_sh = Ham.copy()
    Ham_sh[0] += E0 * np.eye(nb)
    BB_sh = BB + E0 * AA
    Rc = np.array(R_list, dtype=np.float64) @ L
    tc = tau_red @ L
    disp = Rc[:, None, None, :] + (tc[None, None, :, :] - tc[None, :, None, :])
    aA, bA = list(ne.ALPHA), list(ne.BETA)
    rotAA_R = 1j * (disp[..., aA] * AA[..., bA] - disp[..., bA] * AA[..., aA])
    CC_sh = CC + E0 * rotAA_R
    sys_sh = make_wb_system(
        L, tau_red, {r: Ham_sh[i] for i, r in enumerate(R_list)},
        extra={"AA": AA, "BB": BB_sh, "CC": CC_sh}, spin=None, internal_only=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wm_sh = sr.WannierModel(sys_sh, cr, spin_order="spinless")
        res_sh = sr.compute_responses(
            wm_sh, None, ("morb",), efermi=ef_t + E0, nk=nk, temp_k=T_k, external_terms=True, symmetry="raw"
        )
    assert float(np.max(np.abs(res_sh.values["morb"] - res_t.values["morb"]))) <= 1e-12
