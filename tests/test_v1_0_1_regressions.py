"""Deterministic regression tests for symresp 1.0.1 surgical parser and lattice_atol fixes."""
from __future__ import annotations

import textwrap
import warnings

import numpy as np
import pytest
import symresp as sr
import symresp.wb_bridge as sr_wb

from conftest import RUO2_3SHELL_JX_PARAMS, SYMRESP_RUNS, make_ruo2_crystal_and_roig_params


def _write_win(path, L: np.ndarray, atoms_lines: list[str], proj_lines: list[str], *, num_wann: int = 4) -> None:
    uc = "\n".join(" ".join(f"{v:.10f}" for v in row) for row in L)
    body = (
        f"num_wann = {num_wann}\n"
        "num_iter = 0\n"
        "spinors = .true.\n"
        "begin unit_cell_cart\n"
        "ang\n"
        f"{uc}\n"
        "end unit_cell_cart\n"
        "begin atoms_frac\n"
        + "\n".join(atoms_lines)
        + "\nend atoms_frac\n"
        "begin projections\n"
        + "\n".join(proj_lines)
        + "\nend projections\n"
    )
    path.write_text(body, encoding="utf-8")


def _write_nnkp(path, L: np.ndarray, model: sr.TBModel) -> None:
    orb_to_lmr = {"s": (0, 1), "pz": (1, 1), "px": (1, 2), "py": (1, 3),
                  "dz2": (2, 1), "dxz": (2, 2), "dyz": (2, 3), "dx2-y2": (2, 4), "dxy": (2, 5)}
    uc = "\n".join(" ".join(f"{v:.10f}" for v in row) for row in L)
    proj_rows = []
    for fc, lbl in zip(model.frac_centres, model.orbital_labels):
        lv, mr = orb_to_lmr[lbl[:-2]]
        sp_int = 1 if lbl.endswith("up") else -1
        proj_rows.append(
            f"  {fc[0]:.8f} {fc[1]:.8f} {fc[2]:.8f}  {lv} {mr} 1  "
            f"0.0 0.0 1.0  1.0 0.0 0.0  1.0  {sp_int}  0.0 0.0 1.0"
        )
    text = (
        "begin real_lattice\n"
        f"{uc}\n"
        "end real_lattice\n"
        "begin kpoints\n1\n0.0 0.0 0.0\nend kpoints\n"
        "begin nnkpts\n1\n1 1 0 0 0\nend nnkpts\n"
        f"begin spinor_projections\n{model.num_wann}\n"
        + "\n".join(proj_rows)
        + "\nend spinor_projections\n"
    )
    path.write_text(text, encoding="utf-8")


def test_v1_0_1_mcif_partial_atom_site_aniso_loop_and_truncated_column_guard(tmp_path):
    """Fix 1: partial _atom_site_aniso_* loop loads cleanly, while truncated _atom_site_type_symbol still fails."""
    base_mcif = SYMRESP_RUNS / "structures/RuO2_MAGNDATA-0.607.mcif"
    cr_ref = sr.prepare_crystal(base_mcif)

    # Append a valid heavy-atom-only _atom_site_aniso_* loop (1 entry for Ru1 vs 2 Wyckoff sites in _atom_site_label)
    aniso_text = (
        base_mcif.read_text(encoding="utf-8")
        + textwrap.dedent(
            """\

            loop_
            _atom_site_aniso_label
            _atom_site_aniso_U_11
            _atom_site_aniso_U_22
            _atom_site_aniso_U_33
            Ru1 0.0045 0.0045 0.0038
            """
        )
    )
    aniso_mcif = tmp_path / "RuO2_with_partial_aniso.mcif"
    aniso_mcif.write_text(aniso_text, encoding="utf-8")

    cr_aniso = sr.prepare_crystal(aniso_mcif)
    assert cr_aniso.bns == cr_ref.bns == "136.499"
    assert cr_aniso.species == cr_ref.species
    assert np.allclose(cr_aniso.lattice, cr_ref.lattice, atol=1e-12)
    assert np.allclose(cr_aniso.cart_positions, cr_ref.cart_positions, atol=1e-12)
    assert np.allclose(cr_aniso.cart_moments, cr_ref.cart_moments, atol=1e-12)

    # A genuinely truncated _atom_site_type_symbol column (1 entry for 2 sites) must still raise ValueError
    bad_text = textwrap.dedent(
        """\
        data_RuO2_trunc
        _cell_length_a 4.4968
        _cell_length_b 4.4968
        _cell_length_c 3.1049
        _cell_angle_alpha 90.0
        _cell_angle_beta  90.0
        _cell_angle_gamma 90.0
        loop_
        _space_group_symop_magn_operation.id
        _space_group_symop_magn_operation.xyz
        1 x,y,z,+1
        loop_
        _atom_site_label
        _atom_site_fract_x
        _atom_site_fract_y
        _atom_site_fract_z
        Ru1 0.0 0.0 0.0
        O1  0.30558 0.30558 0.0
        loop_
        _atom_site_type_symbol
        Ru
        """
    )
    bad_mcif = tmp_path / "RuO2_truncated_type_symbol.mcif"
    bad_mcif.write_text(bad_text, encoding="utf-8")
    with pytest.raises(ValueError, match="_atom_site_type_symbol"):
        sr.prepare_crystal(bad_mcif)


def test_v1_0_1_win_magnetic_site_labels_exact_and_element_grouped(tmp_path):
    """Fix 2: .win atoms_frac labels like Ru_up, Ru_dn, Mn_1, FeA, Co+ load and project cleanly."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    p_true = dict(RUO2_3SHELL_JX_PARAMS)
    L = crystal.lattice
    k_fit = np.random.default_rng(101).uniform(-0.45, 0.45, (20, 3))

    # 1) Exact magnetic labels Ru_up / Ru_dn in .win alongside _hr.dat
    d_exact = tmp_path / "ru_exact"
    d_exact.mkdir()
    hr_ex, win_ex, _ = sr.export_wannier90(model, p_true, d_exact / "ru")
    _write_win(
        win_ex,
        L,
        ["Ru_up 0.0 0.0 0.0", "Ru_dn 0.5 0.5 0.5"],
        ["Ru_up: dxy", "Ru_dn: dxy"],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wm_ex = sr.load_wannier90(hr_ex, crystal, spin_order="interlaced", format="hr")
        e_ex, v_ex = wm_ex.project_eigenpairs(model, k_fit)
    assert not any("could not verify spin_order" in str(w.message) for w in caught)
    fit_ex = sr.fit_eigenpairs(model, k_fit, e_ex, v_ex)
    assert fit_ex.converged and fit_ex.rms_error < 1e-13

    # 2) Element-grouped projection `Ru: dxy` resolving magnetic labels `Ru_up`, `Ru_dn`
    win_grp = tmp_path / "ru_grouped.win"
    _write_win(
        win_grp,
        L,
        ["Ru_up 0.0 0.0 0.0", "Ru_dn 0.5 0.5 0.5"],
        ["Ru: dxy"],
    )
    e_grp, v_grp = wm_ex.project_eigenpairs(model, k_fit, win_path=win_grp)
    fit_grp = sr.fit_eigenpairs(model, k_fit, e_grp, v_grp)
    assert fit_grp.converged and fit_grp.rms_error < 1e-13

    # 3) Additional magnetic/decorated labels Mn_1, Mn_dn, FeA, Co+ in _parse_win_projections
    L_box = np.diag([4.0, 4.0, 4.0])
    win_dec = tmp_path / "decorated.win"
    _write_win(
        win_dec,
        L_box,
        [
            "Mn_1 0.0 0.0 0.0",
            "Mn_dn 0.5 0.0 0.0",
            "FeA 0.0 0.5 0.0",
            "Co+ 0.0 0.0 0.5",
        ],
        ["Mn: s", "FeA: s", "Co+: s"],
        num_wann=8,
    )
    recs, num_iter = sr_wb._parse_win_projections(win_dec, L_box, 8)
    assert num_iter == 0 and len(recs) == 8
    assert [r[1] for r in recs] == ["s"] * 8
    assert np.allclose(recs[0][0], [0.0, 0.0, 0.0])
    assert np.allclose(recs[2][0], [0.5, 0.0, 0.0])
    assert np.allclose(recs[4][0], [0.0, 0.5, 0.0])
    assert np.allclose(recs[6][0], [0.0, 0.0, 0.5])


def test_v1_0_1_win_spin_selector_du_preserves_dn_up_order(tmp_path):
    """Fix 3: explicit (d,u) spin selector produces ('dn', 'up') records instead of flipping to ('up', 'dn')."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=2)
    p_true = {nm: RUO2_3SHELL_JX_PARAMS[nm] for nm in model.param_names}
    L = crystal.lattice

    win_du = tmp_path / "ru_du.win"
    _write_win(win_du, L, ["Ru 0.0 0.0 0.0", "Ru 0.5 0.5 0.5"], ["Ru: dxy (d,u)"])
    recs_du, _ = sr_wb._parse_win_projections(win_du, L, 4)
    assert [r[2] for r in recs_du] == ["dn", "up", "dn", "up"]

    win_ud = tmp_path / "ru_ud.win"
    _write_win(win_ud, L, ["Ru 0.0 0.0 0.0", "Ru 0.5 0.5 0.5"], ["Ru: dxy (u,d)"])
    recs_ud, _ = sr_wb._parse_win_projections(win_ud, L, 4)
    assert [r[2] for r in recs_ud] == ["up", "dn", "up", "dn"]

    # End-to-end: interlaced load_wannier90 catches a (d,u) .win whose spin order contradicts interlaced (up, dn)
    d_du = tmp_path / "du_check"
    d_du.mkdir()
    hr_du, win_comp, _ = sr.export_wannier90(model, p_true, d_du / "ru")
    _write_win(win_comp, L, ["Ru 0.0 0.0 0.0", "Ru 0.5 0.5 0.5"], ["Ru: dxy (d,u)"])
    with pytest.raises(ValueError, match="conflicts with Wannier90 projection metadata"):
        sr.load_wannier90(hr_du, crystal, spin_order="interlaced", format="hr")


def test_v1_0_1_lattice_atol_propagates_to_project_eigenpairs_win_and_nnkp(tmp_path):
    """Fix 4: lattice_atol passed to load_wannier90 propagates through project_eigenpairs, .win, and .nnkp checks."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=2)
    p_true = {nm: RUO2_3SHELL_JX_PARAMS[nm] for nm in model.param_names}
    L0 = crystal.lattice.copy()
    L_3m = L0.copy()
    L_3m[0, 0] += 3e-3  # 3e-3 A: > default 1e-3 A, <= 5e-3 A
    L_6m = L0.copy()
    L_6m[0, 0] += 6e-3  # 6e-3 A: > 5e-3 A
    k_fit = np.random.default_rng(104).uniform(-0.45, 0.45, (16, 3))

    # Build _hr.dat bundle whose companion .win has lattice L_3m (3e-3 A away from crystal.lattice L0)
    d_lat = tmp_path / "lat_atol"
    d_lat.mkdir()
    hr_path, win_comp, _ = sr.export_wannier90(model, p_true, d_lat / "ru")
    _write_win(win_comp, L_3m, ["Ru 0.0 0.0 0.0", "Ru 0.5 0.5 0.5"], ["Ru: dxy"])

    # Default lattice_atol=1e-3 rejects the 3e-3 A mismatch at load_wannier90
    with pytest.raises(ValueError, match="lattice_atol"):
        sr.load_wannier90(hr_path, crystal, spin_order="interlaced", format="hr")

    # lattice_atol=5e-3 succeeds at load_wannier90 (including companion .nnkp metadata check at 3e-3 A diff)
    # AND propagates to project_eigenpairs
    _write_nnkp(d_lat / "ru.nnkp", L0, model)
    with warnings.catch_warnings(record=True) as w_load:
        warnings.simplefilter("always")
        wm = sr.load_wannier90(hr_path, crystal, spin_order="interlaced", format="hr", lattice_atol=5e-3)
    assert not any("could not verify spin_order" in str(w.message) for w in w_load)
    e_ok, v_ok = wm.project_eigenpairs(model, k_fit)
    assert e_ok.shape == (16, 4) and v_ok.shape == (16, 4, 4)

    # Explicit .win and .nnkp with lattice L0 (3e-3 A away from wm.lattice=L_3m) both pass under lattice_atol=5e-3
    win_3m = tmp_path / "win_3m.win"
    _write_win(win_3m, L0, ["Ru 0.0 0.0 0.0", "Ru 0.5 0.5 0.5"], ["Ru: dxy"])
    e_w3, v_w3 = wm.project_eigenpairs(model, k_fit, win_path=win_3m)
    assert e_w3.shape == (16, 4) and v_w3.shape == (16, 4, 4)

    nnkp_3m = tmp_path / "nnkp_3m.nnkp"
    _write_nnkp(nnkp_3m, L0, model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        e_n3, v_n3 = wm.project_eigenpairs(model, k_fit, win_path=nnkp_3m)
    assert e_n3.shape == (16, 4) and v_n3.shape == (16, 4, 4)

    # Mismatch 6e-3 A (> lattice_atol=5e-3) fails in all three places: model.crystal.lattice, .win, and .nnkp
    # 1) model.crystal.lattice differing from wm.lattice (L_3m) by 6e-3 A (L_9m = L_3m + 6e-3 on [0,0] and [1,1])
    L_far = L_3m.copy()
    L_far[0, 0] += 6e-3
    L_far[1, 1] += 6e-3
    cr_far = sr.prepare_crystal_from_arrays(
        L_far,
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0.0], [0.69442, 0.69442, 0.0],
         [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]],
        ["Ru", "Ru", "O", "O", "O", "O"],
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * 4,
    )
    m_far = sr.build_model(cr_far, {"Ru": ["dxy"]}, max_shell=2)
    with pytest.raises(ValueError, match=r"5\.000e-03 A"):
        wm.project_eigenpairs(m_far, k_fit[:2])

    # 2) .win differing from wm.lattice by 6e-3 A
    L_win_6m = L_3m.copy()
    L_win_6m[0, 0] += 6e-3
    win_6m = tmp_path / "win_6m.win"
    _write_win(win_6m, L_win_6m, ["Ru 0.0 0.0 0.0", "Ru 0.5 0.5 0.5"], ["Ru: dxy"])
    with pytest.raises(ValueError, match="unit_cell_cart disagrees"):
        wm.project_eigenpairs(model, k_fit[:2], win_path=win_6m)

    # 3) .nnkp differing from wm.lattice by 6e-3 A
    nnkp_6m = tmp_path / "nnkp_6m.nnkp"
    _write_nnkp(nnkp_6m, L_win_6m, model)
    with pytest.raises(ValueError, match="real_lattice disagrees"):
        wm.project_eigenpairs(model, k_fit[:2], win_path=nnkp_6m)
