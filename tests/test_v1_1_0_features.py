"""Deterministic physics and guard tests for symresp v1.1.0 features.

Covers:
1. `WannierModel.from_arrays` (2D spinless Chern insulator, RuO2 parity vs `load_wannier90`,
   custom `AA_R`/`SS_R`, Convention-I & Hermiticity guards, caller-mutation isolation,
   auto-padded R=(0,0,0), and input validation).
2. `build_model(..., spinful=False)` (3D/2D spinless models, 2D slab unwrapping,
   `compute_responses`, `kubo_streda`, fitting, Wannier90 export/reload, `to_wannierberri`,
   and spinless guards).
3. `prepare_crystal_from_arrays(..., check_elements=True/False)` and strict file-based element checks.
4. All-caps & mixed `.win` atom-label resolution (`atoms_frac` and `crystal.species` fallback).
"""
from __future__ import annotations

import textwrap
import warnings

import numpy as np
import pytest
import symresp as sr
import symresp.wb_bridge as sr_wb

from conftest import (
    PAULI,
    QUANTUM_G0,
    RUO2_3SHELL_JX_PARAMS,
    SYMRESP_RUNS,
    _orb_rep,
    make_ruo2_crystal_and_roig_params,
    parse_centres_file,
    parse_hr_file,
)


# ------------------------------------------------------------------ Helpers
def _make_qwz_arrays(u: float = -1.0):
    """2-band spinless QWZ Chern insulator on a 2D square cell (C = -1 for -2 < u < 0)."""
    lattice = np.diag([4.0, 4.0, 15.0])
    crystal = sr.prepare_crystal_from_arrays(
        lattice,
        [[0.0, 0.0, 0.0]],
        ["A"],
        [[0.0, 0.0, 1.0]],
        check_elements=False,
    )
    sx, sy, sz = PAULI[0], PAULI[1], PAULI[2]
    iRvec = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
        ],
        dtype=np.int64,
    )
    H_R = np.array(
        [
            u * sz,
            0.5 * (sz - 1j * sx),
            0.5 * (sz + 1j * sx),
            0.5 * (sz - 1j * sy),
            0.5 * (sz + 1j * sy),
        ],
        dtype=np.complex128,
    )
    frac_centres = np.zeros((2, 3), dtype=np.float64)
    return crystal, iRvec, H_R, frac_centres


def _ruo2_3shell_arrays(axis: str = "x"):
    crystal, _ = make_ruo2_crystal_and_roig_params(axis)
    model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    p = sr.tb.param_vector(model, RUO2_3SHELL_JX_PARAMS)
    iRvec, H_R, frac_centres = sr_wb.hopping_blocks(model, p, two_d=False)
    return crystal, model, iRvec, H_R, frac_centres


def _spinless_covariance_error(model: sr.TBModel, params: dict, kpts: np.ndarray) -> float:
    """Independent check of D_orb(g) H(k) D_orb(g)^{-1} = H(g k) for spinless TBModel."""
    assert model.spinful is False
    A = np.asarray(model.crystal.lattice, dtype=np.float64)
    labels = list(model.orbital_labels)
    fc = np.asarray(model.frac_centres, dtype=np.float64)
    sites: list[tuple[np.ndarray, list[int]]] = []
    for i in range(model.num_wann):
        if sites and np.allclose(sites[-1][0], fc[i], atol=1e-9):
            sites[-1][1].append(i)
        else:
            sites.append((fc[i], [i]))

    Hs = model.hamiltonian_k(kpts, params)
    worst = 0.0
    for op in model.crystal.mtb_ops:
        _, W_raw, t_raw, anti = op.to_tuple()
        W = np.array([[float(v) for v in row] for row in W_raw], dtype=np.float64)
        t = np.array([float(v) for v in t_raw], dtype=np.float64)
        R_cart = A.T @ W @ np.linalg.inv(A.T)
        D = np.zeros((model.num_wann, model.num_wann), dtype=np.complex128)
        for tau, rows in sites:
            tp = W @ tau + t
            tgt = [s for s in sites if np.allclose(((s[0] - tp) + 0.5) % 1.0 - 0.5, 0.0, atol=1e-6)]
            assert len(tgt) == 1
            trows = tgt[0][1]
            names = [labels[r] for r in rows]
            D[np.ix_(trows, rows)] = _orb_rep(names, R_cart)
        kp = (-1.0 if anti else 1.0) * (kpts @ np.linalg.inv(W))
        Hp = model.hamiltonian_k(kp, params)
        for Hk, Hgk in zip(Hs, Hp):
            rhs = D @ (Hk.conj() if anti else Hk) @ D.conj().T
            denom = max(1.0, float(np.max(np.abs(Hgk))))
            worst = max(worst, float(np.max(np.abs(Hgk - rhs))) / denom)
    return worst


def _write_win(
    path,
    L: np.ndarray,
    proj_lines: list[str],
    *,
    atoms_lines: list[str] | None = None,
    num_wann: int = 4,
) -> None:
    uc = "\n".join(" ".join(f"{v:.10f}" for v in row) for row in L)
    parts = [
        f"num_wann = {num_wann}",
        "num_iter = 0",
        "spinors = .true.",
        "begin unit_cell_cart",
        "ang",
        uc,
        "end unit_cell_cart",
    ]
    if atoms_lines is not None:
        parts.extend(["begin atoms_frac", *atoms_lines, "end atoms_frac"])
    parts.extend(["begin projections", *proj_lines, "end projections"])
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ 1. WannierModel.from_arrays
def test_from_arrays_qwz_2d_chern_insulator_quantized_ahc_and_spin_guards():
    """Spinless 2D QWZ Chern insulator yields quantized |sigma_xy| == e^2/h and refuses spin observables."""
    crystal, iRvec, H_R, frac_centres = _make_qwz_arrays(u=-1.0)
    wm = sr.WannierModel.from_arrays(
        crystal, iRvec, H_R, frac_centres, spin_order="spinless"
    )
    assert wm.spin_order == "spinless"
    assert wm.num_wann == 2
    assert wm.available_matrices == frozenset({"Ham"})
    assert wm.band_symmetry_defect < 1e-12

    res = sr.compute_responses(
        wm,
        observables=("ahc", "hall_vector", "electrons"),
        efermi=0.0,
        nk=(32, 32, 1),
        kshift=(0.5, 0.5, 0.0),
        two_d=True,
    )
    assert res.two_d is True
    assert res.units["ahc"] == "S"
    assert res.units["hall_vector"] == "S"
    sigma_xy = float(res.values["ahc"][0, 0, 1])
    assert abs(abs(sigma_xy) - QUANTUM_G0) / QUANTUM_G0 < 1e-6
    assert res.values["ahc"][0, 1, 0] == pytest.approx(-sigma_xy, rel=1e-12, abs=1e-14)
    assert res.values["hall_vector"][0, 2] == pytest.approx(sigma_xy, rel=1e-12, abs=1e-14)
    assert res.values["electrons"][0] == pytest.approx(1.0, abs=1e-12)
    assert res.symmetry_violations["ahc"] < 1e-10

    # Spinless WannierModel refuses all spin observables on compute_responses and kubo_streda
    for obs in ("shc", "spin", "spin_drude", "gme_spin", "meeo_spin", "lfahe_spin", "lfahe_spin_fsea"):
        with pytest.raises(ValueError, match="spinless WannierModel cannot evaluate spin observables"):
            sr.compute_responses(wm, observables=(obs,), nk=(4, 4, 1), two_d=True, eta_ev=0.05)

    for obs in ("shc", "spin_drude"):
        with pytest.raises(ValueError, match="spinless WannierModel cannot evaluate spin observables"):
            sr.kubo_streda(wm, observables=(obs,), nk=(4, 4, 1), two_d=True, eta_ev=0.05)


def test_from_arrays_spinful_ruo2_parity_against_load_wannier90():
    """Spinful RuO2 constructed via `from_arrays` matches `load_wannier90` on bands and AHC/SHC/Drude."""
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    hr_path = SYMRESP_RUNS / "ruo2/roig/RuO2_roig_Jx_hr.dat"
    xyz_path = SYMRESP_RUNS / "ruo2/roig/RuO2_roig_Jx_centres.xyz"

    wm_w90 = sr.load_wannier90(hr_path, crystal_x, spin_order="interlaced", format="hr")
    iRvec, H_R, _ = parse_hr_file(hr_path)
    centres_cart = parse_centres_file(xyz_path, H_R.shape[1])
    frac_centres = centres_cart @ np.linalg.inv(crystal_x.lattice)

    wm_arr = sr.WannierModel.from_arrays(
        crystal_x, iRvec, H_R, frac_centres, spin_order="interlaced"
    )
    assert wm_arr.num_wann == wm_w90.num_wann
    assert wm_arr.spin_order == "interlaced"
    assert wm_arr.band_symmetry_defect == pytest.approx(wm_w90.band_symmetry_defect, abs=1e-13)

    kpts = np.random.default_rng(1101).uniform(-0.5, 0.5, (16, 3))
    H_w90 = wm_w90.hamiltonian_k(kpts)
    H_arr = wm_arr.hamiltonian_k(kpts)
    assert np.allclose(H_arr, H_w90, atol=1e-13, rtol=0.0)
    assert np.allclose(np.linalg.eigvalsh(H_arr), np.linalg.eigvalsh(H_w90), atol=1e-13, rtol=0.0)

    kw = dict(observables=("ahc", "shc", "drude"), efermi=0.0, nk=(8, 8, 8), kshift=(0.5, 0.5, 0.5), eta_ev=0.05)
    r_w90 = sr.compute_responses(wm_w90, **kw)
    r_arr = sr.compute_responses(wm_arr, **kw)
    for obs in ("ahc", "shc", "drude"):
        assert np.allclose(r_arr.values[obs], r_w90.values[obs], rtol=1e-11, atol=1e-10)


def test_from_arrays_custom_aa_r_and_ss_r_spn():
    """Custom `AA_R` (+ `external_terms=True`) and custom `SS_R` (`spin_order='spn'`) work end-to-end."""
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    iRvec, H_R, _ = parse_hr_file(SYMRESP_RUNS / "ruo2/roig/RuO2_roig_Jx_hr.dat")
    centres_cart = parse_centres_file(SYMRESP_RUNS / "ruo2/roig/RuO2_roig_Jx_centres.xyz", H_R.shape[1])
    frac_centres = centres_cart @ np.linalg.inv(crystal_x.lattice)
    nR, n, _ = H_R.shape
    r0 = int(np.flatnonzero((iRvec[:, 0] == 0) & (iRvec[:, 1] == 0) & (iRvec[:, 2] == 0))[0])

    # Add Pnn'm'-allowed weak ferromagnetic canting along y so both `spin` and `shc` are genuinely large
    H_R = H_R.copy()
    H_R[r0] += 0.15 * np.kron(np.eye(n // 2, dtype=np.complex128), PAULI[1])

    # Build Pauli SS_R at R=0, and a half-scaled version to verify exact linear scaling of spin & SHC
    SS_pauli = np.zeros((nR, n, n, 3), dtype=np.complex128)
    for a in range(3):
        SS_pauli[r0, :, :, a] = np.kron(np.eye(n // 2, dtype=np.complex128), PAULI[a])
    SS_half = 0.5 * SS_pauli

    wm_ref = sr.WannierModel.from_arrays(crystal_x, iRvec, H_R, frac_centres, spin_order="interlaced")
    wm_half = sr.WannierModel.from_arrays(
        crystal_x, iRvec, H_R, frac_centres, spin_order="spn", SS_R=SS_half
    )
    assert wm_ref.band_symmetry_defect < 1e-12
    assert wm_half.spin_order == "spn"
    assert {"Ham", "SS"} <= wm_half.available_matrices

    # Static responses scale linearly by 0.5 with SS_R
    kw_resp = dict(observables=("spin", "shc"), efermi=0.0, nk=(6, 6, 6), kshift=(0.5, 0.5, 0.5), eta_ev=0.05)
    res_ref = sr.compute_responses(wm_ref, **kw_resp)
    res_half = sr.compute_responses(wm_half, **kw_resp)
    assert np.max(np.abs(res_ref.values["spin"])) > 0.1
    assert np.max(np.abs(res_ref.values["shc"])) > 10.0
    assert np.allclose(res_half.values["shc"], 0.5 * res_ref.values["shc"], rtol=1e-11, atol=1e-10)
    assert np.allclose(res_half.values["spin"], 0.5 * res_ref.values["spin"], rtol=1e-11, atol=1e-10)

    # Kubo-Streda spin responses also scale linearly by 0.5 with SS_R
    ks_ref = sr.kubo_streda(wm_ref, observables=("shc", "spin_drude"), efermi=0.0, nk=(4, 4, 4), kshift=(0.5, 0.5, 0.5), eta_ev=0.05)
    ks_half = sr.kubo_streda(wm_half, observables=("shc", "spin_drude"), efermi=0.0, nk=(4, 4, 4), kshift=(0.5, 0.5, 0.5), eta_ev=0.05)
    assert np.max(np.abs(ks_ref.values["shc"])) > 10.0
    assert np.allclose(ks_half.values["shc"], 0.5 * ks_ref.values["shc"], rtol=1e-11, atol=1e-10)
    assert np.allclose(ks_half.values["spin_drude"], 0.5 * ks_ref.values["spin_drude"], rtol=1e-11, atol=1e-10)

    # Custom Convention-I AA_R (zero diagonal at R=0, Hermitian off-diagonal at R=0)
    AA_R = np.zeros((nR, n, n, 3), dtype=np.complex128)
    off = np.array([[0, 0, 0.15, 0.05j], [0, 0, -0.05j, 0.15], [0.15, 0.05j, 0, 0], [-0.05j, 0.15, 0, 0]], dtype=np.complex128)
    AA_R[r0, :, :, 0] = off
    AA_R[r0, :, :, 1] = 0.7 * off
    AA_R[r0, :, :, 2] = 0.4 * off

    wm_ext = sr.WannierModel.from_arrays(
        crystal_x, iRvec, H_R, frac_centres, spin_order="spn", AA_R=AA_R, SS_R=SS_pauli
    )
    assert {"Ham", "AA", "SS"} <= wm_ext.available_matrices
    r_int = sr.compute_responses(
        wm_ext, observables=("ahc", "spin", "shc"), efermi=0.0, nk=(6, 6, 6),
        kshift=(0.5, 0.5, 0.5), eta_ev=0.05, external_terms=False, symmetry="raw",
    )
    r_ext = sr.compute_responses(
        wm_ext, observables=("ahc", "spin", "shc"), efermi=0.0, nk=(6, 6, 6),
        kshift=(0.5, 0.5, 0.5), eta_ev=0.05, external_terms=True, symmetry="raw",
    )
    assert np.all(np.isfinite(r_ext.values["ahc"]))
    assert np.all(np.isfinite(r_ext.values["shc"]))
    # Nonzero off-diagonal AA_R genuinely alters external-terms AHC
    assert np.max(np.abs(r_ext.values["ahc"] - r_int.values["ahc"])) > 1e-2


def test_from_arrays_convention_i_and_hermiticity_guards():
    """Convention-I diagonal AA_R[R=0, m, m, :] and non-Hermitian H_R/AA_R/SS_R raise ValueError."""
    crystal, iRvec, H_R, frac_centres = _make_qwz_arrays()
    nR, n, _ = H_R.shape

    # Move R=(0,0,0) to a non-zero row index to confirm index-agnostic R=0 lookup
    perm = np.array([1, 2, 0, 3, 4])
    iR_p = iRvec[perm]
    H_p = H_R[perm]
    r0 = 2

    # 1) Convention-I guard: nonzero AA_R[R=0, m, m, a] on any orbital and any Cartesian axis
    for axis in (0, 1, 2):
        AA_bad = np.zeros((nR, n, n, 3), dtype=np.complex128)
        AA_bad[r0, 1, 1, axis] = 1e-3
        with pytest.raises(ValueError, match="Convention I"):
            sr.WannierModel.from_arrays(crystal, iR_p, H_p, frac_centres, spin_order="spinless", AA_R=AA_bad)

    # 2) Non-Hermitian H_R at R=0 and at R != 0 (and missing -R partner)
    H_bad0 = H_R.copy()
    H_bad0[0, 0, 1] = 0.25
    with pytest.raises(ValueError, match="not Hermitian"):
        sr.WannierModel.from_arrays(crystal, iRvec, H_bad0, frac_centres, spin_order="spinless")

    H_badR = H_R.copy()
    H_badR[1, 0, 1] += 0.2
    with pytest.raises(ValueError, match="not Hermitian"):
        sr.WannierModel.from_arrays(crystal, iRvec, H_badR, frac_centres, spin_order="spinless")

    with pytest.raises(ValueError, match="not Hermitian"):
        sr.WannierModel.from_arrays(crystal, iRvec[:2], H_R[:2], frac_centres, spin_order="spinless")

    # 3) Non-Hermitian AA_R on each Cartesian axis (0, 1, 2), both at R=0 and R != 0
    for axis in (0, 1, 2):
        AA_bad0 = np.zeros((nR, n, n, 3), dtype=np.complex128)
        AA_bad0[0, 0, 1, axis] = 0.1
        with pytest.raises(ValueError, match=rf"AA_R \(axis {axis}\) is not Hermitian"):
            sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order="spinless", AA_R=AA_bad0)

        AA_badR = np.zeros((nR, n, n, 3), dtype=np.complex128)
        AA_badR[1, 0, 1, axis] = 0.1  # R=(1,0,0) without matching (-1,0,0) conjugate transpose
        with pytest.raises(ValueError, match=rf"AA_R \(axis {axis}\) is not Hermitian"):
            sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order="spinless", AA_R=AA_badR)

    # 4) Non-Hermitian SS_R on each Cartesian axis (0, 1, 2)
    SS_ok = np.zeros((nR, n, n, 3), dtype=np.complex128)
    for a in range(3):
        SS_ok[0, :, :, a] = PAULI[a]
    for axis in (0, 1, 2):
        SS_bad0 = SS_ok.copy()
        SS_bad0[0, 0, 1, axis] += 0.1
        with pytest.raises(ValueError, match=rf"SS_R \(axis {axis}\) is not Hermitian"):
            sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order="spn", SS_R=SS_bad0)

        SS_badR = SS_ok.copy()
        SS_badR[1, 0, 0, axis] = 0.1
        with pytest.raises(ValueError, match=rf"SS_R \(axis {axis}\) is not Hermitian"):
            sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order="spn", SS_R=SS_badR)


def test_from_arrays_caller_mutation_isolation_and_auto_pad_r0():
    """Caller array mutation does not affect `WannierModel`; missing `R=(0,0,0)` is auto-padded with zeros."""
    crystal, iRvec, H_R, frac_centres = _make_qwz_arrays()
    nR, n, _ = H_R.shape

    AA_R = np.zeros((nR, n, n, 3), dtype=np.complex128)
    AA_R[0, 0, 1, 0] = 0.1j
    AA_R[0, 1, 0, 0] = -0.1j
    SS_R = np.zeros((nR, n, n, 3), dtype=np.complex128)
    for a in range(3):
        SS_R[0, :, :, a] = PAULI[a]

    iR_mut = iRvec.copy()
    H_mut = H_R.copy()
    fc_mut = frac_centres.copy()
    AA_mut = AA_R.copy()
    SS_mut = SS_R.copy()

    wm = sr.WannierModel.from_arrays(
        crystal, iR_mut, H_mut, fc_mut, spin_order="spn", AA_R=AA_mut, SS_R=SS_mut
    )
    kpts = np.array([[0.12, 0.34, 0.0], [0.41, 0.17, 0.0]], dtype=np.float64)
    Hk_before = wm.hamiltonian_k(kpts).copy()
    ham_before = np.array(wm._system.get_R_mat("Ham"), copy=True)
    aa_before = np.array(wm._system.get_R_mat("AA"), copy=True)
    ss_before = np.array(wm._system.get_R_mat("SS"), copy=True)
    ir_before = np.array(wm._system.rvec.iRvec, copy=True)
    fc_before = np.array(wm.frac_centres, copy=True)

    # Mutate all caller arrays in-place
    iR_mut[:] = 77
    H_mut[:] = 999.0 + 123.0j
    fc_mut[:] = 0.42
    AA_mut[:] = -55.0
    SS_mut[:] = 33.0

    assert np.array_equal(wm.hamiltonian_k(kpts), Hk_before)
    assert np.array_equal(wm._system.get_R_mat("Ham"), ham_before)
    assert np.array_equal(wm._system.get_R_mat("AA"), aa_before)
    assert np.array_equal(wm._system.get_R_mat("SS"), ss_before)
    assert np.array_equal(wm._system.rvec.iRvec, ir_before)
    assert np.array_equal(wm.frac_centres, fc_before)
    assert wm.frac_centres.flags.writeable is False
    assert wm.lattice.flags.writeable is False

    # Missing R = (0, 0, 0) pure-hopping model auto-pads zero R=0 block (spinless, interlaced, and spn)
    iR_no0 = iRvec[1:].copy()
    H_no0 = H_R[1:].copy()
    H_with0 = H_R.copy()
    H_with0[0] = 0.0

    for order in ("spinless", "interlaced"):
        wm_pad = sr.WannierModel.from_arrays(crystal, iR_no0, H_no0, frac_centres, spin_order=order)
        wm_exp = sr.WannierModel.from_arrays(crystal, iRvec, H_with0, frac_centres, spin_order=order)
        r0_rows = np.flatnonzero(np.all(wm_pad._system.rvec.iRvec == 0, axis=1))
        assert len(r0_rows) == 1
        assert np.all(wm_pad._system.get_R_mat("Ham")[int(r0_rows[0])] == 0.0)
        assert np.allclose(wm_pad.hamiltonian_k(kpts), wm_exp.hamiltonian_k(kpts), atol=1e-15)
        r_pad = sr.compute_responses(wm_pad, observables=("dos", "drude"), efermi=0.2, nk=(8, 8, 1), kshift=(0.5, 0.5, 0.0), two_d=True, eta_ev=0.1)
        r_exp = sr.compute_responses(wm_exp, observables=("dos", "drude"), efermi=0.2, nk=(8, 8, 1), kshift=(0.5, 0.5, 0.0), two_d=True, eta_ev=0.1)
        assert np.allclose(r_pad.values["dos"], r_exp.values["dos"], atol=1e-13)
        assert np.allclose(r_pad.values["drude"], r_exp.values["drude"], atol=1e-11)

    # Also auto-pad AA_R and SS_R when R=0 is absent
    AA_no0 = np.zeros((len(iR_no0), n, n, 3), dtype=np.complex128)
    SS_no0 = np.zeros((len(iR_no0), n, n, 3), dtype=np.complex128)
    SS_no0[0, :, :, 2] = 0.25 * PAULI[2]
    SS_no0[1, :, :, 2] = 0.25 * PAULI[2]  # (-1, 0, 0) partner
    wm_spn_pad = sr.WannierModel.from_arrays(
        crystal, iR_no0, H_no0, frac_centres, spin_order="spn", AA_R=AA_no0, SS_R=SS_no0
    )
    r0_spn = int(np.flatnonzero(np.all(wm_spn_pad._system.rvec.iRvec == 0, axis=1))[0])
    assert np.all(wm_spn_pad._system.get_R_mat("AA")[r0_spn] == 0.0)
    assert np.all(wm_spn_pad._system.get_R_mat("SS")[r0_spn] == 0.0)


def test_from_arrays_input_validation():
    """Reject duplicate/bool/float/empty `iRvec`, contradictory `SS_R`, missing `SS_R` for `spn`, etc."""
    crystal, iRvec, H_R, frac_centres = _make_qwz_arrays()
    nR, n, _ = H_R.shape
    SS_ok = np.zeros((nR, n, n, 3), dtype=np.complex128)
    for a in range(3):
        SS_ok[0, :, :, a] = PAULI[a]

    # Duplicate iRvec rows
    iR_dup = np.vstack([iRvec, [[0, 0, 0]]])
    H_dup = np.concatenate([H_R, H_R[:1]], axis=0)
    with pytest.raises(ValueError, match="duplicate"):
        sr.WannierModel.from_arrays(crystal, iR_dup, H_dup, frac_centres, spin_order="spinless")

    # Bool iRvec (ndarray and Python list)
    with pytest.raises(ValueError, match="integer"):
        sr.WannierModel.from_arrays(crystal, np.zeros((1, 3), dtype=bool), H_R[:1], frac_centres, spin_order="spinless")
    with pytest.raises(ValueError, match="integer"):
        sr.WannierModel.from_arrays(crystal, [[False, False, False]], H_R[:1], frac_centres, spin_order="spinless")

    # Float iRvec (ndarray and Python list)
    with pytest.raises(ValueError, match="integer"):
        sr.WannierModel.from_arrays(crystal, iRvec.astype(np.float64), H_R, frac_centres, spin_order="spinless")
    with pytest.raises(ValueError, match="integer"):
        sr.WannierModel.from_arrays(crystal, [[0.0, 0.0, 0.0]], H_R[:1], frac_centres, spin_order="spinless")

    # Empty iRvec
    with pytest.raises(ValueError, match="shape"):
        sr.WannierModel.from_arrays(crystal, np.empty((0, 3), dtype=np.int64), np.empty((0, 2, 2)), frac_centres, spin_order="spinless")
    with pytest.raises(ValueError, match="shape"):
        sr.WannierModel.from_arrays(crystal, [], np.empty((0, 2, 2)), frac_centres, spin_order="spinless")

    # Contradictory SS_R with spin_order != 'spn'
    for bad_order in ("interlaced", "blocked", "spinless"):
        with pytest.raises(ValueError, match="SS_R is only allowed"):
            sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order=bad_order, SS_R=SS_ok)

    # spin_order == 'spn' without SS_R
    with pytest.raises(ValueError, match="requires SS_R"):
        sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order="spn")

    # Non-PreparedCrystal and bad spin_order
    with pytest.raises(ValueError, match="PreparedCrystal"):
        sr.WannierModel.from_arrays("not_a_crystal", iRvec, H_R, frac_centres, spin_order="spinless")
    with pytest.raises(ValueError, match="spin_order"):
        sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order="auto")


# ------------------------------------------------------------------ 2. build_model(..., spinful=False)
def test_build_model_spinless_3d_and_2d_full_pipeline(tmp_path):
    """Spinless 3D & 2D `TBModel` works across responses, Kubo-Streda, fitting, export/reload, and WB."""
    # --- 3D RuO2 ---
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    m_sf = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3, spinful=True)
    m_sl = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3, spinful=False)

    assert m_sf.spinful is True
    assert m_sl.spinful is False
    assert m_sl.num_wann == m_sf.num_wann // 2 == 2
    assert m_sl.orbital_labels == ("dxy", "dxy")
    assert all(not lbl.endswith(("up", "dn")) for lbl in m_sl.orbital_labels)

    rng = np.random.default_rng(1102)
    p_sl = {nm: float(val) for nm, val in zip(m_sl.param_names, np.linspace(0.15, -0.35, len(m_sl.param_names)))}
    k_check = rng.uniform(-0.45, 0.45, (24, 3))
    assert _spinless_covariance_error(m_sl, p_sl, k_check) < 1e-13

    # compute_responses & kubo_streda
    resp_3d = sr.compute_responses(
        m_sl, p_sl,
        observables=("dos", "electrons", "drude", "ahc", "hall_vector", "morb", "quantum_metric"),
        efermi=0.0, nk=(6, 6, 6), kshift=(0.5, 0.5, 0.5), eta_ev=0.05,
    )
    assert resp_3d.values["dos"].shape == (1,)
    assert np.all(np.isfinite(resp_3d.values["drude"]))
    assert max(resp_3d.symmetry_violations.values()) < 1e-10

    ks_3d = sr.kubo_streda(
        m_sl, p_sl,
        observables=("dos", "drude", "ahc", "hall_vector"),
        efermi=0.0, nk=(6, 6, 6), kshift=(0.5, 0.5, 0.5), eta_ev=0.05, include_fermi_sea=True,
    )
    assert np.all(np.isfinite(ks_3d.values["drude"]))
    assert max(ks_3d.symmetry_violations.values()) < 1e-10

    # fit_eigenpairs
    Hk = m_sl.hamiltonian_k(k_check, p_sl)
    E_ref, U_ref = np.linalg.eigh(Hk)
    fit_ep = sr.fit_eigenpairs(m_sl, k_check, E_ref, np.swapaxes(U_ref, 1, 2))
    assert fit_ep.converged and fit_ep.rms_error < 1e-13 and fit_ep.weight_rms_error < 1e-13
    for nm in m_sl.param_names:
        assert fit_ep.params[nm] == pytest.approx(p_sl[nm], abs=1e-12)

    # fit_bands
    p_init = {nm: val + 0.02 for nm, val in p_sl.items()}
    fit_b = sr.fit_bands(m_sl, k_check, E_ref, p_init)
    assert fit_b.converged and fit_b.rms_error < 1e-7

    # fit_bands_traces with a 2x2 Hermitian sublattice operator
    op_sub = np.diag([1.0, -1.0]).astype(np.complex128)
    ref_w = np.einsum("kmi,mn,kni->ki", U_ref.conj(), op_sub, U_ref).real[..., None]
    fit_tr = sr.fit_bands_traces(m_sl, k_check, E_ref, p_init, ref_w, op_sub[None, :, :])
    assert fit_tr.converged and fit_tr.rms_error < 1e-7 and fit_tr.weight_rms_error < 1e-7

    # export_wannier90 + reload as spinless WannierModel
    hr_p, win_p, xyz_p = sr.export_wannier90(m_sl, p_sl, tmp_path / "ruo2_spinless")
    assert hr_p.is_file() and win_p.is_file() and xyz_p.is_file()
    wm_back = sr.load_wannier90(hr_p, crystal_x, spin_order="spinless", format="hr")
    assert wm_back.spin_order == "spinless" and wm_back.num_wann == 2
    assert np.allclose(wm_back.hamiltonian_k(k_check), Hk, atol=1e-13)
    resp_back = sr.compute_responses(
        wm_back, observables=("dos", "drude"), efermi=0.0, nk=(6, 6, 6), kshift=(0.5, 0.5, 0.5), eta_ev=0.05
    )
    assert np.allclose(resp_back.values["dos"], resp_3d.values["dos"], rtol=1e-11, atol=1e-11)
    assert np.allclose(resp_back.values["drude"], resp_3d.values["drude"], rtol=1e-11, atol=1e-10)

    # to_wannierberri
    sys_3d = sr.to_wannierberri(m_sl, p_sl)
    assert sys_3d.spinor is False
    assert sys_3d.num_wann == 2
    assert not sys_3d.has_R_mat("SS")

    # --- 2D spinless slab straddling z=0 / z=1 to exercise `unwrap_slab(..., spinful=False)` ---
    L_2d = np.diag([4.0, 4.0, 16.0])
    cr_2d = sr.prepare_crystal_from_arrays(
        L_2d,
        [[0.0, 0.0, 0.03], [0.5, 0.5, 0.97]],
        ["A", "A"],
        check_elements=False,
    )
    m_2d = sr.build_model(cr_2d, {"A": ["s"]}, max_shell=2, spinful=False)
    assert m_2d.spinful is False
    assert m_2d.num_wann == 2
    assert m_2d.orbital_labels == ("s", "s")
    # Confirm raw model indeed has R_z != 0 before slab unwrapping
    assert np.any(m_2d._R[:, 2] != 0)

    p_2d = {nm: 0.25 if i else 0.0 for i, nm in enumerate(m_2d.param_names)}
    sys_2d = sr.to_wannierberri(m_2d, p_2d, two_d=True)
    assert sys_2d.spinor is False
    assert list(sys_2d.periodic) == [True, True, False]
    assert np.all(sys_2d.rvec.iRvec[:, 2] == 0)

    r_2d = sr.compute_responses(
        m_2d, p_2d, observables=("dos", "drude"), efermi=0.0,
        nk=(8, 8, 1), kshift=(0.5, 0.5, 0.0), eta_ev=0.1, two_d=True,
    )
    assert r_2d.two_d is True and r_2d.units["drude"] == "S"
    assert r_2d.values["drude"][0, 0, 0] > 0.0
    assert max(r_2d.symmetry_violations.values()) < 1e-10

    ks_2d = sr.kubo_streda(
        m_2d, p_2d, observables=("dos", "drude"), efermi=0.0,
        nk=(8, 8, 1), kshift=(0.5, 0.5, 0.0), eta_ev=0.1, two_d=True,
    )
    assert ks_2d.two_d is True and ks_2d.units["drude"] == "S"
    assert ks_2d.values["drude"][0, 0, 0] > 0.0


def test_build_model_spinless_guards(tmp_path):
    """Spinless `TBModel` refuses spin observables and spinful/spinless `project_eigenpairs` mismatches; `spinful` must be a Python bool."""
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")

    # Reject non-bool spinful
    for bad in (1, 0, "no", "false", None, np.bool_(False)):
        with pytest.raises(ValueError, match="spinful must be a Python bool"):
            sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=2, spinful=bad)

    m_sl = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=2, spinful=False)
    p_sl = {nm: 0.1 for nm in m_sl.param_names}

    for obs in ("spin", "shc", "spin_drude", "gme_spin", "meeo_spin", "lfahe_spin_fsea", "lfahe_spin"):
        with pytest.raises(ValueError, match="spinless TBModel cannot evaluate spin observables"):
            sr.compute_responses(m_sl, p_sl, observables=(obs,), nk=(4, 4, 4), eta_ev=0.05)

    for obs in ("shc", "spin_drude"):
        with pytest.raises(ValueError, match="spinless TBModel cannot evaluate spin observables"):
            sr.kubo_streda(m_sl, p_sl, observables=(obs,), nk=(4, 4, 4), eta_ev=0.05)

    # project_eigenpairs refuses mismatched spinful/spinless pairs
    wm_sf = sr.load_wannier90(SYMRESP_RUNS / "ruo2/roig/RuO2_roig_Jx_hr.dat", crystal_x, spin_order="interlaced", format="hr")
    hr_sl, _, _ = sr.export_wannier90(m_sl, p_sl, tmp_path / "sl")
    wm_sl = sr.load_wannier90(hr_sl, crystal_x, spin_order="spinless", format="hr")
    m_sf = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=2, spinful=True)
    k2 = [[0.1, 0.2, 0.3], [0.2, 0.3, 0.1]]
    with pytest.raises(ValueError, match="spinless WannierModel"):
        wm_sf.project_eigenpairs(m_sl, k2)
    with pytest.raises(ValueError, match="spinful WannierModel"):
        wm_sl.project_eigenpairs(m_sf, k2)


def _shift_and_permute_blocks(
    iR_tb: np.ndarray,
    H_tb: np.ndarray,
    fc_tb: np.ndarray,
    perm_tb_to_w: list[int],
    shift_w: np.ndarray,
    dtau_w: np.ndarray | None = None,
):
    """Permute basis, wrap centres by integer `shift_w` (shifting `H_R` accordingly), and optionally displace by `dtau_w`."""
    n = len(perm_tb_to_w)
    fc_w = fc_tb[perm_tb_to_w].copy() + shift_w.astype(np.float64)
    if dtau_w is not None:
        fc_w = fc_w + np.asarray(dtau_w, dtype=np.float64)
    H_by_R: dict[tuple[int, int, int], np.ndarray] = {}
    for idx_r, rv in enumerate(iR_tb):
        H_p = H_tb[idx_r][np.ix_(perm_tb_to_w, perm_tb_to_w)]
        for a in range(n):
            for b in range(n):
                val = H_p[a, b]
                if val == 0.0:
                    continue
                r_new = (
                    int(rv[0] + shift_w[a, 0] - shift_w[b, 0]),
                    int(rv[1] + shift_w[a, 1] - shift_w[b, 1]),
                    int(rv[2] + shift_w[a, 2] - shift_w[b, 2]),
                )
                blk = H_by_R.get(r_new)
                if blk is None:
                    blk = np.zeros((n, n), dtype=np.complex128)
                    H_by_R[r_new] = blk
                blk[a, b] += val
    iR_w = np.array(sorted(H_by_R.keys()), dtype=np.int64)
    H_w = np.array([H_by_R[tuple(r)] for r in iR_w], dtype=np.complex128)
    return iR_w, H_w, fc_w


def test_project_eigenpairs_spinless_win_nnkp_and_fit_eigenpairs(tmp_path):
    """Spinless `project_eigenpairs` aligns .win/.nnkp (nonzero dtau, wrap, odd n, s/p/d) into `fit_eigenpairs`."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    L = crystal.lattice
    model = sr.build_model(crystal, {"Ru": ["px", "py", "pz"]}, max_shell=2, spinful=False)
    assert model.spinful is False and model.num_wann == 6
    rng = np.random.default_rng(20261216)
    p_true = rng.uniform(-0.35, 0.35, size=len(model.param_names))
    p_map = dict(zip(model.param_names, p_true))
    iR_tb, H_tb, fc_tb = sr_wb.hopping_blocks(model, p_true, two_d=False)

    # Permute Wannier basis (reverse atoms, reorder pz, px, py), wrap orbital 0 by R=(1,0,0),
    # and displace centres by nonzero dtau (~0.08 A) so Convention-I phase alignment is strictly required.
    # TB order: [Ru0: px(0), py(1), pz(2), Ru1: px(3), py(4), pz(5)]
    perm_tb_to_w = [5, 3, 4, 2, 0, 1]
    shift_w = np.zeros((6, 3), dtype=np.int64)
    shift_w[0] = [1, 0, 0]
    dtau_w = np.zeros((6, 3), dtype=np.float64)
    dtau_w[1] = [0.040, -0.030, 0.035]
    dtau_w[4] = [-0.035, 0.040, -0.025]
    iR_w, H_w, fc_w = _shift_and_permute_blocks(iR_tb, H_tb, fc_tb, perm_tb_to_w, shift_w, dtau_w=dtau_w)

    wm_sl = sr.WannierModel.from_arrays(crystal, iR_w, H_w, fc_w, spin_order="spinless")
    k_fit = rng.uniform(-0.45, 0.45, size=(18, 3))

    # 1. Explicit spinless .win (spinors = .false.) with nonzero dtau, permutation, and cell wrap
    uc = "\n".join(" ".join(f"{v:.10f}" for v in row) for row in L)
    win_false_text = "\n".join([
        "num_wann = 6",
        "num_iter = 0",
        "spinors = .false.",
        "begin unit_cell_cart",
        "ang",
        uc,
        "end unit_cell_cart",
        "begin projections",
        "f=0.5,0.5,0.5:pz",
        "f=0.5,0.5,0.5:px",
        "f=0.5,0.5,0.5:py",
        "f=0.0,0.0,0.0:pz",
        "f=0.0,0.0,0.0:px",
        "f=0.0,0.0,0.0:py",
        "end projections",
    ]) + "\n"
    win_false = tmp_path / "sl_false.win"
    win_false.write_text(win_false_text, encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e_win, a_win = wm_sl.project_eigenpairs(model, k_fit, win_path=win_false)
    assert not caught, f"Unexpected warnings on clean spinless projection: {[str(w.message) for w in caught]}"
    fit = sr.fit_eigenpairs(model, k_fit, e_win, a_win)
    p_fit = np.array([fit.params[nm] for nm in model.param_names])
    assert fit.converged and fit.rms_error < 1e-12
    assert float(np.max(np.abs(p_fit - p_true))) < 1e-11

    # Counterfactual: omitting the exp(2*pi*i*k.dtau) phase factor must break fit_eigenpairs
    perm_w_to_tb = [4, 5, 3, 1, 2, 0]
    E_raw, U_raw = np.linalg.eigh(wm_sl.hamiltonian_k(k_fit))
    A_unphased = np.swapaxes(U_raw, 1, 2)[:, :, perm_w_to_tb]
    fit_unphased = sr.fit_eigenpairs(model, k_fit, E_raw, A_unphased)
    assert fit_unphased.rms_error > 1e-3 and fit_unphased.weight_rms_error > 1e-2

    # Drift guard & explicit max_centre_drift opt-in on spinless models
    dtau_big = np.zeros((6, 3), dtype=np.float64)
    dtau_big[1] = [0.55 / L[0, 0], 0.0, 0.0]  # 0.55 A > default 0.45 A, < 0.5 * d_nn
    iR_big, H_big, fc_big = _shift_and_permute_blocks(iR_tb, H_tb, fc_tb, perm_tb_to_w, shift_w, dtau_w=dtau_big)
    wm_big = sr.WannierModel.from_arrays(crystal, iR_big, H_big, fc_big, spin_order="spinless")
    with pytest.raises(ValueError, match="drifted by"):
        wm_big.project_eigenpairs(model, k_fit[:2], win_path=win_false)
    e_big, a_big = wm_big.project_eigenpairs(model, k_fit, win_path=win_false, max_centre_drift=0.65)
    assert sr.fit_eigenpairs(model, k_fit, e_big, a_big).rms_error < 1e-12

    # 2. Spinless .win with omitted spinors (Wannier90 default is false)
    win_omit = tmp_path / "sl_omit.win"
    win_omit.write_text(win_false_text.replace("spinors = .false.\n", ""), encoding="utf-8")
    e_omit, a_omit = wm_sl.project_eigenpairs(model, k_fit, win_path=win_omit)
    assert np.allclose(e_omit, e_win, atol=1e-14)
    assert np.allclose(a_omit, a_win, atol=1e-13)

    # 3. Spinless .nnkp (begin projections) both with .nnkp suffix and non-.nnkp filename (exact num_iter warning)
    # Wannier90 (l=1): mr=1 -> pz, mr=2 -> px, mr=3 -> py
    nnkp_proj_rows = [
        (0.5, 0.5, 0.5, 1, 1),
        (0.5, 0.5, 0.5, 1, 2),
        (0.5, 0.5, 0.5, 1, 3),
        (0.0, 0.0, 0.0, 1, 1),
        (0.0, 0.0, 0.0, 1, 2),
        (0.0, 0.0, 0.0, 1, 3),
    ]
    proj_txt = "\n".join(
        f"  {cx:.8f} {cy:.8f} {cz:.8f}  {lv} {mr} 1\n  0.0 0.0 1.0  1.0 0.0 0.0  1.0"
        for cx, cy, cz, lv, mr in nnkp_proj_rows
    )
    nnkp_text = "\n".join([
        "begin real_lattice", uc, "end real_lattice",
        "begin kpoints", "1", "  0.0 0.0 0.0", "end kpoints",
        "begin projections", "6", proj_txt, "end projections",
        "begin nnkpts", "1", "  1 1 0 0 0", "end nnkpts",
    ]) + "\n"
    nnkp_file = tmp_path / "sl.nnkp"
    nnkp_file.write_text(nnkp_text, encoding="utf-8")
    nnkp_alias = tmp_path / "sl_nnkp_copy.txt"
    nnkp_alias.write_text(nnkp_text, encoding="utf-8")
    with pytest.warns(UserWarning, match="num_iter could not be verified"):
        e_nnkp, a_nnkp = wm_sl.project_eigenpairs(model, k_fit, win_path=nnkp_file)
    with pytest.warns(UserWarning, match="num_iter could not be verified"):
        e_alias, a_alias = wm_sl.project_eigenpairs(model, k_fit, win_path=nnkp_alias)
    assert np.allclose(e_nnkp, e_win, atol=1e-14)
    assert np.allclose(a_nnkp, a_win, atol=1e-13)
    assert np.allclose(e_alias, e_win, atol=1e-14)
    assert np.allclose(a_alias, a_win, atol=1e-13)

    # 4. Auto-discovered SEED.win & SEED.nnkp via load_wannier90(..., spin_order="spinless")
    hr_auto, _, _ = sr.export_wannier90(model, p_map, tmp_path / "auto_sl")
    auto_win_text = "\n".join([
        "num_wann = 6",
        "num_iter = 0",
        "spinors = .false.",
        "begin unit_cell_cart",
        "ang",
        uc,
        "end unit_cell_cart",
        "begin projections",
        "f=0.0,0.0,0.0:px",
        "f=0.0,0.0,0.0:py",
        "f=0.0,0.0,0.0:pz",
        "f=0.5,0.5,0.5:px",
        "f=0.5,0.5,0.5:py",
        "f=0.5,0.5,0.5:pz",
        "end projections",
    ]) + "\n"
    (tmp_path / "auto_sl.win").write_text(auto_win_text, encoding="utf-8")
    wm_auto = sr.load_wannier90(hr_auto, crystal, spin_order="spinless", format="hr")
    e_auto, a_auto = wm_auto.project_eigenpairs(model, k_fit)
    fit_auto = sr.fit_eigenpairs(model, k_fit, e_auto, a_auto)
    assert fit_auto.converged and fit_auto.rms_error < 1e-12

    # 4b. Auto-discovered SEED.nnkp + SEED.win (clean num_iter=0, num_iter>0 warning, contradictory spinors)
    nnkp_auto_rows = [
        (0.0, 0.0, 0.0, 1, 2),
        (0.0, 0.0, 0.0, 1, 3),
        (0.0, 0.0, 0.0, 1, 1),
        (0.5, 0.5, 0.5, 1, 2),
        (0.5, 0.5, 0.5, 1, 3),
        (0.5, 0.5, 0.5, 1, 1),
    ]
    auto_proj_txt = "\n".join(
        f"  {cx:.8f} {cy:.8f} {cz:.8f}  {lv} {mr} 1\n  0.0 0.0 1.0  1.0 0.0 0.0  1.0"
        for cx, cy, cz, lv, mr in nnkp_auto_rows
    )
    auto_nnkp_text = "\n".join([
        "begin real_lattice", uc, "end real_lattice",
        "begin kpoints", "1", "  0.0 0.0 0.0", "end kpoints",
        "begin projections", "6", auto_proj_txt, "end projections",
        "begin nnkpts", "1", "  1 1 0 0 0", "end nnkpts",
    ]) + "\n"
    (tmp_path / "auto_sl.nnkp").write_text(auto_nnkp_text, encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught_auto:
        warnings.simplefilter("always")
        e_an, a_an = wm_auto.project_eigenpairs(model, k_fit)
    assert not caught_auto
    assert sr.fit_eigenpairs(model, k_fit, e_an, a_an).rms_error < 1e-12

    # Spinful load_wannier90 on a directory with coincident same-site orbitals + spinless SEED.nnkp or spinors=.false. SEED.win must fail loudly
    m_sl4 = sr.build_model(crystal, {"Ru": ["px", "py"]}, max_shell=2, spinful=False)
    p_sl4 = {nm: 0.1 for nm in m_sl4.param_names}
    hr_sl4, _, _ = sr.export_wannier90(m_sl4, p_sl4, tmp_path / "coinc_sl4")
    sl4_proj_txt = "\n".join(
        f"  {cx:.8f} {cy:.8f} {cz:.8f}  1 {mr} 1\n  0.0 0.0 1.0  1.0 0.0 0.0  1.0"
        for cx, cy, cz, mr in [(0.0, 0.0, 0.0, 2), (0.0, 0.0, 0.0, 3), (0.5, 0.5, 0.5, 2), (0.5, 0.5, 0.5, 3)]
    )
    (tmp_path / "coinc_sl4.nnkp").write_text("\n".join([
        "begin real_lattice", uc, "end real_lattice",
        "begin kpoints", "1", "  0.0 0.0 0.0", "end kpoints",
        "begin projections", "4", sl4_proj_txt, "end projections",
        "begin nnkpts", "1", "  1 1 0 0 0", "end nnkpts",
    ]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts with Wannier90 projection metadata"):
        sr.load_wannier90(hr_sl4, crystal, spin_order="interlaced", format="hr")
    (tmp_path / "coinc_sl4.nnkp").unlink()
    (tmp_path / "coinc_sl4.win").write_text("\n".join([
        "num_wann = 4",
        "num_iter = 0",
        "spinors = .false.",
        "begin unit_cell_cart", "ang", uc, "end unit_cell_cart",
        "begin projections",
        "f=0.0,0.0,0.0:px", "f=0.0,0.0,0.0:py",
        "f=0.5,0.5,0.5:px", "f=0.5,0.5,0.5:py",
        "end projections",
    ]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="spinors=false"):
        sr.load_wannier90(hr_sl4, crystal, spin_order="interlaced", format="hr")

    # SEED.nnkp + SEED.win with num_iter=20 warns; contradictory spinors=.true. raises
    (tmp_path / "auto_sl.win").write_text(auto_win_text.replace("num_iter = 0", "num_iter = 20"), encoding="utf-8")
    with pytest.warns(UserWarning, match="num_iter=20"):
        wm_auto.project_eigenpairs(model, k_fit[:2])
    (tmp_path / "auto_sl.win").write_text(auto_win_text.replace("spinors = .false.", "spinors = .true."), encoding="utf-8")
    with pytest.raises(ValueError, match="spinors=true"):
        wm_auto.project_eigenpairs(model, k_fit[:2])

    # 4c. Species-block shorthand (Ru:px;py;pz -> sorted pz, px, py per atom in Wannier90 v3.1 order)
    win_species = tmp_path / "sl_species.win"
    win_species.write_text("\n".join([
        "num_wann = 6",
        "num_iter = 0",
        "spinors = .false.",
        "begin unit_cell_cart",
        "ang",
        uc,
        "end unit_cell_cart",
        "begin atoms_frac",
        "Ru 0.5 0.5 0.5",
        "Ru 0.0 0.0 0.0",
        "end atoms_frac",
        "begin projections",
        "Ru:px;py;pz",
        "end projections",
    ]) + "\n", encoding="utf-8")
    e_sp, a_sp = wm_sl.project_eigenpairs(model, k_fit, win_path=win_species)
    assert np.allclose(e_sp, e_win, atol=1e-14)
    assert np.allclose(a_sp, a_win, atol=1e-13)

    # 5. Guards on spinless/spinful .win and .nnkp metadata
    win_spinor_true = tmp_path / "sl_bad_true.win"
    win_spinor_true.write_text(win_false_text.replace("spinors = .false.", "spinors = .true."), encoding="utf-8")
    with pytest.raises(ValueError, match="spinors=true"):
        wm_sl.project_eigenpairs(model, k_fit[:2], win_path=win_spinor_true)

    win_spinor_typo = tmp_path / "sl_bad_typo.win"
    win_spinor_typo.write_text(win_false_text.replace("spinors = .false.", "spinors = tru"), encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized spinors"):
        wm_sl.project_eigenpairs(model, k_fit[:2], win_path=win_spinor_typo)

    win_bad_nw = tmp_path / "sl_bad_nw.win"
    win_bad_nw.write_text(win_false_text.replace("num_wann = 6", "num_wann = 4"), encoding="utf-8")
    with pytest.raises(ValueError, match="num_wann=4"):
        wm_sl.project_eigenpairs(model, k_fit[:2], win_path=win_bad_nw)

    # Non-SOC .win (num_wann=6, omitted spinors) must NOT silently pass against a 12-band spinful model
    model_sf12 = sr.build_model(crystal, {"Ru": ["px", "py", "pz"]}, max_shell=2, spinful=True)
    iR_sf12, H_sf12, fc_sf12 = sr_wb.hopping_blocks(
        model_sf12, np.linspace(-0.2, 0.2, len(model_sf12.param_names)), two_d=False
    )
    wm_sf12 = sr.WannierModel.from_arrays(crystal, iR_sf12, H_sf12, fc_sf12, spin_order="interlaced")
    with pytest.raises(ValueError, match="num_wann=6"):
        wm_sf12.project_eigenpairs(model_sf12, k_fit[:2], win_path=win_omit)

    win_spin_sel = tmp_path / "sl_bad_sel.win"
    win_spin_sel.write_text(win_false_text.replace(":pz", ":pz(u)"), encoding="utf-8")
    with pytest.raises(ValueError, match="spin selector"):
        wm_sl.project_eigenpairs(model, k_fit[:2], win_path=win_spin_sel)

    nnkp_spinor_only = tmp_path / "sl_spinor_only.nnkp"
    spinor_rows = "\n".join(
        f"  {cx:.8f} {cy:.8f} {cz:.8f}  {lv} {mr} 1\n  0.0 0.0 1.0  1.0 0.0 0.0  1.0\n  1  0.0 0.0 1.0"
        for cx, cy, cz, lv, mr in nnkp_proj_rows
    )
    nnkp_spinor_only.write_text("\n".join([
        "begin real_lattice", uc, "end real_lattice",
        "begin kpoints", "1", "  0.0 0.0 0.0", "end kpoints",
        "begin spinor_projections", "6", spinor_rows, "end spinor_projections",
        "begin nnkpts", "1", "  1 1 0 0 0", "end nnkpts",
    ]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts with Wannier90 projection metadata"):
        wm_sl.project_eigenpairs(model, k_fit[:2], win_path=nnkp_spinor_only)

    nnkp_both = tmp_path / "sl_both.nnkp"
    nnkp_both.write_text("\n".join([
        "begin real_lattice", uc, "end real_lattice",
        "begin kpoints", "1", "  0.0 0.0 0.0", "end kpoints",
        "begin projections", "6", proj_txt, "end projections",
        "begin spinor_projections", "6", spinor_rows, "end spinor_projections",
        "begin nnkpts", "1", "  1 1 0 0 0", "end nnkpts",
    ]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains both projections and spinor_projections"):
        wm_sl.project_eigenpairs(model, k_fit[:2], win_path=nnkp_both)

    # 6. Clean symmetric H_aniso: 0 warnings unswapped; onsite warning when pz <-> px swapped on one Ru site
    p_aniso = p_true.copy()
    idx_e1 = model.param_names.index("e1")
    idx_e3 = model.param_names.index("e3")
    idx_e4 = model.param_names.index("e4")
    p_aniso[idx_e1], p_aniso[idx_e3], p_aniso[idx_e4] = 0.0, 0.0, 5.0
    iR_an_tb, H_an_tb, fc_an_tb = sr_wb.hopping_blocks(model, p_aniso, two_d=False)
    iR_an, H_an, fc_an = _shift_and_permute_blocks(iR_an_tb, H_an_tb, fc_an_tb, perm_tb_to_w, shift_w)
    wm_aniso = sr.WannierModel.from_arrays(crystal, iR_an, H_an, fc_an, spin_order="spinless")
    with warnings.catch_warnings(record=True) as caught_an:
        warnings.simplefilter("always")
        wm_aniso.project_eigenpairs(model, k_fit[:2], win_path=win_false)
    assert not caught_an
    win_swapped = tmp_path / "sl_swapped.win"
    swapped_lines = []
    for ln in win_false_text.splitlines():
        if ln == "f=0.5,0.5,0.5:pz":
            swapped_lines.append("f=0.5,0.5,0.5:px")
        elif ln == "f=0.5,0.5,0.5:px":
            swapped_lines.append("f=0.5,0.5,0.5:pz")
        else:
            swapped_lines.append(ln)
    win_swapped.write_text("\n".join(swapped_lines) + "\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="onsite H\\(R=0\\) symmetry residual"):
        wm_aniso.project_eigenpairs(model, k_fit[:2], win_path=win_swapped)

    # 7. Odd num_wann: 1-band s (l=0) and 5-band d (l=2, mr=1..5) spinless .win and .nnkp round-trip
    L_cub = np.diag([4.0, 4.0, 4.0])
    uc_cub = "\n".join(" ".join(f"{v:.10f}" for v in row) for row in L_cub)
    cr_pt = sr.prepare_crystal_from_arrays(L_cub, [[0.0, 0.0, 0.0]], ["Pt"])
    for orbs, win_proj, nnkp_l_mr in (
        (["s"], "Pt: s", [(0, 1)]),
        (["dz2", "dx2-y2", "dxy", "dyz", "dxz"], "Pt: d", [(2, 1), (2, 2), (2, 3), (2, 4), (2, 5)]),
    ):
        m_odd = sr.build_model(cr_pt, {"Pt": orbs}, max_shell=2, spinful=False)
        n_odd = m_odd.num_wann
        assert n_odd == len(orbs) and n_odd % 2 == 1
        p_odd = rng.uniform(-0.3, 0.3, size=len(m_odd.param_names))
        iR_o, H_o, fc_o = sr_wb.hopping_blocks(m_odd, p_odd, two_d=False)
        # Wannier90 mr order for d is [dz2, dxz, dyz, dx2-y2, dxy]
        w90_names = [sr_wb._MR_TO_ORB[(lv, mr)] for lv, mr in nnkp_l_mr]
        perm_o = [list(m_odd.orbital_labels).index(nm) for nm in w90_names]
        iR_ow, H_ow, fc_ow = _shift_and_permute_blocks(iR_o, H_o, fc_o, perm_o, np.zeros((n_odd, 3), dtype=np.int64))
        wm_odd = sr.WannierModel.from_arrays(cr_pt, iR_ow, H_ow, fc_ow, spin_order="spinless")
        w_odd = tmp_path / f"odd_{n_odd}.win"
        w_odd.write_text("\n".join([
            f"num_wann = {n_odd}",
            "num_iter = 0",
            "spinors = .false.",
            "begin unit_cell_cart", "ang", uc_cub, "end unit_cell_cart",
            "begin atoms_frac", "Pt 0.0 0.0 0.0", "end atoms_frac",
            "begin projections", win_proj, "end projections",
        ]) + "\n", encoding="utf-8")
        e_ow, a_ow = wm_odd.project_eigenpairs(m_odd, k_fit, win_path=w_odd)
        assert sr.fit_eigenpairs(m_odd, k_fit, e_ow, a_ow).rms_error < 1e-12

        nnkp_o = tmp_path / f"odd_{n_odd}.nnkp"
        rows_o = "\n".join(
            f"  0.0 0.0 0.0  {lv} {mr} 1\n  0.0 0.0 1.0  1.0 0.0 0.0  1.0"
            for lv, mr in nnkp_l_mr
        )
        nnkp_o.write_text("\n".join([
            "begin real_lattice", uc_cub, "end real_lattice",
            "begin kpoints", "1", "  0.0 0.0 0.0", "end kpoints",
            "begin projections", str(n_odd), rows_o, "end projections",
            "begin nnkpts", "1", "  1 1 0 0 0", "end nnkpts",
        ]) + "\n", encoding="utf-8")
        with pytest.warns(UserWarning, match="num_iter could not be verified"):
            e_on, a_on = wm_odd.project_eigenpairs(m_odd, k_fit, win_path=nnkp_o)
        assert sr.fit_eigenpairs(m_odd, k_fit, e_on, a_on).rms_error < 1e-12


def test_project_eigenpairs_spinful_wrapped_onsite_symmetry_guard(tmp_path):
    """Wrapped spinful orbitals still fail loudly on interlaced-vs-blocked onsite symmetry mismatch."""
    L = np.diag([3.0, 3.0, 4.0])
    cr = sr.prepare_crystal_from_arrays(L, [[0.0, 0.0, 0.0]], ["Fe"], [[1.0, 0.0, 0.0]])
    model = sr.build_model(cr, {"Fe": ["s", "pz"]}, max_shell=1, spinful=True)
    assert model.num_wann == 4
    rng = np.random.default_rng(1216)
    p = rng.uniform(-0.4, 0.4, size=len(model.param_names))
    iR_tb, H_tb, fc_tb = sr_wb.hopping_blocks(model, p, two_d=False)

    # Blocked order [s_up(0), pz_up(2), s_dn(1), pz_dn(3)] with s wrapped to (1,0,0) and pz at (0,0,0)
    perm_blk = [0, 2, 1, 3]
    shift_blk = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=np.int64)
    iR_blk, H_blk, fc_blk = _shift_and_permute_blocks(iR_tb, H_tb, fc_tb, perm_blk, shift_blk)
    # In-plane SS along x (sz == 0) so _check_spn_spin_signs is silent and onsite symmetry guard is decisive
    SS_R = np.zeros((len(iR_blk), 4, 4, 3), dtype=np.complex128)
    r0_idx = int(np.flatnonzero((iR_blk[:, 0] == 0) & (iR_blk[:, 1] == 0) & (iR_blk[:, 2] == 0))[0])
    for orb in (0, 1):
        SS_R[r0_idx, orb, orb + 2, 0] = 1.0
        SS_R[r0_idx, orb + 2, orb, 0] = 1.0
    wm_blk_as_spn = sr.WannierModel.from_arrays(cr, iR_blk, H_blk, fc_blk, spin_order="spn", SS_R=SS_R)
    uc = "\n".join(" ".join(f"{v:.10f}" for v in row) for row in L)
    win_inter = tmp_path / "fe_inter.win"
    win_inter.write_text("\n".join([
        "num_wann = 4",
        "num_iter = 0",
        "spinors = .true.",
        "begin unit_cell_cart", "ang", uc, "end unit_cell_cart",
        "begin atoms_frac", "Fe 0.0 0.0 0.0", "end atoms_frac",
        "begin projections", "Fe: s; pz", "end projections",
    ]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="onsite H\\(R=0\\) symmetry residual"):
        wm_blk_as_spn.project_eigenpairs(model, [[0.1, 0.2, 0.3]], win_path=win_inter)


# ------------------------------------------------------------------ 3. check_elements & file guard
def test_prepare_crystal_from_arrays_check_elements_and_file_guard(tmp_path):
    """`check_elements=True/False` validation, abstract-label end-to-end pipeline, and file-based element guard."""
    L = np.diag([4.0, 4.0, 15.0])
    frac_1 = [[0.0, 0.0, 0.0]]

    # Default check_elements=True rejects unknown / malformed symbols
    for bad_sym in ("A", "Ruu", "fe"):
        with pytest.raises(ValueError, match="unknown element symbol"):
            sr.prepare_crystal_from_arrays(L, frac_1, [bad_sym])

    # Reject non-bool check_elements
    for bad_flag in (0, 1, "false", "true", None, np.bool_(False)):
        with pytest.raises(ValueError, match="check_elements must be a Python bool"):
            sr.prepare_crystal_from_arrays(L, frac_1, ["Fe"], check_elements=bad_flag)

    # check_elements=False accepts abstract labels ["A", "A", "B", "B"] and runs full pipeline
    frac_4 = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
    ]
    cr_ab = sr.prepare_crystal_from_arrays(L, frac_4, ["A", "A", "B", "B"], check_elements=False)
    assert cr_ab.species == ["A", "A", "B", "B"]
    assert cr_ab.orbit_species == ["A", "B"]

    # Distinct labels lower symmetry relative to identical labels
    cr_aa = sr.prepare_crystal_from_arrays(L, frac_4, ["A", "A", "A", "A"], check_elements=False)
    assert len(cr_aa.mtb_ops) > len(cr_ab.mtb_ops)

    allowed = sr.allowed_tensors(cr_ab, ("dos", "drude", "ahc"))
    assert allowed["drude"].n_free >= 1 and allowed["ahc"].n_free == 0

    m_ab = sr.build_model(cr_ab, {"A": ["s"], "B": ["s"]}, max_shell=2, spinful=False)
    assert m_ab.spinful is False and m_ab.num_wann == 4
    p_ab = {nm: 0.2 for nm in m_ab.param_names}
    res_ab = sr.compute_responses(
        m_ab, p_ab, observables=("dos", "drude"), efermi=0.0,
        nk=(8, 8, 1), kshift=(0.5, 0.5, 0.0), eta_ev=0.1, two_d=True,
    )
    assert np.all(np.isfinite(res_ab.values["drude"]))
    assert max(res_ab.symmetry_violations.values()) < 1e-10

    # Empty / whitespace-only labels are still rejected with check_elements=False
    for empty_lbl in ("", "   ", "\t"):
        with pytest.raises(ValueError, match="non-empty"):
            sr.prepare_crystal_from_arrays(L, frac_1, [empty_lbl], check_elements=False)

    # File-based prepare_crystal still strictly rejects bogus element symbol Zz1 (.mcif and .cif)
    bad_mcif = tmp_path / "bogus.mcif"
    bad_mcif.write_text(
        textwrap.dedent(
            """\
            data_bogus
            _cell_length_a 4.0
            _cell_length_b 4.0
            _cell_length_c 4.0
            _cell_angle_alpha 90.0
            _cell_angle_beta 90.0
            _cell_angle_gamma 90.0
            loop_
            _space_group_symop_magn_operation.id
            _space_group_symop_magn_operation.xyz
            1 x,y,z,+1
            loop_
            _atom_site_label
            _atom_site_type_symbol
            _atom_site_fract_x
            _atom_site_fract_y
            _atom_site_fract_z
            Zz1 Zz1 0.0 0.0 0.0
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sr.prepare_crystal(bad_mcif)

    bad_cif = tmp_path / "bogus.cif"
    bad_cif.write_text(
        textwrap.dedent(
            """\
            data_bogus
            _cell_length_a 4.0
            _cell_length_b 4.0
            _cell_length_c 4.0
            _cell_angle_alpha 90.0
            _cell_angle_beta 90.0
            _cell_angle_gamma 90.0
            _symmetry_space_group_name_H-M 'P 1'
            loop_
            _atom_site_label
            _atom_site_type_symbol
            _atom_site_fract_x
            _atom_site_fract_y
            _atom_site_fract_z
            Zz1 Zz1 0.0 0.0 0.0
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sr.prepare_crystal(bad_cif)


# ------------------------------------------------------------------ 4. All-caps .win atom-label fix
def test_win_all_caps_and_mixed_atom_labels_atoms_frac_and_crystal_fallback(tmp_path):
    """Mixed all-caps/decorated `.win` labels resolve without 1-letter elements stealing 2-letter elements."""
    L = np.diag([10.0, 10.0, 10.0])
    # 9 distinct sites covering FE1, F1, RU1, CO_UP, FeA, FEA, Feup, OA, OB
    sites = [
        ("FE1", [0.00, 0.00, 0.00]),
        ("F1", [0.10, 0.00, 0.00]),
        ("RU1", [0.20, 0.00, 0.00]),
        ("CO_UP", [0.30, 0.00, 0.00]),
        ("FeA", [0.40, 0.00, 0.00]),
        ("FEA", [0.50, 0.00, 0.00]),
        ("Feup", [0.60, 0.00, 0.00]),
        ("OA", [0.70, 0.00, 0.00]),
        ("OB", [0.80, 0.00, 0.00]),
    ]
    atoms_lines = [f"{lbl} {c[0]:.2f} {c[1]:.2f} {c[2]:.2f}" for lbl, c in sites]
    cr_all = sr.prepare_crystal_from_arrays(
        L, [c for _, c in sites], [lbl for lbl, _ in sites], check_elements=False
    )

    # Also build a crystal/list WITHOUT F1 to verify `F: p` still refuses FE1/FeA/FEA/Feup
    sites_no_f = [item for item in sites if item[0] != "F1"]
    atoms_no_f = [f"{lbl} {c[0]:.2f} {c[1]:.2f} {c[2]:.2f}" for lbl, c in sites_no_f]
    cr_no_f = sr.prepare_crystal_from_arrays(
        L, [c for _, c in sites_no_f], [lbl for lbl, _ in sites_no_f], check_elements=False
    )

    for mode in ("atoms_frac", "crystal_fallback"):
        use_atoms = atoms_lines if mode == "atoms_frac" else None
        use_atoms_no_f = atoms_no_f if mode == "atoms_frac" else None
        use_cr = None if mode == "atoms_frac" else cr_all
        use_cr_no_f = None if mode == "atoms_frac" else cr_no_f

        # 1) F: p matches ONLY F1 (1 site * 3 p-orbitals * 2 spins = 6) and never steals FE1/FeA/FEA/Feup
        w_f = tmp_path / f"{mode}_f.win"
        _write_win(w_f, L, ["F: p"], atoms_lines=use_atoms, num_wann=6)
        recs_f, _ = sr_wb._parse_win_projections(w_f, L, 6, crystal=use_cr)
        f_xs = sorted({round(float(r[0][0]), 2) for r in recs_f})
        assert f_xs == [0.10], f"{mode}: F: p matched x={f_xs}"

        # 1b) Without F1, F: p must NOT steal FE1/FeA/FEA/Feup
        w_fno = tmp_path / f"{mode}_fno.win"
        _write_win(w_fno, L, ["F: p"], atoms_lines=use_atoms_no_f, num_wann=6)
        with pytest.raises(ValueError, match="matches no atom"):
            sr_wb._parse_win_projections(w_fno, L, 6, crystal=use_cr_no_f)

        # 2) C: p must NEVER steal CO_UP
        w_c = tmp_path / f"{mode}_c.win"
        _write_win(w_c, L, ["C: p"], atoms_lines=use_atoms, num_wann=6)
        with pytest.raises(ValueError, match="matches no atom"):
            sr_wb._parse_win_projections(w_c, L, 6, crystal=use_cr)

        # 3) O: p matches both OA and OB (2 sites * 3 p-orbitals * 2 spins = 12)
        w_o = tmp_path / f"{mode}_o.win"
        _write_win(w_o, L, ["O: p"], atoms_lines=use_atoms, num_wann=12)
        recs_o, _ = sr_wb._parse_win_projections(w_o, L, 12, crystal=use_cr)
        o_xs = sorted({round(float(r[0][0]), 2) for r in recs_o})
        assert o_xs == [0.70, 0.80], f"{mode}: O: p matched x={o_xs}"

        # 4) Ru: s matches RU1; Co: s matches CO_UP
        w_ru_co = tmp_path / f"{mode}_ru_co.win"
        _write_win(w_ru_co, L, ["Ru: s", "Co: s"], atoms_lines=use_atoms, num_wann=4)
        recs_rc, _ = sr_wb._parse_win_projections(w_ru_co, L, 4, crystal=use_cr)
        assert [round(float(r[0][0]), 2) for r in recs_rc] == [0.20, 0.20, 0.30, 0.30]

        # 5) Fe: d matches ALL FOUR of FE1, FeA, FEA, Feup (4 sites * 5 d-orbitals * 2 spins = 40)
        w_fe = tmp_path / f"{mode}_fe.win"
        _write_win(w_fe, L, ["Fe: d"], atoms_lines=use_atoms, num_wann=40)
        recs_fe, _ = sr_wb._parse_win_projections(w_fe, L, 40, crystal=use_cr)
        fe_xs = sorted({round(float(r[0][0]), 2) for r in recs_fe})
        assert fe_xs == [0.00, 0.40, 0.50, 0.60], f"{mode}: Fe: d matched x={fe_xs}"

        # 6) Exact label match always beats element-prefix match (Wannier90 exact-first rule):
        #    Fe + Fe1 with `Fe: s` and `Fe1: s`, and B + Bx with `B: s` and `Bx: s`.
        for pair_tag, lbl_a, lbl_b in (("fe_pair", "Fe", "Fe1"), ("b_pair", "B", "Bx")):
            pair_sites = [(lbl_a, [0.00, 0.00, 0.00]), (lbl_b, [0.50, 0.50, 0.50])]
            pair_atoms = [f"{lb} {c[0]:.2f} {c[1]:.2f} {c[2]:.2f}" for lb, c in pair_sites]
            pair_cr = sr.prepare_crystal_from_arrays(
                L, [c for _, c in pair_sites], [lb for lb, _ in pair_sites], check_elements=False
            )
            w_pair = tmp_path / f"{mode}_{pair_tag}.win"
            _write_win(
                w_pair,
                L,
                [f"{lbl_a}: s", f"{lbl_b}: s"],
                atoms_lines=pair_atoms if mode == "atoms_frac" else None,
                num_wann=4,
            )
            recs_pair, _ = sr_wb._parse_win_projections(
                w_pair, L, 4, crystal=None if mode == "atoms_frac" else pair_cr
            )
            assert [round(float(r[0][0]), 2) for r in recs_pair] == [0.00, 0.00, 0.50, 0.50]


def test_build_model_spinless_grey_group_p_orbitals_covariance():
    """Spinless grey-group (nonmagnetic) cubic p-orbital TBModel obeys full space-group & TR covariance."""
    L = np.diag([4.0, 4.0, 4.0])
    cr = sr.prepare_crystal_from_arrays(L, [[0.0, 0.0, 0.0]], ["Si"])
    m = sr.build_model(cr, {"Si": ["p"]}, max_shell=2, spinful=False)
    assert m.spinful is False
    assert m.num_wann == 3
    assert set(m.orbital_labels) == {"px", "py", "pz"}
    rng = np.random.default_rng(11)
    p = rng.uniform(-0.4, 0.4, size=len(m.param_names))
    k_pts = rng.random((12, 3))
    H_k = m.hamiltonian_k(k_pts, p)
    # Time reversal on spinless real p-orbitals: H(-k) == H(k)^*
    H_mk = m.hamiltonian_k(-k_pts, p)
    np.testing.assert_allclose(H_mk, H_k.conj(), atol=1e-13)
    # Every crystal symmetry preserves the band spectrum to machine precision
    E0 = np.linalg.eigvalsh(H_k)
    for _, W, _, anti in cr.mtb_ops:
        W_arr = np.array([[float(x) for x in row] for row in W], dtype=np.float64)
        M = (-1.0 if anti else 1.0) * np.linalg.inv(W_arr).T
        E1 = np.linalg.eigvalsh(m.hamiltonian_k(k_pts @ M.T, p))
        np.testing.assert_allclose(E1, E0, atol=1e-13)
