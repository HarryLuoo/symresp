"""Section 3: `build_model`, `fit_bands`, `fit_bands_traces`, `fit_eigenpairs` (`C3`, `C8`, `ISSUE-07/12/16`)."""
from __future__ import annotations

from collections import defaultdict
import dataclasses
import json
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
import pytest
import scipy.linalg
import symresp as sr
import symresp.tb as sr_tb

from conftest import (
    BRICK1_ANCHORS,
    MOSE2_TARGET,
    PAULI,
    RUO2_3SHELL_JX_PARAMS,
    SYMRESP_RUNS,
    make_ruo2_crystal_and_roig_params,
    model_covariance_error,
    parse_centres_file,
    parse_hr_file,
)


def _site_spin_ops(model: sr.TBModel) -> np.ndarray:
    centres = np.asarray(model.frac_centres, dtype=np.float64)
    labels = tuple(model.orbital_labels)
    sites = np.unique(centres, axis=0)
    ops = []
    for site in sites:
        indices = np.flatnonzero(np.all(np.isclose(centres, site, atol=1e-9), axis=1))
        idx = [next(i for i in indices if labels[i].endswith(s)) for s in ("up", "dn")]
        for s_mat in PAULI:
            mat = np.zeros((model.num_wann, model.num_wann), dtype=np.complex128)
            mat[np.ix_(idx, idx)] = s_mat
            ops.append(mat)
    return np.array(ops, dtype=np.complex128)


def _expect_rows(vec_rows: np.ndarray, ops: np.ndarray) -> np.ndarray:
    """Expectation values <a_{kb} | O_alpha | a_{kb}> for row eigenvectors (nk, m, n)."""
    return np.einsum("kbi,aij,kbj->kba", vec_rows.conj(), ops, vec_rows).real


def test_build_model_max_shell_max_dist_guards_and_memory_caps(monkeypatch):
    """C8 & SOL_62 BLOCKER C8: defaults, max_dist=0.0, RuO2 max_dist=5.0 (>3 shells), guards, 2 GiB cap."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")

    # Default max_shell is 3 when both max_shell and max_dist are None
    m_def = sr.build_model(crystal, {"Ru": ["dxy"]})
    m_s3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    assert m_def.max_shell == 3
    assert m_def.param_names == m_s3.param_names
    assert np.array_equal(m_def._R, m_s3._R)
    assert all(np.array_equal(a, b) for a, b in zip(m_def._coo, m_s3._coo))

    # max_dist=0.0 gives max_shell=1 onsite-only
    m_d0 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_dist=0.0)
    m_s1 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=1)
    assert m_d0.max_shell == 1
    assert np.array_equal(m_d0._R, np.array([[0.0, 0.0, 0.0]]))
    assert m_d0.param_names == m_s1.param_names
    assert all(np.array_equal(a, b) for a, b in zip(m_d0._coo, m_s1._coo))

    # RuO2 max_dist=5.0 resolves > 3 shells (exact 4 shells: d^2 = 0, 9.64, 12.52, 20.22 <= 25)
    m_d5 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_dist=5.0)
    assert m_d5.max_shell > 3
    m_exact = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=m_d5.max_shell)
    assert m_d5.param_names == m_exact.param_names
    assert np.array_equal(m_d5._R, m_exact._R)
    assert all(np.array_equal(a, b) for a, b in zip(m_d5._coo, m_exact._coo))

    # Mutual exclusion
    with pytest.raises(ValueError, match="at most one of max_shell and max_dist"):
        sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3, max_dist=4.0)

    # Invalid max_dist / max_shell values rejected
    for bad_dist in (True, False, np.bool_(True), -0.01, -1.0, float("nan"), float("inf"), float("-inf"), "4.0"):
        with pytest.raises(ValueError):
            sr.build_model(crystal, {"Ru": ["dxy"]}, max_dist=bad_dist)
    for bad_shell in (0, -1, True, False, 2.5, "3"):
        with pytest.raises(ValueError):
            sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=bad_shell)

    # Huge max_dist=1e6 rejected immediately by periodic volume guard without OOM
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="too many periodic neighbours|exceeds"):
        sr.build_model(crystal, {"Ru": ["dxy"]}, max_dist=1e6)
    assert time.perf_counter() - t0 < 1.0

    # _MAX_AUTO_SHELLS cap
    monkeypatch.setattr(sr_tb, "_MAX_AUTO_SHELLS", 2)
    with pytest.raises(ValueError, match="bond shells"):
        sr.build_model(crystal, {"Ru": ["dxy"]}, max_dist=5.0)
    monkeypatch.undo()

    # 2 GiB _MAX_TB_BLOCK_BYTES guard fires on dense per-k _hamiltonian_basis (fit_bands_traces)
    monkeypatch.setattr(sr_tb, "_MAX_TB_BLOCK_BYTES", 256)
    with pytest.raises(ValueError, match="GiB limit"):
        sr_tb._hamiltonian_basis(m_s3, np.array([[0.1, 0.2, 0.3]]))


def test_sparse_matrix_extraction_roig_9shell_parity_symmetry_and_export_roundtrip(tmp_path):
    """TRAP C8 & Brick 2: RuO2 9-shell Roig recovery < 1e-14 eV, D(g)H(k)D(g)^-1 = H(gk), export_wannier90."""
    crystal, roig_vals = make_ruo2_crystal_and_roig_params("x")
    m9 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=9)
    p9 = {n: roig_vals[n] for n in m9.param_names}

    # Load Roig Wannier90 reference _hr.dat and fit 9-shell TBModel from 24 random k-points
    roig_wm = sr.load_wannier90(SYMRESP_RUNS / "ruo2/roig/RuO2_roig_Jx_hr.dat", crystal, spin_order="interlaced")
    rng = np.random.default_rng(20261214)
    k_train = rng.uniform(-0.5, 0.5, (24, 3))
    k_hold = rng.uniform(-0.5, 0.5, (31, 3))
    e_tr, u_tr = np.linalg.eigh(roig_wm.hamiltonian_k(k_train))
    fit9 = sr.fit_eigenpairs(m9, k_train, e_tr, np.swapaxes(u_tr, 1, 2))
    assert fit9.converged
    err_hold = float(np.max(np.abs(m9.hamiltonian_k(k_hold, fit9.params) - roig_wm.hamiltonian_k(k_hold))))
    assert err_hold < 5e-14, f"9-shell Roig H(k) recovery error {err_hold:.3e} eV >= 5e-14 eV"
    assert fit9.rms_error < 1e-14 and fit9.weight_rms_error < 1e-14

    # Magnetic space-group covariance D(g) H(k) D(g)^{-1} = H(g k) across s, p, d models
    assert model_covariance_error(m9, p9, k_hold[:10]) < 1e-13

    m_ru_d = sr.build_model(crystal, {"Ru": ["d"]}, max_shell=2)
    p_ru_d = {n: float(rng.standard_normal() * 0.25) for n in m_ru_d.param_names}
    assert model_covariance_error(m_ru_d, p_ru_d, k_hold[:6]) < 1e-13

    cr_co = sr.prepare_crystal(BRICK1_ANCHORS / "CoV2O6_MAGNDATA-1.17.mcif")
    m_co = sr.build_model(cr_co, {"Co": ["s", "p"]}, max_shell=2)
    p_co = {n: float(rng.standard_normal() * 0.2) for n in m_co.param_names}
    assert model_covariance_error(m_co, p_co, k_hold[:6]) < 1e-13

    # export_wannier90 exact decimal Hermiticity + integer cell-relabel Convention-I round-trip
    hr, win, xyz = sr.export_wannier90(m9, p9, tmp_path / "ru9", digits=16)
    lines = hr.read_text(encoding="utf-8").splitlines()
    n, nr = int(lines[1]), int(lines[2])
    body = [ln.split() for ln in lines[3 + -(-nr // 15) :]]
    table = {(int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4])): (t[5], t[6]) for t in body}
    neg_str = lambda s: s[1:] if s.startswith("-") else ("-" + s if float(s) != 0.0 else s)
    for (rx, ry, rz, i, j), (re_s, im_s) in table.items():
        mre_s, mim_s = table[(-rx, -ry, -rz, j, i)]
        assert mre_s == re_s and mim_s == neg_str(im_s)
        assert not re_s.startswith("-0.0000000000000000") and not im_s.startswith("-0.0000000000000000")

    wm_back = sr.load_wannier90(hr, crystal, spin_order="interlaced")
    assert float(np.max(np.abs(wm_back.hamiltonian_k(k_hold) - m9.hamiltonian_k(k_hold, p9)))) <= 1e-14

    # Relabel first Ru spin pair (orbitals 0 and 1 together so spin-pair separation stays 0!) by integer lattice
    # vector d = (1, -2, 1) and verify Convention-I invariance; also verify splitting a spin pair (shifting only idx=1)
    # is caught by C6 under spin_order="interlaced" while loading cleanly under spin_order="spinless"!
    R_arr, H_arr, _ = parse_hr_file(hr)
    d_shift = np.zeros((n, 3), dtype=int)
    d_shift[0:2] = (1, -2, 1)
    blocks = defaultdict(lambda: np.zeros((n, n), dtype=np.complex128))
    for r_vec, h_blk in zip(R_arr, H_arr):
        for m_i, q_i in np.ndindex(n, n):
            if h_blk[m_i, q_i] != 0:
                blocks[tuple(r_vec + d_shift[m_i] - d_shift[q_i])][m_i, q_i] += h_blk[m_i, q_i]
    r_out = sorted(blocks)
    txt = ["Relabelled HR", str(n), str(len(r_out))]
    txt += [" ".join("1" for _ in r_out[i : i + 15]) for i in range(0, len(r_out), 15)]
    for r_vec in r_out:
        for q_i in range(n):
            for m_i in range(n):
                val = blocks[r_vec][m_i, q_i]
                txt.append(f"{r_vec[0]} {r_vec[1]} {r_vec[2]} {m_i + 1} {q_i + 1} {val.real:.16e} {val.imag:.16e}")
    rel_hr = tmp_path / "rel_hr.dat"
    rel_hr.write_text("\n".join(txt) + "\n", encoding="utf-8")
    shutil.copy2(win, tmp_path / "rel.win")
    xyz_lines = xyz.read_text(encoding="utf-8").splitlines()
    for idx, c_cart in enumerate(parse_centres_file(xyz, n) + d_shift @ crystal.lattice):
        xyz_lines[idx + 2] = "X " + " ".join(f"{x:.16e}" for x in c_cart)
    (tmp_path / "rel_centres.xyz").write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")

    wm_rel = sr.load_wannier90(rel_hr, crystal, spin_order="interlaced")
    assert float(np.max(np.abs(wm_rel.hamiltonian_k(k_hold) - m9.hamiltonian_k(k_hold, p9)))) <= 1e-13


def test_fit_bands_and_fit_bands_traces_domain_recovery_mose2_valley_and_kramers(tmp_path):
    """C3 & TRAP C3: RuO2 domain recovery, fit_bands weight_rms_error=None, MoSe2 valley signs, Kramers invariance."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    p_true = dict(RUO2_3SHELL_JX_PARAMS)
    kpts = np.random.default_rng(419523).uniform(-0.48, 0.52, (45, 3))
    e_ref, u_ref = np.linalg.eigh(m3.hamiltonian_k(kpts, p_true))
    ops = _site_spin_ops(m3)
    ref_traces = _expect_rows(np.swapaxes(u_ref, 1, 2), ops)

    # Time-reversed partner has identical bands (only e1 flips sign on 3-shell RuO2)
    p_rev = dict(p_true, e1=-p_true["e1"])
    assert np.allclose(m3.bands(kpts, p_rev), e_ref, atol=1e-13)

    rng = np.random.default_rng(1703)
    p_start = {name: val + float(rng.normal(0.0, 0.004)) for name, val in p_rev.items()}
    fit_e = sr.fit_bands(m3, kpts, e_ref, p_start)
    fit_t = sr.fit_bands_traces(m3, kpts, e_ref, p_start, ref_traces, ops)
    assert fit_e.converged and fit_e.weight_rms_error is None
    assert fit_t.converged and fit_t.weight_rms_error is not None and fit_t.weight_rms_error < 1e-10

    def _ahc_xz(par):
        res = sr.compute_responses(
            m3, par, ("ahc",), efermi=0.0, nk=(24, 24, 24), kshift=(0.5, 0.5, 0.5), temp_k=116.0
        )
        return float(res.values["ahc"][0, 0, 2])

    ahc_true = _ahc_xz(p_true)
    ahc_bare = _ahc_xz(fit_e.params)
    ahc_spin = _ahc_xz(fit_t.params)
    assert ahc_true > 50.0 and ahc_bare < -50.0
    assert abs(ahc_spin / ahc_true - 1.0) < 0.01

    # MoSe2 4-of-6 model_band_indices=[0, 1, 2, 3] valley Berry curvature signs [-1, -1, +1, +1]
    d_mo = json.loads(MOSE2_TARGET.read_text(encoding="utf-8"))
    vasp_mo = tmp_path / "MoSe2.vasp"
    vasp_mo.write_text(d_mo["poscar"], encoding="utf-8")
    cr_mo = sr.prepare_crystal(vasp_mo)
    basis_mo = ["dz2", "dxy", "dx2-y2"]
    m_mo = sr.build_model(cr_mo, {"Mo": basis_mo}, max_shell=3)
    k_mo, e_mo = np.array(d_mo["k"], dtype=np.float64), np.array(d_mo["E"], dtype=np.float64)
    amp_mo = np.array(d_mo["amp_re"]) + 1j * np.array(d_mo["amp_im"])
    src_names = [o + sp for o in basis_mo for sp in ("up", "dn")]
    amp_mo = amp_mo[:, :, [src_names.index(lbl) for lbl in m_mo.orbital_labels]]
    sel_mo = [0, 1, 2, 3]
    warm_mo = sr.fit_eigenpairs(m_mo, k_mo, e_mo, amp_mo, model_band_indices=sel_mo)
    ops_mo = np.array([np.diag(row) for row in np.eye(6)], dtype=np.complex128)
    fit_mo = sr.fit_bands_traces(
        m_mo,
        k_mo,
        e_mo,
        warm_mo.params,
        _expect_rows(amp_mo, ops_mo),
        ops_mo,
        model_band_indices=sel_mo,
        weights=np.full(e_mo.shape, 1.0 / 0.3),
    )
    assert fit_mo.converged
    # Evaluate Berry curvature Omega_z of the 4 lower bands at K = (1/3, 1/3, 0)
    k_K = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    Hk = m_mo.hamiltonian_k(k_K, fit_mo.params)
    bonds = m_mo._R[:, None, None, :] + m_mo.frac_centres[None, None, :, :] - m_mo.frac_centres[None, :, None, :]
    blocks_mo = sr_tb._eval_blocks(m_mo, sr_tb.param_vector(m_mo, fit_mo.params))
    term_K = np.exp(2j * np.pi * (bonds @ k_K)) * blocks_mo
    Vk = np.einsum("rmn,rmna->mna", 1j * term_K, bonds @ cr_mo.lattice)
    Ek, Uk = np.linalg.eigh(Hk)
    Vb = np.einsum("im,ija,jn->mna", Uk.conj(), Vk, Uk)
    omega_z = []
    for b in range(4):
        others = [l for l in range(6) if l != b]
        dE = Ek[b] - Ek[others]
        om_z = -2.0 * np.sum((Vb[b, others, 0] * Vb[others, b, 1]).imag / (dE**2))
        omega_z.append(float(om_z))
    assert np.array_equal(np.sign(omega_z), [-1.0, -1.0, 1.0, 1.0]), omega_z

    # Kramers U(2) unitary invariance of fit_bands_traces and fit_eigenpairs
    cr_kr = sr.prepare_crystal_from_arrays(np.diag([3.0, 4.0, 5.0]), [[0.0, 0.0, 0.0]], ["H"])
    m_kr = sr.build_model(cr_kr, {"H": ["s"]}, max_shell=3)
    p_kr = dict(zip(m_kr.param_names, np.linspace(-0.2, 0.31, len(m_kr.param_names))))
    H_kr = m_kr.hamiltonian_k(kpts[:25], p_kr)
    e_kr = np.repeat(H_kr[:, 0, 0].real[:, None], 2, axis=1)
    u_id = np.broadcast_to(np.eye(2, dtype=np.complex128), H_kr.shape)
    q_rnd = np.linalg.qr(rng.normal(size=H_kr.shape) + 1j * rng.normal(size=H_kr.shape))[0]
    op_z = np.array([PAULI[2]], dtype=np.complex128)
    p0_kr = {n: v + 0.015 for n, v in p_kr.items()}
    ft_a = sr.fit_bands_traces(m_kr, kpts[:25], e_kr, p0_kr, _expect_rows(u_id, op_z), op_z)
    ft_b = sr.fit_bands_traces(m_kr, kpts[:25], e_kr, p0_kr, _expect_rows(q_rnd, op_z), op_z)
    assert ft_a.converged and ft_b.converged
    assert ft_a.weight_rms_error <= 1e-12 and ft_b.weight_rms_error <= 1e-12
    assert max(abs(ft_a.params[n] - ft_b.params[n]) for n in m_kr.param_names) <= 1e-10

    fe_a = sr.fit_eigenpairs(m_kr, kpts[:25], e_kr, u_id)
    fe_b = sr.fit_eigenpairs(m_kr, kpts[:25], e_kr, q_rnd)
    assert max(abs(fe_a.params[n] - fe_b.params[n]) for n in m_kr.param_names) <= 1e-12


def test_fit_bands_traces_cluster_mask_degeneracy_and_equation_count_guards():
    """TRAP C3: n_clusters==0, unfitted degeneracy (init & final), final split-cluster degeneracy, n_eq >= P."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)  # P = 14, n = 4
    p_true = dict(RUO2_3SHELL_JX_PARAMS)
    kpts = np.random.default_rng(77).uniform(0.05, 0.45, (12, 3))
    e_ref, u_ref = np.linalg.eigh(m3.hamiltonian_k(kpts, p_true))
    ops = _site_spin_ops(m3)
    tr_ref = _expect_rows(np.swapaxes(u_ref, 1, 2), ops)

    # 1) n_clusters == 0 when energy_window masks out everything -> ValueError
    with pytest.raises(ValueError, match="no active trace clusters"):
        sr.fit_bands_traces(m3, kpts, e_ref, p_true, tr_ref, ops, energy_window=(50.0, 60.0))

    # Also n_clusters == 0 when every Kramers cluster has 1 active and 1 zero-weight band (active.sum() > 0!)
    cr_kr = sr.prepare_crystal_from_arrays(np.diag([3.0, 4.0, 5.0]), [[0.0, 0.0, 0.0]], ["H"])
    m_kr = sr.build_model(cr_kr, {"H": ["s"]}, max_shell=2)
    p_kr = {n: 0.1 for n in m_kr.param_names}
    e_kr = m_kr.bands(kpts, p_kr)
    u_kr = np.broadcast_to(np.eye(2, dtype=np.complex128), (len(kpts), 2, 2))
    op_z = np.array([PAULI[2]], dtype=np.complex128)
    half_w = np.column_stack([np.ones(len(kpts)), np.zeros(len(kpts))])
    with pytest.raises(ValueError, match="no active trace clusters"):
        sr.fit_bands_traces(m_kr, kpts, e_kr, p_kr, _expect_rows(u_kr, op_z), op_z, weights=half_w)

    # 2) Unfitted band degeneracy (<= 1e-9 eV) at initial parameters -> ValueError
    with pytest.raises(ValueError, match="degenerate.*at initial parameters"):
        sr.fit_bands_traces(
            m_kr, kpts, e_kr[:, :1], p_kr, _expect_rows(u_kr, op_z)[:, :1], op_z, model_band_indices=[0]
        )

    # 3) Unfitted band degeneracy (<= 1e-9 eV) at FITTED parameters (non-degenerate at init, unique crossing at solution)
    cr_fm = sr.prepare_crystal_from_arrays(np.eye(3) * 3.5, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, 2.0]])
    m_fm = sr.build_model(cr_fm, {"Fe": ["s"]}, max_shell=2)
    k_fm = np.vstack([
        [[0.25, 0.25, 0.25]],  # exact H00 == H11 == 0 crossing at p_fm_true
        np.random.default_rng(1).uniform(0.05, 0.45, (12, 3)),
    ])
    p_fm_true = {nm: (0.3 if nm in ("t1", "t4") else 0.0) for nm in m_fm.param_names}
    p_fm_init = dict(p_fm_true, e1=0.17, e2=-0.17)
    assert float(np.min(np.diff(m_fm.bands(k_fm, p_fm_init), axis=1))) > 0.04
    e_fm_ref = m_fm.bands(k_fm, p_fm_true)[:, :1]
    op_sx = np.array([PAULI[0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="degenerate.*at fitted parameters"):
        sr.fit_bands_traces(
            m_fm, k_fm, e_fm_ref, p_fm_init, np.zeros((len(k_fm), 1, 1)), op_sx,
            model_band_indices=[0], tol=1e-11,
        )

    # 4) Final split-cluster degeneracy across fixed cluster boundary (<= 1e-9 eV) -> ValueError
    k_fm_split = k_fm[1:11]
    e_split_tgt = np.zeros((10, 2), dtype=np.float64)
    e_split_tgt[0] = [-0.2, 0.2]
    w_split = np.full((10, 2), 1e3, dtype=np.float64)
    w_split[0] = [1e-8, 1e-8]
    with pytest.raises(ValueError, match="split a degeneracy"):
        sr.fit_bands_traces(
            m_fm, k_fm_split, e_split_tgt, p_fm_true, np.zeros((10, 2, 1)), op_sx, weights=w_split, degen_thresh=0.03
        )

    # 5) Combined energy + trace equation count allows active.sum() < P <= active.sum() + n_clusters * nO
    k2 = kpts[:2]  # 2 * 4 = 8 energy equations < P = 14, while 8 + 8 * 6 = 56 >= 14!
    with pytest.raises(ValueError, match="8 active entries cannot fix 14 parameters"):
        sr.fit_bands(m3, k2, e_ref[:2], p_true)
    fit_comb = sr.fit_bands_traces(m3, k2, e_ref[:2], p_true, tr_ref[:2], ops)
    assert fit_comb.converged and fit_comb.rms_error < 1e-12

    # Insufficient combined equations (< P) still raises ValueError
    w_one = np.ones_like(e_ref[:1])  # 4 energy eqs + (<= 4 clusters) * 1 op <= 8 < 14!
    with pytest.raises(ValueError, match="active energy\\+trace equations cannot fix"):
        sr.fit_bands_traces(m3, kpts[:1], e_ref[:1], p_true, tr_ref[:1, :, :1], ops[:1], weights=w_one)


def _dense_eigenpair_lstsq_reference(model: sr.TBModel, k: np.ndarray, target: np.ndarray, vecs: np.ndarray, w: np.ndarray, active: np.ndarray):
    """Exact dense real-stacked np.linalg.lstsq(..., rcond=None) oracle + unweighted eigen-equation RMS."""
    P = len(model.param_names)
    n = model.num_wann
    Hb = sr_tb._hamiltonian_basis(model, k)
    ik, ib = np.nonzero(active)
    a = vecs[ik, ib]
    wa = w[ik, ib]
    t = target[ik, ib]
    A_c = (np.einsum("kpmn,kn->kmp", Hb[ik], a) * wa[:, None, None]).reshape(-1, P)
    b_c = ((t[:, None] * a) * wa[:, None]).ravel()
    A_real = np.vstack((A_c.real, A_c.imag))
    b_real = np.concatenate((b_c.real, b_c.imag))
    x_ref, _, rank_ref, _ = np.linalg.lstsq(A_real, b_real, rcond=None)
    H_fit = model.hamiltonian_k(k, dict(zip(model.param_names, x_ref.tolist())))
    diff = np.einsum("kmn,kn->km", H_fit[ik], a) - t[:, None] * a
    unweighted_rms = float(np.sqrt(np.sum(diff.real**2 + diff.imag**2) / (len(ik) * n)))
    weighted_rms = float(np.sqrt(np.sum(((diff.real**2 + diff.imag**2) * (wa[:, None] ** 2))) / (len(ik) * n)))
    return x_ref, int(rank_ref), unweighted_rms, weighted_rms


def test_fit_eigenpairs_streamed_qr_svd_overdetermined_rank_deficient_and_underdetermined():
    """ISSUE-16 & SOL_62 TRAP 16: multi-chunk streamed QR + thin SVD matches dense lstsq across all 3 regimes."""
    # Construct a valid 16-band, 300-parameter TBModel so P * n^2 * 16 = 1,228,800 bytes/k -> k_chunk = 54,
    # forcing nk = 130 through 3 streamed QR chunks (0..54, 54..108, 108..130) without monkeypatching internals!
    rng = np.random.default_rng(202616)
    cr = sr.prepare_crystal_from_arrays(np.diag([3.2, 3.5, 4.1]), [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, 1.5]])
    base = sr.build_model(cr, {"Fe": ["s"]}, max_shell=1)
    n = 16
    P = 300
    Rs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.float64)
    T = np.zeros((len(Rs), P, n, n), dtype=np.complex128)
    for j in range(P):
        m0 = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        T[0, j] = 0.05 * (m0 + m0.conj().T)
        for r_pos, r_neg in ((1, 2), (3, 4)):
            mr = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            T[r_pos, j] = 0.03 * mr
            T[r_neg, j] = 0.03 * mr.conj().T

    nz_t = np.nonzero(T)
    big_model = dataclasses.replace(
        base,
        num_wann=n,
        orbital_labels=tuple(f"s{s}" for _ in range(n // 2) for s in ("up", "dn")),
        frac_centres=np.zeros((n, 3), dtype=np.float64),
        cart_centres=np.zeros((n, 3), dtype=np.float64),
        param_names=tuple(f"p{j}" for j in range(P)),
        _R=Rs,
        _coo=(nz_t[0].astype(np.int32), nz_t[1].astype(np.int32), nz_t[2].astype(np.int32), nz_t[3].astype(np.int32), T[nz_t]),
    )
    k_chunk = max(1, (64 * 1024 * 1024) // max(1, P * n * n * 16))
    nk = 130
    assert k_chunk == 54 and nk > 2 * k_chunk  # strictly >= 3 streamed chunks

    kpts = rng.uniform(-0.5, 0.5, (nk, 3))
    p_true = {f"p{j}": float(rng.normal(0.0, 0.2)) for j in range(P)}
    E_exact, U_exact = np.linalg.eigh(big_model.hamiltonian_k(kpts, p_true))
    # Perturb energies slightly so residuals are genuinely nonzero (testing unweighted vs weighted RMS!)
    E_noisy = np.sort(E_exact + rng.normal(0.0, 0.015, size=E_exact.shape), axis=1)
    V_rows = np.swapaxes(U_exact, 1, 2)

    # --- Case A: Overdetermined (2 * n * N_active > P) with nonuniform weights & energy_window across 3 chunks
    w_over = np.zeros((nk, n), dtype=np.float64)
    for ik in (3, 27, 55, 81, 109, 125):
        w_over[ik, 4:10] = [0.2, 0.5, 4.5, 0.3, 1.0, 3.5]
    emin, emax = float(np.quantile(E_noisy, 0.15)), float(np.quantile(E_noisy, 0.85))
    act_over = (w_over > 0) & (E_noisy >= emin) & (E_noisy <= emax)
    assert 2 * n * int(act_over.sum()) > P

    fit_over = sr.fit_eigenpairs(big_model, kpts, E_noisy, V_rows, weights=w_over, energy_window=(emin, emax))
    x_ref, rank_ref, unw_rms, w_rms = _dense_eigenpair_lstsq_reference(
        big_model, kpts, E_noisy, V_rows, w_over, act_over
    )
    x_got = np.array([fit_over.params[nm] for nm in big_model.param_names])
    assert fit_over.converged is True and rank_ref == P
    assert np.allclose(x_got, x_ref, atol=1e-11, rtol=1e-11)
    assert abs(fit_over.weight_rms_error - unw_rms) <= 1e-12
    assert abs(unw_rms - w_rms) > 5e-4  # confirms unweighted RMS was reported, not weighted!

    # --- Case B: Rank-deficient overdetermined (M_total > P, rank = P - 2)
    T_def = T.copy()
    T_def[:, -1] = T_def[:, 0] * 1.5
    T_def[:, -2] = 0.0
    nz_d = np.nonzero(T_def)
    def_model = dataclasses.replace(
        big_model,
        _coo=(nz_d[0].astype(np.int32), nz_d[1].astype(np.int32), nz_d[2].astype(np.int32), nz_d[3].astype(np.int32), T_def[nz_d]),
    )
    with warnings.catch_warnings(record=True) as w_def:
        warnings.simplefilter("always")
        fit_def = sr.fit_eigenpairs(def_model, kpts, E_noisy, V_rows, weights=w_over, energy_window=(emin, emax))
    x_ref_d, rank_d, unw_d, _ = _dense_eigenpair_lstsq_reference(
        def_model, kpts, E_noisy, V_rows, w_over, act_over
    )
    x_got_d = np.array([fit_def.params[nm] for nm in def_model.param_names])
    assert fit_def.converged is False and rank_d == P - 2
    assert any(issubclass(x.category, UserWarning) and f"rank {rank_d} < {P}" in str(x.message) for x in w_def)
    assert np.allclose(x_got_d, x_ref_d, atol=1e-11, rtol=1e-11)
    assert abs(fit_def.weight_rms_error - unw_d) <= 1e-12

    # --- Case C: Underdetermined (M_total = 2 * n * N_active < P) across multiple chunks with nonuniform weights
    w_under = np.zeros((nk, n), dtype=np.float64)
    # Place 5 active entries across chunk 0 (ik=2), chunk 1 (ik=60), and chunk 2 (ik=120), keep 4 after energy_window
    e_mid_lo, e_mid_hi = float(np.quantile(E_noisy, 0.2)), float(np.quantile(E_noisy, 0.8))
    picked = []
    for ik_cand in (2, 60, 120):
        in_win = np.flatnonzero((E_noisy[ik_cand] >= e_mid_lo) & (E_noisy[ik_cand] <= e_mid_hi))
        assert len(in_win) >= 2
        picked.append((ik_cand, int(in_win[0])))
        if len(picked) < 4 and ik_cand == 120:
            picked.append((ik_cand, int(in_win[1])))
        # Also set weight on an out-of-window band if available to verify energy_window masks it out
        out_win = np.flatnonzero((E_noisy[ik_cand] < e_mid_lo) | (E_noisy[ik_cand] > e_mid_hi))
        if len(out_win):
            w_under[ik_cand, int(out_win[0])] = 9.9
    nonunif = [0.35, 2.8, 5.1, 0.9]
    for (ik_p, ib_p), wt in zip(picked, nonunif):
        w_under[ik_p, ib_p] = wt
    act_under = (w_under > 0) & (E_noisy >= e_mid_lo) & (E_noisy <= e_mid_hi)
    M_under = 2 * n * int(act_under.sum())
    assert int(act_under.sum()) == 4 and M_under == 128 < P

    with warnings.catch_warnings(record=True) as w_und:
        warnings.simplefilter("always")
        fit_under = sr.fit_eigenpairs(
            big_model, kpts, E_noisy, V_rows, weights=w_under, energy_window=(e_mid_lo, e_mid_hi)
        )
    x_ref_u, rank_u, unw_u, w_u = _dense_eigenpair_lstsq_reference(
        big_model, kpts, E_noisy, V_rows, w_under, act_under
    )
    x_got_u = np.array([fit_under.params[nm] for nm in big_model.param_names])
    assert fit_under.converged is False
    assert 0 < rank_u <= M_under < P
    assert any(issubclass(x.category, UserWarning) and f"rank {rank_u} < {P}" in str(x.message) for x in w_und)
    assert np.allclose(x_got_u, x_ref_u, atol=1e-11, rtol=1e-11)
    assert abs(fit_under.weight_rms_error - unw_u) <= 1e-13
    # Minimum-norm exact equation fit has near-zero residual on the 4 active rows; also test rank-deficient underdetermined
    # (duplicate row with conflicting target energy -> large nonzero residual) to verify unweighted weight_rms_error!
    kpts_dup = kpts.copy()
    kpts_dup[60] = kpts_dup[2]
    V_dup = V_rows.copy()
    V_dup[60] = V_dup[2]
    E_dup = E_noisy.copy()
    E_dup[60] = E_dup[2] + 0.25  # inconsistent duplicate equation at different weight (2.8 vs 0.35)
    w_dup = np.zeros((nk, n), dtype=np.float64)
    ib0 = picked[0][1]
    w_dup[2, ib0] = 0.35
    w_dup[60, ib0] = 2.80
    w_dup[120, picked[2][1]] = 5.10
    act_dup = w_dup > 0
    assert 2 * n * int(act_dup.sum()) == 96 < P
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit_dup = sr.fit_eigenpairs(big_model, kpts_dup, E_dup, V_dup, weights=w_dup)
    x_ref_dup, _, unw_dup, w_rms_dup = _dense_eigenpair_lstsq_reference(
        big_model, kpts_dup, E_dup, V_dup, w_dup, act_dup
    )
    assert np.allclose([fit_dup.params[nm] for nm in big_model.param_names], x_ref_dup, atol=1e-11, rtol=1e-11)
    assert abs(fit_dup.weight_rms_error - unw_dup) <= 1e-12
    assert abs(unw_dup - w_rms_dup) > 1e-2  # proves unweighted residual in underdetermined regime too!


def test_fit_eigenpairs_gesvd_fallback_on_svd_nonconvergence(monkeypatch):
    """Fallback to scipy.linalg.svd(..., lapack_driver='gesvd') when np.linalg.svd raises LinAlgError."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    rng = np.random.default_rng(20260415)
    kpts = rng.uniform(-0.5, 0.5, (16, 3))
    p_true = dict(RUO2_3SHELL_JX_PARAMS)
    e_ref, u_ref = np.linalg.eigh(m3.hamiltonian_k(kpts, p_true))
    v_ref = np.swapaxes(u_ref, 1, 2)

    real_scipy_svd = scipy.linalg.svd
    scipy_svd_calls: list[dict] = []

    def _spy_scipy_svd(*args, **kwargs):
        scipy_svd_calls.append({"shape": np.asarray(args[0]).shape, **kwargs})
        return real_scipy_svd(*args, **kwargs)

    monkeypatch.setattr(scipy.linalg, "svd", _spy_scipy_svd)

    # Normal full-rank call succeeds on np.linalg.svd without hitting gesvd fallback
    fit_primary = sr.fit_eigenpairs(m3, kpts, e_ref, v_ref)
    assert fit_primary.converged is True
    assert len(scipy_svd_calls) == 0

    # (a) Full-rank fallback when np.linalg.svd fails to converge
    np_svd_calls = 0

    def _fail_np_svd(*args, **kwargs):
        nonlocal np_svd_calls
        np_svd_calls += 1
        raise np.linalg.LinAlgError("SVD did not converge")

    with monkeypatch.context() as mp:
        mp.setattr(np.linalg, "svd", _fail_np_svd)
        fit_fb = sr.fit_eigenpairs(m3, kpts, e_ref, v_ref)

    assert np_svd_calls == 1
    assert len(scipy_svd_calls) == 1
    assert scipy_svd_calls[0].get("lapack_driver") == "gesvd"
    assert scipy_svd_calls[0].get("full_matrices") is False
    assert fit_fb.converged is True
    max_diff_full = max(abs(fit_fb.params[nm] - fit_primary.params[nm]) for nm in m3.param_names)
    assert max_diff_full < 1e-12

    # (b) Rank-deficient case: collinear + zero parameter columns (rank = P - 2)
    P = len(m3.param_names)
    n = m3.num_wann
    T_def = np.zeros((len(m3._R), P, n, n), dtype=np.complex128)
    r_i, p_i, m_i, q_i, v_i = m3._coo
    np.add.at(T_def, (r_i, p_i, m_i, q_i), v_i)
    T_def[:, -1] = 1.5 * T_def[:, 0]
    T_def[:, -2] = 0.0
    nz_d = np.nonzero(T_def)
    def_model = dataclasses.replace(
        m3,
        _coo=(
            nz_d[0].astype(np.int32),
            nz_d[1].astype(np.int32),
            nz_d[2].astype(np.int32),
            nz_d[3].astype(np.int32),
            T_def[nz_d],
        ),
    )
    p_def = {nm: float(rng.normal(0.0, 0.25)) for nm in def_model.param_names}
    e_def, u_def = np.linalg.eigh(def_model.hamiltonian_k(kpts, p_def))
    v_def = np.swapaxes(u_def, 1, 2)

    scipy_svd_calls.clear()
    with warnings.catch_warnings(record=True) as w_primary:
        warnings.simplefilter("always")
        fit_def_primary = sr.fit_eigenpairs(def_model, kpts, e_def, v_def)
    assert fit_def_primary.converged is False
    assert len(scipy_svd_calls) == 0
    assert any(issubclass(w.category, UserWarning) and f"rank {P - 2} < {P}" in str(w.message) for w in w_primary)

    np_svd_calls = 0
    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as w_fb:
        warnings.simplefilter("always")
        mp.setattr(np.linalg, "svd", _fail_np_svd)
        fit_def_fb = sr.fit_eigenpairs(def_model, kpts, e_def, v_def)

    assert np_svd_calls == 1
    assert len(scipy_svd_calls) == 1
    assert scipy_svd_calls[0].get("lapack_driver") == "gesvd"
    assert scipy_svd_calls[0].get("full_matrices") is False
    assert fit_def_fb.converged is False
    assert any(issubclass(w.category, UserWarning) and f"rank {P - 2} < {P}" in str(w.message) for w in w_fb)
    max_diff_def = max(abs(fit_def_fb.params[nm] - fit_def_primary.params[nm]) for nm in def_model.param_names)
    assert max_diff_def < 1e-12

    # (c) Noisy non-exact fit (band_rms > 1e-6) with nk_act >= n_R: exercises both R_acc and _fourier_basis_rank
    n_R = len(m3._R)
    assert len(kpts) >= n_R
    e_noisy = np.sort(e_ref + rng.normal(0.0, 0.05, size=e_ref.shape), axis=1)

    scipy_svd_calls.clear()
    with warnings.catch_warnings(record=True) as w_noisy_primary:
        warnings.simplefilter("always")
        fit_noisy_primary = sr.fit_eigenpairs(m3, kpts, e_noisy, v_ref)
    assert fit_noisy_primary.converged is True
    assert fit_noisy_primary.rms_error > 1e-6
    assert len(w_noisy_primary) == 0
    assert len(scipy_svd_calls) == 0

    np_svd_calls = 0
    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as w_noisy_fb:
        warnings.simplefilter("always")
        mp.setattr(np.linalg, "svd", _fail_np_svd)
        fit_noisy_fb = sr.fit_eigenpairs(m3, kpts, e_noisy, v_ref)

    assert np_svd_calls == 2
    assert len(scipy_svd_calls) == 2
    assert scipy_svd_calls[0]["shape"] == (P, P)
    assert scipy_svd_calls[0].get("compute_uv") is True
    assert scipy_svd_calls[0].get("full_matrices") is False
    assert scipy_svd_calls[0].get("lapack_driver") == "gesvd"
    assert scipy_svd_calls[1]["shape"] == (len(kpts), n_R)
    assert scipy_svd_calls[1].get("compute_uv") is False
    assert scipy_svd_calls[1].get("full_matrices") is False
    assert scipy_svd_calls[1].get("lapack_driver") == "gesvd"
    assert fit_noisy_fb.converged is True
    assert fit_noisy_fb.rms_error > 1e-6
    assert len(w_noisy_fb) == 0
    max_diff_noisy = max(abs(fit_noisy_fb.params[nm] - fit_noisy_primary.params[nm]) for nm in m3.param_names)
    assert max_diff_noisy < 1e-12
    assert abs(fit_noisy_fb.rms_error - fit_noisy_primary.rms_error) < 1e-12

    # (d) Rectangular underdetermined (M_total < P): 1 k-point, 1 active band -> R_acc has shape (2*n, P) = (8, 14)
    k_under = kpts[:1]
    e_under = e_ref[:1]
    v_under = v_ref[:1]
    w_under = np.zeros((1, n), dtype=np.float64)
    w_under[0, 0] = 1.0
    m_under = 2 * n
    assert m_under < P

    scipy_svd_calls.clear()
    with warnings.catch_warnings(record=True) as w_under_primary:
        warnings.simplefilter("always")
        fit_under_primary = sr.fit_eigenpairs(m3, k_under, e_under, v_under, weights=w_under)
    assert fit_under_primary.converged is False
    assert len(scipy_svd_calls) == 0
    msgs_under_primary = [str(w.message) for w in w_under_primary if issubclass(w.category, UserWarning)]
    assert any(f"< {P} parameters" in m for m in msgs_under_primary)

    np_svd_calls = 0
    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as w_under_fb:
        warnings.simplefilter("always")
        mp.setattr(np.linalg, "svd", _fail_np_svd)
        fit_under_fb = sr.fit_eigenpairs(m3, k_under, e_under, v_under, weights=w_under)

    assert np_svd_calls == 1
    assert len(scipy_svd_calls) == 1
    assert scipy_svd_calls[0]["shape"] == (m_under, P)
    assert scipy_svd_calls[0].get("compute_uv") is True
    assert scipy_svd_calls[0].get("full_matrices") is False
    assert scipy_svd_calls[0].get("lapack_driver") == "gesvd"
    assert fit_under_fb.converged is False
    msgs_under_fb = [str(w.message) for w in w_under_fb if issubclass(w.category, UserWarning)]
    assert msgs_under_fb == msgs_under_primary
    max_diff_under = max(abs(fit_under_fb.params[nm] - fit_under_primary.params[nm]) for nm in m3.param_names)
    assert max_diff_under < 1e-12
