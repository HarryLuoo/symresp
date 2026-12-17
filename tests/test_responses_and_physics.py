"""Section 5: Responses, Symmetry Modes, Commuting `NKFFT`, `ISSUE-04`, `ISSUE-09`, & Physics Spot-Checks."""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
import symresp as sr
import symresp.native_engine as sr_ne
import symresp.responses as sr_resp
import symresp.wb_bridge as sr_wb

from conftest import (
    ALPHA_STRUCTS,
    KB_EV,
    PAULI,
    QUANTUM_G0,
    RUO2_3SHELL_JX_PARAMS,
    VAC_MOS2_V10,
    VAC_MOS2_V25,
    make_ruo2_crystal_and_roig_params,
    make_wb_system,
    oracle_occupation_weights,
)


def test_c1_broadening_modes_step_fermi_gaussian_and_convolution():
    """C1 & TRAP C1: (0,0) step, (>0,0) Fermi, (0,>0) Gaussian, (>0,>0) convolution + ResponseResult.broadening."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=2)
    p = {nm: float(v) for nm, v in zip(m.param_names, np.linspace(-0.25, 0.3, len(m.param_names)))}

    # 1) (temp_k=0, eta_ev=0): step + centered two-bin derivative dos[i] == (electrons[i+1] - electrons[i-1]) / (2 dE)
    ef_unif = np.linspace(-0.6, 0.6, 13)
    dE = float(ef_unif[1] - ef_unif[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_step = sr.compute_responses(
            m, p, ("electrons", "dos"), efermi=ef_unif, nk=(4, 4, 4), temp_k=0.0, eta_ev=0.0
        )
    assert r_step.broadening == "fermi"
    el = r_step.values["electrons"]
    dos = r_step.values["dos"]
    assert np.allclose(dos[1:-1], (el[2:] - el[:-2]) / (2.0 * dE), atol=1e-13, rtol=0.0)

    # Single-point or non-uniform efermi rejected for surface observables at T=eta=0, allowed for Fermi-sea
    r_sea_1pt = sr.compute_responses(m, p, ("electrons", "ahc"), efermi=0.0, nk=(4, 4, 4), temp_k=0.0, eta_ev=0.0)
    assert r_sea_1pt.broadening == "fermi"
    with pytest.raises(ValueError, match="uniform efermi grid"):
        sr.compute_responses(m, p, ("dos",), efermi=0.0, nk=(4, 4, 4), temp_k=0.0, eta_ev=0.0)
    with pytest.raises(ValueError, match="uniform efermi grid"):
        sr.compute_responses(m, p, ("dos",), efermi=[-0.2, 0.0, 0.3], nk=(4, 4, 4), temp_k=0.0, eta_ev=0.0)

    # 2) (>0, 0) Fermi-Dirac and (0, >0) Gaussian match independent occupation weights & set res.broadening
    kpts = sr_ne.mesh((4, 4, 4), (0.0, 0.0, 0.0))
    all_E = m.bands(kpts, p).ravel()
    ef_3 = np.array([-0.3, 0.0, 0.35], dtype=np.float64)

    r_fd = sr.compute_responses(m, p, ("electrons", "dos"), efermi=ef_3, nk=(4, 4, 4), temp_k=300.0, eta_ev=0.0)
    assert r_fd.broadening == "fermi"
    f_ref, w_ref, _ = oracle_occupation_weights(all_E, ef_3, temp_k=300.0, eta_ev=0.0)
    assert np.allclose(r_fd.values["electrons"], f_ref.sum(axis=1) / len(kpts), atol=1e-13)
    assert np.allclose(r_fd.values["dos"], w_ref.sum(axis=1) / len(kpts), atol=1e-13)

    r_ga = sr.compute_responses(m, p, ("electrons", "dos"), efermi=ef_3, nk=(4, 4, 4), temp_k=0.0, eta_ev=0.04)
    assert r_ga.broadening == "gaussian"
    fg_ref, wg_ref, _ = oracle_occupation_weights(all_E, ef_3, temp_k=0.0, eta_ev=0.04)
    assert np.allclose(r_ga.values["electrons"], fg_ref.sum(axis=1) / len(kpts), atol=1e-13)
    assert np.allclose(r_ga.values["dos"], wg_ref.sum(axis=1) / len(kpts), atol=1e-13)

    # 3) (>0, >0) Fermi+Gaussian convolution: test BOTH branches (eta <= kT Hermite & eta > kT Legendre) vs scipy.integrate.quad
    for temp_k, eta_ev in ((300.0, 0.005), (100.0, 0.04)):
        kT = KB_EV * temp_k
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r_conv = sr.compute_responses(
                m, p, ("electrons", "dos"), efermi=ef_3, nk=(2, 2, 2), temp_k=temp_k, eta_ev=eta_ev
            )
        assert r_conv.broadening == "gaussian"
        E_2 = m.bands(sr_ne.mesh((2, 2, 2), (0.0, 0.0, 0.0)), p).ravel()
        for ie, mu in enumerate(ef_3):
            f_quad = quad(
                lambda z: math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
                * float(expit((mu - E_2 - eta_ev * z) / kT).sum()) / 8.0,
                -14.0,
                14.0,
                epsabs=1e-14,
                epsrel=1e-13,
                limit=300,
            )[0]
            assert abs(float(r_conv.values["electrons"][ie]) - f_quad) < 1e-11

    # 4) kubo_streda sets broadening="lorentzian" and used_irred_kpt=False
    r_ks = sr.kubo_streda(m, p, ("dos", "ahc"), efermi=ef_3, nk=(2, 2, 2), eta_ev=0.02)
    assert r_ks.broadening == "lorentzian" and r_ks.used_irred_kpt is False


def test_c2_full_symmetry_mode_matrix_and_hotspot_projection_consistency(tmp_path):
    """C2 & TRAP C2: (TBModel|WannierModel) x (auto|enforce|project|raw) x (irred False|True), kshift, hotspots."""
    crystal_z, _ = make_ruo2_crystal_and_roig_params("z")  # BNS 136.499: forbids AHC
    tb_clean = sr.build_model(crystal_z, {"Ru": ["s"]}, max_shell=2)
    p_clean = {nm: float(v) for nm, v in zip(tb_clean.param_names, np.linspace(-0.2, 0.25, len(tb_clean.param_names)))}

    # Construct a symmetry-breaking WannierModel (and perturbed TBModel) with an explicit FM Zeeman + Rashba term
    # that produces a nonzero forbidden AHC in BNS 136.499!
    L = crystal_z.lattice
    tau = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=np.float64)
    # 2x2 QWZ block on each Ru site -> strong forbidden ahc_xy!
    s_x, s_y, s_z = PAULI[0], PAULI[1], PAULI[2]
    H_brk = {
        (0, 0, 0): np.kron(np.eye(2), -1.0 * s_z),
        (1, 0, 0): np.kron(np.eye(2), 0.5 * s_z + 0.5 * s_x / 2j),
        (-1, 0, 0): np.kron(np.eye(2), 0.5 * s_z - 0.5 * s_x / 2j),
        (0, 1, 0): np.kron(np.eye(2), 0.5 * s_z + 0.5 * s_y / 2j),
        (0, -1, 0): np.kron(np.eye(2), 0.5 * s_z - 0.5 * s_y / 2j),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wm_brk = sr.WannierModel(make_wb_system(L, tau, H_brk), crystal_z, spin_order="interlaced")

    R_brk_arr = np.array(list(H_brk.keys()), dtype=np.float64)
    T_brk_arr = np.array(list(H_brk.values()), dtype=np.complex128)[:, None, :, :]
    nz_b = np.nonzero(T_brk_arr)
    tb_brk = dataclasses.replace(
        tb_clean,
        param_names=("scale",),
        _R=R_brk_arr,
        _coo=(nz_b[0].astype(np.int32), nz_b[1].astype(np.int32), nz_b[2].astype(np.int32), nz_b[3].astype(np.int32), T_brk_arr[nz_b]),
    )
    p_brk = {"scale": 1.0}

    # --- Full grid (use_irred_kpt=False) mode matrix
    # TBModel clean: auto -> enforce (succeeds, symmetrize=True, float violations)
    r_tb_auto = sr.compute_responses(tb_clean, p_clean, ("ahc", "drude"), efermi=0.0, nk=(4, 4, 4), temp_k=300.0)
    assert r_tb_auto.symmetrize is True and r_tb_auto.used_irred_kpt is False
    assert isinstance(r_tb_auto.symmetry_violations["ahc"], float)

    # TBModel broken: auto & enforce raise ValueError; project succeeds & zeroes forbidden AHC; raw keeps forbidden AHC
    for mode in ("auto", "enforce"):
        with pytest.raises(ValueError, match="breaks the magnetic point group"):
            sr.compute_responses(tb_brk, p_brk, ("ahc",), efermi=0.0, nk=(6, 6, 4), temp_k=100.0, symmetry=mode)
        with pytest.raises(ValueError, match="breaks the magnetic point group"):
            sr.kubo_streda(tb_brk, p_brk, ("ahc",), efermi=0.0, nk=(6, 6, 4), eta_ev=0.05, symmetry=mode)

    r_tb_proj = sr.compute_responses(tb_brk, p_brk, ("ahc",), efermi=0.0, nk=(6, 6, 4), temp_k=100.0, symmetry="project")
    assert r_tb_proj.symmetrize is True
    assert r_tb_proj.symmetry_violations["ahc"] > 0.5
    assert np.allclose(r_tb_proj.values["ahc"], 0.0, atol=1e-15)

    # Raw skips _mesh_closure (accepts unclosed nk=(3, 4, 5) and asymmetric kshift) and skips projection
    r_tb_raw = sr.compute_responses(
        tb_brk, p_brk, ("ahc",), efermi=0.0, nk=(3, 4, 5), kshift=(0.11, 0.23, 0.37), temp_k=100.0, symmetry="raw"
    )
    assert r_tb_raw.symmetrize is False
    assert float(np.max(np.abs(r_tb_raw.values["ahc"]))) > 1.0
    assert r_tb_raw.symmetry_violations["ahc"] > 0.5

    # Unclosed mesh under enforce/project names `symmetry='raw'` in its error message
    with pytest.raises(ValueError, match="symmetry='raw'"):
        sr.compute_responses(tb_clean, p_clean, ("drude",), efermi=0.0, nk=(3, 4, 4), temp_k=300.0, symmetry="project")

    # WannierModel broken: auto -> project (does NOT raise!), enforce raises, raw keeps unprojected
    r_wm_auto = sr.compute_responses(wm_brk, None, ("ahc",), efermi=0.0, nk=(6, 6, 4), temp_k=100.0, symmetry="auto")
    assert r_wm_auto.symmetrize is True and np.allclose(r_wm_auto.values["ahc"], 0.0, atol=1e-15)
    assert r_wm_auto.symmetry_violations["ahc"] > 0.5
    with pytest.raises(ValueError, match="breaks the magnetic point group"):
        sr.compute_responses(wm_brk, None, ("ahc",), efermi=0.0, nk=(6, 6, 4), temp_k=100.0, symmetry="enforce")
    r_wm_raw = sr.compute_responses(wm_brk, None, ("ahc",), efermi=0.0, nk=(6, 6, 4), temp_k=100.0, symmetry="raw")
    assert r_wm_raw.symmetrize is False and float(np.max(np.abs(r_wm_raw.values["ahc"]))) > 1.0

    # kubo_streda WannierModel auto/project/enforce/raw
    ks_wm_auto = sr.kubo_streda(wm_brk, None, ("ahc",), efermi=0.0, nk=(6, 6, 4), eta_ev=0.05, symmetry="auto")
    assert ks_wm_auto.symmetrize is True and ks_wm_auto.used_irred_kpt is False
    assert np.allclose(ks_wm_auto.values["ahc"], 0.0, atol=1e-15)
    with pytest.raises(ValueError, match="breaks the magnetic point group"):
        sr.kubo_streda(wm_brk, None, ("ahc",), efermi=0.0, nk=(6, 6, 4), eta_ev=0.05, symmetry="enforce")
    ks_wm_raw = sr.kubo_streda(wm_brk, None, ("ahc",), efermi=0.0, nk=(3, 4, 5), eta_ev=0.05, symmetry="raw")
    assert ks_wm_raw.symmetrize is False and float(np.max(np.abs(ks_wm_raw.values["ahc"]))) > 1.0

    # --- Irreducible wedge (use_irred_kpt=True) mode matrix
    for bad_mode in ("enforce", "raw"):
        with pytest.raises(ValueError, match="incompatible"):
            sr.compute_responses(
                tb_clean, p_clean, ("drude",), efermi=0.0, nk=(4, 4, 4), temp_k=300.0,
                symmetry=bad_mode, use_irred_kpt=True,
            )
        with pytest.raises(ValueError, match="incompatible"):
            sr.compute_responses(
                wm_brk, None, ("ahc",), efermi=0.0, nk=(4, 4, 4), temp_k=100.0,
                symmetry=bad_mode, use_irred_kpt=True,
            )

    # Exact kshift != (0, 0, 0) rejection at 1e-13 on use_irred_kpt=True!
    with pytest.raises(ValueError, match=r"kshift == \(0\.0, 0\.0, 0\.0\)"):
        sr.compute_responses(
            tb_clean, p_clean, ("drude",), efermi=0.0, nk=(4, 4, 4), kshift=(1e-13, 0.0, 0.0),
            temp_k=300.0, use_irred_kpt=True,
        )

    # TBModel use_irred_kpt=True emits NO Wannier wedge warning and sets symmetry_violations=None
    with warnings.catch_warnings(record=True) as w_tb_irr:
        warnings.simplefilter("always")
        r_tb_irr = sr.compute_responses(
            tb_clean, p_clean, ("electrons", "ahc"), efermi=0.0, nk=(4, 4, 4), temp_k=300.0, use_irred_kpt=True
        )
    assert r_tb_irr.used_irred_kpt is True and r_tb_irr.symmetrize is True
    assert r_tb_irr.symmetry_violations == {"electrons": None, "ahc": None}
    assert not any("irreducible wedge" in str(w.message) for w in w_tb_irr)

    # WannierModel use_irred_kpt=True emits UserWarning and sets symmetry_violations=None
    with warnings.catch_warnings(record=True) as w_wm_irr:
        warnings.simplefilter("always")
        r_wm_irr = sr.compute_responses(
            wm_brk, None, ("ahc",), efermi=0.0, nk=(4, 4, 4), temp_k=100.0, use_irred_kpt=True
        )
    assert r_wm_irr.used_irred_kpt is True and r_wm_irr.symmetry_violations["ahc"] is None
    assert any(issubclass(w.category, UserWarning) and "irreducible wedge" in str(w.message) for w in w_wm_irr)

    # --- Hotspot numerator/denominator projection consistency (TRAP C2):
    # Construct a C_{2z}-symmetric FM-z crystal (monoclinic P2/m with M || z, g >= 4 -> g + 1 >= 5)
    # where `ahc_xy` (Omega_z) is smooth & allowed across the BZ, while `ahc_xz` (Omega_y, FORBIDDEN by C_{2z}!)
    # has two huge opposite spikes at k_+ = (+1/4, 0, 0) and k_- = (-1/4, 0, 0) that cancel to ZERO in T_raw!
    L_c2 = np.array([[3.0, 0.0, 0.0], [0.5, 3.2, 0.0], [0.0, 0.0, 4.0]], dtype=np.float64)
    cr_c2 = sr.prepare_crystal_from_arrays(L_c2, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, 2.0]])
    assert sr.allowed_tensors(cr_c2, ["ahc"])["ahc"].allowed_components == ((0, 1), (1, 0))
    assert sr_resp._point_group_order(cr_c2) >= 4  # g + 1 >= 5 > 2 spike points!

    # 4-band block-diagonal H(k) = H_QWZ(kx, ky) (+) H_spike(kx, ky, kz):
    # Block 0..1 (smooth QWZ in xy): d = (0.6 sin(2pi kx), 0.6 sin(2pi ky), -1.2 + cos(2pi kx) + cos(2pi ky))
    # Block 2..3 (C_{2z}-symmetric spike at (±1/4, 0, 0)):
    #   d_x = 0.4 sin(4pi kx)                      (odd under C_{2z})
    #   d_y = 0.4 sin(2pi kx) sin(2pi kz)          (odd under C_{2z}; d/dkz != 0 at kx=±1/4, kz=0)
    #   d_z = 0.003 + (1 + cos(4pi kx)) + (1 - cos(2pi ky)) + (1 - cos(2pi kz))  (even under C_{2z}; 0.003 ONLY at (±1/4, 0, 0)!)
    H_hot: dict[tuple[int, int, int], np.ndarray] = {}

    def _add_blk(r_tup: tuple[int, int, int], sub: int, mat2: np.ndarray) -> None:
        blk = H_hot.setdefault(r_tup, np.zeros((4, 4), dtype=np.complex128))
        s0 = 2 * sub
        blk[s0 : s0 + 2, s0 : s0 + 2] += mat2

    # Block 0: smooth QWZ
    _add_blk((0, 0, 0), 0, -1.2 * s_z)
    for sign in (1, -1):
        _add_blk((sign, 0, 0), 0, 0.5 * s_z + (0.6 * sign / 2j) * s_x)
        _add_blk((0, sign, 0), 0, 0.5 * s_z + (0.6 * sign / 2j) * s_y)

    # Block 1: C_{2z}-symmetric forbidden Omega_y spike at (±1/4, 0, 0)
    _add_blk((0, 0, 0), 1, (0.003 + 3.0) * s_z)
    for sign in (1, -1):
        _add_blk((2 * sign, 0, 0), 1, 0.5 * s_z + (0.4 * sign / 2j) * s_x)
        _add_blk((0, sign, 0), 1, -0.5 * s_z)
        _add_blk((0, 0, sign), 1, -0.5 * s_z)
    for sx in (1, -1):
        for sz in (1, -1):
            # sin(2pi kx) sin(2pi kz) = -1/4 sum_{sx, sz} sx * sz * exp(2pi i (sx kx + sz kz))
            _add_blk((sx, 0, sz), 1, (-0.1 * sx * sz) * s_y)

    wm_hot = sr.WannierModel(make_wb_system(L_c2, np.zeros((4, 3)), H_hot), cr_c2, spin_order="interlaced")
    assert wm_hot.band_symmetry_defect < 1e-13  # exact C_{2z} symmetry!

    with warnings.catch_warnings(record=True) as w_proj_hot:
        warnings.simplefilter("always")
        r_hot_proj = sr.compute_responses(wm_hot, None, ("ahc",), efermi=0.0, nk=(8, 8, 8), temp_k=0.0, symmetry="project")
    with warnings.catch_warnings(record=True) as w_raw_hot:
        warnings.simplefilter("always")
        r_hot_raw = sr.compute_responses(wm_hot, None, ("ahc",), efermi=0.0, nk=(8, 8, 8), temp_k=0.0, symmetry="raw")

    # Raw forbidden ahc_xz (~1e6 at ±k_0!) cancels between (+1/4,0,0) and (-1/4,0,0) to float64 roundoff (~2.5e-10 out of 1e6)!
    assert np.allclose(r_hot_raw.values["ahc"], r_hot_proj.values["ahc"], atol=1e-8)
    assert abs(float(r_hot_proj.values["ahc"][0, 0, 1])) > 10.0
    # Under symmetry="project", single-k numerators are projected -> ZERO hotspot warnings!
    assert not [w for w in w_proj_hot if "hotspot" in str(w.message).lower()]
    # Under symmetry="raw", single-k numerators keep the raw forbidden spike -> TRIGGERS hotspot warning!
    raw_hot_msgs = [str(w.message) for w in w_raw_hot if "hotspot" in str(w.message).lower()]
    assert len(raw_hot_msgs) == 1 and "raw |T|" in raw_hot_msgs[0]


def test_issue01_monoclinic_bns_10_43_commuting_nkfft_and_wedge_parity(monkeypatch):
    """ISSUE-01: BNS 10.43 cell where F=(1,2,2) passes symmetric_grid but fails FG=GF on nk=(3,6,6)."""
    # Unimodular sheared primitive cell of monoclinic P2/m1' (BNS 10.43):
    L = np.array([[2.0, 3.0, 0.0], [0.0, 3.0, 0.0], [0.5, 0.0, 4.0]], dtype=np.float64)
    cr = sr.prepare_crystal_from_arrays(L, [[0.0, 0.0, 0.0]], ["Ru"])
    assert cr.bns == "10.43" and cr.mtb_lattice is not None

    k_ops = sr_wb._k_space_ops(cr)
    with sr_wb.wb_context() as wb:
        pg = sr_wb.point_group(wb, cr)
        # Both D=(3,3,3) and F=(1,2,2) pass WannierBerri's symmetric_grid individually!
        assert pg.symmetric_grid(np.array([1, 2, 2])) is True
        assert pg.symmetric_grid(np.array([3, 3, 3])) is True
        # Full-grid tiler at num_wann=200 (budget=5) picks F=(1,2,2), whereas accept-filtered _tile_grid rejects non-commuting F=(1,2,2)!
        _, fft_full = sr_resp._tile_grid((3, 6, 6), 200, False)

        def _accept_irred(fft_cand, div_cand):
            f_vec = fft_cand.astype(np.float64)
            if any(float(np.max(np.abs((f_vec[:, None] - f_vec[None, :]) * G))) > 1e-9 for G in k_ops):
                return False
            return bool(pg.symmetric_grid(fft_cand) and pg.symmetric_grid(div_cand))

        div_irr, fft_irr = sr_resp._tile_grid((3, 6, 6), 200, False, accept=_accept_irred)
        assert tuple(fft_full.tolist()) == (1, 2, 2)
        assert tuple(fft_irr.tolist()) != (1, 2, 2)
        # Verify selected fft_irr strictly commutes with every G in k_ops
        F_mat = np.diag(fft_irr.astype(float))
        for G in k_ops:
            assert np.allclose(F_mat @ G, G @ F_mat, atol=1e-12)
        assert tuple((div_irr * fft_irr).tolist()) == (3, 6, 6)

    # End-to-end TBModel parity: use_irred_kpt=True vs use_irred_kpt=False on nk=(3, 6, 6)
    m = sr.build_model(cr, {"Ru": ["s", "p"]}, max_shell=2)
    p = {nm: float(v) for nm, v in zip(m.param_names, np.linspace(-0.08, 0.11, len(m.param_names)))}
    obs = ("electrons", "dos", "drude", "shc", "quantum_metric_sea")
    ef = [-0.05, 0.0, 0.05]

    # Force _tile_grid inside compute_responses (when accept is passed) to use num_wann=200 budget=5 where (1,2,2) is top candidate!
    orig_tiler = sr_resp._tile_grid
    called_tiles = []

    def _capped_tiler(nk, num_wann, two_d, *, accept=None):
        if accept is not None:
            div_c, fft_c = orig_tiler(nk, 200, two_d, accept=accept)
            called_tiles.append((tuple(div_c.tolist()), tuple(fft_c.tolist())))
            return div_c, fft_c
        return orig_tiler(nk, num_wann, two_d)

    monkeypatch.setattr(sr_resp, "_tile_grid", _capped_tiler)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_full = sr.compute_responses(
            m, p, obs, efermi=ef, nk=(3, 6, 6), temp_k=300.0, tau_fs=0.05, use_irred_kpt=False
        )
        r_irr = sr.compute_responses(
            m, p, obs, efermi=ef, nk=(3, 6, 6), temp_k=300.0, tau_fs=0.05, use_irred_kpt=True
        )
    assert called_tiles == [((3, 6, 2), (1, 1, 3))]
    for o in obs:
        diff = float(np.max(np.abs(r_full.values[o] - r_irr.values[o])))
        scale = max(1.0, float(np.max(np.abs(r_full.values[o]))))
        assert diff / scale < 1e-12, f"{o}: full vs irred rel diff {diff / scale:.3e} (abs {diff:.3e}, scale {scale:.3e})"


def test_issue04_ruo2_shc_enforce_occupied_pair_injection_diag_velocity_and_external_qm_scales():
    """ISSUE-04 & SOL_62 BLOCKER 04: RuO2 48^3 shc enforce, occupied-pair + injected forbidden breaking, V=diag(1,0), V=0 AA/FF."""
    # 1) RuO2 N||x 3-shell nk=(48, 48, 48) T=116 K observables=("shc",) passes symmetry="enforce" cleanly!
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    p3 = dict(RUO2_3SHELL_JX_PARAMS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_shc = sr.compute_responses(
            m3, p3, ("shc",), efermi=0.0, nk=(48, 48, 48), temp_k=116.0, symmetry="enforce"
        )
    assert res_shc.symmetry_violations["shc"] == 0.0 or res_shc.symmetry_violations["shc"] < 1e-12

    # 2) Occupied-pair cancellation + injected forbidden signal (~1e-4 S/cm) STILL raises ValueError under enforce!
    # Build an 8-band model on RuO2 N||x:
    # - Bands 0..3: deeply occupied [-11.2, -4.8] eV << efermi=0.25 (f == 1 everywhere) with O(1) spinless velocity
    #   plus 3e-6 * H_m3 creating >100 occupied-pair splittings in (1e-6, 2e-5) eV (> degen_thresh=1e-6 eV) whose
    #   individual interband |SpinOmega| (~10^11) would blow up any non-|f_C - f_D| roundoff floor!
    # - Bands 4..7: RuO2 3-shell H_m3 plus an optional tiny symmetry-breaking term delta_b = 2.4e-5 yielding
    #   ~1.07e-4 (hbar/2e) S/cm forbidden SHC!
    R_m3, H_m3, tau_m3 = sr_wb.hopping_blocks(m3, sr_wb.param_vector(m3, p3))
    H_spinless_nn: dict[tuple[int, int, int], np.ndarray] = {}
    for sx in (-1, 0):
        for sy in (-1, 0):
            for sz in (-1, 0):
                rt, inv = (sx, sy, sz), (-sx, -sy, -sz)
                blk = np.zeros((4, 4), dtype=np.complex128)
                blk[0:2, 2:4] = 0.4 * np.eye(2)
                H_spinless_nn.setdefault(rt, np.zeros((4, 4), dtype=np.complex128))[:, :] += blk
                H_spinless_nn.setdefault(inv, np.zeros((4, 4), dtype=np.complex128))[:, :] += blk.conj().T

    def _make_occ_pair_tb8(delta_b: float) -> sr.TBModel:
        H8: dict[tuple[int, int, int], np.ndarray] = {}
        for rt, blk in H_spinless_nn.items():
            H8.setdefault(rt, np.zeros((8, 8), dtype=np.complex128))[0:4, 0:4] += blk
        for r, blk in zip(R_m3, H_m3):
            rt = tuple(int(x) for x in r)
            H8.setdefault(rt, np.zeros((8, 8), dtype=np.complex128))[0:4, 0:4] += 4e-3 * blk
            H8.setdefault(rt, np.zeros((8, 8), dtype=np.complex128))[4:8, 4:8] += blk
        H8[(0, 0, 0)][0:4, 0:4] += -8.0 * np.eye(4)
        if delta_b != 0.0:
            brk = delta_b * (1j * np.kron(PAULI[2], PAULI[1] + 0.7 * PAULI[2]))
            H8[(1, 0, 0)][4:8, 4:8] += brk
            H8[(-1, 0, 0)][4:8, 4:8] += brk.conj().T
        tau8 = np.vstack([tau_m3, tau_m3])
        T8_arr = np.array(list(H8.values()), dtype=np.complex128)[:, None, :, :]
        nz8 = np.nonzero(T8_arr)
        return dataclasses.replace(
            m3,
            num_wann=8,
            orbital_labels=m3.orbital_labels + m3.orbital_labels,
            frac_centres=tau8,
            cart_centres=tau8 @ crystal_x.lattice,
            param_names=("one",),
            _R=np.array(list(H8.keys()), dtype=np.float64),
            _coo=(nz8[0].astype(np.int32), nz8[1].astype(np.int32), nz8[2].astype(np.int32), nz8[3].astype(np.int32), T8_arr[nz8]),
        )

    tb8_sym = _make_occ_pair_tb8(0.0)
    k8_mesh = sr_ne.mesh((8, 8, 8), (0.5, 0.5, 0.5))
    ev8_occ = tb8_sym.bands(k8_mesh, {"one": 1.0})[:, :4]
    occ_gaps = np.diff(ev8_occ, axis=1)
    assert float(np.max(ev8_occ)) < -4.0 and int(np.sum((occ_gaps > 1e-6) & (occ_gaps < 5e-5))) >= 150

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res8_sym = sr.compute_responses(
            tb8_sym, {"one": 1.0}, ("shc",), efermi=0.25, nk=(8, 8, 8), kshift=(0.5, 0.5, 0.5),
            temp_k=116.0, symmetry="enforce",
        )
    assert res8_sym.symmetry_violations["shc"] == 0.0 or res8_sym.symmetry_violations["shc"] < 1e-12

    tb8_brk = _make_occ_pair_tb8(2.4e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw_chk = sr.compute_responses(
            tb8_brk, {"one": 1.0}, ("shc",), efermi=0.25, nk=(8, 8, 8), kshift=(0.5, 0.5, 0.5),
            temp_k=116.0, symmetry="raw",
        )
    P_shc = sr.tensor_constraint(crystal_x, "shc").projector
    shc_vec = raw_chk.values["shc"].ravel()
    shc_forb_norm = float(np.linalg.norm(shc_vec - P_shc @ shc_vec))
    assert 5e-5 < shc_forb_norm < 5e-4, shc_forb_norm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="breaks the magnetic point group"):
            sr.compute_responses(
                tb8_brk, {"one": 1.0}, ("shc",), efermi=0.25, nk=(8, 8, 8), kshift=(0.5, 0.5, 0.5),
                temp_k=116.0, symmetry="enforce",
            )

    # 3) V = diag(1, 0) non-zero arithmetic dvr bound across BOTH singleton and clustered _cluster_scale_k paths!
    E_2 = np.array([-0.5, 0.5], dtype=np.float64)
    f_s = np.array([[1.0], [0.0]])
    w_s = np.array([[0.5], [0.5]])
    L_s = np.array([[0.5], [0.0]])
    r_2 = np.array([[0.0, -1.0], [1.0, 0.0]])
    d2_2 = np.array([[0.0, 0.04], [0.04, 0.0]])
    d_sq_2 = np.zeros((2, 2, 3), dtype=np.float64)
    d_sq_2[0, 1, 1] = d_sq_2[1, 0, 1] = 0.04
    kap_2 = np.ones((2, 2), dtype=np.float64)
    # V_x = diag(1, 0) -> v_row = [1.0, 0.0] -> arithmetic dvr_x(0, 1) = (1 + 0) * |r_{01}| = 1.0 != 0!
    v2_diag10 = np.array([[1.0, 0.0], [0.0, 0.0]])
    v_sq_10 = np.zeros((2, 2, 3), dtype=np.float64)
    v_sq_10[0, 0, 0] = 1.0
    dvr_zero = np.zeros((2, 2), dtype=np.float64)
    dvr_arith = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    dc_zero = np.zeros((2, 2), dtype=np.float64)
    dc_arith = np.array([[0.0, 2.0 * 0.2 * 1.0], [2.0 * 0.2 * 1.0, 0.0]], dtype=np.float64)
    s2_2 = np.eye(2, dtype=np.float64)
    j2_2 = np.array([[1.0, 0.01], [0.01, 0.0]])
    j_row_10 = np.array([1.0, 0.0])

    for key in ("omega", "spinomega", "qm_band"):
        sc_0 = sr_resp._cluster_scale_k(
            key, E_2, [(0, 1), (1, 2)], f_s, w_s, L_s, r_2, d2_2, dvr_zero, dc_zero, d_sq_2, kap_2,
            v2_diag10, v_sq_10, s2_2, j2_2, j_row_10, f_s, L_s, None, None, None, None, False,
        )
        sc_1 = sr_resp._cluster_scale_k(
            key, E_2, [(0, 1), (1, 2)], f_s, w_s, L_s, r_2, d2_2, dvr_arith, dc_arith, d_sq_2, kap_2,
            v2_diag10, v_sq_10, s2_2, j2_2, j_row_10, f_s, L_s, None, None, None, None, False,
        )
        assert float(sc_1[0]) > float(sc_0[0]), f"singleton {key} failed to grow with arithmetic V=diag(1,0) dvr"

    # Clustered path (3 bands: degenerate cluster (0, 2) with V_00 = 1, plus singleton (2, 3) with V_22 = 0)
    E_3 = np.array([-0.5, -0.5, 0.5], dtype=np.float64)
    cl_3 = [(0, 2), (2, 3)]
    f_c3 = np.array([[1.0], [0.0]])
    w_c3 = np.array([[0.5], [0.5]])
    L_c3 = np.array([[0.5], [0.0]])
    f_b3 = np.array([[1.0], [1.0], [0.0]])
    L_b3 = np.array([[0.5], [0.5], [0.0]])
    r_3 = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 1.0, 0.0]])
    d2_3 = np.array([[0.0, 0.0, 0.04], [0.0, 0.0, 0.0], [0.04, 0.0, 0.0]])
    dvr3_0 = np.zeros((3, 3), dtype=np.float64)
    dvr3_1 = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    dc3_0 = np.zeros((3, 3), dtype=np.float64)
    dc3_1 = np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 0.0], [0.4, 0.0, 0.0]])
    kap_3 = np.ones((3, 3), dtype=np.float64)
    v2_3 = np.diag([1.0, 0.0, 0.0])
    s2_3 = np.eye(3, dtype=np.float64)
    j2_3 = np.array([[1.0, 0.0, 0.01], [0.0, 0.0, 0.0], [0.01, 0.0, 0.0]])
    j_row_3 = np.array([1.0, 0.0, 0.0])
    for key in ("omega", "spinomega", "qm_band", "qm_sea"):
        sc3_0 = sr_resp._cluster_scale_k(
            key, E_3, cl_3, f_c3, w_c3, L_c3, r_3, d2_3, dvr3_0, dc3_0, None, kap_3,
            v2_3, None, s2_3, j2_3, j_row_3, f_b3, L_b3, None, None, None, None, False,
        )
        sc3_1 = sr_resp._cluster_scale_k(
            key, E_3, cl_3, f_c3, w_c3, L_c3, r_3, d2_3, dvr3_1, dc3_1, None, kap_3,
            v2_3, None, s2_3, j2_3, j_row_3, f_b3, L_b3, None, None, None, None, False,
        )
        assert float(sc3_1[0]) > float(sc3_0[0]), f"clustered {key} failed to grow with arithmetic V=diag(1,0) dvr"

    # End-to-end ExactThermalStaticCalculator check on V=diag(v0, 0) Hamiltonian (band 0 dispersive along x, band 1 flat)
    L_box = np.eye(3) * 3.0
    cr_p1 = sr.prepare_crystal_from_arrays(L_box, [[0.0, 0.0, 0.0]], ["Fe"], [[0.2, 0.3, 0.9]])
    H_v10 = {
        (0, 0, 0): np.diag([-0.4, 0.4]).astype(np.complex128),
        (1, 0, 0): np.array([[0.5, 0.0], [0.0, 0.0]], dtype=np.complex128),
        (-1, 0, 0): np.array([[0.5, 0.0], [0.0, 0.0]], dtype=np.complex128),
        (0, 1, 0): np.array([[0.0, 0.05], [0.05, 0.0]], dtype=np.complex128),
        (0, -1, 0): np.array([[0.0, 0.05], [0.05, 0.0]], dtype=np.complex128),
    }
    H_v00 = {**H_v10, (1, 0, 0): np.zeros((2, 2), complex), (-1, 0, 0): np.zeros((2, 2), complex)}
    wm_v10 = sr.WannierModel(make_wb_system(L_box, np.zeros((2, 3)), H_v10), cr_p1, spin_order="interlaced")
    wm_v00 = sr.WannierModel(make_wb_system(L_box, np.zeros((2, 3)), H_v00), cr_p1, spin_order="interlaced")
    cfg_v = sr_resp._validate(
        wm_v10, None, ("quantum_metric",), [0.0], (4, 4, 1), (0.25, 0.0, 0.0),
        300.0, 0.0, 1.0, 1e-6, "raw", False, False, False, "simple", 1e-6, 1e-9,
    )
    _, sc_v10 = sr_resp._run_wannierberri(wm_v10, ["quantum_metric"], cfg_v)
    _, sc_v00 = sr_resp._run_wannierberri(wm_v00, ["quantum_metric"], cfg_v)
    assert float(sc_v10["quantum_metric"][0]) > float(sc_v00["quantum_metric"][0]) > 0.0

    # 4) external_terms=True quantum_metric / quantum_metric_sea with V = 0, AA/FF != 0 finite scale + AA requirement
    AA_flat = np.zeros((1, 2, 2, 3), dtype=np.complex128)
    AA_flat[0, 0, 1, 0] = 0.35 + 0.1j
    AA_flat[0, 1, 0, 0] = 0.35 - 0.1j
    FF_flat = np.zeros((1, 2, 2, 3, 3), dtype=np.complex128)
    FF_flat[0, 0, 0, 0, 0] = 0.42
    FF_flat[0, 1, 1, 1, 1] = 0.27
    wm_flat_ext = sr.WannierModel(
        make_wb_system(
            L_box,
            np.zeros((2, 3)),
            {(0, 0, 0): np.diag([-0.3, 0.3])},
            extra={"AA": AA_flat, "FF": FF_flat},
            internal_only=False,
        ),
        cr_p1,
        spin_order="interlaced",
    )
    cfg_ext = sr_resp._validate(
        wm_flat_ext, None, ("quantum_metric", "quantum_metric_sea"), [0.0], (2, 2, 2), (0.0, 0.0, 0.0),
        300.0, 0.0, 1.0, 1e-6, "raw", False, False, True, "simple", 1e-6, 1e-9,
    )
    raw_ext, sc_ext = sr_resp._run_wannierberri(wm_flat_ext, ["quantum_metric", "quantum_metric_sea"], cfg_ext)
    assert float(sc_ext["quantum_metric"][0]) > 1e-6
    assert float(sc_ext["quantum_metric_sea"][0]) > 1e-6
    assert float(np.linalg.norm(raw_ext["quantum_metric"])) > 1e-7
    assert float(np.linalg.norm(raw_ext["quantum_metric_sea"])) > 1e-6

    # Missing AA alongside FF or BB/CC raises ValueError (SOL_62 BLOCKER C6)
    wm_ff_no_aa = sr.WannierModel(
        make_wb_system(
            L_box, np.zeros((2, 3)), {(0, 0, 0): np.diag([-0.3, 0.3])}, extra={"FF": FF_flat}, internal_only=False
        ),
        cr_p1,
        spin_order="interlaced",
    )
    for qm_obs in ("quantum_metric", "quantum_metric_sea"):
        with pytest.raises(ValueError, match="AA"):
            sr.compute_responses(wm_ff_no_aa, None, (qm_obs,), efermi=0.0, nk=(2, 2, 2), temp_k=300.0, external_terms=True)

    BB_flat = np.zeros((1, 2, 2, 3), dtype=np.complex128)
    CC_flat = np.zeros((1, 2, 2, 3, 3), dtype=np.complex128)
    wm_bbcc_no_aa = sr.WannierModel(
        make_wb_system(
            L_box,
            np.zeros((2, 3)),
            {(0, 0, 0): np.diag([-0.3, 0.3])},
            extra={"BB": BB_flat, "CC": CC_flat},
            internal_only=False,
        ),
        cr_p1,
        spin_order="interlaced",
    )
    for orb_obs in ("morb", "gme_orb", "meeo_orb"):
        with pytest.raises(ValueError, match="AA"):
            sr.compute_responses(
                wm_bbcc_no_aa, None, (orb_obs,), efermi=0.0, nk=(2, 2, 2), temp_k=300.0, external_terms=True
            )


def test_issue09_fermi_surface_step_warning_deduplication_and_resolution():
    """ISSUE-09 & TRAP 09: single deduplicated UserWarning across multiple surface observables, 0 when resolved or sea-only."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    m3 = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    p3 = dict(RUO2_3SHELL_JX_PARAMS)

    # Coarse metallic mesh nk=(6, 6, 6) at T=20 K (k_B T ~ 1.72 meV << 0.2 * Delta E_k) with 3 surface observables
    # including derived `lfahe_spin` (= meeo_spin + lfahe_spin_fsea)
    with warnings.catch_warnings(record=True) as w_coarse:
        warnings.simplefilter("always")
        sr.compute_responses(
            m3, p3, ("drude", "bcd", "lfahe_spin"), efermi=0.0, nk=(6, 6, 6), kshift=(0.5, 0.5, 0.5), temp_k=20.0
        )
    step_warns = [
        w for w in w_coarse
        if issubclass(w.category, UserWarning) and "effective broadening" in str(w.message)
    ]
    assert len(step_warns) == 1, [str(w.message) for w in step_warns]
    msg = str(step_warns[0].message)
    for surf_nm in ("drude", "lfahe_spin"):
        assert surf_nm in msg
    assert "bcd" not in msg  # V8: bcd is symmetry-forbidden in RuO2 Pnn'm' (n_free == 0)

    # Broadening wide enough to resolve 0.2 * Delta E_k -> zero step warnings
    with warnings.catch_warnings(record=True) as w_resolved:
        warnings.simplefilter("always")
        sr.compute_responses(
            m3, p3, ("drude", "bcd", "lfahe_spin"), efermi=0.0, nk=(16, 16, 16), kshift=(0.5, 0.5, 0.5), eta_ev=0.25
        )
    assert not [w for w in w_resolved if "effective broadening" in str(w.message)]

    # Fermi-sea observables ONLY on the exact same coarse mesh and T=20 K -> zero step warnings
    with warnings.catch_warnings(record=True) as w_sea:
        warnings.simplefilter("always")
        sr.compute_responses(
            m3, p3, ("ahc", "electrons", "spin"), efermi=0.0, nk=(6, 6, 6), kshift=(0.5, 0.5, 0.5), temp_k=20.0
        )
    assert not [w for w in w_sea if "effective broadening" in str(w.message)]


def test_historical_physics_spot_checks_qwz_bhz_ruo2_kubo_and_2d_slab_unwrapping():
    """Quantized QWZ AHC (-1 e^2/h), BHZ SHC (+1 e/2pi), RuO2 Kubo convergence, 2D slab unwrap & bulk-unit floor."""
    # 1) Quantized QWZ QAH plateau: ahc_xy / (e^2 / h) == -1.0
    cr_qwz = sr.prepare_crystal(ALPHA_STRUCTS / "10_QWZ_square_FMz.mcif")
    m_qwz = sr.build_model(cr_qwz, {"Hg": ["s", "pz"]}, max_shell=2)
    p_qwz_topo = dict(e1=-1.0, e4=1.0, t1=0.5, t6=-0.5, t5=0.5, e2=3.0, e3=-3.0, t2=0.5, t4=-0.5, t3=0.5)
    p_qwz_triv = dict(e1=3.0, e4=-3.0, t1=0.5, t6=-0.5, t5=0.5, e2=3.0, e3=-3.0, t2=0.5, t4=-0.5, t3=0.5)

    r_qwz = sr.compute_responses(
        m_qwz, p_qwz_topo, ("ahc",), efermi=0.0, nk=(48, 48, 1), kshift=(0.5, 0.5, 0.0), two_d=True
    )
    r_qwz_triv = sr.compute_responses(
        m_qwz, p_qwz_triv, ("ahc",), efermi=0.0, nk=(32, 32, 1), kshift=(0.5, 0.5, 0.0), two_d=True
    )
    ks_qwz = sr.kubo_streda(
        m_qwz, p_qwz_topo, ("ahc",), efermi=0.0, nk=(48, 48, 1), kshift=(0.5, 0.5, 0.0),
        eta_ev=0.001, two_d=True, include_fermi_sea=True,
    )
    assert abs(float(r_qwz.values["ahc"][0, 0, 1]) / QUANTUM_G0 - (-1.0)) < 1e-5
    assert abs(float(r_qwz_triv.values["ahc"][0, 0, 1]) / QUANTUM_G0) < 1e-12
    assert abs(float(ks_qwz.values["ahc"][0, 0, 1]) / QUANTUM_G0 - (-1.0)) < 1e-4

    # 2) Quantized BHZ QSH plateau ((s, px, py) basis): shc_xyz / (e / (2*pi)) == +1.0, ahc == 0
    cr_bhz = sr.prepare_crystal(ALPHA_STRUCTS / "10_BHZ_square.cif")
    m_bhz = sr.build_model(cr_bhz, {"Hg": ["s", "px", "py"]}, max_shell=2)
    p_bhz_topo = dict(e1=-1.0, e2=-2.0, e3=3.0, t1=0.5, t2=0.5, t3=-0.5, t4=-0.5, t5=0.0, t6=0.0)
    r_bhz = sr.compute_responses(
        m_bhz, p_bhz_topo, ("ahc", "shc"), efermi=0.0, nk=(48, 48, 1), kshift=(0.5, 0.5, 0.0), two_d=True
    )
    ks_bhz = sr.kubo_streda(
        m_bhz, p_bhz_topo, ("ahc", "shc"), efermi=0.0, nk=(48, 48, 1), kshift=(0.5, 0.5, 0.0),
        eta_ev=0.001, two_d=True, include_fermi_sea=True,
    )
    assert abs(float(r_bhz.values["shc"][0, 0, 1, 2]) / QUANTUM_G0 - 1.0) < 1e-5
    assert float(np.max(np.abs(r_bhz.values["ahc"]))) < 1e-15
    assert abs(float(ks_bhz.values["shc"][0, 0, 1, 2]) / QUANTUM_G0 - 1.0) < 1e-4

    # 3) RuO2 static vs kubo_streda(include_fermi_sea=True) clean-limit convergence
    cr_ru, _ = make_ruo2_crystal_and_roig_params("x")
    m_ru = sr.build_model(cr_ru, {"Ru": ["dxy"]}, max_shell=3)
    p_ru = dict(RUO2_3SHELL_JX_PARAMS)
    r_ru_st = sr.compute_responses(
        m_ru, p_ru, ("ahc",), efermi=0.0, nk=(16, 16, 16), kshift=(0.5, 0.5, 0.5), temp_k=0.0
    )
    st_val = float(r_ru_st.values["ahc"][0, 0, 2])
    errs = []
    for eta in (0.05, 0.01, 0.002):
        r_ks = sr.kubo_streda(
            m_ru, p_ru, ("ahc",), efermi=0.0, nk=(16, 16, 16), kshift=(0.5, 0.5, 0.5),
            eta_ev=eta, include_fermi_sea=True,
        )
        errs.append(abs(float(r_ks.values["ahc"][0, 0, 2]) - st_val))
    assert errs[2] < errs[1] < errs[0] and errs[2] / abs(st_val) < 0.01, errs

    # 4) 2D slab unwrapping across periodic z boundary & bulk-unit symmetry_abs_tol floor before h_z scaling
    cr_v10 = sr.prepare_crystal(VAC_MOS2_V10)
    cr_v25 = sr.prepare_crystal(VAC_MOS2_V25)
    m_v10 = sr.build_model(cr_v10, {"Mo": ["s"], "S": ["s"]}, max_shell=2)
    m_v25 = sr.build_model(cr_v25, {"Mo": ["s"], "S": ["s"]}, max_shell=2)
    p_v = {nm: float(v) for nm, v in zip(m_v10.param_names, np.linspace(0.05, 0.22, len(m_v10.param_names)))}
    mu_v = float(np.median(m_v10.bands([[0.1, 0.2, 0.0], [0.3, 0.4, 0.0]], p_v)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rv10 = sr.compute_responses(m_v10, p_v, ("drude", "shc", "bcd"), efermi=mu_v, nk=(6, 6, 1), temp_k=300.0, two_d=True)
        rv25 = sr.compute_responses(m_v25, p_v, ("drude", "shc", "bcd"), efermi=mu_v, nk=(6, 6, 1), temp_k=300.0, two_d=True)
    for o in ("drude", "shc", "bcd"):
        assert np.allclose(rv10.values[o], rv25.values[o], rtol=1e-10, atol=1e-12)

    # Wrap one S site across z -> z + 1 (tau'_m = tau_m - s_m => R'_mn = R_mn + (s_n - s_m) so R' + tau'_n - tau'_m == R + tau_n - tau_m!)
    tau_orig = np.array(m_v25.frac_centres, dtype=np.float64)
    s_pair = np.zeros(m_v25.num_wann // 2, dtype=int)
    s_pair[-1] = -1  # wrap last spin pair by +1 along a3 (tau'_z = tau_z + 1)
    s_orb = np.repeat(s_pair, 2)
    tau_wrap = tau_orig.copy()
    tau_wrap[:, 2] = tau_orig[:, 2] - s_orb
    dz_mat = s_orb[None, :] - s_orb[:, None]
    r_old, p_old, m_old, q_old, v_old = m_v25._coo
    R_old_int = np.rint(m_v25._R).astype(int)
    new_entries: dict[tuple[tuple[int, int, int], int, int, int], complex] = {}
    for ri, pi, mi, qi, vi in zip(r_old, p_old, m_old, q_old, v_old):
        rvec = R_old_int[int(ri)]
        rk = (int(rvec[0]), int(rvec[1]), int(rvec[2] + dz_mat[int(mi), int(qi)]))
        key = (rk, int(pi), int(mi), int(qi))
        new_entries[key] = new_entries.get(key, 0j) + complex(vi)
    r_keys = sorted({k[0] for k in new_entries})
    r_map = {rk: idx for idx, rk in enumerate(r_keys)}
    items_w = [(r_map[k[0]], k[1], k[2], k[3], val) for k, val in sorted(new_entries.items()) if val != 0]
    m_v25_wrapped = dataclasses.replace(
        m_v25,
        frac_centres=tau_wrap,
        cart_centres=tau_wrap @ cr_v25.lattice,
        _R=np.array(r_keys, dtype=np.float64),
        _coo=(
            np.array([x[0] for x in items_w], dtype=np.int32),
            np.array([x[1] for x in items_w], dtype=np.int32),
            np.array([x[2] for x in items_w], dtype=np.int32),
            np.array([x[3] for x in items_w], dtype=np.int32),
            np.array([x[4] for x in items_w], dtype=np.complex128),
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rv_wrap = sr.compute_responses(
            m_v25_wrapped, p_v, ("drude", "shc", "bcd"), efermi=mu_v, nk=(6, 6, 1), temp_k=300.0, two_d=True
        )
    for o in ("drude", "shc", "bcd"):
        assert np.allclose(rv_wrap.values[o], rv25.values[o], rtol=1e-12, atol=1e-13)

    # Genuine interlayer R_z != 0 self-hopping raises ValueError under two_d=True
    nR_orig = len(m_v25._R)
    bad_R = np.vstack([m_v25._R, [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]])
    bad_coo = (
        np.concatenate([r_old, np.array([nR_orig, nR_orig + 1], dtype=np.int32)]),
        np.concatenate([p_old, np.array([0, 0], dtype=np.int32)]),
        np.concatenate([m_old, np.array([0, 0], dtype=np.int32)]),
        np.concatenate([q_old, np.array([0, 0], dtype=np.int32)]),
        np.concatenate([v_old, np.array([0.2, 0.2], dtype=np.complex128)]),
    )
    m_v25_3d_leak = dataclasses.replace(m_v25, _R=bad_R, _coo=bad_coo)
    with pytest.raises(ValueError, match="two_d"):
        sr.compute_responses(m_v25_3d_leak, p_v, ("drude",), efermi=mu_v, nk=(4, 4, 1), temp_k=300.0, two_d=True)

    # Bulk-unit symmetry_abs_tol floor is applied BEFORE 2D h_z scaling (TRAP C2):
    # For bcd (SCALE_2D["bcd"] == 1.0, so 2D multiplies bulk by h_z = 25.0 A!), inject a raw bulk forbidden residual
    # of norm 0.4 (below symmetry_abs_tol = 1.0 in bulk units, whereas after * 25.0 it would be 10.0 > 1.0!).
    raw_bcd = {"bcd": np.array([[[0.0, 0.4, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float64)}
    cfg_2d_floor = dict(
        names=("bcd",),
        two_d=True,
        symmetrize=True,
        measure_sym=True,
        enforce_sym=True,
        symmetry_atol=1e-6,
        symmetry_abs_tol=1.0,
    )
    # In P-6m2 (vac_MoS2), bcd is completely forbidden (n_free == 0):
    assert sr.allowed_tensors(cr_v25, ["bcd"])["bcd"].n_free == 0
    vals_2d, viols_2d = sr_resp._finish(m_v25, raw_bcd, {"bcd": None}, ("bcd",), cfg_2d_floor, raw_available=True)
    assert viols_2d["bcd"] == 0.0
    assert np.allclose(vals_2d["bcd"], 0.0)
    # Whereas with symmetry_abs_tol=0.1 (< 0.4 bulk norm), enforce_sym raises ValueError!
    cfg_2d_strict = dict(cfg_2d_floor, symmetry_abs_tol=0.1)
    with pytest.raises(ValueError, match="breaks the magnetic point group"):
        sr_resp._finish(m_v25, raw_bcd, {"bcd": None}, ("bcd",), cfg_2d_strict, raw_available=True)


def test_quantum_metric_sea_truncated_subspace_full_prefix_term():
    """Regression: `quantum_metric_sea` includes the `f[-1]` full-Wannier-space term when `external_terms=True`.

    Constructs an exact 8-band gapped parent (`H_parent(k) = D(k) Q (H_low + H_high) Q^dag D(k)^dag`
    with integer lattice-vector phases `D(k) = diag(exp(i k . delta_j))`) and its exact 4-band lower
    Wannier projection carrying non-zero `AA` and `FF` (`FF != AA @ AA`) under an 8-op magnetic point group.
    """
    L = np.diag([3.0, 3.5, 4.0])
    cr = sr.prepare_crystal_from_arrays(L, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, 1.0]])
    assert len(cr.mtb_ops) == 8

    # Constant unitary Q mixing opposite-delta parity combinations between lower-4 and upper-4 subspaces
    th = 0.65
    s2 = 1.0 / math.sqrt(2.0)
    deltas_sp = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=int)
    px_p = np.array([s2, s2, 0.0, 0.0])
    px_m = np.array([s2, -s2, 0.0, 0.0])
    py_p = np.array([0.0, 0.0, s2, s2])
    py_m = np.array([0.0, 0.0, s2, -s2])
    Q_sp = np.column_stack([
        math.cos(th) * px_p + math.sin(th) * py_p,
        px_m,
        -math.sin(th) * px_p + math.cos(th) * py_p,
        py_m,
    ])
    Q = np.kron(Q_sp, np.eye(2))
    deltas = np.repeat(deltas_sp, 2, axis=0)

    # Lower 4 bands span ~[-2.7, +0.29] eV (4th band spans [-0.73, +0.29] eV); upper 4 bands sit at +8.2..+9.3 eV
    sz = np.diag([1.0, -1.0])
    H_low: dict[tuple[int, int, int], np.ndarray] = {}
    H_low[(0, 0, 0)] = (np.kron(np.diag([-1.6, -0.5]), np.eye(2)) + np.kron(np.diag([0.12, 0.18]), sz)).astype(
        np.complex128
    )
    for sgn in (1, -1):
        H_low[(sgn, 0, 0)] = np.kron(np.array([[0.22, sgn * 0.14], [-sgn * 0.14, -0.18]]), np.eye(2)).astype(
            np.complex128
        )
        H_low[(0, sgn, 0)] = np.kron(np.diag([0.15, 0.075]), np.eye(2)).astype(np.complex128)
        H_low[(0, 0, sgn)] = np.kron(np.diag([0.12, 0.048]), np.eye(2)).astype(np.complex128)
    H_high = {(0, 0, 0): np.diag([8.2, 8.4, 9.1, 9.3]).astype(np.complex128)}

    # Exact finite-range 8-band parent Hamiltonian
    H_parent: dict[tuple[int, int, int], np.ndarray] = {}
    for R0 in sorted(set(H_low) | set(H_high)):
        M0 = np.zeros((8, 8), dtype=np.complex128)
        if R0 in H_low:
            M0[:4, :4] = H_low[R0]
        if R0 in H_high:
            M0[4:, 4:] = H_high[R0]
        MQ = Q @ M0 @ Q.conj().T
        for m in range(8):
            for n in range(8):
                val = MQ[m, n]
                if abs(val) > 1e-15:
                    R_new = tuple(int(x) for x in (np.array(R0) + deltas[m] - deltas[n]))
                    H_parent.setdefault(R_new, np.zeros((8, 8), dtype=np.complex128))[m, n] += val

    # Exact projected 4-band Wannier AA(R=0) and FF(R=0) with FF != AA @ AA
    delta_cart = deltas @ L
    Q_low = Q[:, :4]
    AA0 = -np.einsum("jm,ja,jn->mna", Q_low.conj(), delta_cart, Q_low).astype(np.complex128)
    FF0 = np.einsum("jm,ja,jb,jn->mnab", Q_low.conj(), delta_cart, delta_cart, Q_low).astype(np.complex128)
    assert float(np.linalg.norm(FF0 - np.einsum("mka,knb->mnab", AA0, AA0))) > 1.0

    R_low_list = list(H_low.keys())
    AA_arr = np.zeros((len(R_low_list), 4, 4, 3), dtype=np.complex128)
    FF_arr = np.zeros((len(R_low_list), 4, 4, 3, 3), dtype=np.complex128)
    idx0 = R_low_list.index((0, 0, 0))
    AA_arr[idx0] = AA0
    FF_arr[idx0] = FF0

    sys_parent = make_wb_system(L, np.zeros((8, 3)), H_parent, internal_only=True)
    sys_wann = make_wb_system(L, np.zeros((4, 3)), H_low, extra={"AA": AA_arr, "FF": FF_arr}, internal_only=False)
    wm_parent = sr.WannierModel(sys_parent, cr, spin_order="interlaced")
    wm_wann = sr.WannierModel(sys_wann, cr, spin_order="interlaced")

    nk = (4, 4, 4)
    ef = np.array([-0.30, 2.0])  # -0.30 eV inside 4th band; 2.0 eV in gap above all 4 bands

    # (a) external_terms=True matches exact 8-band parent and WannierBerri QuantumMetric_FermiSea to < 1e-10
    r_par_0 = sr.compute_responses(
        wm_parent, None, ("quantum_metric_sea",), efermi=ef, nk=nk, temp_k=0.0, external_terms=False, symmetry="raw"
    )
    r_wan_0 = sr.compute_responses(
        wm_wann, None, ("quantum_metric_sea",), efermi=ef, nk=nk, temp_k=0.0, external_terms=True, symmetry="raw"
    )
    with sr_wb.wb_context() as wb:
        grid = wb.Grid(sys_wann, NK=list(nk), NKFFT=[1, 1, 1])
        res_wb = wb.run(
            sys_wann,
            grid=grid,
            calculators={
                "qm": wb.calculators.static.QuantumMetric_FermiSea(
                    Efermi=ef, kwargs_formula={"external_terms": True}
                )
            },
            print_Kpoints=False,
        )
        wb_qm = res_wb.results["qm"].data

    assert float(np.linalg.norm(r_wan_0.values["quantum_metric_sea"][1])) > 0.1
    assert np.allclose(r_wan_0.values["quantum_metric_sea"], r_par_0.values["quantum_metric_sea"], atol=1e-10, rtol=1e-10)
    assert np.allclose(r_wan_0.values["quantum_metric_sea"], wb_qm, atol=1e-10, rtol=1e-10)

    # Also at T = 300 K (partial occupation of 4th band at -0.30 eV and full occupation at 2.0 eV)
    r_par_T = sr.compute_responses(
        wm_parent, None, ("quantum_metric_sea",), efermi=ef, nk=nk, temp_k=300.0, external_terms=False, symmetry="raw"
    )
    r_wan_T = sr.compute_responses(
        wm_wann, None, ("quantum_metric_sea",), efermi=ef, nk=nk, temp_k=300.0, external_terms=True, symmetry="raw"
    )
    assert np.allclose(r_wan_T.values["quantum_metric_sea"], r_par_T.values["quantum_metric_sea"], atol=1e-10, rtol=1e-10)

    # (b) external_terms=False with all 4 bands occupied obeys exact filled-band sum rule (0.0)
    r_wan_int = sr.compute_responses(
        wm_wann, None, ("quantum_metric_sea",), efermi=2.0, nk=nk, temp_k=0.0, external_terms=False, symmetry="raw"
    )
    assert np.allclose(r_wan_int.values["quantum_metric_sea"], 0.0, atol=1e-14, rtol=0.0)

    # (c) use_irred_kpt=True vs False agree under the 8-op magnetic point group
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_irred = sr.compute_responses(
            wm_wann, None, ("quantum_metric_sea",), efermi=ef, nk=nk, temp_k=300.0,
            external_terms=True, use_irred_kpt=True,
        )
    r_full = sr.compute_responses(
        wm_wann, None, ("quantum_metric_sea",), efermi=ef, nk=nk, temp_k=300.0,
        external_terms=True, use_irred_kpt=False,
    )
    assert np.allclose(r_irred.values["quantum_metric_sea"], r_full.values["quantum_metric_sea"], atol=1e-10, rtol=1e-10)

    # (d) symmetry="raw" (want_scale=True) yields finite positive Davis-Kahan scale including the f[-1] gap point
    cfg_raw = sr_resp._validate(
        wm_wann, None, ("quantum_metric_sea",), ef, nk, (0.0, 0.0, 0.0),
        300.0, 0.0, 1.0, 1e-6, "raw", False, False, True, "simple", 1e-6, 1e-9,
    )
    raw_vals, scales = sr_resp._run_wannierberri(wm_wann, ["quantum_metric_sea"], cfg_raw)
    assert np.allclose(raw_vals["quantum_metric_sea"], r_wan_T.values["quantum_metric_sea"], atol=1e-12, rtol=1e-12)
    assert np.all(np.isfinite(scales["quantum_metric_sea"])) and np.all(scales["quantum_metric_sea"] > 1.0)
