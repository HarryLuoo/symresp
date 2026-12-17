"""Tests for iterative symmetry-closed uniform k-mesh convergence (`converge_kmesh`)."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import symresp as sr
import symresp.wb_bridge as sr_wb
from symresp.responses import _is_235_smooth, _mesh_closure, _symmetry_closed_nk

from conftest import (
    ALPHA_STRUCTS,
    MN3SN_POSCAR,
    PAULI,
    QUANTUM_G0,
    RUO2_3SHELL_JX_PARAMS,
    VAC_MOS2_V10,
    make_ruo2_crystal_and_roig_params,
)


def _make_qwz_model(u: float = -1.0):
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
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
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
    wm = sr.WannierModel.from_arrays(crystal, iRvec, H_R, frac_centres, spin_order="spinless")
    return crystal, wm


def _dummy_result(
    values: dict[str, np.ndarray],
    *,
    efermi=(0.0,),
    nk=(4, 4, 4),
    kshift=(0.0, 0.0, 0.0),
    two_d: bool = False,
    broadening_underresolved: bool = False,
    hotspot_dominated: bool = False,
) -> sr.ResponseResult:
    ef = np.asarray(efermi, dtype=np.float64)
    unit_attr = "unit_2d" if two_d else "unit_3d"
    res = sr.ResponseResult(
        values={k: np.asarray(v, dtype=np.float64) for k, v in values.items()},
        efermi=ef,
        units={k: getattr(sr.TENSOR_REGISTRY[k], unit_attr) for k in values},
        specs={k: sr.TENSOR_REGISTRY[k] for k in values},
        symmetry_violations={k: 0.0 for k in values},
        engine="wannierberri",
        nk=tuple(nk),
        kshift=tuple(kshift),
        temp_k=0.0,
        eta_ev=0.05,
        broadening="gaussian",
        tau_fs=1.0,
        degen_thresh=1e-6,
        two_d=two_d,
        symmetrize=True,
        include_fermi_sea=None,
        used_irred_kpt=False,
    )
    object.__setattr__(
        res,
        "_diagnostics",
        {
            "broadening_underresolved": broadening_underresolved,
            "hotspot_dominated": hotspot_dominated,
        },
    )
    return res


def test_symmetry_closed_nk_across_all_crystal_systems():
    """`_symmetry_closed_nk` handles tetragonal, hexagonal, trigonal, rhombohedral, BCC, FCC, BCT, monoclinic."""
    ruo2_x, _ = make_ruo2_crystal_and_roig_params("x")
    ruo2_z, _ = make_ruo2_crystal_and_roig_params("z")
    for ruo2 in (ruo2_x, ruo2_z):
        nk_ruo2 = _symmetry_closed_nk(ruo2, 0.15, kshift=(0.5, 0.5, 0.5))
        assert nk_ruo2[0] == nk_ruo2[1]
        assert nk_ruo2[2] > nk_ruo2[0]
        assert all(_is_235_smooth(n) for n in nk_ruo2)
        _mesh_closure(ruo2, (2 * nk_ruo2[0], 2 * nk_ruo2[1], 2 * nk_ruo2[2]), (0.5, 0.5, 0.5))

    # Hexagonal (3D & 2D) and trigonal: in-plane axes tied and multiples of 6; kshift=0.5 fails
    hex_crystals = [
        sr.prepare_crystal(VAC_MOS2_V10),
        sr.prepare_crystal(MN3SN_POSCAR),
        sr.prepare_crystal(ALPHA_STRUCTS / "02_Co3Sn2S2.mcif"),
        sr.prepare_crystal_from_arrays(
            np.array([[3.0, 0.0, 0.0], [-1.5, 3.0 * math.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 5.0]]),
            [[0.0, 0.0, 0.0]],
            ["Co"],
            [[0.0, 0.0, 1.0]],
        ),
    ]
    for crys in hex_crystals:
        nk3 = _symmetry_closed_nk(crys, 0.25, kshift=(0.0, 0.0, 0.0))
        assert nk3[0] == nk3[1]
        assert nk3[0] % 6 == 0
        assert all(_is_235_smooth(n) for n in nk3)
        _mesh_closure(crys, nk3, (0.0, 0.0, 0.0))
        _mesh_closure(crys, (2 * nk3[0], 2 * nk3[1], 2 * nk3[2]), (0.0, 0.0, 0.0))
        with pytest.raises(ValueError, match="not closed"):
            _symmetry_closed_nk(crys, 0.25, kshift=(0.5, 0.5, 0.5))

    mos2 = sr.prepare_crystal(VAC_MOS2_V10)
    nk_2d = _symmetry_closed_nk(mos2, 0.25, two_d=True, kshift=(0.0, 0.0, 0.0))
    assert nk_2d[2] == 1
    assert nk_2d[0] == nk_2d[1] and nk_2d[0] % 6 == 0 and _is_235_smooth(nk_2d[0])

    # Rhombohedral, BCC, FCC, BCT, monoclinic
    bravais = {
        "rhombohedral": sr.prepare_crystal_from_arrays(
            np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]),
            [[0.0, 0.0, 0.0]],
            ["Fe"],
            [[1.0, 1.0, 1.0]],
        ),
        "bcc": sr.prepare_crystal_from_arrays(
            np.array([[-1.4, 1.4, 1.4], [1.4, -1.4, 1.4], [1.4, 1.4, -1.4]]),
            [[0.0, 0.0, 0.0]],
            ["Fe"],
            [[0.0, 0.0, 1.0]],
        ),
        "fcc": sr.prepare_crystal_from_arrays(
            np.array([[0.0, 2.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 0.0]]),
            [[0.0, 0.0, 0.0]],
            ["Pt"],
            [[0.0, 0.0, 0.0]],
        ),
        "bct": sr.prepare_crystal_from_arrays(
            np.array([[-1.5, 1.5, 2.5], [1.5, -1.5, 2.5], [1.5, 1.5, -2.5]]),
            [[0.0, 0.0, 0.0]],
            ["Fe"],
            [[0.0, 0.0, 1.0]],
        ),
        "monoclinic": sr.prepare_crystal(ALPHA_STRUCTS / "CoV2O6_MAGNDATA-1.17.mcif"),
    }
    for name, crys in bravais.items():
        nk = _symmetry_closed_nk(crys, 0.35, kshift=(0.0, 0.0, 0.0))
        assert all(_is_235_smooth(n) for n in nk), f"{name}: {nk}"
        _mesh_closure(crys, nk, (0.0, 0.0, 0.0))
        _mesh_closure(crys, (2 * nk[0], 2 * nk[1], 2 * nk[2]), (0.0, 0.0, 0.0))
        if name in ("rhombohedral", "bcc", "fcc", "bct"):
            assert nk[0] == nk[1] == nk[2] and nk[0] % 6 == 0, f"{name}: {nk}"

    with pytest.raises(ValueError, match="not closed"):
        _symmetry_closed_nk(bravais["fcc"], 0.35, kshift=(0.5, 0.5, 0.5))


def test_ruo2_anisotropic_compute_responses_and_kubo_streda_converge_to_dense_ref():
    """Anisotropic 3D RuO2 converges cleanly on both `compute_responses` and `kubo_streda`."""
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    kshift = (0.5, 0.5, 0.5)
    rtol = 2e-2

    # 1) compute_responses
    conv_wb = sr.converge_kmesh(
        lambda nk: sr.compute_responses(
            model, RUO2_3SHELL_JX_PARAMS, ("drude", "ahc"), efermi=0.0, nk=nk, kshift=kshift, eta_ev=0.2
        ),
        crystal_x,
        dk_inv_a=0.25,
        kshift=kshift,
        rtol=rtol,
    )
    assert isinstance(conv_wb, sr.ConvergenceResult)
    assert conv_wb.converged is True
    assert conv_wb.reason == "converged"
    assert conv_wb.result is conv_wb.history[-1]
    assert len(conv_wb.history) >= 2
    nk0 = conv_wb.history[0].nk
    assert nk0[2] > nk0[0] == nk0[1]
    for prev, curr in zip(conv_wb.history, conv_wb.history[1:]):
        assert curr.nk == (2 * prev.nk[0], 2 * prev.nk[1], 2 * prev.nk[2])
    assert all(v <= rtol for v in conv_wb.rel_change.values())

    ref_wb = sr.compute_responses(
        model, RUO2_3SHELL_JX_PARAMS, ("drude", "ahc"), efermi=0.0, nk=(30, 30, 45), kshift=kshift, eta_ev=0.2
    )
    # Determinism check on direct compute_responses call
    det_wb_1 = sr.compute_responses(
        model, RUO2_3SHELL_JX_PARAMS, ("drude", "ahc"), efermi=0.0, nk=(8, 8, 12), kshift=kshift, eta_ev=0.2
    )
    det_wb_2 = sr.compute_responses(
        model, RUO2_3SHELL_JX_PARAMS, ("drude", "ahc"), efermi=0.0, nk=(8, 8, 12), kshift=kshift, eta_ev=0.2
    )
    for obs in ("drude", "ahc"):
        assert np.array_equal(det_wb_1.values[obs], det_wb_2.values[obs])
        err = float(np.max(np.abs(conv_wb.result.values[obs] - ref_wb.values[obs])))
        scale = float(np.max(np.abs(ref_wb.values[obs])))
        assert err <= rtol * scale, f"WB {obs}: err={err}, scale={scale}"

    # 2) kubo_streda
    conv_ks = sr.converge_kmesh(
        lambda nk: sr.kubo_streda(
            model,
            RUO2_3SHELL_JX_PARAMS,
            ("drude", "ahc"),
            efermi=0.0,
            nk=nk,
            kshift=kshift,
            eta_ev=0.2,
            include_fermi_sea=True,
        ),
        crystal_x,
        dk_inv_a=0.25,
        kshift=kshift,
        rtol=rtol,
    )
    assert conv_ks.converged is True
    assert conv_ks.reason == "converged"
    assert conv_ks.result is conv_ks.history[-1]
    assert conv_ks.history[0].nk == nk0
    assert len(conv_ks.history) >= 2
    assert all(v <= rtol for v in conv_ks.rel_change.values())

    ref_ks = sr.kubo_streda(
        model,
        RUO2_3SHELL_JX_PARAMS,
        ("drude", "ahc"),
        efermi=0.0,
        nk=(30, 30, 45),
        kshift=kshift,
        eta_ev=0.2,
        include_fermi_sea=True,
    )
    det_ks_1 = sr.kubo_streda(
        model,
        RUO2_3SHELL_JX_PARAMS,
        ("drude", "ahc"),
        efermi=0.0,
        nk=(8, 8, 12),
        kshift=kshift,
        eta_ev=0.2,
        include_fermi_sea=True,
    )
    det_ks_2 = sr.kubo_streda(
        model,
        RUO2_3SHELL_JX_PARAMS,
        ("drude", "ahc"),
        efermi=0.0,
        nk=(8, 8, 12),
        kshift=kshift,
        eta_ev=0.2,
        include_fermi_sea=True,
    )
    for obs in ("drude", "ahc"):
        assert np.array_equal(det_ks_1.values[obs], det_ks_2.values[obs])
        err = float(np.max(np.abs(conv_ks.result.values[obs] - ref_ks.values[obs])))
        scale = float(np.max(np.abs(ref_ks.values[obs])))
        assert err <= rtol * scale, f"KS {obs}: err={err}, scale={scale}"


def test_multiscale_drude_and_2d_ahc_with_zero_crossing():
    """Simultaneous large `drude` (~1e5) + 2D quantized `ahc` (~3.87e-5) + zero-crossing behaves cleanly."""
    crystal, wm = _make_qwz_model(u=-1.0)
    kshift = (0.5, 0.5, 0.0)
    ef = np.array([-1.5, 0.0, 1.5])

    # Real 2D QWZ model: huge Drude (via tau_fs=2e9 -> ~1e5 S) in bands, zero Drude in gap, quantized AHC ~ 3.87e-5 S in gap
    conv_real = sr.converge_kmesh(
        lambda nk: sr.compute_responses(
            wm,
            observables=("drude", "ahc"),
            efermi=ef,
            nk=nk,
            kshift=kshift,
            eta_ev=0.25,
            tau_fs=2e9,
            two_d=True,
        ),
        crystal,
        nk0=(8, 8, 1),
        two_d=True,
        kshift=kshift,
        rtol=1e-2,
    )
    assert conv_real.converged is True
    assert conv_real.reason == "converged"
    assert all(r.nk[2] == 1 for r in conv_real.history)
    # Verify scale separation (~1e9 ratio) and quantized AHC at mu=0
    drude_scale = float(np.max(np.abs(conv_real.result.values["drude"])))
    ahc_gap = abs(float(conv_real.result.values["ahc"][1, 0, 1]))
    assert drude_scale > 5e4
    assert abs(ahc_gap - QUANTUM_G0) / QUANTUM_G0 < 1e-2

    # Controlled multi-scale + zero-crossing check:
    # - Step 0 -> Step 1: drude (~1e5) already converged, but 2D ahc (~3.87e-5) has 100% error -> MUST NOT stop!
    # - Step 1 -> Step 2: ahc converges to 0.1% while crossing zero at efermi=0 with small noise -> MUST stop!
    g0 = QUANTUM_G0
    steps = [
        (1e5 * np.array([1.0, 1.0, 1.0]), np.array([-0.5 * g0, 0.0, 0.5 * g0])),
        (1e5 * np.array([1.0, 1.0, 1.0]), np.array([-1.0 * g0, 1e-12, 1.0 * g0])),
        (1e5 * np.array([1.0, 1.0, 1.0]), np.array([-1.001 * g0, -2e-9, 1.001 * g0])),
    ]
    call_idx = {"i": 0}

    def _eval_multiscale(nk):
        idx = min(call_idx["i"], len(steps) - 1)
        call_idx["i"] += 1
        d_val, a_val = steps[idx]
        drude = np.zeros((3, 3, 3))
        drude[:, 0, 0] = d_val
        drude[:, 1, 1] = d_val
        ahc = np.zeros((3, 3, 3))
        ahc[:, 0, 1] = a_val
        ahc[:, 1, 0] = -a_val
        return _dummy_result({"drude": drude, "ahc": ahc}, efermi=ef, nk=nk, kshift=kshift, two_d=True)

    conv_ctrl = sr.converge_kmesh(
        _eval_multiscale,
        crystal,
        nk0=(4, 4, 1),
        two_d=True,
        kshift=kshift,
        rtol=1e-2,
    )
    assert conv_ctrl.converged is True
    assert conv_ctrl.reason == "converged"
    # Must have rejected step 1 (100% ahc error) and accepted step 2 (3 evaluations total)
    assert len(conv_ctrl.history) == 3
    assert conv_ctrl.history[-1].nk == (16, 16, 1)
    assert conv_ctrl.rel_change["ahc"] < 1e-2


def test_per_energy_scale_discrimination_20x_dynamic_range():
    """A 3% error on a 20x-smaller energy slice must NOT be masked by global `scale_obs`."""
    crystal, _ = _make_qwz_model(u=-1.0)
    kshift = (0.5, 0.5, 0.0)
    ef = np.array([-1.0, 0.0])

    # |T(e_0)| = 20, |T(e_1)| = 1.0 (> 1e-2 * scale_obs = 0.2):
    # - Step 0 -> Step 1: e_1 changes by 0.03 -> 0.03 / 1.03 ~= 2.91% > rtol=1%,
    #   even though 0.03 / 20.0 = 0.15% < rtol=1%. Must reject Step 1!
    # - Step 1 -> Step 2: e_1 changes by 0.005 -> 0.005 / 1.035 ~= 0.48% < rtol=1%. Must pass!
    seq = [
        np.array([20.0, 1.0]),
        np.array([20.0, 1.03]),
        np.array([20.0, 1.035]),
    ]

    def _make_eval():
        idx = {"i": 0}

        def _eval(nk):
            vals = seq[min(idx["i"], len(seq) - 1)]
            idx["i"] += 1
            drude = np.zeros((2, 3, 3))
            drude[:, 0, 0] = vals
            drude[:, 1, 1] = vals
            return _dummy_result({"drude": drude}, efermi=ef, nk=nk, kshift=kshift, two_d=True)

        return _eval

    # With budget for only 2 evaluations ((4,4,1) -> (8,8,1)), Step 1 must fail convergence
    conv_two = sr.converge_kmesh(
        _make_eval(),
        crystal,
        nk0=(4, 4, 1),
        two_d=True,
        kshift=kshift,
        rtol=1e-2,
        max_kpoints=64,
    )
    assert conv_two.converged is False
    assert conv_two.reason == "max_kpoints"
    assert len(conv_two.history) == 2
    assert conv_two.rel_change["drude"] == pytest.approx(0.03 / 1.03, rel=1e-12)
    assert conv_two.rel_change["drude"] > 1e-2

    # With budget for 3 evaluations, Step 1 is rejected and Step 2 converges at (16, 16, 1)
    conv_three = sr.converge_kmesh(
        _make_eval(),
        crystal,
        nk0=(4, 4, 1),
        two_d=True,
        kshift=kshift,
        rtol=1e-2,
        max_kpoints=1000,
    )
    assert conv_three.converged is True
    assert conv_three.reason == "converged"
    assert len(conv_three.history) == 3
    assert conv_three.history[-1].nk == (16, 16, 1)
    assert conv_three.rel_change["drude"] == pytest.approx(0.005 / 1.035, rel=1e-12)


def test_hexagonal_2d_convergence_and_invalid_kshift():
    """Hexagonal crystal picks in-plane multiples of 6, converges at kshift=0, and rejects kshift=0.5."""
    crystal = sr.prepare_crystal(VAC_MOS2_V10)
    model = sr.build_model(crystal, {"Mo": ["dz2"]}, max_shell=2, spinful=False)
    params = {name: 0.2 for name in model.param_names}

    # Invalid kshift fails immediately before evaluating
    called = False

    def _should_not_run(nk):
        nonlocal called
        called = True
        return sr.compute_responses(model, params, ("dos",), nk=nk, two_d=True, kshift=(0.5, 0.5, 0.0), eta_ev=0.2)

    with pytest.raises(ValueError, match="not closed"):
        sr.converge_kmesh(_should_not_run, crystal, dk_inv_a=0.4, two_d=True, kshift=(0.5, 0.5, 0.0))
    assert called is False

    conv = sr.converge_kmesh(
        lambda nk: sr.compute_responses(
            model, params, ("dos", "drude"), efermi=0.0, nk=nk, kshift=(0.0, 0.0, 0.0), eta_ev=0.2, two_d=True
        ),
        crystal,
        dk_inv_a=0.4,
        two_d=True,
        kshift=(0.0, 0.0, 0.0),
        rtol=2e-2,
    )
    assert conv.converged is True
    assert conv.reason == "converged"
    nk0 = conv.history[0].nk
    assert nk0[0] == nk0[1] and nk0[0] % 6 == 0 and nk0[2] == 1
    assert all(r.nk[0] % 6 == 0 and r.nk[1] % 6 == 0 and r.nk[2] == 1 for r in conv.history)


def test_wannier_model_permanent_irred_warning_still_converges():
    """Permanent `use_irred_kpt=True` UserWarning on `WannierModel` does NOT block convergence."""
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    tb = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    p = sr.tb.param_vector(tb, RUO2_3SHELL_JX_PARAMS)
    iRvec, H_R, frac_centres = sr_wb.hopping_blocks(tb, p, two_d=False)
    wm = sr.WannierModel.from_arrays(crystal_x, iRvec, H_R, frac_centres, spin_order="interlaced")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        conv = sr.converge_kmesh(
            lambda nk: sr.compute_responses(
                wm,
                observables=("drude", "ahc"),
                efermi=0.0,
                nk=nk,
                kshift=(0.0, 0.0, 0.0),
                eta_ev=0.2,
                use_irred_kpt=True,
            ),
            crystal_x,
            nk0=(6, 6, 8),
            kshift=(0.0, 0.0, 0.0),
            rtol=2e-2,
        )

    irred_warns = [str(w.message) for w in caught if "use_irred_kpt=True on WannierModel" in str(w.message)]
    assert len(irred_warns) == len(conv.history)
    assert conv.converged is True
    assert conv.reason == "converged"


def test_symmetry_forbidden_observable_alongside_allowed_and_per_obs_atol():
    """Symmetry-forbidden observable (`n_free == 0`) does not stall or divide by zero."""
    crystal_z, _ = make_ruo2_crystal_and_roig_params("z")
    assert sr.tensor_constraint(crystal_z, "ahc").n_free == 0
    assert sr.tensor_constraint(crystal_z, "drude").n_free > 0

    model = sr.build_model(crystal_z, {"Ru": ["dxy"]}, max_shell=1)
    params = {name: 0.25 for name in model.param_names}
    kshift = (0.5, 0.5, 0.5)

    conv = sr.converge_kmesh(
        lambda nk: sr.compute_responses(
            model, params, ("ahc", "drude"), efermi=0.0, nk=nk, kshift=kshift, eta_ev=0.2
        ),
        crystal_z,
        nk0=(6, 6, 8),
        kshift=kshift,
        rtol=2e-2,
        atol={"ahc": 0.0, "drude": 1e-3},
    )
    assert conv.converged is True
    assert conv.reason == "converged"
    assert conv.rel_change["ahc"] == 0.0
    assert math.isfinite(conv.rel_change["drude"])
    assert np.all(conv.result.values["ahc"] == 0.0)


def test_atol_decides_convergence_scalar_and_per_observable():
    """`atol` (scalar or per-observable) flips `diff_e > rtol * ref_e` from unconverged to converged."""
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    kshift = (0.5, 0.5, 0.5)

    # Deterministic 2-step sequence ((4,4,4) -> (8,8,8)):
    # diff_e = 0.5, ref_e = 10.5 -> rtol * ref_e = 0.105 < 0.5 (rel_change ~= 0.0476 > rtol=0.01).
    def _make_eval(include_ahc: bool = False):
        def _eval(nk):
            val = 10.0 if nk == (4, 4, 4) else 10.5
            drude = np.zeros((1, 3, 3))
            drude[0, 0, 0] = val
            drude[0, 1, 1] = val
            out = {"drude": drude}
            if include_ahc:
                ahc = np.zeros((1, 3, 3))
                ahc[0, 0, 2] = val
                ahc[0, 2, 0] = -val
                out["ahc"] = ahc
            return _dummy_result(out, nk=nk, kshift=kshift)

        return _eval

    # 1) atol=0.0 fails to converge at max_kpoints=1000
    conv_zero = sr.converge_kmesh(
        _make_eval(), crystal_x, nk0=(4, 4, 4), kshift=kshift, rtol=1e-2, atol=0.0, max_kpoints=1000
    )
    assert conv_zero.converged is False
    assert conv_zero.reason == "max_kpoints"
    assert len(conv_zero.history) == 2
    assert conv_zero.rel_change["drude"] == pytest.approx(0.5 / 10.5, rel=1e-12)

    # 2) Scalar atol too small (0.1 + 0.105 = 0.205 < 0.5) still fails
    conv_small = sr.converge_kmesh(
        _make_eval(), crystal_x, nk0=(4, 4, 4), kshift=kshift, rtol=1e-2, atol=0.1, max_kpoints=1000
    )
    assert conv_small.converged is False
    assert conv_small.reason == "max_kpoints"

    # 3) Scalar atol strictly above diff_e (= 0.5) flips to converged=True
    conv_scalar = sr.converge_kmesh(
        _make_eval(), crystal_x, nk0=(4, 4, 4), kshift=kshift, rtol=1e-2, atol=0.6, max_kpoints=1000
    )
    assert conv_scalar.converged is True
    assert conv_scalar.reason == "converged"
    assert len(conv_scalar.history) == 2
    assert conv_scalar.rel_change["drude"] == pytest.approx(0.5 / 10.5, rel=1e-12)

    # 4) Per-observable dict atol flips only the named observable
    conv_dict_only_drude = sr.converge_kmesh(
        _make_eval(include_ahc=True),
        crystal_x,
        nk0=(4, 4, 4),
        kshift=kshift,
        rtol=1e-2,
        atol={"drude": 0.6},
        max_kpoints=1000,
    )
    assert conv_dict_only_drude.converged is False
    assert conv_dict_only_drude.reason == "max_kpoints"

    conv_dict_both = sr.converge_kmesh(
        _make_eval(include_ahc=True),
        crystal_x,
        nk0=(4, 4, 4),
        kshift=kshift,
        rtol=1e-2,
        atol={"drude": 0.6, "ahc": 0.6},
        max_kpoints=1000,
    )
    assert conv_dict_both.converged is True
    assert conv_dict_both.reason == "converged"
    assert len(conv_dict_both.history) == 2


def test_counterfactual_max_kpoints_broadening_and_hotspot():
    """Tight `max_kpoints`, unresolved broadening, and hotspot domination return `converged=False` with exact reason."""
    crystal_x, roig_params = make_ruo2_crystal_and_roig_params("x")
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    kshift = (0.5, 0.5, 0.5)

    # 1) Tight max_kpoints allowing only 1 evaluation -> rel_change == inf, reason == "max_kpoints"
    # Starting mesh exceeding max_kpoints raises ValueError before calling evaluate
    called = []
    with pytest.raises(ValueError, match="max_kpoints"):
        sr.converge_kmesh(
            lambda nk: called.append(nk),
            crystal_x,
            nk0=(6, 6, 8),
            kshift=kshift,
            max_kpoints=100,
        )
    assert called == []

    conv_one = sr.converge_kmesh(
        lambda nk: sr.compute_responses(
            model, RUO2_3SHELL_JX_PARAMS, ("ahc",), efermi=0.0, nk=nk, kshift=kshift, eta_ev=0.2
        ),
        crystal_x,
        nk0=(6, 6, 8),
        kshift=kshift,
        max_kpoints=1000,
    )
    assert conv_one.converged is False
    assert conv_one.reason == "max_kpoints"
    assert len(conv_one.history) == 1
    assert math.isinf(conv_one.rel_change["ahc"])

    # 2) Tight max_kpoints with 2 evaluations where rtol is unreachable -> reason == "max_kpoints"
    conv_tight = sr.converge_kmesh(
        lambda nk: sr.compute_responses(
            model, RUO2_3SHELL_JX_PARAMS, ("ahc",), efermi=0.0, nk=nk, kshift=kshift, eta_ev=0.1
        ),
        crystal_x,
        nk0=(6, 6, 8),
        kshift=kshift,
        rtol=1e-12,
        max_kpoints=4000,
    )
    assert conv_tight.converged is False
    assert conv_tight.reason == "max_kpoints"
    assert len(conv_tight.history) == 2
    assert math.isfinite(conv_tight.rel_change["ahc"]) and conv_tight.rel_change["ahc"] > 1e-12

    # 3) Narrow eta_ev leaving broadening unresolved at max_kpoints while tolerances pass -> reason == "broadening"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        conv_broad = sr.converge_kmesh(
            lambda nk: sr.compute_responses(
                model, RUO2_3SHELL_JX_PARAMS, ("dos",), efermi=0.0, nk=nk, kshift=kshift, eta_ev=0.01
            ),
            crystal_x,
            nk0=(6, 6, 8),
            kshift=kshift,
            rtol=5.0,
            max_kpoints=4000,
        )
    assert conv_broad.converged is False
    assert conv_broad.reason == "broadening"
    assert len(conv_broad.history) == 2
    assert conv_broad.result._diagnostics["broadening_underresolved"] is True

    # 4) Real compute_responses on unshifted RuO2 `ahc` (8^3 -> 16^3): tolerances pass (rtol=5.0)
    #    and broadening_underresolved=False (Fermi-sea observable), while real hotspot warning stays
    #    active on 16^3 -> returns converged=False, reason == "hotspot".
    model_roig = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=9)
    with warnings.catch_warnings(record=True) as caught_hot:
        warnings.simplefilter("always")
        conv_hot = sr.converge_kmesh(
            lambda nk: sr.compute_responses(
                model_roig,
                roig_params,
                ("ahc",),
                efermi=0.0,
                nk=nk,
                kshift=(0.0, 0.0, 0.0),
                temp_k=116.0,
            ),
            crystal_x,
            nk0=(8, 8, 8),
            kshift=(0.0, 0.0, 0.0),
            rtol=5.0,
            max_kpoints=5000,
        )
    assert conv_hot.converged is False
    assert conv_hot.reason == "hotspot"
    assert len(conv_hot.history) == 2
    assert conv_hot.history[0].nk == (8, 8, 8)
    assert conv_hot.history[1].nk == (16, 16, 16)
    assert conv_hot.rel_change["ahc"] <= 5.0
    assert conv_hot.result._diagnostics["broadening_underresolved"] is False
    assert conv_hot.result._diagnostics["hotspot_dominated"] is True
    assert any("hotspot" in str(w.message).lower() for w in caught_hot)


def test_evaluate_validation_and_invalid_arguments():
    """Mismatched callback outputs and invalid `converge_kmesh` arguments fail loudly with `ValueError`."""
    crystal_x, _ = make_ruo2_crystal_and_roig_params("x")
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=1)
    params = {name: 0.2 for name in model.param_names}

    # Callback forgets to forward nk
    with pytest.raises(ValueError, match="nk="):
        sr.converge_kmesh(
            lambda nk: sr.compute_responses(model, params, ("dos",), nk=(4, 4, 4), eta_ev=0.2),
            crystal_x,
            nk0=(6, 6, 8),
        )

    # Callback forgets to forward two_d
    crystal_2d, wm_2d = _make_qwz_model()
    with pytest.raises(ValueError, match="two_d="):
        sr.converge_kmesh(
            lambda nk: _dummy_result({"ahc": np.zeros((1, 3, 3))}, nk=nk, two_d=False),
            crystal_2d,
            nk0=(4, 4, 1),
            two_d=True,
        )

    # Callback forgets to forward kshift
    with pytest.raises(ValueError, match="kshift="):
        sr.converge_kmesh(
            lambda nk: _dummy_result({"ahc": np.zeros((1, 3, 3))}, nk=nk, kshift=(0.0, 0.0, 0.0)),
            crystal_x,
            nk0=(4, 4, 4),
            kshift=(0.5, 0.5, 0.5),
        )

    # Callback returns wrong type
    with pytest.raises(ValueError, match="ResponseResult"):
        sr.converge_kmesh(lambda nk: {"nk": nk}, crystal_x, nk0=(4, 4, 4))

    # Callback changes observables across steps
    seen = {"n": 0}

    def _flip_obs(nk):
        seen["n"] += 1
        key = "dos" if seen["n"] == 1 else "ahc"
        val = np.zeros((1,)) if key == "dos" else np.zeros((1, 3, 3))
        return _dummy_result({key: val}, nk=nk)

    with pytest.raises(ValueError, match="inconsistent observables"):
        sr.converge_kmesh(_flip_obs, crystal_x, nk0=(4, 4, 4), max_kpoints=1000)

    # Callback changes efermi values or length across steps
    ef_val_seen = {"n": 0}

    def _shift_efermi(nk):
        ef_val_seen["n"] += 1
        ef = (0.0,) if ef_val_seen["n"] == 1 else (0.1,)
        return _dummy_result({"dos": np.ones((1,))}, efermi=ef, nk=nk)

    with pytest.raises(ValueError, match="inconsistent efermi"):
        sr.converge_kmesh(_shift_efermi, crystal_x, nk0=(4, 4, 4), max_kpoints=1000)

    ef_len_seen = {"n": 0}

    def _resize_efermi(nk):
        ef_len_seen["n"] += 1
        ef = (0.0,) if ef_len_seen["n"] == 1 else (0.0, 0.1)
        return _dummy_result({"dos": np.ones((len(ef),))}, efermi=ef, nk=nk)

    with pytest.raises(ValueError, match="inconsistent efermi"):
        sr.converge_kmesh(_resize_efermi, crystal_x, nk0=(4, 4, 4), max_kpoints=1000)

    # NaN / Inf outputs from evaluate must never declare converged=True
    for bad_pair in (
        (np.array([1.0]), np.array([np.nan])),
        (np.array([np.nan]), np.array([np.nan])),
        (np.array([1.0]), np.array([np.inf])),
        (np.array([np.inf]), np.array([np.inf])),
        (np.array([np.nan]), np.array([1.0])),
    ):
        step_seen = {"n": 0}

        def _nonfinite_eval(nk, pair=bad_pair):
            arr = pair[min(step_seen["n"], 1)]
            step_seen["n"] += 1
            return _dummy_result({"dos": arr}, nk=nk)

        conv_nf = sr.converge_kmesh(
            _nonfinite_eval,
            crystal_x,
            nk0=(4, 4, 4),
            rtol=1e6,
            atol=1e6,
            max_kpoints=1000,
        )
        assert conv_nf.converged is False
        assert conv_nf.reason == "max_kpoints"
        assert math.isinf(conv_nf.rel_change["dos"])

    # Invalid scalar / mapping / structural arguments
    valid_eval = lambda nk: _dummy_result({"dos": np.ones((1,))}, nk=nk)
    for bad_kwargs in (
        {"rtol": 0.0},
        {"rtol": -1e-2},
        {"rtol": True},
        {"rtol": float("nan")},
        {"dk_inv_a": 0.0},
        {"dk_inv_a": -0.1},
        {"dk_inv_a": True},
        {"max_kpoints": 0},
        {"max_kpoints": -5},
        {"max_kpoints": True},
        {"max_kpoints": 100.5},
        {"two_d": 1},
        {"two_d": np.bool_(True)},
        {"atol": -1e-3},
        {"atol": True},
        {"atol": {"not_an_observable": 1e-3}},
        {"atol": {"ahc": -1e-3}},
        {"atol": {"ahc": True}},
        {"nk0": (4, 4, 2), "two_d": True},
        {"kshift": (1.0, 0.0, 0.0)},
    ):
        with pytest.raises(ValueError):
            sr.converge_kmesh(valid_eval, crystal_x, **bad_kwargs)

    # Explicit nk0 breaking tetragonal C4' symmetry closure (RuO2 Jz, BNS 136.499)
    crystal_z, _ = make_ruo2_crystal_and_roig_params("z")
    with pytest.raises(ValueError, match="not closed"):
        sr.converge_kmesh(valid_eval, crystal_z, nk0=(4, 6, 4))

    with pytest.raises(ValueError, match="PreparedCrystal"):
        sr.converge_kmesh(valid_eval, "not-a-crystal")

    with pytest.raises(ValueError, match="callable"):
        sr.converge_kmesh("not-callable", crystal_x)
