"""Static (`compute_responses`) and finite-broadening (`kubo_streda`) response tensors.

`compute_responses` evaluates the 18 static observables of `TENSOR_REGISTRY` on `TBModel` or
`WannierModel` through WannierBerri 26.11 with exact thermal cluster weights (no energy binning),
bounded `NKdiv x NKFFT` full-grid tiling, and Davis-Kahan pre-cancellation roundoff floors; on both a
full grid and an irreducible wedge it warns when a few k-points dominate a tensor (`_HotspotTracker`),
and on a full grid it also warns when a prime grid dimension defeats the FFT tiling. `kubo_streda` evaluates the 6 finite-broadening conductivities for a constant retarded self-energy
`-i eta` on `TBModel` or internal-terms `WannierModel`.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.constants import e as elementary_charge, hbar
from scipy.special import expit

from . import native_engine as ne
from .crystal import PreparedCrystal
from .symmetry_tensors import (ALL_OBSERVABLES, DEFAULT_OBSERVABLES, KUBO_STREDA_OBSERVABLES,
                               TENSOR_REGISTRY, _check_bool as _bool, _check_real as _real, _is_int, _names,
                               project_tensor, symmetry_violation, tensor_constraint)
from .tb import TBModel, _is_real, param_vector
from .wb_bridge import (WannierModel, _check_wannier_two_d, _k_space_ops, build_system, check_plane,
                        hopping_blocks, prepare_wannier_run_system, wb_context)

WB_DEGEN_FLOOR = 1e-7          # data_K.py:338 zeroes 1/(E_i - E_j) below this
ROUNDOFF_C = 16.0              # multiplier on eps_float64 * S_dk(E)
SCALE_2D = {"ahc": 1e-8, "hall_vector": 1e-8, "drude": 1e-8, "shc": 1e-8, "spin_drude": 1e-8,
            "meeo_orb": 1e-8, "meeo_spin": 1e-8, "lfahe_spin_fsea": 1e-8, "lfahe_spin": 1e-8,
            "bcd": 1.0, "quantum_metric": 1.0, "quantum_metric_sea": 1.0,
            "gme_orb": 1e-10, "gme_spin": 1e-10}               # times h_z; per-cell ones unscaled

_SPIN_OBSERVABLES = frozenset(("spin", "shc", "spin_drude", "gme_spin", "meeo_spin",
                               "lfahe_spin_fsea", "lfahe_spin"))
_AA_OBSERVABLES = frozenset(("hall_vector", "ahc", "bcd", "meeo_spin", "lfahe_spin_fsea",
                             "lfahe_spin", "shc", "spin_drude"))
_BBCC_OBSERVABLES = frozenset(("morb", "gme_orb", "meeo_orb"))
_FF_OBSERVABLES = frozenset(("quantum_metric", "quantum_metric_sea"))
_SPIN_CURRENT_TYPES = ("simple", "qiao", "ryoo")
_SYMMETRY_MODES = ("auto", "enforce", "project", "raw")


@dataclass(frozen=True)
class ResponseResult:
    r"""The response tensors of one `compute_responses` or `kubo_streda` call, at each Fermi energy, with their
    units, symmetry residuals and the settings that produced them.

    ## Attributes

    | name | type and shape | meaning |
    |---|---|---|
    | `values` | dict of float arrays | per observable, shape `(nE,)` for rank 0 or `(nE, 3, ..., 3)`; projected onto the allowed tensors when `symmetrize` |
    | `efermi` | float, (nE,) | the Fermi energies $\mu$, eV |
    | `units` | dict of str | per observable, `unit_3d` or (for `two_d`) `unit_2d` of its `TensorSpec` |
    | `specs` | dict of `TensorSpec` | per observable |
    | `symmetry_violations` | dict of float or None | per observable, `symmetry_violation` of the raw (unprojected) full-grid tensor over all energies; None on an irreducible mesh (`use_irred_kpt=True`) |
    | `engine` | str | `'wannierberri'` or `'kubo_streda'` |
    | `nk` | tuple of 3 int | the k mesh |
    | `kshift` | tuple of 3 float | its shift, in units of the mesh spacing |
    | `temp_k` | float | temperature, K |
    | `eta_ev` | float | Gaussian width (`compute_responses`) or Lorentzian broadening (`kubo_streda`), eV |
    | `broadening` | str | `'fermi'`, `'gaussian'` or `'lorentzian'` |
    | `tau_fs` | float or None | relaxation time of the Drude-type tensors, fs; None for `kubo_streda` |
    | `degen_thresh` | float or None | degeneracy threshold of the clusters, eV; None for `kubo_streda` |
    | `two_d` | bool | values are sheet quantities (`unit_2d`) |
    | `symmetrize` | bool | whether `values` were projected |
    | `include_fermi_sea` | bool or None | `kubo_streda` only: whether the Hall tensors include the Fermi-sea term |
    | `used_irred_kpt` | bool | True when WannierBerri ran on the irreducible k mesh |

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    crystal = sr.prepare_crystal("structures/RuO2_MAGNDATA-0.607.mcif")
    model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=1)
    params = {name: 0.1 for name in model.param_names}
    res = sr.compute_responses(model, params, ("dos", "drude"), efermi=[-0.1, 0.0, 0.1], nk=(8, 8, 8),
                               kshift=(0.5, 0.5, 0.5), temp_k=300.0)
    print(res.engine, res.efermi, res.units, res.symmetry_violations)
    print(res.values["dos"].round(4), res.values["drude"].shape)
    ```
    """
    values: dict                      # obs -> shape (nE, *(3,)*rank) or (nE,) for r=0
    efermi: np.ndarray                 # 1D float64, shape (nE,)
    units: dict
    specs: dict
    symmetry_violations: dict          # obs -> float, or None when the raw check was skipped
    engine: str                        # "wannierberri" | "kubo_streda"
    nk: tuple
    kshift: tuple
    temp_k: float
    eta_ev: float
    broadening: str                    # "fermi" | "gaussian" | "lorentzian"
    tau_fs: float | None
    degen_thresh: float | None
    two_d: bool
    symmetrize: bool
    include_fermi_sea: bool | None = None
    used_irred_kpt: bool = False       # True only for WannierBerri on the irreducible k mesh


@dataclass(frozen=True)
class ConvergenceResult:
    r"""Result of an iterative uniform k-mesh convergence run (`converge_kmesh`).

    ## Attributes

    | name | type | meaning |
    |---|---|---|
    | `result` | `ResponseResult` | the final evaluated `ResponseResult` (same object as `history[-1]`) |
    | `converged` | bool | True iff all observables met `rtol`/`atol` on the last doubling step and no broadening/hotspot diagnostic remained active |
    | `history` | tuple of `ResponseResult` | every evaluated mesh in order: `nk0`, `2*nk0`, ... |
    | `rel_change` | dict of float | per observable, the last step's max scale-normalized change across `efermi` (`inf` if `< 2` steps) |
    | `reason` | str | `'converged'`, `'max_kpoints'`, `'broadening'`, or `'hotspot'` |
    """
    result: ResponseResult
    converged: bool
    history: tuple        # tuple of ResponseResult from nk0, 2*nk0, ...
    rel_change: dict      # obs -> float (last step's max scale-normalized change; inf if < 2 steps)
    reason: str           # "converged" | "max_kpoints" | "broadening" | "hotspot"


# ------------------------------------------------------------------ validation
def _efermi(efermi):
    if isinstance(efermi, (bool, np.bool_)) or isinstance(efermi, (str, bytes)):
        raise ValueError("efermi must be a finite real or an increasing 1D array of reals")
    if np.ndim(efermi) == 0:
        return np.array([_real(efermi if not isinstance(efermi, np.ndarray) else efermi.item(), "efermi")])
    obj = np.asarray(efermi, dtype=object)
    if obj.ndim != 1 or obj.size == 0:
        raise ValueError("efermi must be a scalar or a non-empty 1D array")
    if not all(_is_real(v) for v in obj):
        raise ValueError("efermi must hold finite reals (no bool, complex, NaN or Inf)")
    ef = obj.astype(np.float64)
    if len(ef) >= 2 and not np.all(np.diff(ef) > 0):
        raise ValueError("efermi must be strictly increasing")
    return ef


def _triple(value, name, what):
    """The three entries of a 1D length-3 sequence or array (0-D arrays and scalars rejected)."""
    if (isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray))
            or np.ndim(value) != 1 or len(value) != 3):
        raise ValueError(f"{name} must be a one-dimensional length-3 sequence of {what}, got {value!r}")
    return list(value)


def _nk(nk, two_d):
    out = []
    for v in _triple(nk, "nk", "positive ints"):
        if not _is_int(v) or v < 1:
            raise ValueError(f"nk must hold positive ints (no bool or float), got {v!r}")
        out.append(int(v))
    if two_d and out[2] != 1:
        raise ValueError("two_d=True requires nk[2] == 1")
    return tuple(out)


def _kshift(kshift):
    out = []
    for v in _triple(kshift, "kshift", "reals in [0, 1)"):
        v = _real(v, "kshift")
        if not 0.0 <= v < 1.0:
            raise ValueError(f"kshift entries must lie in [0, 1), got {v}")
        out.append(v)
    return tuple(out)


def _mesh_closure(crystal, nk, kshift):
    """Every k-space operation M_g = (-1)^a W^{-T} must map the mesh (n + s)/nk onto itself."""
    D = np.diag(np.array(nk, float))
    Dinv = np.diag(1.0 / np.array(nk, float))
    s = np.array(kshift)
    for label, W, _, anti in crystal.mtb_ops:
        W = np.array([[float(x) for x in row] for row in W])
        M = (-1.0 if anti else 1.0) * np.linalg.inv(W).T
        A = D @ M @ Dinv
        b = (A - np.eye(3)) @ s
        if np.abs(A - np.round(A)).max() > 1e-9 or np.abs(b - np.round(b)).max() > 1e-9:
            raise ValueError(f"the k mesh nk={nk}, kshift={kshift} is not closed under operation {label!r}; "
                             "use a symmetric mesh or set symmetry='raw'")


def _resolve_symmetry_mode(model, symmetry: str, *, use_irred_kpt: bool) -> dict:
    """Resolve `symmetry` ('auto' | 'enforce' | 'project' | 'raw') and `use_irred_kpt`."""
    if not isinstance(symmetry, str) or symmetry not in _SYMMETRY_MODES:
        raise ValueError(f"symmetry must be one of {_SYMMETRY_MODES}, got {symmetry!r}")
    if use_irred_kpt:
        if symmetry in ("enforce", "raw"):
            raise ValueError(
                f"use_irred_kpt=True is incompatible with symmetry={symmetry!r} "
                "(full-grid raw checks require use_irred_kpt=False; use symmetry='auto' or 'project')"
            )
        return dict(mode="project", symmetrize=True, measure_sym=False, enforce_sym=False)
    mode = ("enforce" if isinstance(model, TBModel) else "project") if symmetry == "auto" else symmetry
    if mode == "enforce":
        return dict(mode="enforce", symmetrize=True, measure_sym=True, enforce_sym=True)
    if mode == "project":
        return dict(mode="project", symmetrize=True, measure_sym=True, enforce_sym=False)
    return dict(mode="raw", symmetrize=False, measure_sym=True, enforce_sym=False)


def _divisors(n: int) -> list[int]:
    small, large = [], []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
        d += 1
    return small + large[::-1]


def _tile_grid(nk: tuple[int, int, int], num_wann: int, two_d: bool, *, accept=None) -> tuple[np.ndarray, np.ndarray]:
    """Factor `nk == NKdiv * NKFFT` with band-aware bounded FFT tile volume, optionally filtered by `accept(fft, div)`."""
    budget = max(1, min(512, 200_000 // max(1, int(num_wann) * int(num_wann))))
    d0 = [d for d in _divisors(nk[0]) if d <= budget]
    d1 = [d for d in _divisors(nk[1]) if d <= budget]
    d2 = [1] if (two_d or nk[2] == 1) else [d for d in _divisors(nk[2]) if d <= budget]
    best = (1, 1, 1)
    best_score = (1, -1)
    for f0 in d0:
        for f1 in d1:
            p01 = f0 * f1
            if p01 > budget:
                break
            for f2 in d2:
                prod = p01 * f2
                if prod > budget:
                    break
                if accept is not None:
                    fft_cand = np.array([f0, f1, f2], dtype=int)
                    div_cand = np.array([nk[0] // f0, nk[1] // f1, nk[2] // f2], dtype=int)
                    if not accept(fft_cand, div_cand):
                        continue
                score = (prod, -max(f0, f1, f2))
                if score > best_score:
                    best_score = score
                    best = (f0, f1, f2)
    nk_fft = np.array(best, dtype=int)
    nk_div = np.array([nk[i] // best[i] for i in range(3)], dtype=int)
    return nk_div, nk_fft


def _validate_model_options(model, params, names, external_terms, spin_current_type):
    external_terms = _bool(external_terms, "external_terms")
    if not isinstance(spin_current_type, str) or spin_current_type not in _SPIN_CURRENT_TYPES:
        raise ValueError(f"spin_current_type must be one of {_SPIN_CURRENT_TYPES}, got {spin_current_type!r}")
    name_set = set(names)
    if isinstance(model, TBModel):
        if params is None:
            raise ValueError("params is required for TBModel")
        if not getattr(model, "spinful", True) and (_SPIN_OBSERVABLES & name_set):
            raise ValueError(f"spinless TBModel cannot evaluate spin observables {sorted(_SPIN_OBSERVABLES & name_set)}")
        if external_terms:
            raise ValueError("external_terms=True is not supported for TBModel (point-center internal terms only)")
        if spin_current_type != "simple":
            raise ValueError(f"spin_current_type={spin_current_type!r} requires a WannierModel with "
                             "external_terms=True and ab-initio spin matrices")
        return param_vector(model, params), external_terms, spin_current_type

    if isinstance(model, WannierModel):
        if params is not None:
            raise ValueError("params must be None for WannierModel")
        if model.spin_order == "spinless" and (_SPIN_OBSERVABLES & name_set):
            bad = sorted(_SPIN_OBSERVABLES & name_set)
            raise ValueError(f"spinless WannierModel cannot evaluate spin observables {bad}")
        mats = model.available_matrices
        ab_spn = bool(getattr(model, "_ab_initio_spn", False))
        if external_terms:
            if (_AA_OBSERVABLES & name_set) and "AA" not in mats:
                raise ValueError(f"external_terms=True for {sorted(_AA_OBSERVABLES & name_set)} requires 'AA' "
                                 "matrix (load from _tb.dat or .chk/.mmn/.eig)")
            if (_BBCC_OBSERVABLES & name_set) and not ({"AA", "BB", "CC"} <= mats):
                missing = sorted({"AA", "BB", "CC"} - mats)
                raise ValueError(f"external_terms=True for {sorted(_BBCC_OBSERVABLES & name_set)} requires "
                                 f"missing matrices {missing} (needs .uHu and .mmn)")
            if (_FF_OBSERVABLES & name_set) and not ({"AA", "FF"} <= mats):
                missing = sorted({"AA", "FF"} - mats)
                raise ValueError(f"external_terms=True for {sorted(_FF_OBSERVABLES & name_set)} requires "
                                 f"missing matrices {missing} (needs .uIu and .mmn)")
        if spin_current_type in ("qiao", "ryoo"):
            if not external_terms:
                raise ValueError(f"spin_current_type={spin_current_type!r} requires external_terms=True")
            if not ab_spn:
                raise ValueError(
                    f"spin_current_type={spin_current_type!r} requires ab-initio spin matrices from a .spn file "
                    "(or WannierModel(..., spin_order='spn')), not synthetic Pauli spin pairs"
                )
            req = {"AA", "SS", "SH", "SR", "SHR"} if spin_current_type == "qiao" else {"AA", "SS", "SH", "SA", "SHA"}
            need_msg = "(needs .spn, .mmn, and .eig)" if spin_current_type == "qiao" else "(needs .spn, .sHu, .sIu, .mmn, and .eig)"
            if not (req <= mats):
                raise ValueError(f"spin_current_type={spin_current_type!r} requires missing matrices {sorted(req - mats)} {need_msg}")
        if external_terms and (_SPIN_OBSERVABLES & name_set) and not ab_spn:
            warnings.warn(
                "external_terms=True with synthetic Pauli spin matrices (no .spn loaded): "
                "position-matrix external terms are included while spin uses ideal Pauli blocks",
                UserWarning,
                stacklevel=3,
            )
        return None, external_terms, spin_current_type

    raise ValueError("model must be a TBModel or WannierModel")


def _validate(model, params, observables, efermi, nk, kshift, temp_k, eta_ev, tau_fs,
              degen_thresh, symmetry, use_irred_kpt, two_d, external_terms, spin_current_type,
              symmetry_atol, symmetry_abs_tol):
    names = _names(observables, ALL_OBSERVABLES, "compute_responses")
    p, external_terms, spin_current_type = _validate_model_options(
        model, params, names, external_terms, spin_current_type)
    two_d = _bool(two_d, "two_d")
    use_irred_kpt = _bool(use_irred_kpt, "use_irred_kpt")
    sym_cfg = _resolve_symmetry_mode(model, symmetry, use_irred_kpt=use_irred_kpt)
    ef = _efermi(efermi)
    nk = _nk(nk, two_d)
    kshift = _kshift(kshift)
    temp_k = _real(temp_k, "temp_k", minimum=0.0)
    eta_ev = _real(eta_ev, "eta_ev", minimum=0.0)
    broadening = "gaussian" if eta_ev > 0.0 else "fermi"
    tau_fs = _real(tau_fs, "tau_fs", positive=True)
    degen_thresh = _real(degen_thresh, "degen_thresh", positive=True)
    symmetry_atol = _real(symmetry_atol, "symmetry_atol", minimum=0.0)
    symmetry_abs_tol = _real(symmetry_abs_tol, "symmetry_abs_tol", minimum=0.0)
    if degen_thresh < WB_DEGEN_FLOOR:
        raise ValueError(f"degen_thresh must be >= {WB_DEGEN_FLOOR} eV "
                         "(WannierBerri zeroes 1/(E_i - E_j) below it)")
    dE = None
    base_names = ne.base_observables(names)
    surface = any(TENSOR_REGISTRY[b].fder == 1 for b in base_names)
    if temp_k == 0.0 and eta_ev == 0.0 and len(ef) >= 2:
        step = (ef[-1] - ef[0]) / (len(ef) - 1)
        if np.allclose(np.diff(ef), step, rtol=0, atol=1e-6 * step):
            dE = float(step)
    if surface and temp_k == 0.0 and eta_ev == 0.0 and dE is None:
        raise ValueError("Fermi-surface observables at temp_k = eta_ev = 0 need a uniform efermi grid "
                         "with at least two points (or set temp_k > 0 or eta_ev > 0)")
    if two_d:
        check_plane(model.crystal)
    if sym_cfg["symmetrize"]:
        _mesh_closure(model.crystal, nk, kshift)
    if use_irred_kpt:
        if any(s != 0.0 for s in kshift):
            raise ValueError("use_irred_kpt=True requires kshift == (0.0, 0.0, 0.0)")
        if isinstance(model, WannierModel):
            warnings.warn(
                "use_irred_kpt=True on WannierModel integrates over the irreducible wedge without checking "
                "full-grid operator covariance; compare against use_irred_kpt=False when Wannier matrices break symmetry",
                UserWarning,
                stacklevel=3,
            )
    return dict(names=names, two_d=two_d, symmetry_mode=sym_cfg["mode"], symmetrize=sym_cfg["symmetrize"],
                measure_sym=sym_cfg["measure_sym"], enforce_sym=sym_cfg["enforce_sym"],
                use_irred_kpt=use_irred_kpt, efermi=ef, nk=nk, kshift=kshift,
                broadening=broadening, temp_k=temp_k, eta_ev=eta_ev, tau_fs=tau_fs, degen_thresh=degen_thresh,
                external_terms=external_terms, spin_current_type=spin_current_type,
                symmetry_atol=symmetry_atol, symmetry_abs_tol=symmetry_abs_tol, dE=dE, p=p, surface=surface)


# ------------------------------------------------------------------ Davis-Kahan roundoff scale
def _cluster_scale_k(key, E, cl, f, w, L, r, d2, dvr_norm, dcross, d_sq, kap, v2, v_sq, s2, j2, j_row,
                     f_band, L_band, A, a_row, rotAA, F_mat, ext):
    """Per-energy Davis-Kahan pre-cancellation magnitude bound at one k-point (unscaled by kernel const)."""
    nb = len(E)
    nE = f.shape[1]
    out = np.zeros(nE, dtype=np.float64)
    if key == "count":
        return out

    # Fast vectorized path when all clusters are singletons (|C| == 1) and internal terms only
    if len(cl) == nb and not ext:
        if key == "spin":
            return np.abs(f).T @ np.sqrt(np.diag(s2))
        if key == "velvel":
            return np.abs(w).T @ np.diag(v2)
        if key == "velspin":
            return np.abs(w).T @ np.sqrt(np.diag(v2) * np.diag(s2))
        if key == "spinvelvel":
            return np.abs(w).T @ np.sqrt(np.diag(j2) * np.diag(v2))
        if key == "omega":
            df = np.abs(f[:, None, :] - f[None, :, :])
            return np.abs(f).T @ dcross.sum(axis=1) + np.einsum('ij,ije->e', dcross * kap, df)
        if key == "velomega":
            return np.abs(w).T @ (np.sqrt(np.diag(v2)) * (dcross * kap).sum(axis=1))
        if key == "omegaspin":
            return np.abs(w).T @ ((dcross * kap).sum(axis=1) * np.sqrt(np.diag(s2)))
        if key == "spinomega":
            d_abs = np.sqrt(d2)
            jg_abs = np.sqrt(j2) * np.abs(r)
            djg = ((j_row[:, None] + j_row[None, :]) * np.abs(r) + 2.0 * jg_abs)
            dda = (dvr_norm + 2.0 * d_abs)
            pair_w = 2.0 * (jg_abs * d_abs + (djg * d_abs + jg_abs * dda) * kap)
            df = np.abs(f[:, None, :] - f[None, :, :])
            return 0.5 * np.einsum('ij,ije->e', pair_w, df)
        if key == "qm_band":
            qm_p = (3.0 * d2 + 2.0 * np.sqrt(d2) * dvr_norm) * kap
            return np.abs(w).T @ qm_p.sum(axis=1)
        if key == "morb":
            dE = np.abs(E[None, :] - E[:, None])
            e_dc = dcross * dE
            df = np.abs(f[:, None, :] - f[None, :, :])
            dL = np.abs(L[:, None, :] - L[None, :, :])
            return (np.abs(f).T @ e_dc.sum(axis=1) + np.einsum('ij,ije->e', e_dc * kap, df)
                    + 2.0 * (np.abs(L).T @ dcross.sum(axis=1) + np.einsum('ij,ije->e', dcross * kap, dL)))
        if key == "velmorb":
            dE = np.abs(E[None, :] - E[:, None])
            bMm = (dcross * dE * kap).sum(axis=1)
            return np.abs(w).T @ (np.sqrt(np.diag(v2)) * bMm)
        if key == "omegamorb":
            dE = np.abs(E[None, :] - E[:, None])
            bOm_pre = dcross.sum(axis=1)
            bOm_c = (dcross * kap).sum(axis=1)
            bMm_pre = (dcross * dE).sum(axis=1)
            bMm_c = (dcross * dE * kap).sum(axis=1)
            return np.abs(w).T @ (bOm_pre * bMm_c + bOm_c * bMm_pre)

    bV_l_ax = np.sqrt(v_sq.sum(axis=1)) if key == "pert" else None
    bS_l = np.sqrt(s2.sum(axis=1)) if (key == "pert" and s2 is not None) else None
    a_norm_mat = np.linalg.norm(A, axis=-1) if (ext and A is not None) else None
    for ic, (a, b) in enumerate(cl):
        if key == "spin":
            out += np.abs(f[ic]) * math.sqrt(float(s2[a:b, a:b].sum()))
        elif key == "velvel":
            out += np.abs(w[ic]) * float(v2[a:b, a:b].sum())
        elif key == "velspin":
            out += np.abs(w[ic]) * math.sqrt(float(v2[a:b, a:b].sum()) * float(s2[a:b, a:b].sum()))
        elif key == "spinvelvel":
            out += np.abs(w[ic]) * math.sqrt(float(j2[a:b, a:b].sum()) * float(v2[a:b, a:b].sum()))
        elif key == "omega":
            dc_c = dcross[a:b]
            s_pre = float(dc_c.sum())
            dk_vec = (dc_c * kap[a:b]).sum(axis=0)
            df = np.abs(f[ic][None, :] - f_band)
            if ext and A is not None:
                b_ext = (float(np.linalg.norm(rotAA[a:b, a:b]))
                         + 2.0 * math.sqrt(max(0.0, float((d2[a:b] + dvr_norm[a:b] ** 2).sum()))) * float(np.linalg.norm(A[a:b]))
                         + float(np.linalg.norm(A[a:b, a:b])) ** 2)
                s_pre += b_ext
            out += np.abs(f[ic]) * s_pre + dk_vec @ df
        elif key == "morb":
            dc_c = dcross[a:b]
            dE_c = np.abs(E[None, :] - E[a:b, None])
            e_dc = dc_c * dE_c
            s_om_pre = float(dc_c.sum())
            s_mm_pre = float(e_dc.sum())
            dk_om = (dc_c * kap[a:b]).sum(axis=0)
            dk_mm = (e_dc * kap[a:b]).sum(axis=0)
            df = np.abs(f[ic][None, :] - f_band)
            dL = np.abs(L[ic][None, :] - L_band)
            out += np.abs(f[ic]) * s_mm_pre + dk_mm @ df + 2.0 * (np.abs(L[ic]) * s_om_pre + dk_om @ dL)
        elif key == "velomega":
            dc_c = dcross[a:b]
            bOm = float((dc_c * kap[a:b]).sum())
            if ext and A is not None:
                bOm += (float(np.linalg.norm(rotAA[a:b, a:b]))
                        + 2.0 * math.sqrt(max(0.0, float((d2[a:b] + dvr_norm[a:b] ** 2).sum()))) * float(np.linalg.norm(A[a:b]))
                        + float(np.linalg.norm(A[a:b, a:b])) ** 2)
            out += np.abs(w[ic]) * (math.sqrt(float(v2[a:b, a:b].sum())) * bOm)
        elif key == "velmorb":
            dc_c = dcross[a:b]
            dE_c = np.abs(E[None, :] - E[a:b, None])
            bMm = float((dc_c * dE_c * kap[a:b]).sum())
            out += np.abs(w[ic]) * (math.sqrt(float(v2[a:b, a:b].sum())) * bMm)
        elif key == "omegamorb":
            dc_c = dcross[a:b]
            dE_c = np.abs(E[None, :] - E[a:b, None])
            bOm_pre = float(dc_c.sum())
            bOm_c = float((dc_c * kap[a:b]).sum())
            bMm_pre = float((dc_c * dE_c).sum())
            bMm_c = float((dc_c * dE_c * kap[a:b]).sum())
            out += np.abs(w[ic]) * (bOm_pre * bMm_c + bOm_c * bMm_pre)
        elif key == "omegaspin":
            dc_c = dcross[a:b]
            bOm = float((dc_c * kap[a:b]).sum())
            if ext and A is not None:
                bOm += (float(np.linalg.norm(rotAA[a:b, a:b]))
                        + 2.0 * math.sqrt(max(0.0, float((d2[a:b] + dvr_norm[a:b] ** 2).sum()))) * float(np.linalg.norm(A[a:b]))
                        + float(np.linalg.norm(A[a:b, a:b])) ** 2)
            out += np.abs(w[ic]) * (bOm * math.sqrt(float(s2[a:b, a:b].sum())))
        elif key == "spinomega":
            r_c = np.abs(r[a:b])
            jg_c = np.sqrt(j2[a:b]) * r_c
            djg_c = (j_row[a:b, None] + j_row[None, :]) * r_c + 2.0 * jg_c
            d_c = np.sqrt(d2[:, a:b]).T
            dda_c = dvr_norm[:, a:b].T + 2.0 * d_c
            if ext and a_norm_mat is not None:
                a_ext_c = a_norm_mat[:, a:b].T.copy()
                a_ext_c[:, a:b] = 0.0
                d_c = d_c + a_ext_c
                a_rot_c = (a_row[a:b, None] + a_row[None, :]).copy()
                a_rot_c[:, a:b] = 0.0
                dda_c = dda_c + a_rot_c
            pair_c = 2.0 * (jg_c * d_c + (djg_c * d_c + jg_c * dda_c) * kap[a:b])
            df = np.abs(f[ic][None, :] - f_band)
            out += 0.5 * (pair_c.sum(axis=0) @ df)
        elif key == "qm_band":
            d_c = np.sqrt(d2[a:b])
            qm_c = float(((3.0 * d2[a:b] + 2.0 * d_c * dvr_norm[a:b]) * kap[a:b]).sum())
            if ext:
                if F_mat is not None:
                    qm_c += float(np.linalg.norm(F_mat[a:b, a:b])) + 2.0 * float(np.linalg.norm(F_mat[a:b]))
                if a_norm_mat is not None:
                    a_c = a_norm_mat[a:b].copy()
                    a_c[:, a:b] = 0.0
                    a_rot_c = (a_row[a:b, None] + a_row[None, :]).copy()
                    a_rot_c[:, a:b] = 0.0
                    qm_c += float((2.0 * ((d_c + dvr_norm[a:b]) * a_c + d_c * a_rot_c) * kap[a:b]).sum())
                    ann = float(np.linalg.norm(A[a:b, a:b]))
                    qm_c += ann * ann + 2.0 * ann * float(np.linalg.norm(A[a:b]))
            out += np.abs(w[ic]) * qm_c
        elif key == "qm_sea":
            d_all_abs = np.sqrt(d2)
            qm_mat = 3.0 * d2 + 2.0 * d_all_abs * dvr_norm
            if ext and a_norm_mat is not None:
                a_off = a_norm_mat.copy()
                a_off[a:b, a:b] = 0.0
                a_rot_m = (a_row[:, None] + a_row[None, :]).copy()
                a_rot_m[a:b, a:b] = 0.0
                qm_mat = qm_mat + 2.0 * ((d_all_abs + dvr_norm) * a_off + d_all_abs * a_rot_m)
            s_pre = (float(qm_mat[:a, a:].sum()) if a > 0 else 0.0) + (float(qm_mat[:b, b:].sum()) if b < nb else 0.0)
            if ext:
                if F_mat is not None:
                    s_pre += float(np.linalg.norm(F_mat[a:b, a:b])) + 2.0 * float(np.linalg.norm(F_mat[a:b]))
                if A is not None:
                    ann = float(np.linalg.norm(A[a:b, a:b]))
                    s_pre += ann * ann + 2.0 * ann * float(np.linalg.norm(A[a:b]))
            out += np.abs(f[ic]) * s_pre
            if a > 0:
                out += (qm_mat[:a, a:] * kap[:a, a:]).sum(axis=0) @ np.abs(f[ic][None, :] - f_band[a:])
            if b < nb:
                out += (qm_mat[:b, b:] * kap[:b, b:]).sum(axis=0) @ np.abs(f[ic][None, :] - f_band[b:])
        elif key == "pert":
            a_l_ax = np.sqrt((d_sq[a:b] * (r[a:b, :, None] ** 2)).sum(axis=0))
            t_l = np.sqrt((s2[:, a:b] * (r[:, a:b] ** 2)).sum(axis=1))
            d_l_ax = np.sqrt(d_sq[:, a:b].sum(axis=1))
            bU_l_ax = bV_l_ax * t_l[:, None] + bS_l[:, None] * d_l_ax
            c0 = a_l_ax[:, 1] * bU_l_ax[:, 2] + a_l_ax[:, 2] * bU_l_ax[:, 1]
            c1 = a_l_ax[:, 2] * bU_l_ax[:, 0] + a_l_ax[:, 0] * bU_l_ax[:, 2]
            c2 = a_l_ax[:, 0] * bU_l_ax[:, 1] + a_l_ax[:, 1] * bU_l_ax[:, 0]
            raw_l = 4.0 * np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            kap_l = np.max(kap[a:b], axis=0)
            df = np.abs(f[ic][None, :] - f_band)
            out += np.abs(f[ic]) * float(np.sum(raw_l)) + (raw_l * kap_l) @ df
    return out


# ------------------------------------------------------------------ WannierBerri engine
@lru_cache(maxsize=1)
def _wb_classes():
    """Build the WannierBerri subclasses once (call inside `wb_context`)."""
    from wannierberri.calculators.calculator import Calculator
    from wannierberri.formula import covariant as frml
    from wannierberri.formula import perturbation as frml_pert
    from wannierberri.formula.formula import FormulaProduct
    from wannierberri.grid import Grid
    from wannierberri.grid.Kpoint import KpointBZparallel
    from wannierberri.result import EnergyResult
    from wannierberri.result.result import VoidResult
    from wannierberri.symmetry.point_symmetry import transform_ident, transform_odd

    class BandQuantumMetric_ab(frml.QuantumMetric_ab):
        """Cluster trace of the band quantum metric (additive dispatch: inn = cluster only)."""

        @property
        def additive(self):
            return True

    class ScaledEnergyResult(EnergyResult):
        """`EnergyResult` carrying an optional per-energy Davis-Kahan roundoff scale `(nE,)`."""

        def __init__(self, *args, scale=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.scale = None if scale is None else np.array(scale, dtype=np.float64, copy=True)

        def __add__(self, other):
            if other == 0 or other is None or isinstance(other, VoidResult):
                return self
            res = super().__add__(other)
            s1, s2 = self.scale, getattr(other, "scale", None)
            res.scale = None if (s1 is None or s2 is None) else (s1 + s2)
            return res

        def __mul__(self, number):
            res = super().__mul__(number)
            res.scale = None if self.scale is None else (self.scale * abs(float(number)))
            return res

    class MorbMinusExact(frml.Formula_ln):
        """Shift-invariant Morb_H - E_av * Omega using (E_l - E_m)/2 + (E_l - E_n)/2 directly."""

        def __init__(self, data_K, external_terms=False):
            super().__init__(data_K, external_terms=external_terms)
            self.D = data_K.Dcov
            self.E = data_K.E_K
            self.Eav = frml.Eavln(data_K) if external_terms else None
            self.ext_H = frml.Morb_H(data_K, internal_terms=False, external_terms=True) if external_terms else None
            self.ext_O = frml.Omega(data_K, internal_terms=False, external_terms=True) if external_terms else None
            self.ndim = 1
            self.transformTR = transform_odd
            self.transformInv = transform_ident

        @property
        def additive(self):
            return False

        def nn(self, ik, inn, out):
            D_nl = self.D.nl(ik, inn, out)
            D_ln = self.D.ln(ik, inn, out)
            E_in = self.E[ik][inn]
            E_out = self.E[ik][out]
            dE_ml = E_out[None, :] - E_in[:, None]
            dE_ln = E_out[:, None] - E_in[None, :]
            aA, bA = list(ne.ALPHA), list(ne.BETA)
            summ = -0.5j * (
                np.einsum('mlc,lnc->mnc', D_nl[:, :, aA] * dE_ml[:, :, None], D_ln[:, :, bA])
                + np.einsum('mlc,lnc->mnc', D_nl[:, :, aA], D_ln[:, :, bA] * dE_ln[:, :, None])
            )
            summ += summ.swapaxes(0, 1).conj()
            if self.external_terms:
                summ = summ + self.ext_H.nn(ik, inn, out) - self.Eav.nn(ik, inn, out)[:, :, None] * self.ext_O.nn(ik, inn, out)
            return summ

        def ln(self, ik, inn, out):
            raise NotImplementedError()

    def formula(key, data_K, ext, sct):
        vel = data_K.covariant('Ham', commader=1)
        return {
            "count": lambda: frml.Identity(data_K),
            "spin": lambda: frml.Spin(data_K),
            "omega": lambda: frml.Omega(data_K, external_terms=ext),
            "hminus": lambda: MorbMinusExact(data_K, external_terms=ext),
            "hplus": lambda: frml.Morb_Hpm(data_K, sign=+1, internal_terms=True, external_terms=True),
            "spinomega": lambda: frml.SpinOmega(data_K, spin_current_type=sct, external_terms=ext),
            "pert": lambda: frml_pert.PertOmegaZeemanSpin(data_K, external_terms=ext),
            "qm_sea": lambda: frml.QuantumMetric_ab(data_K, external_terms=ext),
            "velvel": lambda: frml.VelVel(data_K),
            "spinvelvel": lambda: frml.SpinVelVel(data_K, spin_current_type=sct, external_terms=ext),
            "velomega": lambda: frml.VelOmega(data_K, external_terms=ext),
            "velmorb": lambda: FormulaProduct([vel, MorbMinusExact(data_K, external_terms=ext)],
                                              name="VelMorbExact"),
            "velspin": lambda: frml.VelSpin(data_K),
            "omegamorb": lambda: FormulaProduct([frml.Omega(data_K, external_terms=ext),
                                                 MorbMinusExact(data_K, external_terms=ext)],
                                                name="OmegaMorbExact"),
            "omegaspin": lambda: frml.OmegaS(data_K, external_terms=ext),
            "qm_band": lambda: BandQuantumMetric_ab(data_K, external_terms=ext),
        }[key]()

    class ExactThermalStaticCalculator(Calculator):
        """Cluster traces of WannierBerri formulae with exact f, -df/dE and L weights (no bins)."""

        def __init__(self, name, cfg, hot=None, step_tracker=None):
            super().__init__(degen_thresh=cfg["degen_thresh"], degen_Kramers=False, save_mode="",
                             print_comment=False)
            self.name, self.cfg, self.hot, self.step_tracker = name, cfg, hot, step_tracker
            spec = TENSOR_REGISTRY[name]
            self.rank = spec.rank
            self.transformTR = transform_odd if spec.t_odd else transform_ident
            self.transformInv = transform_odd if (spec.rank + int(spec.axial)) % 2 else transform_ident
            self.comment = f"symresp {name}"

        def __call__(self, data_K):
            cfg = self.cfg
            ext, sct = cfg["external_terms"], cfg["spin_current_type"]
            acc = ne.ClusterAccumulator([self.name], cfg["efermi"], temp_k=cfg["temp_k"], eta_ev=cfg["eta_ev"],
                                        dE=cfg["dE"])
            obs_key, obs_kind, _ = ne.OBSERVABLE_KERNELS[self.name]
            use_morb_cut = obs_kind == "morb" and bool(ext)
            keys = ["hplus", "omega"] if use_morb_cut else sorted(ne.trace_keys([self.name]))
            forms = {key: formula(key, data_K, ext, sct) for key in keys}
            E_K = data_K.E_K
            nb = E_K.shape[1]
            want_scale = bool(cfg["measure_sym"] and not cfg["use_irred_kpt"])
            scale_sum = np.zeros(len(cfg["efermi"]), dtype=np.float64) if want_scale else None

            V_all = v2_all = v_sq_all = s2_all = j2_all = j_row_all = None
            d2_all = dvr_norm_all = dcross_all = d_sq_all = r_all = kap_all = None
            A_all = a_row_all = rotAA_all = F_all = None
            need_D = False
            if self.step_tracker is not None:
                V_all = data_K.Xbar("Ham", 1)
            if want_scale and obs_key != "count":
                need_D = obs_key in ("omega", "morb", "velomega", "velmorb", "omegamorb",
                                     "omegaspin", "spinomega", "qm_band", "qm_sea", "pert")
                if obs_key in ("velvel", "velspin", "spinvelvel", "velomega", "velmorb", "pert") or need_D:
                    if V_all is None:
                        V_all = data_K.Xbar("Ham", 1)
                    v_sq_all = V_all.real ** 2 + V_all.imag ** 2
                    v2_all = v_sq_all.sum(axis=-1)
                if obs_key in ("spin", "velspin", "omegaspin", "pert"):
                    S_all = data_K.Xbar("SS")
                    s2_all = (S_all.real ** 2 + S_all.imag ** 2).sum(axis=-1)
                if obs_key in ("spinvelvel", "spinomega"):
                    J_all = (forms["spinomega"].J.matrix if "spinomega" in forms
                             else forms["spinvelvel"].formulae[0].matrix)
                    j_sq_all = J_all.real ** 2 + J_all.imag ** 2
                    j2_all = j_sq_all.sum(axis=(-2, -1))
                    if obs_key == "spinomega":
                        j_row_all = np.sqrt(j_sq_all.sum(axis=(2, 3, 4)))
                if need_D:
                    D_all = data_K.D_H
                    r_all = data_K.dEig_inv
                    d_sq_all = D_all.real ** 2 + D_all.imag ** 2
                    d2_all = d_sq_all.sum(axis=-1)
                    d_abs = np.sqrt(d_sq_all)
                    v_row = np.sqrt(v_sq_all.sum(axis=2))
                    dvr = (v_row[:, :, None, :] + v_row[:, None, :, :]) * np.abs(r_all)[:, :, :, None]
                    dvr_norm_all = np.sqrt((dvr ** 2).sum(axis=-1))
                    dc_pair = 2.0 * np.sqrt(
                        d_sq_all[..., 1] * d_sq_all[..., 2]
                        + d_sq_all[..., 2] * d_sq_all[..., 0]
                        + d_sq_all[..., 0] * d_sq_all[..., 1]
                    )
                    dc_add = 2.0 * np.sqrt(
                        (d_abs[..., 1] * dvr[..., 2] + d_abs[..., 2] * dvr[..., 1]) ** 2
                        + (d_abs[..., 2] * dvr[..., 0] + d_abs[..., 0] * dvr[..., 2]) ** 2
                        + (d_abs[..., 0] * dvr[..., 1] + d_abs[..., 1] * dvr[..., 0]) ** 2
                    )
                    dcross_all = dc_pair + dc_add
                    Hnorms = 0.5 * (np.max(E_K, axis=1) - np.min(E_K, axis=1)) if nb > 1 else np.zeros(data_K.nk)
                    kap_all = np.maximum(1.0, Hnorms[:, None, None] * np.abs(r_all))
                if ext and obs_key in ("omega", "velomega", "omegaspin", "spinomega", "qm_band", "qm_sea"):
                    if data_K.system.has_R_mat("AA"):
                        A_all = data_K.Xbar("AA")
                        a_row_all = np.sqrt((A_all.real ** 2 + A_all.imag ** 2).sum(axis=(2, 3)))
                        if obs_key in ("omega", "velomega", "omegaspin"):
                            rotAA_all = data_K.Xbar("rotAA")
                    if obs_key in ("qm_band", "qm_sea") and data_K.system.has_R_mat("FF"):
                        F_all = data_K.Xbar("FF")

            use_cut = obs_kind == "f" and obs_key == "qm_sea"
            use_spinomega_pairs = obs_kind == "f" and obs_key == "spinomega"
            acc_k = acc.sums[self.name]
            incs = np.zeros((data_K.nk,) + acc_k.shape) if self.hot is not None else None
            for ik in range(data_K.nk):
                E = E_K[ik]
                cl = ne.clusters(E, cfg["degen_thresh"])
                Ebar = np.array([E[a:b].mean() for a, b in cl])
                if self.step_tracker is not None:
                    self.step_tracker.observe(V_all[ik], cl, Ebar)
                f, w, L = ne.occupation_weights(Ebar, cfg["efermi"], temp_k=cfg["temp_k"],
                                                eta_ev=cfg["eta_ev"], dE=cfg["dE"])
                if use_cut:
                    f_obj = forms[obs_key]
                    for ic in range(len(cl) - 1):
                        df = f[ic] - f[ic + 1]
                        if np.any(df):
                            n = cl[ic][1]
                            tr = f_obj.trace(ik, np.arange(0, n), np.arange(n, nb))
                            inc = np.tensordot(df, tr, axes=0)
                            acc_k += inc
                            if incs is not None:
                                incs[ik] += inc
                elif use_spinomega_pairs:
                    f_obj = forms["spinomega"]
                    for ic in range(len(cl) - 1):
                        a_c, b_c = cl[ic]
                        idx_c = np.arange(a_c, b_c)
                        fc = f[ic]
                        for id_ in range(ic + 1, len(cl)):
                            df = fc - f[id_]
                            if np.any(df):
                                a_d, b_d = cl[id_]
                                tr_cd = np.trace(f_obj.nn(ik, idx_c, np.arange(a_d, b_d)), axis1=0, axis2=1).real
                                inc = np.tensordot(df, tr_cd, axes=0)
                                acc_k += inc
                                if incs is not None:
                                    incs[ik] += inc
                elif use_morb_cut:
                    hplus = forms["hplus"]
                    om_obj = forms["omega"]
                    inc = np.zeros_like(acc_k)
                    for ic in range(len(cl) - 1):
                        df = f[ic] - f[ic + 1]
                        if np.any(df):
                            n = cl[ic][1]
                            inc -= np.tensordot(df, hplus.trace(ik, np.arange(0, n), np.arange(n, nb)), axes=0)
                    if np.any(f[-1]):
                        inc -= np.tensordot(f[-1], hplus.trace(ik, np.arange(0, nb), np.arange(nb, nb)), axes=0)
                    tr_om = np.array([
                        om_obj.trace(ik, np.arange(a, b),
                                     np.concatenate((np.arange(0, a), np.arange(b, nb)))) for a, b in cl])
                    inc += 2.0 * np.einsum('ce,ca->ea', L + Ebar[:, None] * f, tr_om)
                    acc_k += inc
                    if incs is not None:
                        incs[ik] = inc
                else:
                    traces = {}
                    for key in keys:
                        f_obj = forms[key]
                        traces[key] = np.array([
                            f_obj.trace(ik, np.arange(a, b),
                                        np.concatenate((np.arange(0, a), np.arange(b, nb)))) for a, b in cl])
                    if obs_kind == "morb":
                        inc = (-np.einsum('ce,ca->ea', f, traces["hminus"])
                               + 2 * np.einsum('ce,ca->ea', L, traces["omega"]))
                    else:
                        wt = f if obs_kind == "f" else w
                        inc = np.tensordot(wt.T, traces[obs_key], axes=(1, 0))
                    acc_k += inc
                    if incs is not None:
                        incs[ik] = inc
                if want_scale:
                    if obs_key == "count":
                        wt = f if obs_kind == "f" else w
                        sizes = np.array([b - a for a, b in cl], dtype=np.float64)
                        scale_sum += np.abs(wt).T @ sizes
                    else:
                        if need_D:
                            if len(cl) == nb:
                                r_k, d2_k, dvr_k, dc_k, dsq_k, kap_k = (
                                    r_all[ik], d2_all[ik], dvr_norm_all[ik], dcross_all[ik],
                                    d_sq_all[ik] if obs_key == "pert" else None, kap_all[ik],
                                )
                            else:
                                r_k = r_all[ik].copy()
                                d2_k = d2_all[ik].copy()
                                dvr_k = dvr_norm_all[ik].copy()
                                dc_k = dcross_all[ik].copy()
                                dsq_k = d_sq_all[ik].copy() if obs_key == "pert" else None
                                kap_k = kap_all[ik].copy()
                                for a, b in cl:
                                    if b - a > 1:
                                        r_k[a:b, a:b] = 0.0
                                        d2_k[a:b, a:b] = 0.0
                                        dvr_k[a:b, a:b] = 0.0
                                        dc_k[a:b, a:b] = 0.0
                                        if dsq_k is not None:
                                            dsq_k[a:b, a:b] = 0.0
                                        kap_k[a:b, a:b] = 1.0
                        else:
                            r_k = d2_k = dvr_k = dc_k = dsq_k = kap_k = None
                        f_band = L_band = None
                        if len(cl) != nb and obs_key in ("omega", "morb", "spinomega", "qm_sea", "pert"):
                            f_band = np.empty((nb, len(cfg["efermi"])), dtype=np.float64)
                            for ic, (a, b) in enumerate(cl):
                                f_band[a:b] = f[ic]
                            if obs_key == "morb":
                                L_band = np.empty((nb, len(cfg["efermi"])), dtype=np.float64)
                                for ic, (a, b) in enumerate(cl):
                                    L_band[a:b] = L[ic]
                        elif obs_key in ("omega", "morb", "spinomega", "qm_sea", "pert"):
                            f_band = f
                            if obs_key == "morb":
                                L_band = L
                        scale_sum += _cluster_scale_k(
                            obs_key, E, cl, f, w, L,
                            r_k, d2_k, dvr_k, dc_k, dsq_k, kap_k,
                            None if v2_all is None else v2_all[ik],
                            None if (v_sq_all is None or obs_key != "pert") else v_sq_all[ik],
                            None if s2_all is None else s2_all[ik],
                            None if j2_all is None else j2_all[ik],
                            None if j_row_all is None else j_row_all[ik],
                            f_band, L_band,
                            None if A_all is None else A_all[ik],
                            None if a_row_all is None else a_row_all[ik],
                            None if rotAA_all is None else rotAA_all[ik],
                            None if F_all is None else F_all[ik],
                            ext,
                        )

            data = acc.values(data_K.nk, data_K.cell_volume, cfg["tau_fs"])[self.name]
            if self.hot is not None:            # single-k increments in output units: const / prod(nk)
                const = ne.OBSERVABLE_KERNELS[self.name][2](data_K.cell_volume, cfg["tau_fs"])
                n_tot = float(np.prod(cfg["nk"]))
                if cfg["use_irred_kpt"]:
                    mult = max(1, int(round(float(data_K.Kpoint.factor) * (n_tot / float(data_K.nk)))))
                else:
                    mult = 1
                self.hot.deposit(self.name, id(data_K), incs * (const / n_tot), mult=mult)
            scale = None
            if want_scale:
                scale = scale_sum * abs(ne.OBSERVABLE_KERNELS[self.name][2](data_K.cell_volume, cfg["tau_fs"])) / data_K.nk
            return ScaledEnergyResult(Energies=cfg["efermi"], data=data, scale=scale, transformTR=self.transformTR,
                                      transformInv=self.transformInv, rank=self.rank, save_mode="",
                                      comment=self.comment)

    class ShiftedGrid(Grid):
        """A full Grid of exactly NKdiv x NKFFT points k = (n + kshift) / nk."""

        def __init__(self, system, NKdiv, NKFFT, kshift, use_symmetry):
            super().__init__(system=system, NKdiv=NKdiv, NKFFT=NKFFT, use_symmetry=use_symmetry)
            self.kshift = np.array(kshift, float)
            if not (np.array_equal(self.div, NKdiv) and np.array_equal(self.FFT, NKFFT)):
                raise RuntimeError(f"WannierBerri changed the grid to {self.div} x {self.FFT}")

        def get_K_list(self, use_symmetry=True, k_batch=None):
            if use_symmetry:
                return super().get_K_list(use_symmetry=True, k_batch=k_batch)
            dK = 1.0 / self.div
            factor = 1.0 / np.prod(self.div)
            return [KpointBZparallel(K=(np.array([x, y, z]) + self.kshift) * dK, dK=dK, NKFFT=self.FFT,
                                     factor=factor, pointgroup=self.pointgroup, refinement_level=0)
                    for x in range(self.div[0]) for y in range(self.div[1]) for z in range(self.div[2])]

    return ExactThermalStaticCalculator, ShiftedGrid


class _SurfaceStepTracker:
    """Gauge-invariant directional energy-step heuristic ||P_C (v . dk_i) P_C||_2 near `efermi`."""

    def __init__(self, elec_lattice: np.ndarray, nk: tuple[int, int, int], two_d: bool,
                 efermi: np.ndarray, w_eff: float):
        B_cart = 2.0 * math.pi * np.linalg.inv(elec_lattice).T
        axes = [i for i in range(2 if two_d else 3) if nk[i] > 1]
        self.dk_vecs = np.array([B_cart[i] / float(nk[i]) for i in axes], dtype=np.float64)
        self.ef_min = float(efermi[0])
        self.ef_max = float(efermi[-1])
        self.w_eff = float(w_eff)
        self.max_step_ev = 0.0

    def observe(self, V_k: np.ndarray, cl: list[tuple[int, int]], Ebar: np.ndarray) -> None:
        if len(self.dk_vecs) == 0:
            return
        for ic, (a, b) in enumerate(cl):
            eb = float(Ebar[ic])
            dist = 0.0 if (self.ef_min <= eb <= self.ef_max) else min(abs(eb - self.ef_min), abs(eb - self.ef_max))
            if b - a == 1:
                v_diag = V_k[a, a].real
                step_c = float(np.max(np.abs(self.dk_vecs @ v_diag)))
            else:
                V_blk = V_k[a:b, a:b]
                mats = np.einsum('da,ija->dij', self.dk_vecs, V_blk)
                mats = 0.5 * (mats + np.conj(np.swapaxes(mats, 1, 2)))
                step_c = float(np.max(np.abs(np.linalg.eigvalsh(mats))))
            if dist <= max(6.0 * self.w_eff, 2.0 * step_c) and step_c > self.max_step_ev:
                self.max_step_ev = step_c


class _HotspotTracker:
    """Per (observable, energy): the g + 1 largest single-k norms ||c_k(E)||_F and their sum over k."""

    def __init__(self, crystal, names, base, nE, g, *, symmetrize: bool):
        self.g1 = g + 1
        self.base = set(base)
        self.symmetrize = bool(symmetrize)
        self.projectors = (
            {name: tensor_constraint(crystal, name).projector for name in names} if self.symmetrize else {}
        )
        self.parts = {name: ne.DERIVED.get(name, (name,)) for name in names}
        self.top = {name: np.zeros((nE, self.g1)) for name in names}
        self.total = {name: np.zeros(nE) for name in names}
        self.pending = {}

    def deposit(self, base_name, key, inc, mult: int = 1):
        slot = self.pending.setdefault(key, {})
        slot[base_name] = inc
        for name, parts in self.parts.items():
            if base_name not in parts or not all(p in slot for p in parts):
                continue
            if name == "ahc":
                c = ne.hall_to_ahc(slot["hall_vector"])
            elif name == "lfahe_spin":
                c = slot["meeo_spin"] + slot["lfahe_spin_fsea"]
            else:
                c = slot[name]
            flat = c.reshape(c.shape[0], c.shape[1], -1)
            if self.symmetrize:
                flat = flat @ self.projectors[name].T
            norms = np.sqrt((flat ** 2).sum(axis=-1))
            self.total[name] += mult * norms.sum(axis=0)
            if mult == 1:
                both = np.concatenate((self.top[name], norms.T), axis=1)
            else:
                k_need = min(norms.shape[0], (self.g1 + mult - 1) // mult)
                if norms.shape[0] > k_need:
                    top_tile = -np.partition(-norms.T, k_need - 1, axis=1)[:, :k_need]
                else:
                    top_tile = norms.T
                rep = np.repeat(top_tile, min(mult, self.g1), axis=1)
                both = np.concatenate((self.top[name], rep), axis=1)
            self.top[name] = -np.sort(-both, axis=1)[:, :self.g1]
        if set(slot) == self.base:
            del self.pending[key]


def _point_group_order(crystal) -> int:
    """g: the number of distinct magnetic point-group operations (W, theta)."""
    return len({(tuple(tuple(int(x) for x in row) for row in W), bool(anti)) for _, W, _, anti in crystal.mtb_ops})


def _run_wannierberri(model, base, cfg, hot=None, step_tracker=None):
    nk = cfg["nk"]
    if not cfg["use_irred_kpt"]:
        nk_div, nk_fft = _tile_grid(nk, model.num_wann, cfg["two_d"])
        if int(np.prod(nk)) >= 100_000 and int(np.prod(nk_fft)) == 1:
            warnings.warn(f"nk={nk} has no divisor within the FFT tile budget, so WannierBerri evaluates "
                          f"{int(np.prod(nk))} single-k tiles one by one (slow); choose composite grid "
                          "dimensions with small factors (e.g. 100 or 96 instead of 101 or 97) for faster FFT tiling",
                          UserWarning, stacklevel=3)
    with wb_context() as wb:
        Calc, ShiftedGrid = _wb_classes()
        if isinstance(model, TBModel):
            R, H, tau = hopping_blocks(model, cfg["p"], two_d=cfg["two_d"])
            system = build_system(wb, model, R, H, tau, cfg["two_d"])
        else:
            system = prepare_wannier_run_system(wb, model, two_d=cfg["two_d"],
                                                external_terms=cfg["external_terms"])
        if cfg["use_irred_kpt"]:
            k_ops = _k_space_ops(model.crystal)
            pg = system.pointgroup

            def _accept_irred(fft_cand, div_cand):
                f_vec = fft_cand.astype(np.float64)
                if any(float(np.max(np.abs((f_vec[:, None] - f_vec[None, :]) * G))) > 1e-9 for G in k_ops):
                    return False
                return bool(pg.symmetric_grid(fft_cand) and pg.symmetric_grid(div_cand))

            nk_div, nk_fft = _tile_grid(nk, model.num_wann, cfg["two_d"], accept=_accept_irred)
            grid = ShiftedGrid(system, NKdiv=nk_div, NKFFT=nk_fft, kshift=(0, 0, 0), use_symmetry=True)
        else:
            grid = ShiftedGrid(system, NKdiv=nk_div, NKFFT=nk_fft, kshift=cfg["kshift"], use_symmetry=False)
        calcs = {}
        attached_step = False
        for name in base:
            st = None
            if step_tracker is not None and not attached_step:
                st = step_tracker
                attached_step = True
            calcs[name] = Calc(name, cfg, hot, st)
        result = wb.run(system, grid=grid, calculators=calcs, use_irred_kpt=cfg["use_irred_kpt"],
                        symmetrize=cfg["use_irred_kpt"], fout_name="symresp", parallel=False,
                        print_Kpoints=False, allow_restart=False, dump_results=False,
                        print_progress_step_time=1e9, print_progress_step_percent=1e9)
        raw = {name: np.array(result.results[name].data, float) for name in base}
        scales = {name: result.results[name].scale for name in base}
        return raw, scales


def _assemble(base_values, base_scales, names):
    out, scales = {}, {}
    for name in names:
        if name == "ahc":
            out[name] = ne.hall_to_ahc(base_values["hall_vector"])
            sh = base_scales.get("hall_vector")
            scales[name] = None if sh is None else (math.sqrt(2.0) * sh)
        elif name == "lfahe_spin":
            out[name] = base_values["meeo_spin"] + base_values["lfahe_spin_fsea"]
            s1, s2 = base_scales.get("meeo_spin"), base_scales.get("lfahe_spin_fsea")
            scales[name] = None if (s1 is None or s2 is None) else (s1 + s2)
        else:
            out[name] = base_values[name]
            scales[name] = base_scales.get(name)
    return out, scales


def _hotspot_warnings(model, raw, scales, names, cfg, hot) -> bool:
    """At most one UserWarning per observable whose k-mesh sum is dominated by fewer than g + 1 points."""
    eps = np.finfo(np.float64).eps
    g1 = hot.g1
    label_kind = "symmetry-projected" if cfg["symmetrize"] else "raw"
    mesh_kind = "irreducible-wedge" if cfg["use_irred_kpt"] else "full-grid"
    emitted = False
    for name in names:
        raw_arr = np.array(raw[name], dtype=float)
        T = project_tensor(model.crystal, raw_arr, name) if cfg["symmetrize"] else raw_arr
        normT = np.sqrt((T.reshape(T.shape[0], -1) ** 2).sum(axis=1))
        sc = scales.get(name)
        atol = (np.maximum(cfg["symmetry_abs_tol"], ROUNDOFF_C * eps * sc) if sc is not None
                else np.full(len(normT), cfg["symmetry_abs_tol"]))
        top, total = hot.top[name], hot.total[name]
        worst = None
        for ie in range(len(normT)):
            m0 = top[ie, 0]
            if not (normT[ie] > max(atol[ie], 1e-6 * total[ie]) and m0 > 0):
                continue
            hot_set = top[ie][top[ie] >= 0.5 * m0]
            share = float(hot_set.sum() / normT[ie])
            if len(hot_set) < g1 and share > 0.5 and (worst is None or share > worst[2]):
                worst = (ie, len(hot_set), share)
        if worst is not None:
            emitted = True
            ie, count, share = worst
            warnings.warn(f"{name}: at efermi = {cfg['efermi'][ie]:.6g} eV, {count} k-point(s) carry {share:.0%} "
                          f"of the {label_kind} |T| (fewer than g + 1 = {g1} points); the {mesh_kind} sum is "
                          "dominated by a band-crossing hotspot. Use a denser or shifted nk mesh and compare",
                          UserWarning, stacklevel=3)
    return emitted


def _elec_lattice(model) -> np.ndarray:
    return np.asarray(model.lattice if isinstance(model, WannierModel) else model.crystal.lattice, dtype=float)


def _finish(model, raw, scales, names, cfg, raw_available):
    """Raw residual check on the bulk-unit tensor, one projection, then 2D sheet scaling."""
    crystal = model.crystal
    if cfg["two_d"]:
        L_e = _elec_lattice(model)
        hz = abs(np.linalg.det(L_e)) / np.linalg.norm(np.cross(L_e[0], L_e[1]))
    else:
        hz = None
    eps = np.finfo(np.float64).eps
    values, violations = {}, {}
    for name in names:
        v = np.array(raw[name], dtype=float)
        if cfg["measure_sym"] and raw_available:
            sc = scales.get(name)
            if sc is not None:
                atol = np.maximum(cfg["symmetry_abs_tol"], ROUNDOFF_C * eps * sc)
            else:
                atol = cfg["symmetry_abs_tol"]
            viol = symmetry_violation(crystal, v, name, atol=atol)
            if cfg["enforce_sym"] and viol > cfg["symmetry_atol"]:
                raise ValueError(f"raw {name} breaks the magnetic point group: relative residual {viol:.3e} "
                                 f"> symmetry_atol = {cfg['symmetry_atol']:.3e}")
            violations[name] = viol
        else:
            violations[name] = None
        if cfg["symmetrize"]:
            v = project_tensor(crystal, v, name)
        if cfg["two_d"] and name in SCALE_2D:
            v = v * (hz * SCALE_2D[name])
        values[name] = v
    return values, violations


def compute_responses(model, params=None, observables=DEFAULT_OBSERVABLES, *, efermi=0.0, nk=(8, 8, 8),
                      kshift=(0.0, 0.0, 0.0), temp_k: float = 0.0, eta_ev: float = 0.0,
                      tau_fs: float = 1.0, degen_thresh: float = 1e-6,
                      symmetry: str = "auto", use_irred_kpt: bool = False, two_d: bool = False,
                      external_terms: bool = False, spin_current_type: str = "simple",
                      symmetry_atol: float = 1e-6, symmetry_abs_tol: float = 1e-9) -> ResponseResult:
    r"""Evaluate static response tensors of a model at given Fermi energies with WannierBerri 26.11, check
    them against the magnetic point group, and project them onto the allowed tensors.

    ## Physics

    Each observable is a Brillouin-zone sum over clusters $\mathcal C$ of states whose energies at
    $\mathbf k$ differ by at most `degen_thresh`,

    $$T(\mu) = \frac{C}{N_k} \sum_{\mathbf k} \sum_{\mathcal C} w_{\mathcal C}(\mu)\,
    \mathrm{Tr}_{\mathcal C}\, X(\mathbf k) ,$$

    where $X$ is the observable's WannierBerri formula (Berry curvature $\Omega$ for `hall_vector` and
    `ahc`, $v_a v_b$ for `drude`, spin, orbital moment, ...; Tsirkin 2021), $C$ its unit constant, and the
    weight is the occupation $f$ (Fermi sea) or $-\partial f/\partial E$ (Fermi surface) at the cluster's
    mean energy: Fermi-Dirac at `temp_k > 0, eta_ev = 0`, a Gaussian of standard deviation `eta_ev` at
    `temp_k = 0, eta_ev > 0`, their numerical-quadrature convolution when both are positive, or a step at
    `temp_k = eta_ev = 0` (`ResponseResult.broadening` reports `'gaussian'` whenever `eta_ev > 0` and
    `'fermi'` otherwise). For `morb` with `external_terms=True`, WannierBerri's external orbital-moment
    term is not additive over clusters, so the code sums it over occupied prefixes $[0, n_{\mathcal C})$
    with weights $f_{\mathcal C} - f_{\mathcal C+1}$, as WannierBerri's `static.Morb` does at $T = 0$.
    For example, with electron charge $-e$,

    $$\sigma_{ab} = -\frac{e^2}{\hbar}\, \frac{1}{V N_k} \sum_{\mathbf k} \sum_n f_n\, \varepsilon_{abc}\, \Omega^c_n(\mathbf k),
    \qquad \Omega^c = -2\,\mathrm{Im}\, Q_{ab}\ \ (abc\ \text{cyclic}) .$$

    On the full grid (`use_irred_kpt=False`), the raw tensor's `symmetry_violation` is measured with a
    per-energy floor $\max(\texttt{symmetry\_abs\_tol},\, 16\,\epsilon_{64}\, S(\mu))$, where $S$ bounds the
    magnitude of the terms before they cancel (Davis-Kahan); in `'enforce'` and `'project'` modes
    `project_tensor` then applies Neumann's principle (`'auto'` selects `'enforce'` for `TBModel` and
    `'project'` for `WannierModel`). With `two_d=True`, intensive tensors are multiplied by the layer height
    $h_z = |\det L| / |\mathbf a_1 \times \mathbf a_2|$ to give sheet quantities (`TensorSpec.unit_2d`).
    `TENSOR_REGISTRY` lists every observable, its index order and unit.

    ## Parameters

    | name | type | unit | meaning |
    |---|---|---|---|
    | `model` | `TBModel` or `WannierModel` | | the model |
    | `params` | dict or None | eV | parameters of a `TBModel`; None for a `WannierModel` |
    | `observables` | str or sequence of str | | names from `ALL_OBSERVABLES`; default `DEFAULT_OBSERVABLES` |
    | `efermi` | float or increasing 1D array | eV | Fermi energies $\mu$ |
    | `nk` | 3 ints | | k mesh; must be closed under the group unless `symmetry='raw'` |
    | `kshift` | 3 floats in [0, 1) | mesh spacing | shift of the mesh (`use_irred_kpt=True` requires `(0, 0, 0)`) |
    | `temp_k` | float $\geq 0$ | K | temperature |
    | `eta_ev` | float $\geq 0$ | eV | Gaussian smearing width (`0` selects pure Fermi-Dirac or step) |
    | `tau_fs` | float > 0 | fs | relaxation time of `drude` and `spin_drude` |
    | `degen_thresh` | float $\geq$ 1e-7 | eV | cluster threshold (WannierBerri drops $1/(E_i - E_j)$ below 1e-7 eV) |
    | `symmetry` | str | | `'auto'` (`'enforce'` on full-grid `TBModel`, `'project'` on `WannierModel` or `use_irred_kpt=True`), `'enforce'`, `'project'`, or `'raw'` (unprojected; on an unclosed mesh its residual includes quadrature asymmetry) |
    | `use_irred_kpt` | bool | | evaluate on the irreducible k-wedge with commuting FFT tiles (`symmetry_violations` are `None`; warns on `WannierModel`) |
    | `two_d` | bool | | a single sheet; needs `nk[2] == 1` |
    | `external_terms` | bool | | `WannierModel` only: include position-matrix terms (needs `AA`, plus `BB`/`CC` or `FF`) |
    | `spin_current_type` | str | | `'simple'`, or for a `WannierModel` with external terms and `.spn` `'qiao'` or `'ryoo'` |
    | `symmetry_atol` | float $\geq 0$ | | largest relative raw residual accepted when `symmetry='enforce'` |
    | `symmetry_abs_tol` | float $\geq 0$ | unit of the tensor | absolute floor of the raw check (in bulk units before 2D scaling) |

    Fermi-surface observables at `temp_k = eta_ev = 0` need a uniform `efermi` grid of at least two points
    (the derivative of the step is a centred difference on that grid). Note that `spin` reports the
    dimensionless Pauli expectation $\langle\boldsymbol\sigma\rangle$ per cell; the spin magnetic moment of an
    electron with negative charge is $\mathbf m_{\rm spin} = -\mu_B\langle\boldsymbol\sigma\rangle$.

    ## Returns

    `ResponseResult` with `engine='wannierberri'`.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    roig = sr.load_wannier90("ruo2/roig/RuO2_roig_Jx_hr.dat", crystal_x, spin_order="interlaced")
    res = sr.compute_responses(roig, observables=("ahc", "spin"), efermi=0.0, nk=(24, 24, 24),
                               kshift=(0.5, 0.5, 0.5), temp_k=116.0)     # a fast mesh, not converged (see Check)
    print(f"sigma_xz = {res.values['ahc'][0, 0, 2]:.2f} {res.units['ahc']}")
    print("spin per cell:", res.values["spin"][0].round(6), res.symmetry_violations)
    ```

    ## Check

    On the Roig et al. model of RuO$_2$ with the Néel vector along $x$, at 116 K, $\sigma_{xz}$ is
    +27.0 S/cm on a shifted 48³ mesh and +27.4 S/cm on a shifted 64³ mesh, with raw symmetry residual 0;
    with the Néel vector along $z$ the group forbids it. An unshifted 16³ mesh gives −20.7 S/cm, the wrong
    sign, and raises the hotspot warning below (ours).

    ## Limits

    - One mesh cannot show that a smooth integrand has converged: rerun at about 1.5 times `nk`, or on a
      shifted mesh, and compare.
    - On both the full mesh (`use_irred_kpt=False`) and the irreducible wedge (`use_irred_kpt=True`,
      weighting each visited tile by its symmetry-star multiplicity) it warns, at most once per observable,
      when at some $\mu$ fewer than $g + 1$ k-points ($g$ the number of magnetic point-group operations)
      each carry at least half of the largest single-k contribution $\|c_{\mathbf k}(\mu)\|_F$ and together
      exceed half of $\|T(\mu)\|_F$ (both projected, or both raw under `symmetry='raw'`).
    - On a `WannierModel` with nonzero symmetry defect, `use_irred_kpt=True` evaluates only one
      representative per star and skips raw symmetry-violation checks, so final or paper numbers should
      still be confirmed on a shifted full mesh (`kshift=(0.5, 0.5, 0.5), use_irred_kpt=False`).
    - For symmetry-allowed Fermi-surface observables it warns when the effective broadening
      (`max(k_B T, eta_ev)`, or the two-bin step `dE` at `T = eta = 0`) is narrower than
      $0.2\,\Delta E_{\mathbf k}$ estimated from the sampled directional band velocity near `efermi` (a
      heuristic; a coarse mesh that misses a tiny pocket cannot prove insulation). Symmetry-forbidden
      Fermi-surface tensors (`n_free == 0`) do not trigger this warning.
    - `lfahe_spin` is the sum of the Fermi-surface `meeo_spin` and Fermi-sea `lfahe_spin_fsea` terms (so it
      inherits Fermi-surface broadening sensitivity). For $\mathcal P\mathcal T$-symmetric Kramers-degenerate
      magnets (such as antiferromagnetic CuMnAs), a Zeeman perturbation lifts Kramers pairs linearly in
      $|\mathbf B|$ (conical splitting), so the finite-$\mathbf B$ limit is non-analytic at $\mathbf B=0$
      when `degen_thresh` merges Kramers partners.
    - It also warns when `nk` has at least 100 000 points and no grid dimension divides into FFT tiles
      (prime dimensions): choose dimensions with small factors.
    - `external_terms` and `spin_current_type='qiao'`/`'ryoo'` need a `WannierModel` with the matrices
      they name (`.spn` is required for `'qiao'`/`'ryoo'`); a `TBModel` has point-like Wannier functions.
    """
    cfg = _validate(model, params, observables, efermi, nk, kshift, temp_k, eta_ev, tau_fs,
                    degen_thresh, symmetry, use_irred_kpt, two_d, external_terms, spin_current_type,
                    symmetry_atol, symmetry_abs_tol)
    base = ne.base_observables(cfg["names"])
    irred = bool(cfg["use_irred_kpt"])
    hot = _HotspotTracker(model.crystal, cfg["names"], base, len(cfg["efermi"]),
                          _point_group_order(model.crystal), symmetrize=cfg["symmetrize"])
    step_tracker = None
    w_eff = None
    active_surf_names = [
        n for n in cfg["names"]
        if any(TENSOR_REGISTRY[b].fder == 1 for b in ne.DERIVED.get(n, (n,)))
        and tensor_constraint(model.crystal, n).n_free > 0
    ]
    if cfg["surface"] and active_surf_names:
        w_eff = max(ne.KB_EV * cfg["temp_k"], cfg["eta_ev"]) if (cfg["temp_k"] > 0.0 or cfg["eta_ev"] > 0.0) else float(cfg["dE"])
        step_tracker = _SurfaceStepTracker(_elec_lattice(model), cfg["nk"], cfg["two_d"], cfg["efermi"], w_eff)
    base_raw, base_scales = _run_wannierberri(model, base, cfg, hot, step_tracker)
    raw, scales = _assemble(base_raw, base_scales, cfg["names"])
    hotspot_dominated = False
    if hot is not None:
        hotspot_dominated = _hotspot_warnings(model, raw, scales, cfg["names"], cfg, hot)
    broadening_underresolved = bool(
        step_tracker is not None
        and w_eff is not None
        and step_tracker.max_step_ev > 0.0
        and w_eff < 0.2 * step_tracker.max_step_ev
    )
    if broadening_underresolved:
        warnings.warn(
            f"Fermi-surface observable(s) {active_surf_names}: effective broadening {w_eff * 1e3:.2f} meV is narrower than "
            f"0.2 * max directional k-step ({0.2 * step_tracker.max_step_ev * 1e3:.2f} meV, step ~ "
            f"{step_tracker.max_step_ev * 1e3:.1f} meV on nk={cfg['nk']}); use a denser nk mesh or larger temp_k/eta_ev",
            UserWarning,
            stacklevel=2,
        )
    values, violations = _finish(model, raw, scales, cfg["names"], cfg, raw_available=not irred)
    res = _result(cfg, values, violations, engine="wannierberri", broadening=cfg["broadening"],
                  tau_fs=cfg["tau_fs"], degen_thresh=cfg["degen_thresh"], include_fermi_sea=None,
                  used_irred_kpt=irred)
    object.__setattr__(res, "_diagnostics", {
        "broadening_underresolved": broadening_underresolved,
        "hotspot_dominated": hotspot_dominated,
    })
    return res


def _result(cfg, values, violations, **kw):
    names = cfg["names"]
    unit = "unit_2d" if cfg["two_d"] else "unit_3d"
    return ResponseResult(values=values, efermi=np.array(cfg["efermi"], dtype=np.float64),
                          units={n: getattr(TENSOR_REGISTRY[n], unit) for n in names},
                          specs={n: TENSOR_REGISTRY[n] for n in names}, symmetry_violations=violations,
                          nk=tuple(cfg["nk"]), kshift=tuple(cfg["kshift"]), temp_k=cfg["temp_k"],
                          eta_ev=cfg["eta_ev"], two_d=cfg["two_d"], symmetrize=cfg["symmetrize"], **kw)


# ------------------------------------------------------------------ Kubo-Streda
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_HALL = ("ahc", "hall_vector", "shc")


def _hall_kernel(E, dx, eta, sea):
    """Odd-in-d imaginary Hall kernel (nq, n, n) at offsets dx[q, n] = eps_q - E_n, free of cancellation."""
    d = (E[:, None] - E[None, :])[None]
    u = dx[:, :, None] * dx[:, None, :] + eta * eta
    de = np.broadcast_to(d * eta, u.shape)
    R = np.hypot(u, de)
    if not sea:
        return de / (R * R)
    th = np.arctan2(de, u)
    dd = np.broadcast_to(d, u.shape)
    out = np.zeros(u.shape)
    big = (np.abs(th) >= 0.1) & (dd != 0)
    out[big] = (2.0 * th[big] - np.sin(2.0 * th[big])) / (dd[big] * dd[big])
    small = (np.abs(th) < 0.1) & (dd != 0)
    ts = th[small]
    s_th = np.where(np.abs(ts) < 1e-8, 1.0 + ts * ts / 6.0, ts / np.where(ts == 0, 1.0, np.sin(ts)))
    tod = (eta / R[small]) * s_th
    t2 = ts * ts
    out[small] = tod * tod * ts * (4 / 3 + t2 * (-4 / 15 + t2 * (8 / 315 + t2 * (-4 / 2835 + t2 * 8 / 155925))))
    return out


def _thermal_panels(E, mu, kT, eta):
    """Node offsets and weights of int d eps (-df/d eps) over mu +- 40 kT for one k and one mu."""
    half = 40.0 * kT
    pts = [np.linspace(-half, half, 81)]
    c_all = E - mu
    c = c_all[np.abs(c_all) <= half + max(40.0 * eta, 1e-6 * half)]
    if len(c):
        J = max(0, int(math.ceil(math.log2(8 * half / eta))))
        steps = 0.25 * eta * 2.0 ** np.arange(J + 1)
        pts += [c, (c[:, None] + steps[None, :]).ravel(), (c[:, None] - steps[None, :]).ravel()]
    t = np.unique(np.clip(np.concatenate(pts), -half, half))
    t = t[np.concatenate(([True], np.diff(t) > 1e-15 * half))]
    t[-1] = half
    a, b = t[:-1], t[1:]
    dx = ((a[:, None] - c_all[None, :])[:, None, :]
          + (0.5 * (b - a))[:, None, None] * (1.0 + _GL16_X)[None, :, None]).reshape(-1, len(E))
    nodes = (a[:, None] + 0.5 * (b - a)[:, None] * (1.0 + _GL16_X)[None, :]).ravel()
    wts = (0.5 * (b - a)[:, None] * _GL16_W[None, :]).ravel() * expit(nodes / kT) * expit(-nodes / kT) / kT
    return dx, wts


def kubo_streda(model, params=None, observables=("dos", "drude", "ahc", "hall_vector", "shc", "spin_drude"), *,
                efermi=0.0, nk=(8, 8, 8), kshift=(0.0, 0.0, 0.0), eta_ev: float = 0.01, temp_k: float = 0.0,
                two_d: bool = False, include_fermi_sea: bool = False, symmetry: str = "auto",
                symmetry_atol: float = 1e-6, symmetry_abs_tol: float = 1e-9) -> ResponseResult:
    r"""Evaluate the density of states and the charge and spin conductivities with a constant Lorentzian
    broadening $\eta$ (Kubo-Středa), at zero temperature or averaged over $-\partial f/\partial\varepsilon$.

    ## Physics

    A constant retarded self-energy $-i\eta$ gives each band the Lorentzian $L_n(\varepsilon) =
    \eta/[(\varepsilon - E_n)^2 + \eta^2]$. With velocities $v^a = \partial H/\partial k_a$ in the band basis,
    $N_k$ k-points and cell volume $V$, the symmetric (dissipative) conductivity is

    $$\sigma_{ab}(\mu) = \frac{e^2}{\pi\hbar V N_k} \sum_{\mathbf k} \sum_{nm} \mathrm{Re}\big(v^a_{nm} v^b_{mn}\big)\,
    L_n(\mu) L_m(\mu),$$

    and the Fermi-surface (Středa I) Hall conductivity is

    $$\sigma^{\rm I}_{ab}(\mu) = \frac{e^2}{2\pi\hbar V N_k} \sum_{\mathbf k} \sum_{nm} \big[-\mathrm{Im}\big(v^a_{nm}
    v^b_{mn}\big)\big]\, \frac{E_n - E_m}{\eta}\, L_n(\mu) L_m(\mu) .$$

    `include_fermi_sea=True` replaces this kernel by $[2\theta - \sin 2\theta]/(E_n - E_m)^2$ with $\theta =
    \arg[(\mu - E_n)(\mu - E_m) + \eta^2 + i\eta(E_n - E_m)]$, which adds the Fermi-sea term and tends to the
    clean Berry-curvature result as $\eta \to 0$. `shc` and `spin_drude` use the spin current
    $j^{s}_a = \tfrac12\{s, v_a\}$ in place of $v^a$ (with a factor $-\tfrac12$), `dos` is
    $\sum_n L_n(\mu)/\pi N_k$. At `temp_k > 0` each term is averaged over $\varepsilon$ with weight
    $-\partial f/\partial\varepsilon$. No vertex corrections.

    ## Parameters

    | name | type | unit | meaning |
    |---|---|---|---|
    | `model` | `TBModel` or `WannierModel` | | the model; a `WannierModel` enters through its `Ham` (and `SS`, including `.spn` when loaded) matrices only |
    | `params` | dict or None | eV | parameters of a `TBModel`; None for a `WannierModel` |
    | `observables` | str or sequence of str | | from `KUBO_STREDA_OBSERVABLES`: `dos`, `drude`, `ahc`, `hall_vector`, `shc`, `spin_drude` |
    | `efermi` | float or increasing 1D array | eV | chemical potentials $\mu$ |
    | `nk`, `kshift` | 3 ints, 3 floats | | full k mesh and its shift |
    | `eta_ev` | float > 0 | eV | broadening $\eta$ |
    | `temp_k` | float $\geq 0$ | K | temperature |
    | `two_d` | bool | | a single sheet; sheet units |
    | `include_fermi_sea` | bool | | the Hall tensors include the Fermi-sea term |
    | `symmetry`, `symmetry_atol`, `symmetry_abs_tol` | str, float, float | | full-grid symmetry mode (`'auto'`, `'enforce'`, `'project'`, `'raw'`) and tolerances, as in `compute_responses` |

    ## Returns

    `ResponseResult` with `engine='kubo_streda'`, `broadening='lorentzian'`, `used_irred_kpt=False` and `eta_ev` the broadening.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    params = dict(e1=0.2, e2=-0.25, e3=0.0, t1=0.0, t2=0.35, t3=0.0, r1=0.2125, r2=-0.0125,
                  r3=0.0125, r4=0.2125, r5=0.0, r6=0.0125, r7=0.0125, r8=0.0)
    for sea in (False, True):
        res = sr.kubo_streda(model, params, ("ahc", "drude"), nk=(16, 16, 16), kshift=(0.5, 0.5, 0.5),
                             eta_ev=0.05, include_fermi_sea=sea)
        print(f"include_fermi_sea={sea}: sigma_xz = {res.values['ahc'][0, 0, 2]:.2f} S/cm, "
              f"sigma_xx = {res.values['drude'][0, 0, 0]:.0f} S/cm")
    ```

    ## Check

    On the 3-shell RuO$_2$ model (Néel vector along $x$, shifted 32³ mesh, $T = 0$), $\sigma_{xz}$ with
    `include_fermi_sea=True` is 51.7, 56.4 and 56.9 S/cm at $\eta$ = 50, 10 and 2 meV, approaching the clean
    `compute_responses` value 57.0 S/cm, while the Fermi-surface term alone falls to 38.3 S/cm (ours).

    ## Limits

    - A constant, band-independent $\eta$ and bare vertices: no vertex corrections, no skew scattering or
      side jump.
    - Full-grid evaluation only (`used_irred_kpt=False`); on a `WannierModel` only the internal terms (`Ham`, `SS`).
    - The mesh must resolve $\eta$: the spacing times the band velocity must stay below $\eta$.
    - No hotspot warning: a finite $\eta$ is a different quantity, not a cure for an under-resolved mesh.
    """
    names = _names(observables, KUBO_STREDA_OBSERVABLES, "kubo_streda")
    two_d = _bool(two_d, "two_d")
    include_fermi_sea = _bool(include_fermi_sea, "include_fermi_sea")
    if not isinstance(model, (TBModel, WannierModel)):
        raise ValueError("model must be a TBModel or WannierModel")
    sym_cfg = _resolve_symmetry_mode(model, symmetry, use_irred_kpt=False)
    symmetrize = sym_cfg["symmetrize"]
    measure_sym = sym_cfg["measure_sym"]
    enforce_sym = sym_cfg["enforce_sym"]
    ef = _efermi(efermi)
    nk = _nk(nk, two_d)
    kshift = _kshift(kshift)
    eta = _real(eta_ev, "eta_ev", positive=True)
    temp_k = _real(temp_k, "temp_k", minimum=0.0)
    if not (math.isfinite(eta * eta) and eta * eta > 0.0):
        raise ValueError(f"eta_ev = {eta!r}: eta_ev^2 must be a finite positive float64")
    kT = ne.KB_EV * temp_k
    if temp_k > 0.0:
        half = 40.0 * kT
        if not (math.isfinite(half) and half > 0.0):
            raise ValueError(f"temp_k = {temp_k!r}: the thermal window 40 k_B T is not a finite positive float64")
        eta_min = 1e-12 * half
        if eta < eta_min:
            raise ValueError(f"eta_ev = {eta!r} is below the float64 finite-temperature pole-resolution limit "
                             f"1e-12 * 40 k_B T = {eta_min!r} eV at temp_k = {temp_k!r}")
    symmetry_atol = _real(symmetry_atol, "symmetry_atol", minimum=0.0)
    symmetry_abs_tol = _real(symmetry_abs_tol, "symmetry_abs_tol", minimum=0.0)

    want = set(names)
    need_dos = "dos" in want
    need_dis = bool({"drude", "spin_drude"} & want)
    need_hall = bool(set(_HALL) & want)
    need_charge = bool({"drude", "ahc", "hall_vector"} & want)
    need_spin = bool({"shc", "spin_drude"} & want)

    if isinstance(model, TBModel):
        if params is None:
            raise ValueError("params is required for TBModel")
        if not getattr(model, "spinful", True) and need_spin:
            raise ValueError(f"spinless TBModel cannot evaluate spin observables {sorted({'shc', 'spin_drude'} & want)}")
        p = param_vector(model, params)
        if two_d:
            check_plane(model.crystal)
        if symmetrize or enforce_sym:
            _mesh_closure(model.crystal, nk, kshift)
        R, H, tau = hopping_blocks(model, p, two_d=two_d)
        SS_R = None
    else:
        if params is not None:
            raise ValueError("params must be None for WannierModel")
        if need_spin and model.spin_order == "spinless":
            bad = sorted({"shc", "spin_drude"} & want)
            raise ValueError(f"spinless WannierModel cannot evaluate spin observables {bad}")
        if two_d:
            _check_wannier_two_d(model)
        if symmetrize or enforce_sym:
            _mesh_closure(model.crystal, nk, kshift)
        R = np.asarray(model._system.rvec.iRvec, dtype=np.int64)
        H = np.asarray(model._system.get_R_mat("Ham"), dtype=np.complex128)
        tau = np.asarray(model.frac_centres, dtype=np.float64)
        SS_R = np.asarray(model._system.get_R_mat("SS"), dtype=np.complex128) if need_spin else None

    kpts = ne.mesh(nk, kshift)
    nE = len(ef)
    sums = {"dos": np.zeros(nE), "drude": np.zeros((nE, 3, 3)), "ahc": np.zeros((nE, 3, 3)),
            "shc": np.zeros((nE, 3, 3, 3)), "spin_drude": np.zeros((nE, 3, 3, 3))}
    s_acc = {k: np.zeros(nE) for k in ("drude", "ahc", "shc", "spin_drude")} if measure_sym else None

    elec_L = _elec_lattice(model)
    for i0 in range(0, len(kpts), 32):
        E, _, V, S = ne.bloch(R, H, tau, elec_L, kpts[i0:i0 + 32],
                              SS_R=SS_R, need_spin=need_spin)
        for ik in range(len(E)):
            Ek = E[ik]
            n = len(Ek)
            Kdis = np.zeros((nE, n, n)) if need_dis else None
            Khall = np.zeros((nE, n, n)) if need_hall else None
            chunk = max(1, 2**19 // (n * n))
            for ie, mu in enumerate(ef):
                if temp_k == 0.0:
                    dx_all, w_all = (mu - Ek)[None, :], np.ones(1)
                else:
                    dx_all, w_all = _thermal_panels(Ek, mu, kT, eta)
                for q0 in range(0, len(w_all), chunk):
                    dx, wt = dx_all[q0:q0 + chunk], w_all[q0:q0 + chunk]
                    if need_dos or need_dis:
                        lor = eta / (dx * dx + eta * eta)
                        if need_dos:
                            sums["dos"][ie] += wt @ lor.sum(axis=1) / np.pi
                        if need_dis:
                            Kdis[ie] += np.einsum('q,qn,qm->nm', wt, lor, lor) * 2.0
                    if need_hall:
                        Khall[ie] += np.einsum('q,qnm->nm', wt, _hall_kernel(Ek, dx, eta, include_fermi_sea))
            Vk = V[ik]
            if need_charge:
                P = np.einsum('nma,mnb->nmab', Vk, Vk)
                if "drude" in want:
                    sums["drude"] += np.einsum('nmab,enm->eab', P.real, Kdis)
                    if measure_sym:
                        P_n = np.linalg.norm(P.real.reshape(n, n, -1), axis=-1)
                        s_acc["drude"] += np.einsum('nm,enm->e', P_n, np.abs(Kdis))
                if {"ahc", "hall_vector"} & want:
                    sums["ahc"] += np.einsum('nmab,enm->eab', -P.imag, Khall)
                    if measure_sym:
                        P_n = np.linalg.norm(P.imag.reshape(n, n, -1), axis=-1)
                        s_acc["ahc"] += np.einsum('nm,enm->e', P_n, np.abs(Khall))
            if need_spin:
                Sk = S[ik]
                J = 0.5 * (np.einsum('nls,lma->nmas', Sk, Vk) + np.einsum('nla,lms->nmas', Vk, Sk))
                P = -0.5 * np.einsum('nmas,mnb->nmabs', J, Vk)
                if "spin_drude" in want:
                    sums["spin_drude"] += np.einsum('nmabs,enm->eabs', P.real, Kdis)
                    if measure_sym:
                        P_n = np.linalg.norm(P.real.reshape(n, n, -1), axis=-1)
                        s_acc["spin_drude"] += np.einsum('nm,enm->e', P_n, np.abs(Kdis))
                if "shc" in want:
                    sums["shc"] += np.einsum('nmabs,enm->eabs', -P.imag, Khall)
                    if measure_sym:
                        P_n = np.linalg.norm(P.imag.reshape(n, n, -1), axis=-1)
                        s_acc["shc"] += np.einsum('nm,enm->e', P_n, np.abs(Khall))

    volume = abs(np.linalg.det(elec_L))
    C = elementary_charge**2 / (2 * np.pi * hbar * 1e-10 * 100 * volume * len(kpts))
    raw, scales = {}, {}
    for name in names:
        if name == "dos":
            raw[name] = sums["dos"] / len(kpts)
            scales[name] = np.abs(raw[name]) if measure_sym else None
        elif name == "hall_vector":
            A = C * sums["ahc"]
            raw[name] = 0.5 * np.stack([A[:, ne.ALPHA[k], ne.BETA[k]] - A[:, ne.BETA[k], ne.ALPHA[k]]
                                        for k in range(3)], axis=-1)
            scales[name] = (C * s_acc["ahc"] / math.sqrt(2.0)) if measure_sym else None
        else:
            raw[name] = C * sums[name]
            scales[name] = (C * s_acc[name]) if measure_sym else None
    cfg = dict(names=names, two_d=two_d, symmetrize=symmetrize, measure_sym=measure_sym,
               enforce_sym=enforce_sym, symmetry_atol=symmetry_atol, symmetry_abs_tol=symmetry_abs_tol,
               efermi=ef, nk=nk, kshift=kshift, temp_k=temp_k, eta_ev=eta)
    values, violations = _finish(model, raw, scales, names, cfg, raw_available=True)
    return _result(cfg, values, violations, engine="kubo_streda", broadening="lorentzian", tau_fs=None,
                   degen_thresh=None, include_fermi_sea=include_fermi_sea, used_irred_kpt=False)


# ------------------------------------------------------------------ Iterative k-mesh convergence
def _is_235_smooth(n: int) -> bool:
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def _next_235_smooth(n: int, *, multiple_of: int = 1) -> int:
    k = max(1, int(n))
    if multiple_of > 1:
        rem = k % multiple_of
        if rem:
            k += multiple_of - rem
    while not _is_235_smooth(k):
        k += multiple_of
    return k


def _component_needs_mult6(comp: list[int], k_ops: list[np.ndarray]) -> bool:
    """True when a symmetry-tied axis component has a 3-fold/6-fold or non-signed-permutation operation."""
    if len(comp) < 2:
        return False
    eye = np.eye(len(comp), dtype=int)
    for M in k_ops:
        sub = np.rint(M[np.ix_(comp, comp)]).astype(int)
        nz = np.abs(sub) > 0
        is_signed_perm = bool(
            np.all(nz.sum(axis=0) == 1)
            and np.all(nz.sum(axis=1) == 1)
            and np.all(np.abs(sub[nz]) == 1)
        )
        if not is_signed_perm:
            return True
        sub2 = sub @ sub
        if not np.array_equal(sub2, eye):
            sub6 = sub2 @ sub2 @ sub2
            if np.array_equal(sub6, eye):
                return True
    return False


def _symmetry_closed_nk(
    crystal: PreparedCrystal,
    dk_inv_a: float,
    *,
    two_d: bool = False,
    kshift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    min_nk: int = 4,
) -> tuple[int, int, int]:
    """Build a symmetry-closed, {2, 3, 5}-smooth uniform k-mesh from a target spacing `dk_inv_a` (A^-1)."""
    if not isinstance(crystal, PreparedCrystal):
        raise ValueError(f"crystal must be a PreparedCrystal, got {type(crystal).__name__}")
    dk_inv_a = _real(dk_inv_a, "dk_inv_a", positive=True)
    two_d = _bool(two_d, "two_d")
    kshift = _kshift(kshift)
    if not _is_int(min_nk) or int(min_nk) < 1:
        raise ValueError(f"min_nk must be a positive int (no bool or float), got {min_nk!r}")
    min_nk = int(min_nk)
    if two_d:
        check_plane(crystal)

    L = np.asarray(crystal.lattice, dtype=np.float64)
    B = 2.0 * math.pi * np.linalg.inv(L).T
    b_len = np.linalg.norm(B, axis=1)
    raw = [max(min_nk, int(math.ceil(float(b_len[j]) / dk_inv_a))) for j in range(3)]
    if two_d:
        raw[2] = 1

    active_axes = (0, 1) if two_d else (0, 1, 2)
    parent = {i: i for i in active_axes}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    k_ops = _k_space_ops(crystal)
    for M in k_ops:
        for i in active_axes:
            for j in active_axes:
                if i != j and abs(M[i, j]) > 1e-9:
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[ri] = rj

    comps: dict[int, list[int]] = {}
    for i in active_axes:
        comps.setdefault(_find(i), []).append(i)

    nk_list = [1, 1, 1]
    for comp in comps.values():
        base_count = max(raw[i] for i in comp)
        mult = 6 if _component_needs_mult6(comp, k_ops) else 1
        count = _next_235_smooth(base_count, multiple_of=mult)
        for i in comp:
            nk_list[i] = count

    nk = (nk_list[0], nk_list[1], 1 if two_d else nk_list[2])
    _mesh_closure(crystal, nk, kshift)
    return nk


def _parse_atol(atol: float | Mapping[str, float]) -> float | dict[str, float]:
    if isinstance(atol, Mapping):
        out = {}
        for k, v in atol.items():
            if not isinstance(k, str) or k not in TENSOR_REGISTRY:
                raise ValueError(f"unknown observable {k!r} in atol; known: {tuple(TENSOR_REGISTRY)}")
            out[k] = _real(v, f"atol[{k!r}]", minimum=0.0)
        return out
    return _real(atol, "atol", minimum=0.0)


def _result_diagnostics(res: ResponseResult) -> dict[str, bool]:
    diag = getattr(res, "_diagnostics", None)
    if not isinstance(diag, Mapping):
        return {"broadening_underresolved": False, "hotspot_dominated": False}
    return {
        "broadening_underresolved": bool(diag.get("broadening_underresolved", False)),
        "hotspot_dominated": bool(diag.get("hotspot_dominated", False)),
    }


def _validate_eval_result(
    res: object,
    expected_nk: tuple[int, int, int],
    expected_two_d: bool,
    expected_kshift: tuple[float, float, float],
    prev: ResponseResult | None = None,
) -> ResponseResult:
    if not isinstance(res, ResponseResult):
        raise ValueError(f"evaluate(nk) must return a ResponseResult, got {type(res).__name__}")
    if tuple(res.nk) != expected_nk:
        raise ValueError(
            f"evaluate(nk) returned ResponseResult with nk={res.nk!r}, expected {expected_nk!r}; "
            "make sure evaluate forwards nk"
        )
    if bool(res.two_d) != expected_two_d:
        raise ValueError(
            f"evaluate(nk) returned ResponseResult with two_d={res.two_d!r}, expected {expected_two_d!r}; "
            "make sure evaluate forwards two_d"
        )
    if not np.allclose(
        np.asarray(res.kshift, dtype=np.float64),
        np.asarray(expected_kshift, dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            f"evaluate(nk) returned ResponseResult with kshift={res.kshift!r}, expected {expected_kshift!r}; "
            "make sure evaluate forwards kshift"
        )
    if prev is not None:
        if set(res.values) != set(prev.values):
            raise ValueError(
                f"evaluate(nk) returned inconsistent observables {sorted(res.values)} vs {sorted(prev.values)}"
            )
        if res.efermi.shape != prev.efermi.shape or not np.allclose(res.efermi, prev.efermi, rtol=0.0, atol=1e-12):
            raise ValueError("evaluate(nk) returned inconsistent efermi grids across refinements")
    return res


def _compare_step(
    res_prev: ResponseResult,
    res_curr: ResponseResult,
    *,
    rtol: float,
    atol_cfg: float | dict[str, float],
) -> tuple[bool, dict[str, float]]:
    all_passed = True
    rel_change: dict[str, float] = {}
    for obs in res_curr.values:
        T1 = np.asarray(res_curr.values[obs], dtype=np.float64)
        T0 = np.asarray(res_prev.values[obs], dtype=np.float64)
        atol_obs = atol_cfg.get(obs, 0.0) if isinstance(atol_cfg, dict) else atol_cfg
        if T1.size == 0 and T0.size == 0:
            rel_change[obs] = 0.0
            continue
        if not (np.all(np.isfinite(T1)) and np.all(np.isfinite(T0))):
            rel_change[obs] = float("inf")
            all_passed = False
            continue
        scale_obs = max(float(np.max(np.abs(T1))), float(np.max(np.abs(T0))))
        if scale_obs == 0.0:
            rel_change[obs] = 0.0
            continue
        nE = T1.shape[0]
        t1_2d = T1.reshape(nE, -1)
        t0_2d = T0.reshape(nE, -1)
        diff_e = np.max(np.abs(t1_2d - t0_2d), axis=1)
        mag_e = np.maximum(np.max(np.abs(t1_2d), axis=1), np.max(np.abs(t0_2d), axis=1))
        ref_e = np.maximum(mag_e, 1e-2 * scale_obs)
        denom_e = atol_obs + rtol * ref_e
        passed_obs = bool(np.all(diff_e <= denom_e))
        rel_change[obs] = float(np.max(diff_e / ref_e))
        if not passed_obs:
            all_passed = False
    return all_passed, rel_change


def converge_kmesh(
    evaluate,
    crystal: PreparedCrystal,
    *,
    dk_inv_a: float = 0.15,
    nk0: tuple[int, int, int] | None = None,
    two_d: bool = False,
    kshift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rtol: float = 1e-2,
    atol: float | Mapping[str, float] = 0.0,
    max_kpoints: int = 200_000,
) -> ConvergenceResult:
    r"""Iteratively double a symmetry-closed uniform k-mesh until every observable converges.

    Builds a symmetry-closed, `{2, 3, 5}`-smooth initial mesh `nk0` from `dk_inv_a` (unless `nk0` is
    supplied), calls `evaluate(nk)` at `nk0`, `2*nk0`, `4*nk0`, ... while the total k-point count stays
    within `max_kpoints`, and stops once every observable satisfies a per-observable, scale-aware
    tolerance and no broadening or hotspot diagnostic remains active.

    ## Parameters

    | name | type | meaning |
    |---|---|---|
    | `evaluate` | callable `nk -> ResponseResult` | wraps `compute_responses(..., nk=nk)` or `kubo_streda(..., nk=nk)`; must forward `nk`, `two_d`, and `kshift` |
    | `crystal` | `PreparedCrystal` | crystal whose magnetic point group and lattice determine the base mesh and symmetry closure |
    | `dk_inv_a` | float > 0 | target reciprocal spacing in $\text{\AA}^{-1}$ when `nk0` is None |
    | `nk0` | 3 ints or None | explicit starting mesh (validated against `two_d` and magnetic point-group closure) |
    | `two_d` | bool | keep `nk[2] == 1` across all refinements |
    | `kshift` | 3 floats in [0, 1) | expected mesh shift (validated for symmetry closure up front) |
    | `rtol` | float > 0 | relative convergence tolerance per observable |
    | `atol` | float $\geq 0$ or dict | absolute convergence tolerance (scalar or per-observable mapping over `TENSOR_REGISTRY`) |
    | `max_kpoints` | int $\geq 1$ | maximum k-point count allowed (including the starting mesh `nk0`) |

    ## Returns

    `ConvergenceResult` with the final `ResponseResult`, `converged`, full `history`, per-observable
    `rel_change`, and termination `reason` (`'converged'`, `'max_kpoints'`, `'broadening'`, or `'hotspot'`).
    """
    if not callable(evaluate):
        raise ValueError(f"evaluate must be callable, got {type(evaluate).__name__}")
    if not isinstance(crystal, PreparedCrystal):
        raise ValueError(f"crystal must be a PreparedCrystal, got {type(crystal).__name__}")
    dk_inv_a = _real(dk_inv_a, "dk_inv_a", positive=True)
    two_d = _bool(two_d, "two_d")
    kshift = _kshift(kshift)
    rtol = _real(rtol, "rtol", positive=True)
    atol_cfg = _parse_atol(atol)
    if not _is_int(max_kpoints) or int(max_kpoints) < 1:
        raise ValueError(f"max_kpoints must be a positive int (no bool or float), got {max_kpoints!r}")
    max_kpoints = int(max_kpoints)
    if two_d:
        check_plane(crystal)

    if nk0 is None:
        nk = _symmetry_closed_nk(crystal, dk_inv_a, two_d=two_d, kshift=kshift)
    else:
        nk = _nk(nk0, two_d)
        _mesh_closure(crystal, nk, kshift)
    n_init = nk[0] * nk[1] * nk[2]
    if n_init > max_kpoints:
        raise ValueError(
            f"starting mesh nk0={nk} has {n_init} k-points > max_kpoints={max_kpoints}; "
            "increase max_kpoints or pass a coarser nk0 / larger dk_inv_a"
        )

    history: list[ResponseResult] = []
    res_curr = _validate_eval_result(evaluate(nk), nk, two_d, kshift)
    history.append(res_curr)
    rel_change: dict[str, float] = {obs: float("inf") for obs in res_curr.values}
    passed_all = False

    while True:
        nk_next = (2 * nk[0], 2 * nk[1], 1 if two_d else 2 * nk[2])
        if nk_next[0] * nk_next[1] * nk_next[2] > max_kpoints:
            break
        nk = nk_next
        res_prev = res_curr
        res_curr = _validate_eval_result(evaluate(nk), nk, two_d, kshift, prev=res_prev)
        history.append(res_curr)
        passed_all, rel_change = _compare_step(res_prev, res_curr, rtol=rtol, atol_cfg=atol_cfg)
        diag = _result_diagnostics(res_curr)
        if passed_all and not diag["broadening_underresolved"] and not diag["hotspot_dominated"]:
            return ConvergenceResult(
                result=res_curr,
                converged=True,
                history=tuple(history),
                rel_change=rel_change,
                reason="converged",
            )

    diag = _result_diagnostics(res_curr)
    if passed_all and diag["broadening_underresolved"]:
        reason = "broadening"
    elif passed_all and diag["hotspot_dominated"]:
        reason = "hotspot"
    else:
        reason = "max_kpoints"
    return ConvergenceResult(
        result=res_curr,
        converged=False,
        history=tuple(history),
        rel_change=rel_change,
        reason=reason,
    )
