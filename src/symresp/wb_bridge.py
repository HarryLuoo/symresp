"""WannierBerri 26.11 bridge: `TBModel` -> `System_R`, `WannierModel`, and `load_wannier90`.

`to_wannierberri` converts a `TBModel` (at fixed `params`) or a `WannierModel` into a
`wannierberri.system.System_R` in memory with the deduplicated magnetic point group of
`crystal.mtb_ops`. `WannierModel` wraps a fixed real-space `System_R` with explicit `spin_order`,
lattice/Hermiticity validation, and deterministic `band_symmetry_defect`. `load_wannier90`
delegates `.chk`/`.eig`/`.mmn`, `_tb.dat`, and `_hr.dat[.xz]` loading to WannierBerri 26.11 inside
`wb_context`, under a lock, in a temporary working directory, so the caller's directory never
receives `wannierberri.{log,out}` (the lock serializes cooperating calls rather than shielding
unrelated threads that perform relative-path I/O while process-wide CWD is temporarily changed).
"""
from __future__ import annotations

import contextlib
import copy
import io
import itertools
import logging
import lzma
import math
import os
import re
import tempfile
import threading
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from pymatgen.core import Element, Lattice

from .crystal import PreparedCrystal
from .symmetry_tensors import _check_bool, _check_real, cartesian_ops
from .tb import TBModel, _bloch, _eval_blocks, _is_real, _kpoints, _numeric_array, param_vector

_WB_LOCK = threading.RLock()
_ELEMENT_SYMBOLS_LOWER = frozenset(el.symbol.lower() for el in Element)
_ELEMENT_2LETTER_LOWER = frozenset(s for s in _ELEMENT_SYMBOLS_LOWER if len(s) == 2)
ZERO_BLOCK = 1e-12        # eV; a block at R_z != 0 above this breaks a 2D slab
PLANE_TOL = 1e-9
SPIN_PAIR_ATOL = 0.05     # A; max unwrapped Cartesian separation when synthesizing Pauli SS
SPIN_ORDERS = ("interlaced", "blocked", "spn", "spinless")
W90_FORMATS = ("auto", "w90", "tb", "hr")
W90_SKIPPABLE = frozenset(("mmn", "spn", "uHu", "uIu", "sHu", "sIu"))
_SPIN_AUX_KEYS = ("SH", "SR", "SHR", "SA", "SHA")
_W90_SUFFIXES = ("_hr.dat.xz", "_hr.dat", "_tb.dat", "_centres.xyz", ".chk", ".eig", ".mmn", ".nnkp", ".win")
_MR_TO_ORB = {
    (0, 1): "s",
    (1, 1): "pz", (1, 2): "px", (1, 3): "py",
    (2, 1): "dz2", (2, 2): "dxz", (2, 3): "dyz", (2, 4): "dx2-y2", (2, 5): "dxy",
}
_WIN_ORB_TOKENS = {
    "s": [(0, 1, "s")], "l=0": [(0, 1, "s")],
    "p": [(1, 1, "pz"), (1, 2, "px"), (1, 3, "py")], "l=1": [(1, 1, "pz"), (1, 2, "px"), (1, 3, "py")],
    "pz": [(1, 1, "pz")], "px": [(1, 2, "px")], "py": [(1, 3, "py")],
    "d": [(2, 1, "dz2"), (2, 2, "dxz"), (2, 3, "dyz"), (2, 4, "dx2-y2"), (2, 5, "dxy")],
    "l=2": [(2, 1, "dz2"), (2, 2, "dxz"), (2, 3, "dyz"), (2, 4, "dx2-y2"), (2, 5, "dxy")],
    "dz2": [(2, 1, "dz2")], "dxz": [(2, 2, "dxz")], "dyz": [(2, 3, "dyz")],
    "dx2-y2": [(2, 4, "dx2-y2")], "dx2y2": [(2, 4, "dx2-y2")], "dxy": [(2, 5, "dxy")],
}
_DEFECT_KPTS = np.array((
    (0.113, 0.271, 0.389),
    (0.197, 0.053, 0.431),
    (0.317, 0.419, 0.083),
    (0.071, 0.359, 0.227),
    (0.443, 0.163, 0.293),
), dtype=np.float64)


def _close_new_handlers(logger: logging.Logger, saved_ids: set[int]) -> None:
    for h in list(logger.handlers):
        if id(h) not in saved_ids:
            with contextlib.suppress(Exception):
                h.close()


@contextlib.contextmanager
def wb_context():
    """Import (once) and use `wannierberri` inside a private temporary working directory, closing all
    transient log handlers and reader file descriptors before the temporary directory exits."""
    with _WB_LOCK:
        cwd = os.getcwd()
        logger = logging.getLogger("wannierberri")
        handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
        saved_ids = {id(h) for h in handlers}
        opened_files: list = []
        patched_fortio: list[tuple[object, str, object]] = []
        patched_opens: list[tuple[object, bool, object]] = []
        with tempfile.TemporaryDirectory(prefix="symresp-wb-") as tmp:
            os.chdir(tmp)
            try:
                logger.setLevel(logging.CRITICAL)
                logger.propagate = False
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    import wannierberri as wb
                    import fortio as _fortio_pkg
                    import wannierberri.w90files.fortio as _wb_fortio
                    import wannierberri.w90files.chk as _wb_chk
                    import wannierberri.w90files.spn as _wb_spn
                    import wannierberri.w90files.xxu as _wb_xxu
                    import wannierberri.system.system_hr as _wb_shr
                    import wannierberri.system.system_tb as _wb_stb

                _close_new_handlers(logger, saved_ids)
                wb.logging.set_no_logging()
                logger.setLevel(logging.CRITICAL)
                logger.propagate = False

                orig_ffr = _wb_fortio.FortranFileR

                class _TrackedFortranFileR(orig_ffr):
                    def __init__(self, filename):
                        try:
                            _fortio_pkg.FortranFile.__init__(
                                self, filename, mode="r", header_dtype="uint32", auto_endian=True, check_file=True
                            )
                        except ValueError:
                            fp0 = getattr(self, "_fp", None)
                            if fp0 is not None:
                                with contextlib.suppress(Exception):
                                    fp0.close()
                            _fortio_pkg.FortranFile.__init__(
                                self, filename, mode="r", header_dtype="int32", auto_endian=True, check_file=True
                            )
                        finally:
                            opened_files.append(self)

                for mod in (_wb_fortio, _wb_chk):
                    if hasattr(mod, "FortranFileR"):
                        patched_fortio.append((mod, "FortranFileR", getattr(mod, "FortranFileR")))
                        setattr(mod, "FortranFileR", _TrackedFortranFileR)

                builtin_open = open

                def _tracked_open(*args, **kwargs):
                    fh = builtin_open(*args, **kwargs)
                    opened_files.append(fh)
                    return fh

                for mod in (_wb_spn, _wb_xxu, _wb_shr, _wb_stb):
                    had = "open" in mod.__dict__
                    prev = mod.__dict__.get("open")
                    patched_opens.append((mod, had, prev))
                    mod.__dict__["open"] = _tracked_open

                yield wb
            finally:
                for mod, attr, orig in reversed(patched_fortio):
                    setattr(mod, attr, orig)
                for mod, had, prev in reversed(patched_opens):
                    if had:
                        mod.__dict__["open"] = prev
                    else:
                        mod.__dict__.pop("open", None)
                for fh in reversed(opened_files):
                    with contextlib.suppress(Exception):
                        fh.close()
                    fp = getattr(fh, "_fp", None)
                    if fp is not None:
                        with contextlib.suppress(Exception):
                            fp.close()
                _close_new_handlers(logger, saved_ids)
                logger.handlers[:] = handlers          # the caller's handlers, level and propagation
                logger.setLevel(level)
                logger.propagate = propagate
                os.chdir(cwd)


# ------------------------------------------------------------------ validation
def check_plane(crystal):
    """The layer plane (a1, a2) must be preserved by every operation, and have nonzero area."""
    L = np.asarray(crystal.lattice, float)
    if np.linalg.norm(np.cross(L[0], L[1])) <= 1e-10:
        raise ValueError("two_d: the cell area |a1 x a2| is zero")
    for label, W, _, _ in crystal.mtb_ops:
        W = np.array([[float(x) for x in row] for row in W])
        if (max(np.abs(W[2, :2]).max(), np.abs(W[:2, 2]).max()) > PLANE_TOL
                or abs(abs(W[2, 2]) - 1) > PLANE_TOL):
            raise ValueError(f"two_d: operation {label!r} does not preserve the layer plane")


def check_model(model):
    """Lattice, basis layout, R vectors and sparse COO entries of `model`, checked before any contraction.

    Returns the integer lattice vectors R (nR, 3).
    """
    L = np.asarray(model.crystal.lattice)
    if (L.dtype == object or np.iscomplexobj(L) or not np.issubdtype(L.dtype, np.number) or L.shape != (3, 3)
            or not np.all(np.isfinite(L)) or abs(np.linalg.det(L.astype(float))) <= 1e-12):
        raise ValueError("crystal.lattice must be a finite real (3, 3) array with |det| > 1e-12")
    spinful = _check_bool(getattr(model, "spinful", True), "model.spinful")
    n = model.num_wann
    if spinful:
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2 or n % 2:
            raise ValueError(f"model.num_wann must be an even positive int, got {n!r}")
    else:
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"model.num_wann must be a positive int, got {n!r}")
    n = int(n)
    labels = model.orbital_labels
    if (isinstance(labels, (str, bytes)) or not isinstance(labels, (Sequence, np.ndarray))
            or getattr(labels, "ndim", 1) != 1 or len(labels) != n):
        raise ValueError(f"model.orbital_labels must hold {n} labels")
    if spinful:
        for j in range(0, n, 2):
            up, dn = labels[j], labels[j + 1]
            if (not isinstance(up, str) or not isinstance(dn, str) or not up.endswith("up") or not dn.endswith("dn")
                    or up[:-2] != dn[:-2]):
                raise ValueError(f"model.orbital_labels must interlace spin pairs (stem+'up', stem+'dn'), "
                                 f"got {up!r}, {dn!r} at {j}, {j + 1}")
    else:
        for j, lbl in enumerate(labels):
            if not isinstance(lbl, str) or not lbl.strip():
                raise ValueError(f"model.orbital_labels[{j}] must be a non-empty string, got {lbl!r}")
    tau = np.asarray(model.frac_centres)
    if (tau.dtype == object or np.iscomplexobj(tau) or not np.issubdtype(tau.dtype, np.number)
            or tau.dtype == bool or tau.shape != (n, 3) or not np.all(np.isfinite(tau))):
        raise ValueError(f"model.frac_centres must be a finite real ({n}, 3) array")
    if spinful and np.abs(tau[0::2] - tau[1::2]).max() > 1e-9:
        raise ValueError("model.frac_centres must agree within each spin pair")
    R = np.asarray(model._R)
    if R.dtype == object or np.iscomplexobj(R) or not np.issubdtype(R.dtype, np.number) or R.dtype == bool:
        raise ValueError("model._R must be a real numeric array")
    if R.ndim != 2 or R.shape[1] != 3:
        raise ValueError(f"model._R must have shape (nR, 3), got {R.shape}")
    R = R.astype(np.float64)
    if not np.all(np.isfinite(R)):
        raise ValueError("model._R holds non-finite lattice vectors")
    if np.abs(R - np.rint(R)).max(initial=0.0) > 1e-9:
        raise ValueError("model._R holds non-integer lattice vectors")
    if np.abs(R).max(initial=0.0) >= 2.0**52:
        raise ValueError("model._R holds lattice vectors too large to represent exactly")
    coo = getattr(model, "_coo", None)
    if not isinstance(coo, tuple) or len(coo) != 5:
        raise ValueError("model._coo must be a 5-tuple (r, p, m, q, v)")
    r_idx, p_idx, m_idx, q_idx, v_arr = (np.asarray(x) for x in coo)
    P = len(model.param_names)
    nR = len(R)
    for nm, arr, upper in (("r", r_idx, nR), ("p", p_idx, P), ("m", m_idx, n), ("q", q_idx, n)):
        if (arr.ndim != 1 or arr.dtype == object or arr.dtype == bool
                or not np.issubdtype(arr.dtype, np.integer)):
            raise ValueError(f"model._coo[{nm}] must be a 1-D integer array")
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= upper):
            raise ValueError(f"model._coo[{nm}] index out of bounds [0, {upper})")
    if (v_arr.ndim != 1 or v_arr.dtype == object or v_arr.dtype == bool
            or not np.issubdtype(v_arr.dtype, np.number) or not np.all(np.isfinite(v_arr))):
        raise ValueError("model._coo[v] must be a finite 1-D numeric array")
    nnz = len(v_arr)
    if any(len(arr) != nnz for arr in (r_idx, p_idx, m_idx, q_idx)):
        raise ValueError("model._coo arrays must have equal length")
    return np.rint(R).astype(np.int64)


def unwrap_slab(R, blocks, tau, *, spinful: bool = True):
    """Shift sites by whole cells along a3 so that every nonzero hopping of a single sheet has R_z = 0.

    Each spin pair (when `spinful=True`) or orbital (when `spinful=False`) gets an integer s_j with
    s_n - s_m = -R_z on every entry |t_mn(R)| > ZERO_BLOCK, solved on each connected component of the
    hopping graph (its first group keeps s = 0). Then tau'_m = tau_m - (0, 0, s_m) and
    R' = R + (0, 0, s_n - s_m), so R' + tau'_n - tau'_m = R + tau_n - tau_m.
    Raises when no such shifts exist (hopping between periodic layers, or a site coupled to its own
    image at R_z != 0) or when any connected component, moved or not, spans 0.5 or more of a3.
    Returns (R', blocks', tau'); unchanged inputs when no site needs a shift.
    """
    n = blocks.shape[1]
    stride = 2 if spinful else 1
    ngroup = n // stride
    big = np.abs(blocks) > ZERO_BLOCK                       # (nR, n, n)
    adj = [[] for _ in range(ngroup)]                       # group -> [(other group, s_other - s_self)]
    for r, m, q in zip(*np.nonzero(big)):
        dz = -int(R[r, 2])
        adj[m // stride].append((q // stride, dz))
        adj[q // stride].append((m // stride, -dz))
    s = np.zeros(ngroup, np.int64)
    comp = np.full(ngroup, -1)
    for root in range(ngroup):
        if comp[root] >= 0:
            continue
        comp[root] = root
        stack = [root]
        while stack:
            a = stack.pop()
            for b, dz in adj[a]:
                if comp[b] < 0:
                    comp[b], s[b] = root, s[a] + dz
                    stack.append(b)
                elif s[b] != s[a] + dz:
                    raise ValueError("two_d: nonzero hoppings at R_z != 0 couple periodic layers "
                                     f"(sites {stride * a} and {stride * b}); this is not a single 2D sheet")
    so = np.repeat(s, stride)                               # per orbital
    tz = tau[:, 2] - so
    for c in np.unique(comp):                               # every component, moved or not
        z = tz[np.repeat(comp == c, stride)]
        if z.max() - z.min() >= 0.5:
            raise ValueError(f"two_d: the unwrapped sheet spans {z.max() - z.min():.3f} of a3 (>= 0.5); "
                             "this is not a single 2D sheet")
    if not np.any(s != 0):
        return R, blocks, tau
    dzs = so[None, :] - so[:, None]                         # R'_z - R_z of entry (m, n)
    out = {}
    for Ri, B in zip(R, blocks):
        for d in np.unique(dzs):
            mask = dzs == d
            key = (int(Ri[0]), int(Ri[1]), int(Ri[2] + d))
            out.setdefault(key, np.zeros((n, n), complex))[mask] += B[mask]
    keys = list(out)
    tau_eff = np.array(tau, float)
    tau_eff[:, 2] = tz
    return np.array(keys, np.int64).reshape(-1, 3), np.array([out[k] for k in keys]), tau_eff


def hopping_blocks(model, p, *, two_d=False, hermitize_tol=1e-10):
    """Integer R (nR, 3), Hermitian blocks H(R) (nR, n, n), padded with -R and R = 0, and the centres tau.

    `tau` is `model.frac_centres`, or for `two_d=True` the unwrapped centres of `unwrap_slab`.
    """
    R = check_model(model)
    blocks = _eval_blocks(model, p)
    if not np.all(np.isfinite(blocks)):
        raise ValueError("the hopping blocks are not finite")
    tau = np.array(model.frac_centres, float)
    if two_d:                                       # raw blocks, before Hermitian partner averaging
        R, blocks, tau = unwrap_slab(R, blocks, tau, spinful=bool(getattr(model, "spinful", True)))
        bad = [tuple(int(x) for x in Ri) for Ri, B in zip(R, blocks) if Ri[2] != 0 and np.abs(B).max() > ZERO_BLOCK]
        if bad:
            raise ValueError(f"two_d: hopping blocks at R_z != 0 are nonzero, e.g. R = {bad[0]}")
    n = int(model.num_wann)
    worst, H = _hermitian_defect(R, blocks)
    if worst > hermitize_tol:
        raise ValueError(f"the hopping blocks are not Hermitian: max |H(-R) - H(R)^dagger| = {worst:.3e} "
                         f"> hermitize_tol = {hermitize_tol:.3e}")
    zero = np.zeros((n, n), complex)
    for Ri in list(H) + [(0, 0, 0)]:
        H.setdefault(tuple(-x for x in Ri), zero.copy())
    keys = sorted(H)
    Hs = {Ri: 0.5 * (H[Ri] + H[tuple(-x for x in Ri)].conj().T) for Ri in keys}
    if two_d:
        keys = [Ri for Ri in keys if Ri[2] == 0]
    return np.array(keys, dtype=int).reshape(-1, 3), np.array([Hs[Ri] for Ri in keys]), tau


def point_group(wb, crystal):
    from wannierberri.symmetry.point_symmetry import PointGroup, PointSymmetry
    ops = [PointSymmetry(Q, TR=anti) for Q, anti in cartesian_ops(crystal)]
    return PointGroup(ops, real_lattice=np.asarray(crystal.lattice, float))


def _build_system_r(
    wb,
    lattice,
    iRvec,
    H_R,
    frac_centres,
    *,
    spinor: bool,
    periodic,
    AA_R=None,
    SS_R=None,
    spin_interlaced: bool = False,
):
    """Construct a WannierBerri `System_R` from real-space arrays; call inside `wb_context`."""
    from wannierberri.fourier.rvectors import Rvectors
    L = np.array(lattice, dtype=np.float64, copy=True)
    tau = np.array(frac_centres, dtype=np.float64, copy=True)
    iR = np.array(iRvec, dtype=np.int64, copy=True)
    H = np.array(H_R, dtype=np.complex128, copy=True)
    system = wb.System_R(
        force_internal_terms_only=(AA_R is None),
        silent=True,
        spinor=spinor,
        periodic=periodic,
    )
    system.real_lattice = L
    system.num_wann = int(H.shape[1])
    system.set_wannier_centers(wannier_centers_red=tau)
    system.rvec = Rvectors(lattice=L, iRvec=iR, shifts_left_red=tau)
    system.set_R_mat("Ham", H)
    if AA_R is not None:
        system.set_R_mat("AA", np.array(AA_R, dtype=np.complex128, copy=True))
    if SS_R is not None:
        system.set_R_mat("SS", np.array(SS_R, dtype=np.complex128, copy=True))
    if spin_interlaced:
        system.set_spin_interlaced()
    return system


def build_system(wb, model, R, H, tau, two_d):
    """`System_R` from validated blocks and centres `tau`; call inside `wb_context`."""
    spinful = bool(getattr(model, "spinful", True))
    system = _build_system_r(
        wb,
        model.crystal.lattice,
        R,
        H,
        tau,
        spinor=spinful,
        periodic=[True, True, not two_d],
        spin_interlaced=spinful,
    )
    system.check_periodic(warn=False)
    system.pointgroup = point_group(wb, model.crystal)
    return system


def _k_space_ops(crystal: PreparedCrystal) -> list[np.ndarray]:
    """Deduplicated fractional k-space operations M_g = (-1)^anti W_g^{-T}."""
    ops, seen = [], set()
    for _, W, _, anti in crystal.mtb_ops:
        W_arr = np.array([[float(x) for x in row] for row in W], dtype=np.float64)
        M = (-1.0 if anti else 1.0) * np.linalg.inv(W_arr).T
        key = tuple(np.round(M, 9).ravel() + 0.0)
        if key not in seen:
            seen.add(key)
            ops.append(M)
    return ops


def _band_symmetry_defect(iRvec: np.ndarray, H_R: np.ndarray, crystal: PreparedCrystal) -> float:
    """max_{k in _DEFECT_KPTS, g} ||sort(E(k)) - sort(E(M_g k))||_inf in eV."""
    def _eval(kpts: np.ndarray) -> np.ndarray:
        Hk = _bloch(kpts, iRvec, H_R)
        Hk = 0.5 * (Hk + np.conj(np.swapaxes(Hk, 1, 2)))
        return np.linalg.eigvalsh(Hk)

    E0 = _eval(_DEFECT_KPTS)
    worst = 0.0
    for M in _k_space_ops(crystal):
        E1 = _eval(_DEFECT_KPTS @ M.T)
        worst = max(worst, float(np.max(np.abs(E0 - E1))))
    return worst


class _MissingProjectionsError(ValueError):
    """Raised when a .win or .nnkp file lacks a projections block (silent skip for synthetic spin check)."""


def _f90_float(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


def _kramers_tr_defect(H_R: np.ndarray, pairs: list[tuple[int, int]], h_scale: float) -> float:
    """max_R ||U H(R)* U^T - H(R)||_max / h_scale where U acts as i*sigma_y on each (u, d) pair."""
    n = H_R.shape[1]
    perm = np.empty(n, dtype=np.int64)
    sgn = np.empty(n, dtype=np.float64)
    for u, d in pairs:
        perm[u], perm[d] = d, u
        sgn[u], sgn[d] = 1.0, -1.0
    sign_mat = sgn[None, :, None] * sgn[None, None, :]
    worst = 0.0
    step = max(1, (32 * 1024 * 1024) // max(1, n * n * 16))
    for i0 in range(0, len(H_R), step):
        blk = H_R[i0:i0 + step]
        tr_blk = sign_mat * blk.conj()[:, perm, :][:, :, perm]
        diff = float(np.max(np.abs(tr_blk - blk)))
        if diff > worst:
            worst = diff
    return worst / h_scale


def _records_in_wf_order(
    records: list[tuple[np.ndarray, str, str]],
    spin_order: str,
    L: np.ndarray,
) -> list[tuple[np.ndarray, str, str]]:
    """Map .win/.nnkp projection records into Wannier-function order for `spin_order`."""
    n = len(records)
    if spin_order != "blocked":
        return list(records)
    if n % 2 != 0:
        raise ValueError(f"spin_order='blocked' requires even num_wann, got {n}")
    M = n // 2
    is_interlaced = all(records[2 * i][2] == "up" and records[2 * i + 1][2] == "dn" for i in range(M))
    is_blocked = all(r[2] == "up" for r in records[:M]) and all(r[2] == "dn" for r in records[M:])
    if is_interlaced:
        ordered = records[0::2] + records[1::2]
    elif is_blocked:
        ordered = list(records)
    else:
        raise ValueError(
            "spin_order='blocked' requires interlaced or blocked (up, dn) projection metadata, "
            "got mixed spin tags"
        )
    for i in range(M):
        fu, ou, su = ordered[i]
        fd, od, sd = ordered[i + M]
        d_site = np.mod(fu - fd + 0.5, 1.0) - 0.5
        if su != "up" or sd != "dn" or ou != od or float(np.linalg.norm(d_site @ L)) > 1e-3:
            raise ValueError(
                f"spin_order='blocked' conflicts with Wannier90 projection metadata at pair ({i}, {i + M}): "
                f"got ({ou}, {su}) and ({od}, {sd})"
            )
    return ordered


def _check_spn_spin_signs(
    wm: "WannierModel",
    records: list[tuple[np.ndarray, str, str]],
) -> None:
    """When ab-initio SS is present, check projection spin tags against sign(Re SS[R=0][w, w, z])."""
    if not wm._ab_initio_spn or not wm._system.has_R_mat("SS"):
        return
    r0 = np.flatnonzero((wm._iRvec[:, 0] == 0) & (wm._iRvec[:, 1] == 0) & (wm._iRvec[:, 2] == 0))
    if len(r0) == 0:
        return
    SS0 = np.asarray(wm._system.get_R_mat("SS"))[int(r0[0])]
    sz = np.real(np.diag(SS0[:, :, 2]))
    nz = np.flatnonzero(np.abs(sz) > 0.1)
    if len(nz) == 0:
        return
    n = len(records)
    tags = np.array([1.0 if sp == "up" else -1.0 for _, _, sp in records], dtype=np.float64)
    mismatch_decl = int(np.sum(tags[nz] * sz[nz] < 0.0))
    mismatch_alt = len(nz)
    if n >= 4 and n % 2 == 0:
        M = n // 2
        if wm._spin_order == "blocked":
            tags_alt = np.empty(n, dtype=np.float64)
            tags_alt[0::2] = tags[:M]
            tags_alt[1::2] = tags[M:]
        else:
            tags_alt = np.concatenate((tags[0::2], tags[1::2]))
        mismatch_alt = int(np.sum(tags_alt[nz] * sz[nz] < 0.0))
    if (mismatch_decl > 0.5 * len(nz)
            or (n >= 4 and n % 2 == 0 and mismatch_decl >= 0.25 * len(nz) and mismatch_decl > 3 * mismatch_alt)):
        raise ValueError(
            f"project_eigenpairs: projection spin tags disagree with ab-initio SS[R=0] z-sign on "
            f"{mismatch_decl}/{len(nz)} Wannier functions (spin_order={wm._spin_order!r}); "
            "check whether Wannier functions are interlaced or blocked"
        )


def _onsite_same_site_basis(model: TBModel, idx_m: np.ndarray, idx_q: np.ndarray) -> np.ndarray | None:
    """Stacked real/imag onsite design matrix (2*K, P_active) of `model` at R=(0,0,0) on same-site entries."""
    r0_m = np.flatnonzero((model._R[:, 0] == 0) & (model._R[:, 1] == 0) & (model._R[:, 2] == 0))
    if len(r0_m) == 0:
        return None
    r0 = int(r0_m[0])
    r_idx, p_idx, m_idx, q_idx, v_arr = model._coo
    mask = r_idx == r0
    if not np.any(mask):
        return np.zeros((2 * len(idx_m), 0), dtype=np.float64)
    pair_to_row = {(int(m), int(q)): row for row, (m, q) in enumerate(zip(idx_m, idx_q))}
    active_p = sorted({int(p) for p, m, q in zip(p_idx[mask], m_idx[mask], q_idx[mask]) if (int(m), int(q)) in pair_to_row})
    if not active_p:
        return np.zeros((2 * len(idx_m), 0), dtype=np.float64)
    p_map = {p: col for col, p in enumerate(active_p)}
    B = np.zeros((len(idx_m), len(active_p)), dtype=np.complex128)
    for p, m, q, val in zip(p_idx[mask], m_idx[mask], q_idx[mask], v_arr[mask]):
        row = pair_to_row.get((int(m), int(q)))
        if row is not None:
            B[row, p_map[int(p)]] += val
    return np.vstack((B.real, B.imag))


def _check_onsite_symmetry(
    wm: "WannierModel", model: TBModel, perm: list[int], R_shift: np.ndarray
) -> None:
    """Compare same-site H_w90(R=0)[perm] onsite symmetry residual (and spin-order swap when spinful)."""
    n = model.num_wann
    if model.spinful and (n < 4 or n % 2 != 0):
        return
    r_map = {(int(r[0]), int(r[1]), int(r[2])): idx for idx, r in enumerate(wm._iRvec)}
    if not r_map:
        return
    diff_fc = model.frac_centres[:, None, :] - model.frac_centres[None, :, :]
    same_site = np.linalg.norm(diff_fc @ wm._lattice, axis=2) < 1e-3
    idx_m, idx_q = np.nonzero(same_site)
    if len(idx_m) == 0:
        return
    A = _onsite_same_site_basis(model, idx_m, idx_q)
    if A is None:
        return
    r_int = np.rint(R_shift).astype(np.int64)

    def _fit_resid(p_idx: list[int], r_shift_int: np.ndarray) -> float:
        sub = np.zeros(len(idx_m), dtype=np.complex128)
        for k_i, (m, q) in enumerate(zip(idx_m, idx_q)):
            dr = (
                int(r_shift_int[m, 0] - r_shift_int[q, 0]),
                int(r_shift_int[m, 1] - r_shift_int[q, 1]),
                int(r_shift_int[m, 2] - r_shift_int[q, 2]),
            )
            r_idx = r_map.get(dr)
            if r_idx is not None:
                sub[k_i] = wm._H_R[r_idx, p_idx[m], p_idx[q]]
        y = np.concatenate((sub.real, sub.imag))
        yn = float(np.linalg.norm(y))
        if yn <= 1e-14:
            return 0.0
        if A.shape[1] == 0:
            return 1.0
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(np.linalg.norm(A @ coef - y) / yn)

    resid_decl = _fit_resid(perm, r_int)
    if not model.spinful:
        if resid_decl > 0.1:
            warnings.warn(
                f"project_eigenpairs: onsite H(R=0) symmetry residual is {resid_decl:.3e} (> 0.1); "
                "orbital ordering or gauge may not match TBModel",
                UserWarning,
                stacklevel=3,
            )
        return

    M = n // 2
    if wm._spin_order == "blocked":
        alt_map = [2 * w if w < M else 2 * (w - M) + 1 for w in range(n)]
    else:
        alt_map = [w // 2 if w % 2 == 0 else (w // 2) + M for w in range(n)]
    perm_alt = [alt_map[w] for w in perm]
    lat = Lattice(wm._lattice)
    r_search = max(1.0, float(np.max(np.linalg.norm(wm._lattice, axis=1))))
    r_alt = np.array(
        [
            _shortest_periodic_image(
                wm._frac_centres[perm_alt[m]] - model.frac_centres[m], lat, wm._lattice, r_search
            )[1]
            for m in range(n)
        ],
        dtype=np.float64,
    )
    r_alt_int = np.rint(r_alt).astype(np.int64)

    resid_alt = _fit_resid(perm_alt, r_alt_int)
    if resid_decl > 1e-2 and resid_decl > 10.0 * resid_alt:
        alt_name = "interlaced" if wm._spin_order == "blocked" else "blocked"
        raise ValueError(
            f"project_eigenpairs: onsite H(R=0) symmetry residual for spin_order={wm._spin_order!r} is "
            f"{resid_decl:.3e} vs {resid_alt:.3e} for {alt_name!r}; check spin_order or orbital alignment"
        )
    alt_drift = float(np.max(np.linalg.norm((wm._frac_centres[perm_alt] - wm._frac_centres[perm]) @ wm._lattice, axis=1)))
    if (not wm._ab_initio_spn and not wm._tr_verified
            and alt_drift <= SPIN_PAIR_ATOL and resid_decl <= 1e-2 and resid_alt <= 1e-2):
        warnings.warn(
            "project_eigenpairs: spin order cannot be verified from symmetry; load .spn",
            UserWarning,
            stacklevel=3,
        )
    elif resid_decl > 0.1:
        warnings.warn(
            f"project_eigenpairs: onsite H(R=0) symmetry residual is {resid_decl:.3e} (> 0.1); "
            "orbital ordering or gauge may not match TBModel",
            UserWarning,
            stacklevel=3,
        )


def _hermitian_defect(R: np.ndarray, H: np.ndarray) -> tuple[float, dict[tuple[int, int, int], np.ndarray]]:
    """Sum duplicate R blocks and return (max_R ||H(-R) - H(R)^dagger||_max, H_map)."""
    n = H.shape[1]
    H_map: dict[tuple[int, int, int], np.ndarray] = {}
    for Ri, blk in zip(R, H):
        key = (int(Ri[0]), int(Ri[1]), int(Ri[2]))
        H_map[key] = H_map[key] + blk if key in H_map else np.array(blk, dtype=complex)
    zero = np.zeros((n, n), dtype=complex)
    worst = 0.0
    for key, blk in H_map.items():
        mkey = (-key[0], -key[1], -key[2])
        diff = float(np.max(np.abs(H_map.get(mkey, zero) - blk.conj().T))) if blk.size else 0.0
        if diff > worst:
            worst = diff
    return worst, H_map


def _check_hermitian_R(
    iRvec: np.ndarray,
    H_R: np.ndarray,
    hermitize_tol: float,
    *,
    name: str | None = None,
) -> None:
    """Require max_R ||M(-R) - M(R)^dagger||_max <= hermitize_tol (missing -R treated as zero)."""
    worst, _ = _hermitian_defect(iRvec, H_R)
    if worst > hermitize_tol:
        if name is None:
            raise ValueError(f"system_R Ham is not Hermitian: max |H(-R) - H(R)^dagger| = {worst:.3e} "
                             f"> hermitize_tol = {hermitize_tol:.3e}")
        raise ValueError(f"{name} is not Hermitian: max |M(-R) - M(R)^dagger| = {worst:.3e} "
                         f"> hermitize_tol = {hermitize_tol:.3e}")


def _int_R_array(value, name: str = "iRvec") -> np.ndarray:
    """Validate integer lattice vectors of shape (nR, 3) with nR >= 1 and no duplicates."""
    if isinstance(value, np.ndarray):
        if (value.dtype == object or value.dtype == bool or np.issubdtype(value.dtype, np.bool_)
                or not np.issubdtype(value.dtype, np.integer)):
            raise ValueError(f"{name} must be an integer array (no bool, float, complex, or object), got dtype {value.dtype}")
        if value.ndim != 2 or value.shape[1] != 3 or value.shape[0] < 1:
            raise ValueError(f"{name} must have shape (nR, 3) with nR >= 1, got {value.shape}")
        if value.dtype == np.uint64 and np.any(value > np.iinfo(np.int64).max):
            raise ValueError(f"{name} holds integers outside int64 range")
        iR = np.array(value, dtype=np.int64, copy=True)
    else:
        try:
            obj = np.asarray(value, dtype=object)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be a 2D integer array of shape (nR, 3)") from error
        if obj.ndim != 2 or obj.shape[1] != 3 or obj.shape[0] < 1:
            raise ValueError(f"{name} must have shape (nR, 3) with nR >= 1, got {obj.shape}")
        for v in obj.ravel():
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"{name} must hold integer entries (no bool, float, complex, or object), got {v!r}")
        try:
            iR = np.array(obj.tolist(), dtype=np.int64)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{name} holds integers outside int64 range") from error
    seen_R: set[tuple[int, int, int]] = set()
    for row in iR:
        key = (int(row[0]), int(row[1]), int(row[2]))
        if key in seen_R:
            raise ValueError(f"{name} contains duplicate R vector {key}")
        seen_R.add(key)
    return iR


def _clear_R_mats(sys_obj, keys) -> None:
    if hasattr(sys_obj, "clear_R_mat"):
        sys_obj.clear_R_mat(list(keys))
    else:
        for k in keys:
            sys_obj._XX_R.pop(k, None)


def _shallow_copy_system(system_R):
    """Shallow copy of a WannierBerri `System_R` with detached `_XX_R` and `rvec`."""
    sys_copy = copy.copy(system_R)
    sys_copy._XX_R = dict(system_R._XX_R)
    if getattr(system_R, "rvec", None) is not None and hasattr(system_R.rvec, "copy"):
        sys_copy.rvec = system_R.rvec.copy()
    return sys_copy


def _check_wannier_two_d(model: "WannierModel") -> None:
    """Validate 2D plane preservation and zero R_z != 0 blocks across all stored matrices."""
    check_plane(model.crystal)
    iR = np.asarray(model._system.rvec.iRvec, dtype=np.int64)
    nz = iR[:, 2] != 0
    if not np.any(nz):
        return
    for key in sorted(model.available_matrices):
        mat = np.asarray(model._system.get_R_mat(key))
        worst = float(np.max(np.abs(mat[nz])))
        if worst > ZERO_BLOCK:
            bad_R = tuple(int(v) for v in iR[nz][int(np.argmax(np.max(np.abs(mat[nz]), axis=tuple(range(1, mat.ndim)))))])
            raise ValueError(f"two_d: matrix {key!r} has nonzero block at R = {bad_R} "
                             f"(max |entry| = {worst:.3e} > {ZERO_BLOCK:.1e})")


class WannierModel:
    r"""A fixed real-space Hamiltonian from Wannier90, WannierBerri, or direct NumPy arrays (`from_arrays`),
    checked against a crystal, with an explicit spin order; the model that `compute_responses` and
    `kubo_streda` take with `params=None`.

    ## Attributes

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `crystal` | `PreparedCrystal` | | the crystal whose magnetic point group the responses are checked against |
    | `lattice` | float, (3, 3), read-only | Å | the lattice of the Wannier model (equal to `crystal.lattice` within `lattice_atol`) |
    | `num_wann` | int | | number of Wannier functions $n$ |
    | `frac_centres` | float, (n, 3), read-only | | fractional Wannier centres $\boldsymbol\tau_m$ |
    | `spin_order` | str | | `'interlaced'` (up, down per orbital), `'blocked'` (all up, then all down), `'spn'` (spin matrices from a `.spn` file or `SS_R`) or `'spinless'` |
    | `available_matrices` | frozenset of str | | the real-space matrices held, e.g. `{'Ham', 'SS', 'AA'}` |
    | `band_symmetry_defect` | float | eV | $\max_{\mathbf k, g} \|E(\mathbf k) - E(g\mathbf k)\|_\infty$ over five fixed generic k-points: how far the bands break the magnetic point group |
    | `from_arrays(crystal, iRvec, H_R, frac_centres, *, spin_order, AA_R=None, SS_R=None, max_band_defect_ev=None, hermitize_tol=1e-5)` | classmethod | eV, Å | build a `WannierModel` directly from real-space arrays (auto-pads zero $\mathbf R = \mathbf 0$ when omitted); optional `AA_R` (Å, Convention I with zero diagonal at $\mathbf R = \mathbf 0$ since centres live in `frac_centres`) and `SS_R` (dimensionless Pauli $\sigma_a$, required for `spin_order='spn'` and refused otherwise) |
    | `hamiltonian_k(kpoints_frac)` | method | eV | the Convention-I Bloch Hamiltonian, complex, (n, n) for one k or (nk, n, n) |
    | `project_eigenpairs(model, kpoints_frac, *, win_path=None, max_centre_drift=0.45)` | method | eV, 1 | `(energies, aligned_vectors)` targets in `TBModel`'s orbital order and unwrapped Convention-I phase for projection-gauge (`num_iter=0`) Wannier90 models with `num_wann == model.num_wann`; raises `ValueError` if a Wannier centre drifts by `>= min(max_centre_drift, 0.5 * d_nn)` Å from its TB site |

    `hamiltonian_k` evaluates, without WannierBerri,

    $$H_{mn}(\mathbf k) = \sum_{\mathbf R} H_{mn}(\mathbf R)\, e^{2\pi i\, \mathbf k \cdot (\mathbf R + \boldsymbol\tau_n
    - \boldsymbol\tau_m)} ,$$

    and `project_eigenpairs` maps a projection-gauge (`num_iter=0`, `.nnkp` or `.win` standard $s, p, d$
    projections) Wannier model with `num_wann == model.num_wann` onto `TBModel.orbital_labels` and unwrapped
    Convention-I centres for `fit_eigenpairs`. It enforces a Wannier-centre drift guard of
    `min(max_centre_drift, d_nn / 2)` Å (default `max_centre_drift=0.45` Å, capped at half the shortest
    distance between TB sites, periodic images of the same site included, `d_nn / 2`, to prevent jumping
    onto a neighboring atom) and raises `ValueError`
    when exceeded.
    When `load_wannier90(..., format='w90')` loads a `.spn` file (and `'spn'` is not in `skip`), `WannierModel`
    preserves its ab-initio `SS` matrix automatically even when `spin_order` is `'interlaced'` or `'blocked'`.
    `WannierModel.from_arrays` builds a `WannierModel` directly from `iRvec` `(nR, 3)`, `H_R` `(nR, n, n)`
    (eV), and `frac_centres` `(n, 3)` without touching Wannier90 files or WannierBerri's `System_R`;
    optional `AA_R` `(nR, n, n, 3)` uses Convention I (Å, Hermitian on every Cartesian axis, with
    `AA_R[R=0, m, m, :] == 0` because orbital centres live in `frac_centres`), and optional `SS_R`
    `(nR, n, n, 3)` holds dimensionless Pauli matrices $\sigma_x, \sigma_y, \sigma_z$ (Hermitian on every
    axis, required with `spin_order='spn'` and disallowed for other `spin_order` values).
    The constructor `WannierModel(system_R, crystal, *, spin_order, max_band_defect_ev=None, lattice_atol=1e-3,
    hermitize_tol=1e-5)` wraps a `wannierberri.system.System_R` (a 0-D integer array is accepted as its
    `num_wann`), warns when `band_symmetry_defect` exceeds 1e-2 eV and raises when it exceeds
    `max_band_defect_ev`. The object is immutable.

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
    print(roig.num_wann, roig.spin_order, sorted(roig.available_matrices), f"{roig.band_symmetry_defect:.1e} eV")
    print(np.linalg.eigvalsh(roig.hamiltonian_k([0.25, 0.1, 0.3])).round(4))
    ```
    """

    def __init__(
        self,
        system_R,
        crystal: PreparedCrystal,
        *,
        spin_order: str,
        max_band_defect_ev: float | None = None,
        lattice_atol: float = 1e-3,
        hermitize_tol: float = 1e-5,
    ):
        _init_wannier_model(
            self,
            system_R,
            crystal,
            spin_order=spin_order,
            max_band_defect_ev=max_band_defect_ev,
            lattice_atol=lattice_atol,
            hermitize_tol=hermitize_tol,
            spn_from_w90=False,
            seed_path=None,
            owned=False,
        )

    @classmethod
    def from_arrays(
        cls,
        crystal: PreparedCrystal,
        iRvec,
        H_R,
        frac_centres,
        *,
        spin_order: str,
        AA_R=None,
        SS_R=None,
        max_band_defect_ev: float | None = None,
        hermitize_tol: float = 1e-5,
    ) -> "WannierModel":
        """Build a `WannierModel` directly from real-space arrays `(iRvec, H_R, frac_centres)` and optional
        Convention-I `AA_R` (Å, zero diagonal at `R = (0, 0, 0)`) and dimensionless Pauli `SS_R`.

        `band_symmetry_defect` checks band energies only (not `frac_centres` placement or `AA_R`/`SS_R`
        covariance); inspect `ResponseResult.symmetry_violations` on a symmetric full mesh (or compare
        against `symmetry="raw"`) to audit full response symmetry. Only `AA_R` and `SS_R` are accepted
        here, so `external_terms=True` observables requiring `BB`/`CC` (`morb`, `gme_orb`, `meeo_orb`) or
        `FF` (`quantum_metric`, `quantum_metric_sea`) still require Wannier90 files via `load_wannier90`."""
        if not isinstance(crystal, PreparedCrystal):
            raise ValueError("crystal must be a PreparedCrystal")
        if not isinstance(spin_order, str) or spin_order not in SPIN_ORDERS:
            raise ValueError(f"spin_order must be one of {SPIN_ORDERS}, got {spin_order!r}")
        hermitize_tol = _check_real(hermitize_tol, "hermitize_tol", minimum=0.0)
        if max_band_defect_ev is not None:
            max_band_defect_ev = _check_real(max_band_defect_ev, "max_band_defect_ev", minimum=0.0)

        iR = _int_R_array(iRvec, "iRvec")
        nR = iR.shape[0]

        H = _numeric_array(H_R, "H_R", allow_complex=True)
        if H.ndim != 3 or H.shape[0] != nR or H.shape[1] != H.shape[2] or H.shape[1] < 1:
            raise ValueError(f"H_R must have shape ({nR}, n, n) with n >= 1, got {H.shape}")
        n = int(H.shape[1])

        fc = _numeric_array(frac_centres, "frac_centres", allow_complex=False)
        if fc.ndim != 2 or fc.shape != (n, 3):
            raise ValueError(f"frac_centres must have shape ({n}, 3), got {fc.shape}")

        if SS_R is not None and spin_order != "spn":
            raise ValueError(f"SS_R is only allowed with spin_order='spn', got spin_order={spin_order!r}")
        if spin_order == "spn" and SS_R is None:
            raise ValueError("spin_order='spn' requires SS_R")

        AA = None
        if AA_R is not None:
            AA = _numeric_array(AA_R, "AA_R", allow_complex=True)
            if AA.ndim != 4 or AA.shape != (nR, n, n, 3):
                raise ValueError(f"AA_R must have shape ({nR}, {n}, {n}, 3), got {AA.shape}")
            for a in range(3):
                _check_hermitian_R(iR, AA[..., a], hermitize_tol, name=f"AA_R (axis {a})")

        SS = None
        if SS_R is not None:
            SS = _numeric_array(SS_R, "SS_R", allow_complex=True)
            if SS.ndim != 4 or SS.shape != (nR, n, n, 3):
                raise ValueError(f"SS_R must have shape ({nR}, {n}, {n}, 3), got {SS.shape}")
            for a in range(3):
                _check_hermitian_R(iR, SS[..., a], hermitize_tol, name=f"SS_R (axis {a})")

        r0_idx = np.flatnonzero((iR[:, 0] == 0) & (iR[:, 1] == 0) & (iR[:, 2] == 0))
        if len(r0_idx) == 0:
            iR = np.vstack((iR, np.zeros((1, 3), dtype=np.int64)))
            H = np.concatenate((H, np.zeros((1, n, n), dtype=np.complex128)), axis=0)
            if AA is not None:
                AA = np.concatenate((AA, np.zeros((1, n, n, 3), dtype=np.complex128)), axis=0)
            if SS is not None:
                SS = np.concatenate((SS, np.zeros((1, n, n, 3), dtype=np.complex128)), axis=0)
            r0 = len(iR) - 1
        else:
            r0 = int(r0_idx[0])

        if AA is not None:
            diag_aa = np.diagonal(AA[r0], axis1=0, axis2=1)
            worst_diag = float(np.max(np.abs(diag_aa)))
            if worst_diag > hermitize_tol:
                raise ValueError(
                    f"AA_R[R=0] has nonzero diagonal entries (max |AA_R[0, m, m, :]| = {worst_diag:.3e} A "
                    f"> hermitize_tol = {hermitize_tol:.3e}); WannierModel uses Convention I where orbital "
                    "centres live in frac_centres, so AA_R[R=0, m, m, :] must be zero to avoid double-counting"
                )

        obj = cls.__new__(cls)
        with wb_context() as wb:
            system = _build_system_r(
                wb,
                crystal.lattice,
                iR,
                H,
                fc,
                spinor=(spin_order != "spinless"),
                periodic=[True, True, True],
                AA_R=AA,
                SS_R=SS,
                spin_interlaced=False,
            )
            _init_wannier_model(
                obj,
                system,
                crystal,
                spin_order=spin_order,
                max_band_defect_ev=max_band_defect_ev,
                lattice_atol=1e-3,
                hermitize_tol=hermitize_tol,
                spn_from_w90=False,
                seed_path=None,
                owned=True,
                _wb=wb,
            )
        return obj

    def __setattr__(self, name, value):
        raise AttributeError("WannierModel is immutable")

    def __delattr__(self, name):
        raise AttributeError("WannierModel is immutable")

    @property
    def crystal(self) -> PreparedCrystal:
        return self._crystal

    @property
    def lattice(self) -> np.ndarray:
        return self._lattice

    @property
    def num_wann(self) -> int:
        return self._num_wann

    @property
    def frac_centres(self) -> np.ndarray:
        return self._frac_centres

    @property
    def spin_order(self) -> str:
        return self._spin_order

    @property
    def available_matrices(self) -> frozenset[str]:
        return self._available_matrices

    @property
    def band_symmetry_defect(self) -> float:
        return self._band_symmetry_defect

    def hamiltonian_k(self, kpoints_frac):
        """Convention-I Bloch Hamiltonian sum_R H(R) exp(2 pi i k.(R + tau_n - tau_m)), complex128,
        (n, n) for k of shape (3,) or (nk, n, n) for (nk, 3); pure NumPy."""
        k, single = _kpoints(kpoints_frac, allow_single=True)
        H = _bloch(k, self._iRvec, self._H_R, self._frac_centres)
        return H[0] if single else H

    def project_eigenpairs(
        self,
        model: TBModel,
        kpoints_frac,
        *,
        win_path=None,
        max_centre_drift: float = 0.45,
    ):
        """Map projection-gauge (`num_iter=0`) Wannier90 eigenpairs onto `model.orbital_labels` and unwrapped
        Convention-I centres, returning `(energies, aligned_vectors)` of shapes `(nk, n)` and `(nk, n, n)`.

        Enforces a centre-drift guard `min(max_centre_drift, d_nn / 2)` (default `max_centre_drift=0.45` A,
        capped at half the shortest distance between TB sites, periodic images of the same site included,
        `d_nn / 2`, to prevent jumping onto a neighboring
        atom) and raises `ValueError` if any projection or Wannier centre meets or exceeds that limit."""
        if not isinstance(model, TBModel):
            raise ValueError("model must be a TBModel")
        wm_spinful = self._spin_order != "spinless"
        if model.spinful and not wm_spinful:
            raise ValueError(
                "project_eigenpairs requires a spinful WannierModel for a spinful TBModel "
                "(got spin_order='spinless')"
            )
        if not model.spinful and wm_spinful:
            raise ValueError(
                f"project_eigenpairs requires a spinless WannierModel for a spinless TBModel "
                f"(got spin_order={self._spin_order!r})"
            )
        max_centre_drift = _check_real(max_centre_drift, "max_centre_drift", positive=True)
        k, _ = _kpoints(kpoints_frac, allow_single=False)
        if not np.allclose(self._lattice, model.crystal.lattice, atol=self._lattice_atol, rtol=0.0):
            diff = float(np.max(np.abs(self._lattice - model.crystal.lattice)))
            raise ValueError(
                f"WannierModel.lattice differs from model.crystal.lattice by {diff:.3e} A > {self._lattice_atol:.3e} A; "
                "build both in the same Cartesian frame"
            )
        Nw, n = self._num_wann, model.num_wann
        if Nw != n:
            raise ValueError(
                f"project_eigenpairs requires WannierModel.num_wann ({Nw}) == model.num_wann ({n}); "
                "either (1) build TBModel on Wannier90's full orbital set, "
                "(2) disentangle in Wannier90 onto the smaller orbital subset, or "
                "(3) fit with fit_bands / fit_bands_traces using band_indices"
            )

        records, num_iter, has_win_num_iter = _projection_records(
            self._seed_path,
            win_path,
            self._crystal,
            self._lattice,
            Nw,
            self._spin_order,
            lattice_atol=self._lattice_atol,
        )
        if has_win_num_iter and num_iter > 0:
            warnings.warn(
                f"Wannier90 num_iter={num_iter} > 0: spread minimization can apply unitary rotations among orbitals; "
                "project_eigenpairs assumes a projection-compatible gauge (num_iter=0)",
                UserWarning,
                stacklevel=2,
            )
        elif not has_win_num_iter:
            warnings.warn(
                "project_eigenpairs: num_iter could not be verified from a .win file; "
                "assuming a projection-compatible gauge (num_iter=0)",
                UserWarning,
                stacklevel=2,
            )

        if model.spinful:
            _check_spn_spin_signs(self, records)
        perm, R_shift = _match_projections_to_tb(
            records, self._frac_centres, self._lattice, model, max_centre_drift=max_centre_drift
        )
        _check_onsite_symmetry(self, model, perm, R_shift)
        dtau = self._frac_centres[perm] - model.frac_centres - R_shift      # (n, 3), unwrapped residual
        phase = np.exp(2j * np.pi * (k @ dtau.T))                           # (nk, n)

        nk = k.shape[0]
        E_out = np.empty((nk, n), dtype=np.float64)
        A_out = np.empty((nk, n, n), dtype=np.complex128)
        chunk = max(1, (64 * 1024 * 1024) // max(1, Nw * Nw * 16))
        for i0 in range(0, nk, chunk):
            i1 = min(nk, i0 + chunk)
            H_c = self.hamiltonian_k(k[i0:i1])
            E_c, U_c = np.linalg.eigh(H_c)
            A_c = np.swapaxes(U_c, 1, 2)[:, :, perm] * phase[i0:i1, None, :]
            E_out[i0:i1] = E_c.astype(np.float64)
            A_out[i0:i1] = A_c.astype(np.complex128)
        return E_out, A_out


def _init_wannier_model(
    self: WannierModel,
    system_R,
    crystal: PreparedCrystal,
    *,
    spin_order: str,
    max_band_defect_ev: float | None,
    lattice_atol: float,
    hermitize_tol: float,
    spn_from_w90: bool,
    seed_path: str | None,
    owned: bool = False,
    _wb=None,
) -> None:
    if not isinstance(crystal, PreparedCrystal):
        raise ValueError("crystal must be a PreparedCrystal")
    if not isinstance(spin_order, str) or spin_order not in SPIN_ORDERS:
        raise ValueError(f"spin_order must be one of {SPIN_ORDERS}, got {spin_order!r}")
    lattice_atol = _check_real(lattice_atol, "lattice_atol", positive=True)
    hermitize_tol = _check_real(hermitize_tol, "hermitize_tol", minimum=0.0)
    if max_band_defect_ev is not None:
        max_band_defect_ev = _check_real(max_band_defect_ev, "max_band_defect_ev", minimum=0.0)

    cm = contextlib.nullcontext(_wb) if _wb is not None else wb_context()
    with cm as wb:
        if not isinstance(system_R, wb.system.System_R):
            raise ValueError(f"system_R must be a wannierberri.system.System_R, got {type(system_R).__name__}")
        if not system_R.has_R_mat("Ham"):
            raise ValueError("system_R must contain real-space 'Ham' matrices")
        raw_n = getattr(system_R, "num_wann", None)
        if (isinstance(raw_n, np.ndarray) and raw_n.ndim == 0 and np.issubdtype(raw_n.dtype, np.integer)
                and not np.issubdtype(raw_n.dtype, np.bool_)):
            raw_n = int(raw_n)                     # a 0-D integer array, as System_R.from_npz stores it
        if isinstance(raw_n, (bool, np.bool_)) or not isinstance(raw_n, (int, np.integer)) or int(raw_n) < 1:
            raise ValueError(f"system_R.num_wann must be a positive int, got {raw_n!r}")
        n = int(raw_n)
        if spin_order in ("interlaced", "blocked") and n % 2 != 0:
            raise ValueError(f"spin_order={spin_order!r} requires even num_wann, got {n}")

        L_raw = np.asarray(system_R.real_lattice)
        if (L_raw.dtype == object or np.iscomplexobj(L_raw) or not np.issubdtype(L_raw.dtype, np.number)
                or L_raw.shape != (3, 3) or not np.all(np.isfinite(L_raw))):
            raise ValueError("system_R.real_lattice must be a finite real (3, 3) array")
        L = np.array(L_raw, dtype=np.float64, copy=True)
        if not np.allclose(L, crystal.lattice, atol=lattice_atol, rtol=0.0):
            diff = float(np.max(np.abs(L - crystal.lattice)))
            raise ValueError(f"system_R.real_lattice disagrees with crystal.lattice by {diff:.3e} A "
                             f"> lattice_atol = {lattice_atol:.3e} (use prepare_crystal_from_arrays "
                             "to preserve Wannier90's Cartesian frame)")

        tau_raw = np.asarray(system_R.wannier_centers_red)
        if (tau_raw.dtype == object or np.iscomplexobj(tau_raw) or not np.issubdtype(tau_raw.dtype, np.number)
                or tau_raw.shape != (n, 3) or not np.all(np.isfinite(tau_raw))):
            raise ValueError(f"system_R.wannier_centers_red must be a finite real ({n}, 3) array")
        tau = np.array(tau_raw, dtype=np.float64, copy=True)

        if getattr(system_R, "rvec", None) is None or getattr(system_R.rvec, "iRvec", None) is None:
            raise ValueError("system_R must have initialized Rvectors")
        iRvec = np.asarray(system_R.rvec.iRvec, dtype=np.int64)
        H_R = np.asarray(system_R.get_R_mat("Ham"), dtype=np.complex128)
        if H_R.shape != (len(iRvec), n, n) or not np.all(np.isfinite(H_R)):
            raise ValueError(f"system_R Ham has invalid shape or non-finite entries: {H_R.shape}")
        _check_hermitian_R(iRvec, H_R, hermitize_tol)

        sys_copy = system_R if owned else copy.deepcopy(system_R)
        tr_verified = False
        if spin_order == "spinless":
            _clear_R_mats(sys_copy, ("SS", *_SPIN_AUX_KEYS))
            sys_copy.spinor = False
            ab_initio_spn = False
        elif spin_order == "spn":
            if not sys_copy.has_R_mat("SS"):
                raise ValueError("spin_order='spn' requires 'SS' matrix already present on system_R")
            sys_copy.spinor = True
            ab_initio_spn = True
        elif spn_from_w90 and sys_copy.has_R_mat("SS"):
            # Preserve ab-initio .spn SS (and SH/SR/SHR/SA/SHA) loaded via format='w90'
            sys_copy.spinor = True
            ab_initio_spn = True
        else:
            # Synthesize ideal Pauli SS at R = (0, 0, 0): verify R=0, unwrapped drift, Kramers TR, and metadata
            has_r0 = bool(np.any((iRvec[:, 0] == 0) & (iRvec[:, 1] == 0) & (iRvec[:, 2] == 0)))
            if not has_r0:
                raise ValueError("synthesizing Pauli spin matrices requires R = (0, 0, 0) in system_R.rvec.iRvec")
            nw2 = n // 2
            if spin_order == "interlaced":
                pairs = [(2 * i, 2 * i + 1) for i in range(nw2)]
                alt_pairs = [(i, i + nw2) for i in range(nw2)]
                delta_cart = (tau[0::2] - tau[1::2]) @ L
            else:
                pairs = [(i, i + nw2) for i in range(nw2)]
                alt_pairs = [(2 * i, 2 * i + 1) for i in range(nw2)]
                delta_cart = (tau[:nw2] - tau[nw2:]) @ L
            max_drift = float(np.max(np.linalg.norm(delta_cart, axis=1)))
            if max_drift > SPIN_PAIR_ATOL:
                raise ValueError(
                    f"spin_order={spin_order!r}: unwrapped Wannier spin-pair separation {max_drift:.3f} A "
                    f"exceeds {SPIN_PAIR_ATOL} A (periodic wraps or mismatched ordering corrupt R=(0,0,0) "
                    "spin operators; load .spn or unwrap Wannier centres)"
                )
            h_scale = float(np.max(np.abs(H_R))) if H_R.size else 0.0
            if crystal.msg_type == 2 and n >= 4 and h_scale > 0.0:
                rho_decl = _kramers_tr_defect(H_R, pairs, h_scale)
                rho_alt = _kramers_tr_defect(H_R, alt_pairs, h_scale)
                if rho_decl > 0.05 and rho_decl > 10.0 * rho_alt:
                    alt_name = "blocked" if spin_order == "interlaced" else "interlaced"
                    raise ValueError(
                        f"spin_order={spin_order!r} violates Kramers time-reversal symmetry of H(R) "
                        f"(rho={rho_decl:.3e} vs {alt_name!r} rho={rho_alt:.3e}); check spin_order"
                    )
                if rho_decl <= 0.05 and rho_alt > 0.05 and rho_alt > 10.0 * rho_decl:
                    tr_verified = True
            if seed_path is not None:
                _check_synthetic_spin_metadata(
                    seed_path, crystal, L, n, pairs, spin_order, lattice_atol=lattice_atol
                )
            _clear_R_mats(sys_copy, _SPIN_AUX_KEYS)
            if spin_order == "interlaced":
                sys_copy.set_spin_interlaced()
            else:
                sys_copy.set_spin_pairs(pairs)
            sys_copy.spinor = True
            ab_initio_spn = False

    defect = _band_symmetry_defect(iRvec, H_R, crystal)
    if max_band_defect_ev is not None and defect > max_band_defect_ev:
        raise ValueError(f"WannierModel band_symmetry_defect = {defect:.3e} eV "
                         f"> max_band_defect_ev = {max_band_defect_ev:.3e} eV for {crystal.bns}")
    if max_band_defect_ev is None and defect > 1e-2:
        warnings.warn(f"WannierModel band_symmetry_defect = {defect:.3e} eV exceeds 1e-2 eV "
                      f"for crystal {crystal.bns}", UserWarning, stacklevel=3)

    L.flags.writeable = False
    tau.flags.writeable = False
    iRvec_f = np.array(iRvec, dtype=np.float64)
    H_R_c = np.array(H_R, dtype=np.complex128)
    iRvec_f.flags.writeable = False
    H_R_c.flags.writeable = False
    object.__setattr__(self, "_crystal", crystal)
    object.__setattr__(self, "_lattice", L)
    object.__setattr__(self, "_num_wann", n)
    object.__setattr__(self, "_frac_centres", tau)
    object.__setattr__(self, "_spin_order", spin_order)
    object.__setattr__(self, "_available_matrices", frozenset(sys_copy._XX_R.keys()))
    object.__setattr__(self, "_band_symmetry_defect", float(defect))
    object.__setattr__(self, "_system", sys_copy)
    object.__setattr__(self, "_iRvec", iRvec_f)
    object.__setattr__(self, "_H_R", H_R_c)
    object.__setattr__(self, "_ab_initio_spn", bool(ab_initio_spn))
    object.__setattr__(self, "_tr_verified", bool(tr_verified))
    object.__setattr__(self, "_seed_path", seed_path)
    object.__setattr__(self, "_lattice_atol", float(lattice_atol))


def _strip_w90_seed(path_str: str) -> str:
    for suf in _W90_SUFFIXES:
        if path_str.endswith(suf):
            return path_str[:-len(suf)]
    return path_str


def _read_hr_num_wann(hr_path: Path) -> int:
    try:
        with open(hr_path, "r", encoding="utf-8") as f:
            f.readline()
            line = f.readline().strip()
        n = int(line)
    except Exception as error:
        raise ValueError(f"{hr_path.name}: cannot read num_wann from line 2 ({error})") from error
    if n < 1:
        raise ValueError(f"{hr_path.name}: invalid num_wann = {n}")
    return n


def _read_centres_xyz(xyz_path: Path, num_wann: int) -> np.ndarray:
    if not xyz_path.is_file():
        raise ValueError(f"missing required Wannier centres file {xyz_path}")
    lines = xyz_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2 + num_wann:
        raise ValueError(f"{xyz_path.name}: expected at least {2 + num_wann} lines for num_wann={num_wann}, "
                         f"got {len(lines)}")
    centres = np.empty((num_wann, 3), dtype=np.float64)
    for i, line in enumerate(lines[2:2 + num_wann]):
        parts = line.split()
        if len(parts) < 4 or parts[0] != "X":
            raise ValueError(f"{xyz_path.name}: row {i + 3} must begin with 'X' followed by 3 coordinates, "
                             f"got {line!r}")
        try:
            vals = [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError as error:
            raise ValueError(f"{xyz_path.name}: invalid coordinate on row {i + 3}: {line!r}") from error
        if not all(np.isfinite(vals)):
            raise ValueError(f"{xyz_path.name}: non-finite coordinate on row {i + 3}")
        centres[i] = vals
    return centres


def _read_win_unit_cell(blocks: dict[str, list[str]], source_name: str) -> np.ndarray | None:
    if "unit_cell_cart" not in blocks:
        return None
    uc = list(blocks["unit_cell_cart"])
    uc_scale = 1.0
    if len(uc) == 4 and len(uc[0].split()) == 1:
        uc_scale = _win_length_factor(uc.pop(0))
    if len(uc) != 3:
        raise ValueError(f"{source_name}: invalid unit_cell_cart block")
    rows = []
    for row in uc:
        parts = row.split()
        if len(parts) != 3:
            raise ValueError(f"{source_name}: invalid unit_cell_cart row {row!r}")
        rows.append([_f90_float(x) for x in parts])
    return np.array(rows, dtype=np.float64) * uc_scale


def _win_unit_cell_ang(seed: str) -> np.ndarray | None:
    win_path = Path(seed + ".win")
    if not win_path.is_file():
        return None
    blocks, _ = _extract_win_blocks_and_params(win_path.read_text(encoding="utf-8"))
    return _read_win_unit_cell(blocks, win_path.name)


def _read_mmn_serial(wb, seed: str, bkvec):
    """Read `<seed>.mmn` serially without `multiprocessing.Pool`, matching `MMN.from_w90_file` exactly."""
    from wannierberri.w90files.mmn import MMN
    mmn_path = Path(f"{seed}.mmn")
    with open(mmn_path, "r", encoding="utf-8") as fh:
        if not fh.readline():
            raise ValueError(f"{mmn_path.name}: file is empty")
        hdr = fh.readline().split()
        if len(hdr) < 3:
            raise ValueError(f"{mmn_path.name}: invalid header line")
        try:
            NB, NK, NNB = int(hdr[0]), int(hdr[1]), int(hdr[2])
        except ValueError as error:
            raise ValueError(f"{mmn_path.name}: non-integer header counts") from error
        if NB < 1 or NK < 1 or NNB < 1:
            raise ValueError(f"{mmn_path.name}: counts must be positive, got NB={NB}, NK={NK}, NNB={NNB}")

        total_blocks = NK * NNB
        n_pairs = NB * NB
        blk_lines = 1 + n_pairs
        heads = np.empty((total_blocks, 5), dtype=np.int64)
        cplx = np.empty((total_blocks, n_pairs), dtype=np.complex128)

        for b0 in range(0, total_blocks, 256):
            cnt = min(256, total_blocks - b0)
            chunk = list(itertools.islice(fh, cnt * blk_lines))
            if len(chunk) != cnt * blk_lines:
                raise ValueError(f"{mmn_path.name}: truncated at block {b0} (expected {total_blocks} blocks)")
            payload_parts = []
            for j in range(cnt):
                hp = chunk[j * blk_lines].split()
                if len(hp) != 5:
                    raise ValueError(f"{mmn_path.name}: malformed block header {chunk[j * blk_lines]!r}")
                try:
                    heads[b0 + j] = [int(x) for x in hp]
                except ValueError as error:
                    raise ValueError(f"{mmn_path.name}: non-integer block header {chunk[j * blk_lines]!r}") from error
                payload_parts.extend(chunk[j * blk_lines + 1:(j + 1) * blk_lines])
            raw_str = "".join(payload_parts).replace("D", "E").replace("d", "e")
            vals = np.fromstring(raw_str, sep=" ", dtype=np.float64)
            if vals.size != cnt * n_pairs * 2 or not np.all(np.isfinite(vals)):
                raise ValueError(f"{mmn_path.name}: malformed or non-finite overlap matrix values")
            vals = vals.reshape(cnt, n_pairs, 2)
            cplx[b0:b0 + cnt] = vals[:, :, 0] + 1j * vals[:, :, 1]

    heads = heads.reshape(NK, NNB, 5)
    expected_ik = np.broadcast_to(np.arange(NK, dtype=np.int64)[:, None], (NK, NNB))
    if not np.array_equal(heads[:, :, 0] - 1, expected_ik):
        raise ValueError(f"{mmn_path.name}: k-point block indices are not in 1..{NK} order")
    neighbours = heads[:, :, 1] - 1
    if np.any((neighbours < 0) | (neighbours >= NK)):
        raise ValueError(f"{mmn_path.name}: neighbour k-point index out of [1, {NK}]")
    G = heads[:, :, 2:]
    arr = cplx.reshape(NK, NNB, NB, NB).transpose((0, 1, 3, 2))
    data = {ik: np.ascontiguousarray(arr[ik]) for ik in range(NK)}
    bk_reorder = [None for _ in range(NK)]
    for ik in range(NK):
        bk_reorder[ik] = bkvec.reorder_bk_vectors(ik, neighbours[ik], G[ik], data[ik])
    return MMN(data=data, bk_reorder=bk_reorder, NK=NK)


def _win_length_factor(unit_token: str) -> float:
    from scipy.constants import physical_constants
    u = unit_token.strip().lower()
    if u in ("ang", "angstrom", "angstroms"):
        return 1.0
    if u in ("bohr", "au", "atomic"):
        return float(physical_constants["Bohr radius"][0] * 1e10)
    raise ValueError(f"unrecognized Wannier90 length unit {unit_token!r}")


def _strip_win_comments(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        s = re.split(r"[#!]", raw, maxsplit=1)[0].strip()
        if s:
            out.append(s)
    return out


def _extract_win_blocks_and_params(text: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    lines = _strip_win_comments(text)
    blocks: dict[str, list[str]] = {}
    params: dict[str, str] = {}
    i = 0
    while i < len(lines):
        m = re.match(r"^begin\s+(\w+)\s*$", lines[i], flags=re.IGNORECASE)
        if m:
            bname = m.group(1).lower()
            body = []
            i += 1
            closed = False
            while i < len(lines):
                m_end = re.match(rf"^end\s+{re.escape(bname)}\s*$", lines[i], flags=re.IGNORECASE)
                if m_end:
                    closed = True
                    i += 1
                    break
                body.append(lines[i])
                i += 1
            if not closed:
                raise ValueError(f"unclosed 'begin {bname}' block in .win")
            blocks[bname] = body
        else:
            m_kv = re.match(r"^([A-Za-z_]\w*)\s*[=:\s]\s*(.+)$", lines[i])
            if m_kv:
                params[m_kv.group(1).lower()] = m_kv.group(2).strip()
            i += 1
    return blocks, params


def _check_axis_vec(vec, target: tuple[float, float, float], label: str) -> None:
    v = np.asarray(vec, dtype=np.float64)
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-8 or not np.allclose(v / nrm, np.asarray(target, dtype=np.float64), atol=1e-5, rtol=0.0):
        raise ValueError(f"non-standard {label} axis {v.tolist()} is not supported by project_eigenpairs "
                         f"(requires global Cartesian {list(target)})")


def _parse_nnkp_projections(
    nnkp_path: Path,
    L_expected: np.ndarray,
    num_wann: int,
    *,
    spinful: bool = True,
    lattice_atol: float = 1e-3,
) -> list[tuple[np.ndarray, str, str]]:
    from wannierberri.w90files.nnkp import parse_nnkp
    parsed = parse_nnkp(nnkp_path.read_text(encoding="utf-8"))
    L_nnkp = np.asarray(parsed["real_lattice"], dtype=np.float64)
    if not np.allclose(L_nnkp, L_expected, atol=lattice_atol, rtol=0.0):
        raise ValueError(f"{nnkp_path.name}: real_lattice disagrees with WannierModel.lattice")
    if "projections" in parsed and "spinor_projections" in parsed:
        raise ValueError(
            f"{nnkp_path.name}: contains both projections and spinor_projections blocks"
        )
    block_key = "spinor_projections" if spinful else "projections"
    other_key = "projections" if spinful else "spinor_projections"
    if block_key not in parsed:
        kind = "spinful" if spinful else "spinless"
        if other_key in parsed:
            raise ValueError(
                f"{nnkp_path.name}: contains {other_key} (not {block_key}); "
                f"conflicts with Wannier90 projection metadata for {kind} model"
            )
        raise _MissingProjectionsError(
            f"{nnkp_path.name}: missing {block_key} block required for {kind} TBModel alignment"
        )
    projs = parsed[block_key]
    if len(projs) != num_wann:
        raise ValueError(f"{nnkp_path.name}: {block_key} count {len(projs)} != num_wann={num_wann}")
    records: list[tuple[np.ndarray, str, str]] = []
    for idx, p in enumerate(projs):
        lv, mr, rv = int(p["l"]), int(p["mr"]), int(p["r"])
        if (lv, mr) not in _MR_TO_ORB:
            raise ValueError(f"{nnkp_path.name}: projection {idx + 1} uses unsupported (l={lv}, mr={mr}); "
                             "only standard real s, p, d orbitals (no sp* hybrids or f orbitals) are supported")
        if rv != 1:
            raise ValueError(f"{nnkp_path.name}: projection {idx + 1} uses radial node r={rv} != 1")
        if lv > 0:
            _check_axis_vec(p["z-axis"], (0.0, 0.0, 1.0), "orbital z")
            _check_axis_vec(p["x-axis"], (1.0, 0.0, 0.0), "orbital x")
        if spinful:
            _check_axis_vec(p["spin-axis"], (0.0, 0.0, 1.0), "spin")
            sp_int = int(p["spin"])
            if sp_int == 1:
                sp_tag = "up"
            elif sp_int == -1:
                sp_tag = "dn"
            else:
                raise ValueError(f"{nnkp_path.name}: invalid spin={sp_int} on projection {idx + 1}")
        else:
            sp_tag = ""
        records.append((np.asarray(p["center"], dtype=np.float64), _MR_TO_ORB[(lv, mr)], sp_tag))
    return records


def _parse_win_num_iter(params: dict[str, str]) -> int:
    if "num_iter" not in params:
        return 100     # Wannier90 default when num_iter is omitted
    tok = params["num_iter"].split()[0]
    try:
        return int(tok)
    except ValueError as error:
        raise ValueError(f"invalid num_iter={params['num_iter']!r} in .win") from error


def _resolve_win_site_spec(
    site_spec: str,
    atoms_list: list[tuple[str, np.ndarray]],
    win_name: str,
) -> list[np.ndarray]:
    """Resolve a `.win` projection species/label token against atom `(raw_lbl, frac_coord)` entries."""
    if not atoms_list:
        raise ValueError(f"{win_name}: species projection {site_spec!r} requires atoms_frac or atoms_cart")
    spec_l = site_spec.lower()
    exact = [fc for rlbl, fc in atoms_list if rlbl.lower() == spec_l]
    if exact:
        return exact
    if re.search(r"\d", site_spec):
        raise ValueError(f"{win_name}: numbered projection site {site_spec!r} matches no atom label")
    heads = [((re.split(r"[^A-Za-z]", rlbl, maxsplit=1)[0] or rlbl).lower(), fc) for rlbl, fc in atoms_list]
    if spec_l in _ELEMENT_SYMBOLS_LOWER:
        # 1-letter element tokens skip heads whose first 2 letters form a valid 2-letter element
        # (so `F` never steals `FE1`/`FeA`, and `C` never steals `CO_UP` or `CA`; use exact labels or `C1`/`C_A`).
        by_prefix = [
            fc for head_l, fc in heads
            if head_l.startswith(spec_l)
            and not (len(spec_l) == 1 and len(head_l) >= 2 and head_l[:2] in _ELEMENT_2LETTER_LOWER)
        ]
        if by_prefix:
            return by_prefix
        raise ValueError(f"{win_name}: projection site {site_spec!r} matches no atom")
    by_head = [fc for head_l, fc in heads if head_l == spec_l]
    if by_head:
        return by_head
    raise ValueError(f"{win_name}: projection site {site_spec!r} matches no atom")


def _check_win_params_spin_and_count(
    params: dict[str, str],
    spinful: bool,
    num_wann: int,
    win_name: str,
) -> None:
    if "spinors" in params:
        sv = params["spinors"].strip().lower().strip(".")
        if sv in ("f", "false", "0", "no"):
            if spinful:
                raise ValueError(f"{win_name}: spinors=false cannot align onto a spinful TBModel")
        elif sv in ("t", "true", "1", "yes"):
            if not spinful:
                raise ValueError(f"{win_name}: spinors=true cannot align onto a spinless TBModel")
        else:
            raise ValueError(f"{win_name}: unrecognized spinors={params['spinors']!r}")
    if "num_wann" in params:
        tok = params["num_wann"].split()[0]
        try:
            n_win = int(tok)
        except ValueError as error:
            raise ValueError(f"{win_name}: invalid num_wann={params['num_wann']!r}") from error
        if n_win != num_wann:
            raise ValueError(f"{win_name}: num_wann={n_win} != WannierModel.num_wann={num_wann}")


def _parse_win_projections(
    win_path: Path,
    L_expected: np.ndarray,
    num_wann: int,
    *,
    crystal: PreparedCrystal | None = None,
    spinful: bool = True,
    lattice_atol: float = 1e-3,
) -> tuple[list[tuple[np.ndarray, str, str]], int]:
    blocks, params = _extract_win_blocks_and_params(win_path.read_text(encoding="utf-8"))
    if "select_projections" in blocks or "select_projections" in params:
        raise ValueError(f"{win_path.name}: select_projections is not supported without a .nnkp file")
    _check_win_params_spin_and_count(params, spinful, num_wann, win_path.name)

    num_iter = _parse_win_num_iter(params)

    L_win = _read_win_unit_cell(blocks, win_path.name)
    if L_win is None:
        L_win = L_expected
    elif L_win.shape != (3, 3) or not np.allclose(L_win, L_expected, atol=lattice_atol, rtol=0.0):
        raise ValueError(f"{win_path.name}: unit_cell_cart disagrees with WannierModel.lattice")

    inv_L = np.linalg.inv(L_win)
    atoms_list: list[tuple[str, np.ndarray]] = []
    if "atoms_frac" in blocks and "atoms_cart" in blocks:
        raise ValueError(f"{win_path.name}: contains both atoms_frac and atoms_cart")
    atom_block = "atoms_frac" if "atoms_frac" in blocks else ("atoms_cart" if "atoms_cart" in blocks else None)
    if atom_block is not None:
        a_lines = list(blocks[atom_block])
        a_scale = 1.0
        if atom_block == "atoms_cart" and a_lines and len(a_lines[0].split()) == 1:
            a_scale = _win_length_factor(a_lines.pop(0))
        for line in a_lines:
            pts = line.split()
            if len(pts) < 4:
                raise ValueError(f"{win_path.name}: malformed {atom_block} line {line!r}")
            raw_lbl = pts[0]
            coords = np.array([_f90_float(x) for x in pts[1:4]], dtype=np.float64)
            fc = (coords * a_scale) @ inv_L if atom_block == "atoms_cart" else coords
            atoms_list.append((raw_lbl, fc))
    elif crystal is not None:
        c_frac = np.asarray(crystal.cart_positions, dtype=np.float64) @ inv_L
        atoms_list = [(sp, fc) for sp, fc in zip(crystal.species, c_frac)]

    if "projections" not in blocks or not blocks["projections"]:
        raise _MissingProjectionsError(f"{win_path.name}: missing or empty projections block")
    proj_lines = list(blocks["projections"])
    proj_scale = 1.0
    if proj_lines and ":" not in proj_lines[0] and proj_lines[0].strip().lower() in ("ang", "angstrom", "angstroms", "bohr", "au", "atomic"):
        proj_scale = _win_length_factor(proj_lines.pop(0))

    records: list[tuple[np.ndarray, str, str]] = []
    for raw_line in proj_lines:
        line = raw_line.strip()
        if line.lower() == "random" or line.lower().startswith("random"):
            raise ValueError(f"{win_path.name}: 'random' projections cannot identify orbital basis labels")
        # Extract optional trailing spin selector (u), (d), (u,d), (d,u) or [u], [d]
        line_spins = ("up", "dn") if spinful else ("",)
        m_sp = re.search(r"[\(\[](u\s*,\s*d|d\s*,\s*u|u|d)[\)\]]\s*$", line, flags=re.IGNORECASE)
        if m_sp:
            if not spinful:
                raise ValueError(
                    f"{win_path.name}: spin selector {m_sp.group(0).strip()!r} is not valid for a spinless TBModel"
                )
            sp_tok = re.sub(r"\s+", "", m_sp.group(1).lower())
            line = line[:m_sp.start()].strip()
            if sp_tok == "u":
                line_spins = ("up",)
            elif sp_tok == "d":
                line_spins = ("dn",)
            elif sp_tok == "d,u":
                line_spins = ("dn", "up")
            else:
                line_spins = ("up", "dn")

        fields = [f.strip() for f in line.split(":")]
        if len(fields) < 2:
            raise ValueError(f"{win_path.name}: malformed projection line {raw_line!r}")
        site_spec, ang_spec = fields[0], fields[1]
        z_vec, x_vec = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
        for opt in fields[2:]:
            for sub in opt.split(";"):
                sub = sub.strip()
                if not sub:
                    continue
                if "=" not in sub:
                    raise ValueError(f"{win_path.name}: unrecognized projection modifier {sub!r} in {raw_line!r}")
                k_opt, v_opt = [s.strip().lower() for s in sub.split("=", 1)]
                if k_opt == "z":
                    z_vec = tuple(_f90_float(v) for v in v_opt.split(","))
                elif k_opt == "x":
                    x_vec = tuple(_f90_float(v) for v in v_opt.split(","))
                elif k_opt == "r":
                    if int(v_opt) != 1:
                        raise ValueError(f"{win_path.name}: radial node r={v_opt} != 1 is not supported")
                elif k_opt == "zona":
                    _f90_float(v_opt)
                else:
                    raise ValueError(f"{win_path.name}: unsupported projection option {sub!r} (e.g. rotated spin axis)")

        # Resolve site(s)
        site_l = re.sub(r"\s+", "", site_spec)
        if site_l.lower().startswith("f="):
            coords = [_f90_float(v) for v in site_l[2:].split(",")]
            if len(coords) != 3:
                raise ValueError(f"{win_path.name}: invalid fractional projection centre {site_spec!r}")
            line_sites = [np.array(coords, dtype=np.float64)]
        elif site_l.lower().startswith("c="):
            coords = [_f90_float(v) for v in site_l[2:].split(",")]
            if len(coords) != 3:
                raise ValueError(f"{win_path.name}: invalid Cartesian projection centre {site_spec!r}")
            line_sites = [(np.array(coords, dtype=np.float64) * proj_scale) @ inv_L]
        else:
            line_sites = _resolve_win_site_spec(site_spec, atoms_list, win_path.name)

        # Resolve angular momentum tokens on this line, sorted by (l, mr) per Wannier90 v3.1
        orb_tuples: list[tuple[int, int, str]] = []
        for semi_tok in ang_spec.split(";"):
            for tok in re.split(r",(?!\s*(?:mr\s*=|\d))", semi_tok, flags=re.IGNORECASE):
                t_clean = re.sub(r"\s+", "", tok.lower())
                if not t_clean:
                    continue
                if t_clean in _WIN_ORB_TOKENS:
                    orb_tuples.extend(_WIN_ORB_TOKENS[t_clean])
                elif "," in t_clean and t_clean.startswith("l="):
                    # e.g. l=2,mr=1,4
                    l_part, rest = t_clean.split(",", 1)
                    lv = int(l_part[2:])
                    if not rest.startswith("mr="):
                        raise ValueError(f"{win_path.name}: unsupported angular token {tok!r}")
                    for mr_s in rest[3:].split(","):
                        mr_v = int(mr_s)
                        if (lv, mr_v) not in _MR_TO_ORB:
                            raise ValueError(f"{win_path.name}: unsupported (l={lv}, mr={mr_v}) in {raw_line!r}")
                        orb_tuples.append((lv, mr_v, _MR_TO_ORB[(lv, mr_v)]))
                else:
                    raise ValueError(
                        f"{win_path.name}: unsupported orbital projection {tok!r} "
                        "(only standard real s, p, d orbitals are supported; sp* hybrids and f orbitals are refused)"
                    )
        if not orb_tuples:
            raise ValueError(f"{win_path.name}: empty orbital specification in {raw_line!r}")
        if len({(lv, mrv) for lv, mrv, _ in orb_tuples}) != len(orb_tuples):
            raise ValueError(f"{win_path.name}: duplicate orbital in projection line {raw_line!r}")
        orb_tuples.sort(key=lambda item: (item[0], item[1]))
        if any(lv > 0 for lv, _, _ in orb_tuples):
            _check_axis_vec(z_vec, (0.0, 0.0, 1.0), "orbital z")
            _check_axis_vec(x_vec, (1.0, 0.0, 0.0), "orbital x")

        for s_fc in line_sites:
            for _, _, oname in orb_tuples:
                for sp_tag in line_spins:
                    records.append((s_fc, oname, sp_tag))

    if len(records) != num_wann:
        raise ValueError(f"{win_path.name}: expanded projections count {len(records)} != num_wann={num_wann}")
    return records, num_iter


def _is_nnkp_file(path: Path) -> bool:
    if path.suffix.lower() == ".nnkp":
        return True
    text = path.read_text(encoding="utf-8", errors="replace")
    return bool(re.search(r"^\s*begin\s+(?:spinor_projections|nnkpts)\b", text, flags=re.IGNORECASE | re.MULTILINE))


def _projection_records(
    seed_path: str | None,
    win_path,
    crystal: PreparedCrystal | None,
    L_expected: np.ndarray,
    num_wann: int,
    spin_order: str,
    *,
    lattice_atol: float = 1e-3,
) -> tuple[list[tuple[np.ndarray, str, str]], int, bool]:
    spinful = spin_order != "spinless"
    if win_path is not None:
        if not isinstance(win_path, (str, Path)) or not str(win_path).strip():
            raise ValueError("win_path must be a nonempty path string or Path")
        wp = Path(win_path)
        if not wp.is_file():
            raise ValueError(f"win_path {win_path!r} does not exist")
        if _is_nnkp_file(wp):
            records = _parse_nnkp_projections(
                wp, L_expected, num_wann, spinful=spinful, lattice_atol=lattice_atol
            )
            num_iter, has_num_iter = 0, False
        else:
            records, num_iter = _parse_win_projections(
                wp, L_expected, num_wann, crystal=crystal, spinful=spinful, lattice_atol=lattice_atol
            )
            has_num_iter = True
    else:
        if seed_path is None:
            raise ValueError(
                "project_eigenpairs requires a WannierModel loaded via load_wannier90 with a .nnkp or .win "
                "file, or an explicit win_path"
            )
        nnkp_p = Path(f"{seed_path}.nnkp")
        win_p = Path(f"{seed_path}.win")
        has_win = win_p.is_file()
        num_iter = 0
        has_num_iter = False
        if has_win:
            _, win_params = _extract_win_blocks_and_params(win_p.read_text(encoding="utf-8"))
            _check_win_params_spin_and_count(win_params, spinful, num_wann, win_p.name)
            num_iter = _parse_win_num_iter(win_params)
            has_num_iter = True
        if nnkp_p.is_file():
            records = _parse_nnkp_projections(
                nnkp_p, L_expected, num_wann, spinful=spinful, lattice_atol=lattice_atol
            )
        elif has_win:
            records, num_iter = _parse_win_projections(
                win_p, L_expected, num_wann, crystal=crystal, spinful=spinful, lattice_atol=lattice_atol
            )
            has_num_iter = True
        else:
            raise _MissingProjectionsError(
                f"missing {nnkp_p.name} and {win_p.name} needed by project_eigenpairs (pass win_path explicitly)"
            )
    ordered = _records_in_wf_order(records, spin_order, L_expected)
    return ordered, num_iter, has_num_iter


def _check_synthetic_spin_metadata(
    seed_path: str,
    crystal: PreparedCrystal,
    L: np.ndarray,
    num_wann: int,
    pairs: list[tuple[int, int]],
    spin_order: str,
    *,
    lattice_atol: float = 1e-3,
) -> None:
    """When .nnkp or .win spinful projections are present, verify synthetic spin_order pairs match (+z up, -z dn)."""
    try:
        records, _, _ = _projection_records(
            seed_path, None, crystal, L, num_wann, spin_order, lattice_atol=lattice_atol
        )
    except _MissingProjectionsError:
        return   # e.g. export_wannier90 minimal .win without projections block, or no .win/.nnkp
    except ValueError as err:
        msg = str(err)
        if (
            "conflicts with Wannier90 projection metadata" in msg
            or "mixed spin tags" in msg
            or "spinors=false" in msg
        ):
            raise
        warnings.warn(
            f"could not verify spin_order={spin_order!r} against Wannier90 projection metadata: {err}",
            UserWarning,
            stacklevel=3,
        )
        return
    for u_idx, d_idx in pairs:
        fu, ou, su = records[u_idx]
        fd, od, sd = records[d_idx]
        d_site = np.mod(fu - fd + 0.5, 1.0) - 0.5
        if su != "up" or sd != "dn" or ou != od or float(np.linalg.norm(d_site @ L)) > 1e-3:
            raise ValueError(
                f"spin_order={spin_order!r} conflicts with Wannier90 projection metadata at pair ({u_idx}, {d_idx}): "
                f"got ({ou}, {su}) and ({od}, {sd})"
            )


def _nearest_distinct_site_dist(frac_sites: np.ndarray, L: np.ndarray) -> float:
    lat = Lattice(L)
    wrapped = np.mod(frac_sites, 1.0)
    unique_sites: list[np.ndarray] = []
    for s in wrapped:
        if not any(float(np.linalg.norm((np.mod(s - u + 0.5, 1.0) - 0.5) @ L)) <= 1e-5 for u in unique_sites):
            unique_sites.append(s)
    pts = np.array(unique_sites, dtype=np.float64)
    r_search = float(np.max(np.linalg.norm(L, axis=1))) * 1.5 + 1.0
    best = math.inf
    for s in pts:
        _, dists, _, _ = lat.get_points_in_sphere(pts, s @ L, r_search, zip_results=False)
        pos = dists[dists > 1e-5]
        if len(pos):
            best = min(best, float(np.min(pos)))
    return best


def _shortest_periodic_image(delta_frac: np.ndarray, lat: Lattice, L: np.ndarray, radius: float) -> tuple[float, np.ndarray, bool]:
    """Exact shortest periodic image R in Z^3 minimizing ||(delta_frac - R) @ L||_2, with tie flag."""
    n_wrap = np.floor(delta_frac)
    rem = delta_frac - n_wrap
    _, dists, _, imgs = lat.get_points_in_sphere(
        np.zeros((1, 3), dtype=np.float64), rem @ L, max(radius + 0.25, 1.0), zip_results=False
    )
    if len(dists) == 0:
        r_round = np.rint(delta_frac)
        return float(np.linalg.norm((delta_frac - r_round) @ L)), r_round.astype(np.float64), False
    order = np.argsort(dists)
    d0 = float(dists[order[0]])
    r0 = (n_wrap + np.rint(imgs[order[0]])).astype(np.float64)
    d_exact = float(np.linalg.norm((delta_frac - r0) @ L))
    tied = bool(len(order) >= 2 and abs(float(dists[order[1]]) - d0) <= 1e-6)
    return d_exact, r0, tied


def _match_projections_to_tb(
    records: list[tuple[np.ndarray, str, str]],
    w90_centres: np.ndarray,
    L: np.ndarray,
    model: TBModel,
    *,
    max_centre_drift: float = 0.45,
) -> tuple[list[int], np.ndarray]:
    d_nn = _nearest_distinct_site_dist(model.frac_centres, L)
    half_nn = 0.5 * d_nn
    drift_limit = min(max_centre_drift, half_nn - 1e-6)
    if drift_limit <= 0.0:
        raise ValueError("TBModel contains coincident distinct sites")

    lat = Lattice(L)
    n = model.num_wann
    perm: list[int] = []
    R_shift = np.empty((n, 3), dtype=np.float64)
    used_w: set[int] = set()

    for m in range(n):
        lbl_m = model.orbital_labels[m]
        orb_m, sp_m = (lbl_m[:-2], lbl_m[-2:]) if model.spinful else (lbl_m, "")
        tau_m = model.frac_centres[m]
        matches: list[tuple[float, int, np.ndarray]] = []
        for w, (proj_fc, orb_w, sp_w) in enumerate(records):
            if orb_w != orb_m or sp_w != sp_m:
                continue
            d_proj, R_p, tie_p = _shortest_periodic_image(proj_fc - tau_m, lat, L, drift_limit)
            if d_proj >= drift_limit:
                continue
            if tie_p:
                raise ValueError(f"project_eigenpairs: projection {w} is equidistant to two periodic images of TB state {m}")
            # Also check actual Wannier centre relative to the SAME physical atom image (tau_m + R_w)
            d_wc, R_w, tie_w = _shortest_periodic_image(w90_centres[w] - tau_m, lat, L, drift_limit)
            if tie_w or d_wc >= drift_limit:
                raise ValueError(
                    f"project_eigenpairs: Wannier function {w} ({orb_w}{sp_w}) drifted by {d_wc:.3f} A "
                    f">= limit {drift_limit:.3f} A (min(max_centre_drift={max_centre_drift:.3f} A, "
                    f"0.5 * d_nn={half_nn:.3f} A)) from TB site {m}; "
                    "for diffuse orbitals still within 0.5 * d_nn of their own site, pass an explicit "
                    "max_centre_drift=... (capped at 0.5 * d_nn), or fit with fit_bands / fit_bands_traces"
                )
            # Verify projection site and Wannier centre did not jump to different periodic cells without wrapping:
            # R_w accounts for periodic wrapping of w90_centres[w] relative to tau_m.
            matches.append((d_proj, w, R_w))
        if not matches:
            raise ValueError(
                f"project_eigenpairs: no Wannier90 projection within {drift_limit:.3f} A "
                f"(min(max_centre_drift={max_centre_drift:.3f} A, 0.5 * d_nn={half_nn:.3f} A)) matches "
                f"TB state {m} ({lbl_m} at {tau_m.round(4).tolist()})"
            )
        if len(matches) > 1:
            raise ValueError(f"project_eigenpairs: multiple Wannier90 projections match TB state {m} ({lbl_m})")
        _, w_sel, r_sel = matches[0]
        if w_sel in used_w:
            raise ValueError(f"project_eigenpairs: Wannier function {w_sel} matched more than one TB state")
        used_w.add(w_sel)
        perm.append(w_sel)
        R_shift[m] = r_sel
    return perm, R_shift


def load_wannier90(
    seed_or_path,
    crystal: PreparedCrystal,
    *,
    spin_order: str,
    format: str = "auto",
    skip: Sequence[str] = (),
    max_band_defect_ev: float | None = None,
    lattice_atol: float = 1e-3,
    hermitize_tol: float = 1e-5,
) -> WannierModel:
    r"""Load a Wannier90 model (`.chk` + `.eig` with optional matrix files, `_tb.dat`, or `_hr.dat[.xz]`) as a
    `WannierModel` checked against a crystal.

    ## Physics

    A Wannier model gives the Hamiltonian between Wannier functions in cells $\mathbf 0$ and $\mathbf R$,
    $H_{mn}(\mathbf R) = \langle m\mathbf 0 | \hat H | n\mathbf R \rangle$, and optionally the position
    (`AA`), spin (`SS`) and further matrices that the external terms of the Berry curvature, orbital
    moment and spin currents need. WannierBerri 26.11 reads the files (`System_R.from_wannierdata`,
    `from_tb_dat` with Convention II converted to I, `from_hr_file`); `WannierModel` then checks the lattice,
    the Hermiticity $H(-\mathbf R) = H(\mathbf R)^\dagger$ and the band symmetry defect.

    ## Parameters

    | name | type | unit | meaning |
    |---|---|---|---|
    | `seed_or_path` | str or Path | | the seed, or one of its files (`_hr.dat`, `_hr.dat.xz`, `_tb.dat`, `.chk`, ...) |
    | `crystal` | `PreparedCrystal` | | the crystal in the frame of the Wannier model; build it with `prepare_crystal_from_arrays` from the `.win` lattice |
    | `spin_order` | str | | `'interlaced'`, `'blocked'`, `'spn'` or `'spinless'`; required, never guessed |
    | `format` | str | | `'auto'`, `'w90'` (`.chk` + `.eig`, plus `.mmn`, `.spn`, `.uHu`, `.uIu`, `.sHu`, `.sIu` when present), `'tb'` or `'hr'` (with `_centres.xyz` and, if present, the `.win` lattice) |
    | `skip` | sequence of str | | matrix files not to read, from `mmn`, `spn`, `uHu`, `uIu`, `sHu`, `sIu` |
    | `max_band_defect_ev` | float or None | eV | raise when `band_symmetry_defect` exceeds it; None warns above 1e-2 eV |
    | `lattice_atol` | float > 0 | Å | largest difference between the file's lattice and `crystal.lattice` |
    | `hermitize_tol` | float $\geq 0$ | eV | largest $\|H(-\mathbf R) - H(\mathbf R)^\dagger\|$ accepted |

    ## Returns

    `WannierModel`.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])          # from ruo2/roig/RuO2_roig_Jx.win
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    roig = sr.load_wannier90("ruo2/roig/RuO2_roig_Jx_hr.dat", crystal_x, spin_order="interlaced")
    print(roig.num_wann, sorted(roig.available_matrices), roig.band_symmetry_defect < 1e-10)
    ```

    ## Check

    The Roig et al. model of RuO$_2$ obeys its magnetic group ($Pnn'm'$) to roundoff: its
    `band_symmetry_defect` is 1e-15 eV. A model written by `export_wannier90` reloads with a Hamiltonian
    equal to the `TBModel` one.

    ## Limits

    - The `hr` route reads internal terms only (no `AA`); `external_terms=True` in `compute_responses` needs
      the `w90` or `tb` route with the matrices it names.
    - It does not symmetrize the model: a large `band_symmetry_defect` means the Wannier functions break
      the group, and raw symmetry checks of the responses will report it.
    - WannierBerri runs inside a private temporary directory under a lock; other threads that do
      relative-path file work meanwhile see that directory as the working directory.
    """
    if not isinstance(seed_or_path, (str, Path)) or not str(seed_or_path).strip():
        raise ValueError("seed_or_path must be a nonempty path string or Path")
    if not isinstance(crystal, PreparedCrystal):
        raise ValueError("crystal must be a PreparedCrystal")
    if not isinstance(spin_order, str) or spin_order not in SPIN_ORDERS:
        raise ValueError(f"spin_order must be one of {SPIN_ORDERS}, got {spin_order!r}")
    if not isinstance(format, str) or format not in W90_FORMATS:
        raise ValueError(f"format must be one of {W90_FORMATS}, got {format!r}")
    if isinstance(skip, (str, bytes)) or not isinstance(skip, Sequence):
        raise ValueError("skip must be a sequence of extension names (e.g. ('uHu',))")
    skip_set = set()
    for item in skip:
        if not isinstance(item, str) or item not in W90_SKIPPABLE:
            raise ValueError(f"skip entries must be in {sorted(W90_SKIPPABLE)}, got {item!r}")
        skip_set.add(item)

    raw_abs = os.path.abspath(os.path.expanduser(os.fspath(seed_or_path)))
    seed = _strip_w90_seed(raw_abs)

    chosen = format
    if chosen == "auto":
        if raw_abs.endswith("_tb.dat"):
            chosen = "tb"
        elif Path(seed + ".chk").is_file() and Path(seed + ".eig").is_file():
            chosen = "w90"
        elif Path(seed + "_tb.dat").is_file():
            chosen = "tb"
        elif Path(seed + "_hr.dat").is_file() or Path(seed + "_hr.dat.xz").is_file():
            chosen = "hr"
        else:
            raise ValueError(f"could not locate Wannier90 files (.chk+.eig, _tb.dat, or _hr.dat[.xz]) "
                             f"for {seed_or_path!r}")

    with wb_context() as wb, contextlib.redirect_stdout(io.StringIO()):
        spn_loaded = False
        try:
            if chosen == "tb":
                if spin_order == "spn":
                    raise ValueError("spin_order='spn' requires format='w90' with a .spn file (not _tb.dat)")
                tb_path = Path(raw_abs) if raw_abs.endswith("_tb.dat") else Path(seed + "_tb.dat")
                if not tb_path.is_file():
                    raise ValueError(f"missing Wannier90 _tb.dat file {tb_path}")
                system = wb.system.System_R.from_tb_dat(
                    tb_file=str(tb_path),
                    berry=("mmn" not in skip_set),
                    convention_II_to_I=True,
                    silent=True,
                )
            elif chosen == "w90":
                if not (Path(seed + ".chk").is_file() and Path(seed + ".eig").is_file()):
                    raise ValueError(f"format='w90' requires both {seed}.chk and {seed}.eig")
                present = [ext for ext in ("mmn", "spn", "uHu", "uIu", "sHu", "sIu")
                           if ext not in skip_set and Path(f"{seed}.{ext}").is_file()]
                if "mmn" not in present:
                    present = [ext for ext in present if ext not in ("uHu", "uIu", "sHu", "sIu")]
                if spin_order == "spn" and "spn" not in present:
                    raise ValueError(f"spin_order='spn' requires {seed}.spn (and not listed in skip)")
                if spin_order == "spinless":
                    present = [ext for ext in present if ext not in ("spn", "sHu", "sIu")]
                wandata = wb.WannierData.from_w90_files(
                    seedname=seed,
                    files=["chk", "eig"],
                    npar=1,
                    readnnkp=Path(f"{seed}.nnkp").is_file(),
                )
                if "mmn" in present:
                    mmn = _read_mmn_serial(wb, seed, wandata.get_file("bkvec"))
                    wandata.set_file("mmn", mmn)
                from wannierberri.w90files.wandata import FILES_CLASSES
                for ext in present:
                    if ext == "mmn":
                        continue
                    key = ext.lower()
                    kw_w90: dict[str, object] = {"formatted": False}
                    if key in ("uhu", "uiu", "shu", "siu"):
                        kw_w90["bk_reorder"] = wandata.get_file("mmn").bk_reorder
                    val = FILES_CLASSES[key].from_w90_file(seedname=seed, **kw_w90)
                    wandata.set_file(key, val=val)

                has_mmn = "mmn" in present
                has_spn = "spn" in present
                spn_loaded = bool(has_spn and spin_order != "spinless")
                system = wb.system.System_R.from_wannierdata(
                    wandata,
                    berry=has_mmn,
                    morb=("uHu" in present and has_mmn),
                    qmetric=("uIu" in present and has_mmn),
                    spin=has_spn,
                    SHCqiao=(has_spn and has_mmn),
                    SHCryoo=(has_spn and "sHu" in present and "sIu" in present and has_mmn),
                    silent=True,
                )
            else:  # hr
                if spin_order == "spn":
                    raise ValueError("spin_order='spn' requires format='w90' with a .spn file (not _hr.dat)")
                if raw_abs.endswith("_hr.dat.xz"):
                    hr_src = Path(raw_abs)
                elif raw_abs.endswith("_hr.dat"):
                    hr_src = Path(raw_abs)
                elif Path(seed + "_hr.dat").is_file():
                    hr_src = Path(seed + "_hr.dat")
                elif Path(seed + "_hr.dat.xz").is_file():
                    hr_src = Path(seed + "_hr.dat.xz")
                else:
                    raise ValueError(f"missing {seed}_hr.dat or {seed}_hr.dat.xz")
                if not hr_src.is_file():
                    raise ValueError(f"missing Wannier90 HR file {hr_src}")
                if hr_src.name.endswith(".xz"):
                    local_hr = Path(os.getcwd()) / f"{Path(seed).name}_hr.dat"
                    with lzma.open(hr_src, "rb") as fin, open(local_hr, "wb") as fout:
                        fout.write(fin.read())
                    hr_plain = local_hr
                    hr_seed = str(Path(os.getcwd()) / Path(seed).name)
                else:
                    hr_plain = hr_src
                    hr_seed = seed
                num_wann = _read_hr_num_wann(hr_plain)
                centres_cart = _read_centres_xyz(Path(seed + "_centres.xyz"), num_wann)
                real_lattice = _win_unit_cell_ang(seed)
                if real_lattice is None:
                    real_lattice = np.asarray(crystal.lattice, dtype=float)
                system = wb.system.System_R.from_hr_file(
                    hr_seed,
                    wannier_centers_cart=centres_cart,
                    real_lattice=real_lattice,
                    force_internal_terms_only=True,
                    silent=True,
                )
        except FileNotFoundError as error:
            raise ValueError(f"missing Wannier90 input file: {error}") from error

    wm = object.__new__(WannierModel)
    _init_wannier_model(
        wm,
        system,
        crystal,
        spin_order=spin_order,
        max_band_defect_ev=max_band_defect_ev,
        lattice_atol=lattice_atol,
        hermitize_tol=hermitize_tol,
        spn_from_w90=spn_loaded,
        seed_path=seed,
        owned=True,
    )
    return wm


def prepare_wannier_run_system(wb, model: WannierModel, *, two_d: bool, external_terms: bool, deep: bool = False):
    """Pure, non-mutating `System_R` copy for `to_wannierberri` / `compute_responses`; call inside `wb_context`."""
    if two_d:
        _check_wannier_two_d(model)
    sys_copy = copy.deepcopy(model._system) if deep else _shallow_copy_system(model._system)
    sys_copy.periodic = np.array([True, True, not two_d])
    sys_copy.force_internal_terms_only = not external_terms
    sys_copy.pointgroup = point_group(wb, model.crystal)
    return sys_copy


def to_wannierberri(model, params=None, *, two_d=False, hermitize_tol=1e-10):
    r"""Build the WannierBerri 26.11 `System_R` of a model, carrying the magnetic point group of its crystal,
    for calculations that `compute_responses` does not offer.

    ## Physics

    For a `TBModel` at fixed parameters: the Hermitian blocks $H(\mathbf R)$ (each pair averaged as
    $\tfrac12[H(\mathbf R) + H(-\mathbf R)^\dagger]$ after a check against `hermitize_tol`), the Wannier
    centres $\boldsymbol\tau_m$ and interlaced spin, so that WannierBerri's Convention-I Bloch Hamiltonian is
    that of `TBModel.hamiltonian_k`. For a `WannierModel`: a copy of its `System_R`. Either way the system
    carries the deduplicated magnetic point group $\{(Q_g, \theta_g)\}$ of `crystal.mtb_ops` as its
    `pointgroup`, so WannierBerri's own symmetrization and irreducible k mesh use the right group. With
    `two_d=True` the third axis is not periodic and every block at $R_z \neq 0$ must vanish.

    ## Parameters

    | name | type | unit | meaning |
    |---|---|---|---|
    | `model` | `TBModel` or `WannierModel` | | the model |
    | `params` | dict, sequence, or None | eV | parameters of a `TBModel` (dict keyed by `param_names`, or values in that order); None for a `WannierModel` |
    | `two_d` | bool | | a single sheet: periodic along $\mathbf a_1, \mathbf a_2$ only |
    | `hermitize_tol` | float $\geq 0$ | eV | largest $\|H(-\mathbf R) - H(\mathbf R)^\dagger\|$ accepted for a `TBModel` |

    ## Returns

    `wannierberri.system.System_R`; use it with `wannierberri` calls, inside your own working directory.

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
    system = sr.to_wannierberri(model, params)
    print(type(system).__name__, system.num_wann, len(system.rvec.iRvec), system.pointgroup.size)
    ```

    ## Check

    `compute_responses` builds this same system (the same blocks, centres and point group) for its own
    WannierBerri run. Its point group has as many elements as the magnetic point group of the crystal
    (8 for $Pnn'm'$).

    ## Limits

    - It returns WannierBerri objects; `symresp` checks nothing that you compute with them afterwards.
      WannierBerri writes `wannierberri.out` and logs into the working directory of such calls.
    - For point hotspots (a 2D Dirac or Weyl point), WannierBerri's adaptive refinement (`adpt_num_iter`)
      on this system is an exploratory recipe: refine one observable per run, on the full grid, and expect
      the raw symmetry check to fail once the refined mesh is no longer symmetric.
    """
    two_d = _check_bool(two_d, "two_d")
    tol = _check_real(hermitize_tol, "hermitize_tol", minimum=0.0)
    if isinstance(model, TBModel):
        if params is None:
            raise ValueError("params is required for TBModel")
        p = param_vector(model, params)
        if two_d:
            check_plane(model.crystal)
        R, H, tau = hopping_blocks(model, p, two_d=two_d, hermitize_tol=tol)
        with wb_context() as wb:
            return build_system(wb, model, R, H, tau, two_d)
    if isinstance(model, WannierModel):
        if params is not None:
            raise ValueError("params must be None for WannierModel")
        with wb_context() as wb:
            return prepare_wannier_run_system(
                wb, model, two_d=two_d, external_terms=not model._system.force_internal_terms_only, deep=True
            )
    raise ValueError("model must be a TBModel or WannierModel")
