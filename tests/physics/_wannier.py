"""Hands a `models.RModel` to symresp: the only bridge between the pure-NumPy models and the package under test."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import symresp as sr
from symresp.symmetry_tensors import ALL_OBSERVABLES, TENSOR_REGISTRY
from symresp.wb_bridge import wb_context

ALL18 = tuple(ALL_OBSERVABLES)
KUBO6 = ("dos", "drude", "ahc", "hall_vector", "shc", "spin_drude")


@lru_cache(maxsize=None)
def _p1_crystal(lattice):
    """Three different magnetic atoms at general positions: space group P1, no constraint on any tensor."""
    return sr.prepare_crystal_from_arrays(
        np.array(lattice), [[0.03, 0.07, 0.11], [0.41, 0.23, 0.31], [0.19, 0.57, 0.71]], ["Fe", "Co", "Ni"],
        [[0.3, 0.7, 1.5], [0.9, -0.2, 0.4], [-0.5, 1.1, 0.6]])


def wannier(m, crystal=None):
    """`WannierModel` carrying every matrix of `m` (spin from `S`, position matrices from `ext`)."""
    if crystal is None:
        crystal = _p1_crystal(tuple(map(tuple, m.lattice)))
    with wb_context() as wb:
        from wannierberri.fourier.rvectors import Rvectors
        s = wb.system.System_R(force_internal_terms_only=not m.ext, silent=True, spinor=m.S is not None,
                               periodic=[True] * 3)
        s.real_lattice, s.num_wann = np.array(m.lattice), m.nb
        s.set_wannier_centers(wannier_centers_red=m.tau)
        s.rvec = Rvectors(lattice=m.lattice, iRvec=m.R, shifts_left_red=m.tau)
        s.set_R_mat("Ham", m.H.copy())
        for name, X in {**m.ext, **({} if m.S is None else {"SS": m.S})}.items():
            s.set_R_mat(name, X.copy())
        return sr.WannierModel(s, crystal, spin_order="spinless" if m.S is None else "spn")


def static(m, obs, crystal=None, **kw):
    """Raw (never symmetry-projected) `compute_responses` values."""
    kw.setdefault("symmetry", "raw")
    return sr.compute_responses(wannier(m, crystal), None, obs, **kw).values


def kubo(m, obs, crystal=None, **kw):
    kw.setdefault("symmetry", "raw")
    return sr.kubo_streda(wannier(m, crystal), None, obs, **kw).values


def rel(x, ref):
    """max |x - ref| / max |ref|."""
    return float(np.max(np.abs(np.asarray(x) - ref)) / np.max(np.abs(ref)))


__all__ = ["ALL18", "KUBO6", "TENSOR_REGISTRY", "kubo", "rel", "static", "wannier"]
