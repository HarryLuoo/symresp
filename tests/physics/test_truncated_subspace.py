"""Truncated-subspace oracle: a Wannier model that keeps 4 (or 6) of 8 bands must still give the 8-band answer.

The parent is an ordinary 8-band lattice model. The Wannier basis W(k) is a finite Fourier series, so Ham, SS, AA,
BB, CC, FF, SH, SR, SHR, SA and SHA of the small model are exact and any mismatch belongs to the response code.

What theory allows (and these tests pin):
* Geometric tensors of occupied bands need the remote bands only through AA, BB, CC, FF: exact.
* For the isolated lower group, H W = W h gives BB = H.AA and SH = S.H identically. Only CC, FF, SR, SHR carry
  remote bands there. BB != H.AA and SH != S.H need a basis that is not H-invariant: the 6-band frozen-window one.
* `shc` in Wannier interpolation sums intermediate states INSIDE the Wannier space. SR / SHR repair the matrix
  elements <n|{s, v}|l>, never the missing states l. So it must match the parent's sum restricted to those l.
"""
from __future__ import annotations

import numpy as np
import pytest

import models as M
from _wannier import ALL18, rel, static

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")      # coarse-mesh advice: identities hold per k

KW = dict(efermi=[-1.5, -0.9, 1.25], nk=(3, 3, 2), kshift=(0.1, 0.2, 0.3), temp_k=300.0)    # band, band, gap
SUMS_OVER_STATES = ("shc", "lfahe_spin_fsea", "lfahe_spin")          # intermediate states limited to the Wannier space
EXACT = tuple(n for n in ALL18 if n not in SUMS_OVER_STATES + ("spin_drude",))
NEEDS_EXTERNAL = ("ahc", "morb", "quantum_metric", "quantum_metric_sea", "gme_orb", "bcd", "meeo_orb", "meeo_spin")


@pytest.fixture(scope="module")
def system():
    parent, W4, W6 = M.eight_band_parent()
    return parent, M.embed(parent, W4), M.embed(parent, W6)


@pytest.fixture(scope="module")
def truth(system):
    return static(system[0], ALL18, **KW)


def _bloch_set(m):
    k = m.cartesian(M.mesh(KW["nk"], KW["kshift"]))
    return {n: m.bloch(k, n) for n in ("H", "S", *m.ext)}


def test_the_subspace_matrices_are_genuinely_truncated(system):
    parent, w4, w6 = system
    k = parent.cartesian(M.mesh((6, 6, 6)))
    E8, E4, E6 = (np.linalg.eigvalsh(m.bloch(k)) for m in system)
    assert E8[:, 4].min() - E8[:, 3].max() > 1.5
    assert np.abs(E4 - E8[:, :4]).max() < 1e-12 and np.abs(E6[:, :4] - E8[:, :4]).max() < 1e-12
    assert np.abs(E6[:, 4:] - E8[:, 4:6]).max() > 0.1                # the extra two are not eigenstates of the parent

    def defects(m):
        X = _bloch_set(m)
        H, S, A = X["H"], X["S"], X["AA"]
        AHA = np.stack([1j * (np.einsum("kij,kjl,kln->kin", A[..., a], H, A[..., b])
                              - np.einsum("kij,kjl,kln->kin", A[..., b], H, A[..., a])) for a, b in M.CYCLIC], axis=-1)
        SA = np.einsum("kijs,kjla->kilas", S, A)
        return {"BB - H A": np.abs(X["BB"] - np.einsum("kij,kjla->kila", H, A)).max(),
                "SH - S H": np.abs(X["SH"] - np.einsum("kijs,kjl->kils", S, H)).max(),
                "CC - A H A": np.abs(X["CC"] - AHA).max(),
                "FF - A A": np.abs(X["FF"] - np.einsum("kija,kjlb->kilab", A, A)).max(),
                "SR - S A": np.abs(X["SR"] - SA).max(), "SA - S A": np.abs(X["SA"] - SA).max(),
                "SHR - SH A": np.abs(X["SHR"] - np.einsum("kijs,kjla->kilas", X["SH"], A)).max()}

    d4, d6 = defects(w4), defects(w6)
    assert d4.pop("BB - H A") < 1e-12 and d4.pop("SH - S H") < 1e-12  # forced by H-invariance of an isolated group
    assert min(d4.values()) > 0.05, d4
    assert min(d6.values()) > 0.05, d6                               # frozen window: everything is truncated


@pytest.mark.parametrize("which", [1, 2], ids=["isolated-4", "frozen-window-6"])
def test_small_model_reproduces_the_parent(system, truth, which):
    m = system[which]
    got = static(m, EXACT, external_terms=True, **KW)
    for name in EXACT:
        for i in range(len(KW["efermi"])):
            if name == "quantum_metric_sea" and which == 1 and i > 0:
                continue                                             # known defect, see the xfail below
            if np.abs(truth[name][i]).max() > 1e-6 * np.abs(truth[name]).max():    # Fermi-surface terms die in the gap
                assert rel(got[name][i], truth[name][i]) < 1e-10, (name, KW["efermi"][i])
    internal = static(m, EXACT, external_terms=False, **KW)
    for name in NEEDS_EXTERNAL:
        assert rel(internal[name], truth[name]) > 0.1, name


@pytest.mark.xfail(strict=True, reason="compute_responses drops the f_top Tr[g_full] term of quantum_metric_sea: "
                   "its prefix-cut loop stops before the prefix holding ALL Wannier bands, whose metric vanishes only "
                   "for a complete basis (the morb branch does include it)")
def test_quantum_metric_sea_with_every_wannier_band_occupied(system, truth):
    """KNOWN DEFECT: mu in the gap above an isolated Wannier group gives 0 instead of the parent's metric."""
    got = static(system[1], "quantum_metric_sea", external_terms=True, **KW)
    assert rel(got["quantum_metric_sea"][2], truth["quantum_metric_sea"][2]) < 1e-10


@pytest.mark.parametrize("which", [1, 2], ids=["isolated-4", "frozen-window-6"])
def test_fermi_surface_spin_conductivity_needs_the_full_spin_velocity(system, truth, which):
    """<n|{s, v}|n> on occupied bands involves remote bands: qiao and ryoo carry them, {S, V}/2 cannot."""
    err = {}
    for kind in ("qiao", "ryoo", "simple"):
        got = static(system[which], "spin_drude", external_terms=True, spin_current_type=kind, **KW)
        err[kind] = rel(got["spin_drude"], truth["spin_drude"])
    assert err["qiao"] < 1e-10 and err["ryoo"] < 1e-10 and err["simple"] > 0.02, err


def _parent_shc(parent, keep):
    """Parent Kubo sum, intermediate states restricted to the lowest `keep` bands."""
    k = parent.cartesian(M.mesh(KW["nk"], KW["kshift"]))
    E, U = np.linalg.eigh(parent.bloch(k))
    V, S = (np.einsum("kim,kija,kjn->kmna", U.conj(), X, U) for X in (parent.bloch(k, der=1), parent.bloch(k, "S")))
    J = 0.5 * (np.einsum("kmls,klna->kmnas", S, V) + np.einsum("kmla,klns->kmnas", V, S))
    dE = E[:, :, None] - E[:, None, :] + np.where(np.eye(parent.nb), np.inf, 0)
    dE[:, :, keep:] = np.inf
    out = []
    for mu in KW["efermi"]:
        f = 1 / (np.exp((E - mu) / (M.KB_EV * KW["temp_k"])) + 1)
        out.append(np.einsum("kn,knlas,klnb->abs", f, J / dE[..., None, None]**2, V).imag)
    return -M.SIGMA0 / parent.volume / len(k) * np.array(out)         # (-1/2)(-e^2/hbar)(-2 Im)


def test_spin_hall_conductivity_sums_inside_the_wannier_space(system, truth):
    parent, w4, _ = system
    assert rel(_parent_shc(parent, 8), truth["shc"]) < 1e-10
    inside = _parent_shc(parent, 4)
    remote = rel(inside, truth["shc"])
    for kind in ("qiao", "ryoo"):
        got = static(w4, "shc", external_terms=True, spin_current_type=kind, **KW)["shc"]
        assert rel(got, inside) < 1e-10, kind                        # exact, with the intermediate states it has
        assert rel(got, truth["shc"]) < 1.001 * remote               # and no further from the full answer than that
    simple = static(w4, "shc", external_terms=True, **KW)["shc"]
    internal = static(w4, "shc", external_terms=False, **KW)["shc"]
    assert remote < 0.2 and min(rel(simple, inside), rel(internal, inside), rel(internal, truth["shc"])) > 0.5
