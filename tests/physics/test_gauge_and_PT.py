"""Law B: exact invariances. A response may not depend on the choice of Wannier basis or home cell, and it must
carry the inversion and time-reversal parity its tensor character says. No symmetry projection anywhere."""
from __future__ import annotations

import numpy as np
import pytest

import models as M
import symresp as sr
from _wannier import ALL18, KUBO6, TENSOR_REGISTRY, kubo, rel, static

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")      # coarse-mesh advice: identities hold per k

KW = dict(efermi=[-0.6, 0.1, 0.7], nk=(3, 3, 2), kshift=(0.1, 0.2, 0.3), temp_k=1200.0)
POSITION_DEPENDENT = ("morb", "hall_vector", "ahc", "shc", "spin_drude", "bcd", "gme_orb", "meeo_orb", "meeo_spin",
                      "lfahe_spin_fsea", "lfahe_spin", "quantum_metric", "quantum_metric_sea")


@pytest.fixture(scope="module")
def generic():
    m = M.generic_four_band()
    return m, static(m, ALL18, **KW)


@pytest.fixture(scope="module")
def gauged(generic):
    return M.embed(generic[0], M.generic_gauge())


def test_generic_model_activates_everything(generic):
    """Guards the premise of this file: [H, sigma] != 0 and no tensor component is accidentally zero."""
    m, ref = generic
    k = m.cartesian(M.mesh((3, 3, 2), (0.1, 0.2, 0.3)))
    H, S = m.bloch(k), m.bloch(k, "S")
    assert np.abs(np.einsum("kij,kjls->kils", H, S) - np.einsum("kijs,kjl->kils", S, H)).max() > 0.3
    off = {"ahc": ~np.eye(3, dtype=bool)}                            # antisymmetric: the diagonal is zero by definition
    assert len(ALL18) == 18
    for name in ALL18:
        v = np.abs(ref[name])
        peak = v.max(axis=0)[off.get(name, ...)]
        assert v.max() > 0 and peak.min() > 1e-3 * v.max(), name


# ------------------------------------------------------------------ gauge
def test_unitary_gauge_invariance_of_all_18_observables(generic, gauged):
    """|w_n> -> sum_m |w_m> U_mn(k): H' = U^+ H U, A' = U^+ A U + i U^+ dU (here A = 0), and so on."""
    _, ref = generic
    full = static(gauged, ALL18, external_terms=True, **KW)
    for name in ALL18:
        assert rel(full[name], ref[name]) < 1e-12, name
    # counterfactual: without the position matrices the same basis gives wrong answers, so U(k) is not trivial
    internal = static(gauged, ALL18, external_terms=False, **KW)
    for name in ALL18:
        if name in POSITION_DEPENDENT:
            assert rel(internal[name], ref[name]) > 0.05, name
        else:
            assert rel(internal[name], ref[name]) < 1e-12, name


@pytest.mark.parametrize("kind", ["qiao", "ryoo"])
def test_three_spin_current_constructions_agree_on_a_complete_basis(generic, gauged, kind):
    """Qiao, Ryoo and {s, v}/2 differ only by remote bands; a complete basis has none, even with [H, sigma] != 0."""
    _, ref = generic
    got = static(gauged, ("shc", "spin_drude"), external_terms=True, spin_current_type=kind, **KW)
    for name in got:
        assert rel(got[name], ref[name]) < 1e-12, name


# ------------------------------------------------------------------ parity
def _sign(name, inv, tr):
    s = TENSOR_REGISTRY[name]
    return (-1) ** (s.axial * inv) * (-1) ** (s.t_odd * tr) * (-1) ** (s.rank * inv)


# Physical parities (P, T), written down independently of the registry
PHYSICAL_PARITY = {
    "dos": (1, 1), "electrons": (1, 1), "spin": (1, -1), "morb": (1, -1), "hall_vector": (1, -1), "ahc": (1, -1),
    "drude": (1, 1), "shc": (1, 1), "spin_drude": (1, -1), "bcd": (-1, 1), "gme_orb": (-1, 1), "gme_spin": (-1, 1),
    "meeo_orb": (1, 1), "meeo_spin": (1, 1), "lfahe_spin_fsea": (1, 1), "lfahe_spin": (1, 1),
    "quantum_metric": (1, 1), "quantum_metric_sea": (1, 1)}


@pytest.mark.parametrize("op, inv, tr", [(M.inversion, 1, 0), (M.time_reversal, 0, 1)], ids=["P", "T"])
def test_inversion_and_time_reversal_parity(generic, op, inv, tr):
    m, ref = generic
    kw = {**KW, "kshift": tuple(1 - s for s in KW["kshift"])}        # the mesh {-k}
    got = static(op(m), ALL18, **kw)
    for name in ALL18:
        sign = _sign(name, inv, tr)
        assert sign == PHYSICAL_PARITY[name][1 if tr else 0], f"TENSOR_REGISTRY[{name!r}]"
        assert rel(sign * got[name], ref[name]) < 1e-12, name
    ref_k = kubo(m, KUBO6, eta_ev=0.1, include_fermi_sea=True, **KW)
    got_k = kubo(op(m), KUBO6, eta_ev=0.1, include_fermi_sea=True, **kw)
    for name in KUBO6:
        assert rel(_sign(name, inv, tr) * got_k[name], ref_k[name]) < 1e-12, f"kubo_streda {name}"


def test_polarization_is_polar_and_time_even():
    """A dipole dies in a centrosymmetric crystal and survives time reversal alone."""
    L, p = M.TRICLINIC, np.array([0.3, -0.7, 1.1])
    centro = sr.prepare_crystal_from_arrays(L, [[0, 0, 0]], ["Fe"], [[0.3, 0.7, 1.5]])               # {1, P}
    grey = sr.prepare_crystal_from_arrays(L, [[0, 0, 0], [0.31, 0.22, 0.17], [0.6, 0.45, 0.83]],
                                          ["Fe", "Co", "Ni"], [[0, 0, 0]] * 3)                       # {1, T}
    assert {bool(op.to_tuple()[3]) for op in centro.mtb_ops} == {False} and len(centro.mtb_ops) == 2
    assert {bool(op.to_tuple()[3]) for op in grey.mtb_ops} == {False, True} and len(grey.mtb_ops) == 2
    spec = TENSOR_REGISTRY["polarization"]
    assert (spec.rank, spec.axial, spec.t_odd, spec.evaluable) == (1, False, False, False)
    assert np.abs(sr.project_tensor(centro, p, "polarization")).max() < 1e-14
    assert np.abs(sr.project_tensor(grey, p, "polarization") - p).max() < 1e-14
    assert np.abs(sr.project_tensor(centro, p, "spin") - p).max() < 1e-14                            # axial, T-odd
    assert np.abs(sr.project_tensor(grey, p, "spin")).max() < 1e-14


# ------------------------------------------------------------------ home cells
def test_home_cell_shift_with_offsite_spin_matrices(generic):
    """tau_m -> tau_m + N_m only relabels cells. Off-site S(R) between unequal centres must follow in Convention I."""
    m, ref = generic
    offsite = np.abs(m.S[np.any(m.R != 0, axis=1)]).max()
    assert offsite > 0.05 and np.abs(m.tau[:, None] - m.tau[None]).max(axis=-1)[~np.eye(4, dtype=bool)].min() > 0.1
    s = M.shift_home_cells(m, [[0, 0, 0], [1, 0, -1], [0, -2, 0], [1, 1, 1]])
    got = static(s, ALL18, **KW)
    for name in ALL18:
        assert rel(got[name], ref[name]) < 1e-12, name
    kw = dict(eta_ev=0.1, include_fermi_sea=True, **KW)
    a, b = kubo(m, KUBO6, **kw), kubo(s, KUBO6, **kw)
    for name in KUBO6:
        assert rel(b[name], a[name]) < 1e-12, f"kubo_streda {name}"
