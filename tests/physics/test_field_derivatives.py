"""Law C: a response is a derivative. Each test applies the physical field to H (or to the band energies, or as
Peierls phases), differentiates numerically, and compares sign and magnitude with the analytic tensor."""
from __future__ import annotations

import numpy as np
import pytest

import models as M
from _wannier import rel, static

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")      # coarse-mesh advice: identities hold per k

KW = dict(efermi=[-0.6, 0.1, 0.7], nk=(3, 3, 2), kshift=(0.1, 0.2, 0.3), temp_k=1200.0)


def _zeeman_slope(m, b, B, kw):
    """[O(+B b) - O(-B b)] / 2B of the Hall vector under H + mu_B B b.sigma, at fixed chemical potential."""
    b = np.asarray(b, float)
    up, dn = (static(M.zeeman(m, s * B * b), "hall_vector", **kw)["hall_vector"] for s in (1, -1))
    return (up - dn) / (2 * B)


def test_zeeman_derivative_of_the_hall_vector():
    """lfahe_spin[a, b] = d O_a / d B_b at fixed mu, for all nine (a, b)."""
    m = M.generic_four_band()
    v = static(m, ("lfahe_spin", "meeo_spin", "lfahe_spin_fsea"), **KW)
    B = 1.0                                                           # mu_B B = 0.06 meV << k_B T = 103 meV
    fd = np.stack([_zeeman_slope(m, b, B, KW) for b in np.eye(3)], axis=-1)
    for i in range(len(KW["efermi"])):
        assert np.abs(v["lfahe_spin"][i]).min() > 1e-2 * np.abs(v["lfahe_spin"][i]).max()
        assert np.abs(fd[i] / v["lfahe_spin"][i] - 1).max() < 1e-4
    assert rel(v["meeo_spin"] + v["lfahe_spin_fsea"], v["lfahe_spin"]) < 1e-14
    for part in ("meeo_spin", "lfahe_spin_fsea"):                     # neither term alone is the derivative
        assert np.abs(v[part]).max() > 0.1 * np.abs(v["lfahe_spin"]).max()
        assert rel(v[part], fd) > 0.1


def _projector_geometry(m, kcart, h=7e-4):
    """E_n, Omega_n (A^2), m_n (eV / T), P_n and dP_n from finite differences of band projectors: no Kubo sums.

    <d_a n|X|d_b n> over the complement of n is Tr[P_n d_aP_n X d_bP_n]; Omega_c = -2 Im <d_a n|d_b n> and
    m_c = (e / hbar) Im <d_a n|H - E_n|d_b n> for an electron of charge -e, (a, b, c) cyclic.
    """
    def proj(k):
        U = np.linalg.eigh(m.bloch(k))[1]
        return np.einsum("kin,kjn->knij", U, U.conj())

    H = m.bloch(kcart)
    E, P = np.linalg.eigvalsh(H), proj(kcart)
    dP = [(8 * (proj(kcart + h * x) - proj(kcart - h * x)) - proj(kcart + 2 * h * x) + proj(kcart - 2 * h * x))
          / (12 * h) for x in np.eye(3)]
    X = H[:, None] - E[..., None, None] * np.eye(m.nb)
    om, mo = np.zeros(E.shape + (3,)), np.zeros(E.shape + (3,))
    for c, (a, b) in enumerate(M.CYCLIC):
        om[..., c] = -2 * np.einsum("knij,knjl,knli->kn", P, dP[a], dP[b]).imag
        mo[..., c] = 2 * np.einsum("knij,knjl,knlp,knpi->kn", P, dP[a], X, dP[b]).imag
    return E, om, mo * M.E_CH / (2 * M.hbar) * M.angstrom**2, P, np.array(dP)


def test_orbital_zeeman_derivative_at_fixed_eigenvectors():
    """meeo_orb[a, b] = d O_a / d B_b when only E_n -> E_n - m_n.B moves the occupations."""
    m = M.generic_four_band()
    v = static(m, ("meeo_orb", "hall_vector"), **KW)
    E, om, mo, _, _ = _projector_geometry(m, m.cartesian(M.mesh(KW["nk"], KW["kshift"])))
    mu, kT = np.array(KW["efermi"]), M.KB_EV * KW["temp_k"]

    def hall(B):
        f = 1 / (np.exp((E - mo @ B - mu[:, None, None]) / kT) + 1)
        return -M.SIGMA0 / m.volume * np.einsum("ekn,knc->ec", f, om) / len(E)

    assert rel(hall(np.zeros(3)), v["hall_vector"]) < 1e-8
    B = 5.0
    fd = np.stack([(hall(B * b) - hall(-B * b)) / (2 * B) for b in np.eye(3)], axis=-1)
    for i in range(len(mu)):
        assert rel(fd[i], v["meeo_orb"][i]) < 1e-5
        assert np.abs(fd[i] / v["meeo_orb"][i] - 1).max() < 1e-3      # component by component


def test_orbital_gyrotropy_and_quantum_metric_from_projectors():
    """gme_orb[a, b] = <v_a m_b>; g_ab = Re Tr[P d_aP d_bP], per band at the Fermi level or of the filled space."""
    m = M.generic_four_band()
    v = static(m, ("gme_orb", "quantum_metric", "quantum_metric_sea"), **KW)
    k, h, kT = m.cartesian(M.mesh(KW["nk"], KW["kshift"])), 7e-4, M.KB_EV * KW["temp_k"]
    E, _, mo, P, dP = _projector_geometry(m, k)
    e = lambda q: np.linalg.eigvalsh(m.bloch(q))                      # noqa: E731
    vel = np.stack([(8 * (e(k + h * x) - e(k - h * x)) - e(k + 2 * h * x) + e(k - 2 * h * x)) / (12 * h)
                    for x in np.eye(3)], axis=-1)
    fill, dfill = np.cumsum(P, axis=1), np.cumsum(dP, axis=2)         # projector on the lowest n + 1 bands
    g, gsea = (np.einsum("knij,aknjl,bknli->knab", p, d, d).real for p, d in ((P, dP), (fill, dfill)))
    norm = len(k) * m.volume
    for i, mu in enumerate(KW["efermi"]):
        f = 1 / (np.exp((E - mu) / kT) + 1)
        w, step = f * (1 - f) / kT, f - np.append(f[:, 1:], np.zeros((len(k), 1)), axis=1)
        gme = np.einsum("kn,kna,knb->ab", w, vel, mo) / norm * M.E_CH / M.angstrom**2                # A
        assert rel(v["gme_orb"][i], gme) < 1e-6
        assert rel(v["quantum_metric"][i], np.einsum("kn,knab->ab", w, g) / norm) < 1e-6
        assert rel(v["quantum_metric_sea"][i], np.einsum("kn,knab->ab", step, gsea) / norm) < 1e-6


def test_orbital_magnetization_from_peierls_flux():
    """morb = -dOmega/dB from the EIGENVALUES of the crystal in a uniform field of +-1/q flux quanta per cell.

    In the gap M varies with slope C e/h in mu (the omega term); in the band the moment term dominates the
    difference. Agreement at every mu pins the sign and weight of both terms. The finite-q error is O(1/q^2).
    """
    m = M.qwz(u=-1.2, e1=0.15)
    T, kT = 1000.0, M.KB_EV * 1000.0
    k = m.cartesian(M.mesh((48, 48, 1)))
    E = np.linalg.eigvalsh(m.bloch(k))
    assert E[:, 0].max() < -0.15 and E[:, 1].min() > 1.15
    mu = np.array([-1.6, -1.0, 0.0, 0.5, 1.5])                        # band, band, gap, gap, upper band
    morb = static(m, "morb", efermi=mu, nk=(48, 48, 1), temp_k=T)["morb"]
    assert np.abs(morb[:, :2]).max() < 1e-12 and np.abs(morb[:, 2]).min() > 0.01

    def grand(p, q):                                                  # grand potential per cell, eV
        e = M.peierls_spectrum(m, p, q, max(1, 48 // q), 48)
        return -kT * np.logaddexp(0, (mu[:, None, None] - e) / kT).sum(axis=-1).mean(axis=-1) / q

    Mz = {}
    for q in (24, 48):
        B = M.FLUX_QUANTUM_A2 / (m.lattice[0, 0] * m.lattice[1, 1]) / q
        Mz[q] = -(grand(1, q) - grand(-1, q)) / (2 * B) / M.MU_B_EV
    err24, err48 = (np.abs(Mz[q] - morb[:, 2]) for q in (24, 48))
    assert np.all(err48 < 0.3 * err24)                                # quadratic convergence in the flux
    limit = (4 * Mz[48] - Mz[24]) / 3
    assert np.abs(limit / morb[:, 2] - 1).max() < 1e-2
    assert np.abs(limit / morb[:, 2] - 1)[2:4].max() < 1e-3           # both gap values


def test_boundary_zeeman_response_of_a_kramers_magnet_is_conical():
    """DOCUMENTED LIMIT, not an identity: with PT-Kramers bands the B -> 0 slope is not linear in the direction of B.

    B splits each doublet along a k-dependent axis fixed by B, however weak B is, so no 3x3 tensor describes the
    slope. `lfahe_spin` (cluster traces at B = 0) is then not the finite-B derivative.
    """
    m = M.pt_magnet()
    E = np.linalg.eigvalsh(m.bloch(m.cartesian(M.mesh((12, 12, 1)))))
    assert np.abs(E[:, ::2] - E[:, 1::2]).max() < 1e-13
    kw = dict(efermi=-0.7, nk=(16, 16, 1), kshift=(0.5, 0.5, 0.0), temp_k=600.0)
    assert np.abs(static(m, "hall_vector", **kw)["hall_vector"]).max() < 1e-10
    x, y, xy = (_zeeman_slope(m, b, 5.0, kw)[0] for b in ([1, 0, 0], [0, 1, 0], [1, 1, 0]))
    again = _zeeman_slope(m, [1, 1, 0], 10.0, kw)[0]
    assert rel(again, xy) < 1e-4                                      # the one-sided slope itself is converged
    assert np.abs(xy - x - y).max() > 0.02 * np.abs(xy).max()         # yet D(x + y) != D(x) + D(y)
    tensor = static(m, "lfahe_spin", **kw)["lfahe_spin"][0]
    assert rel(tensor[:, 0], x) > 0.02
