"""Law C: `kubo_streda` against the Kubo-Bastin formula evaluated with Green's-function matrices only.

The oracle inverts (eps +- i eta - H(k)) at each energy and integrates: it has no eigenvector, no eigenvalue, no
band index, and none of the closed-form kernels of the package. With j the current vertex, v_b = dH/dk_b and
D = G^R - G^A,

  Bastin:            K_ab = -(1/2pi) Re int de f(e) Tr[ j_a dG^R/de v_b D - j_a D v_b dG^A/de ]
  Kubo-Greenwood:    S_ab = -(1/4pi) int de (-f') Tr[ j_a D v_b D ]            (dissipative part of K)
  Streda I:          K^I_ab = (1/4pi) int de (-f') Tr[ j_a D v_b G^A - j_a G^R v_b D ]

sigma = e^2 / (hbar V N_k) sum_k K; j = v_a for charge, j = -(1/2) {s, v_a} / 2 for spin.
"""
from __future__ import annotations

import numpy as np
import pytest

import models as M
from _wannier import KUBO6, kubo, rel, static

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")      # coarse-mesh advice: identities hold per k

NK, SHIFT = (3, 2, 2), (0.1, 0.2, 0.3)
MU = [-0.6, 0.15, 0.7]


# ------------------------------------------------------------------ the oracle
def _panels(a, b, width, n=16):
    """Composite Gauss-Legendre nodes and weights on [a, b]."""
    x, w = np.polynomial.legendre.leggauss(n)
    e = np.linspace(a, b, max(2, int(np.ceil((b - a) / width)) + 1))
    h = 0.5 * np.diff(e)[:, None]
    return (0.5 * (e[1:] + e[:-1])[:, None] + h * x).ravel(), np.broadcast_to(h * w, (len(h), n)).ravel()


def _sea_nodes(lo, top, width):
    """(-inf, top]: panels on [lo, top], then e = lo - (1 - t) / t for the algebraic tail."""
    e, w = _panels(lo, top, width)
    t, wt = np.polynomial.legendre.leggauss(64)
    t, wt = 0.5 * (t + 1), 0.5 * wt
    return np.concatenate([lo - (1 - t) / t, e]), np.concatenate([wt / t**2, w])


def _vertices(m, k):
    H, V = m.bloch(k), np.moveaxis(m.bloch(k, der=1), -1, 1)
    if m.S is None:
        return H, V, None
    S = np.moveaxis(m.bloch(k, "S"), -1, 1)
    J = -0.25 * (np.einsum("ksij,kajl->kasil", S, V) + np.einsum("kaij,ksjl->kasil", V, S))
    return H, V, J.reshape(len(k), 9, m.nb, m.nb)


def bastin(m, mu, eta, *, kT=0.0, nk=NK, shift=SHIFT):
    """{observable: value} at one mu; keys 'ahc' / 'shc' use the full Bastin formula, 'ahc1' / 'shc1' Streda I."""
    k = m.cartesian(M.mesh(nk, shift))
    H, V, J = _vertices(m, k)
    one, nkpt = np.eye(m.nb), len(k)
    bound = np.abs(H).sum(axis=-1).max() + 1.0                        # Gershgorin: no spectrum beyond +-bound
    C = M.SIGMA0 / (m.volume * nkpt)

    def green(e):                                                     # (nq, nk, n, n)
        return np.linalg.inv((e[:, None, None, None] + 1j * eta) * one - H[None])

    def tr(j, X, v, Y, w):                                            # sum_q w_q sum_k Tr[j_a X v_b Y]
        jX = np.einsum("kaij,qkjl->qkail", j, X)
        vY = np.einsum("kbij,qkjl,q->qkbil", v, Y, w)
        return np.einsum("qkail,qkbli->ab", jX, vY)

    if kT:
        es, ws = _panels(mu - 38 * kT, mu + 38 * kT, min(eta, kT))
        x = np.exp((es - mu) / kT)
        ws = ws * x / (1 + x)**2 / kT
        en, wn = _sea_nodes(-bound, mu + 38 * kT, min(eta, kT))
        wn = wn / (np.exp(np.maximum(en - mu, -700 * kT) / kT) + 1)
    else:
        es, ws = np.array([float(mu)]), np.ones(1)
        en, wn = _sea_nodes(min(-bound, mu - 1), mu, eta)

    out, acc = {}, {}
    for q in range(0, len(es), 64):
        GR, w = green(es[q:q + 64]), ws[q:q + 64]
        GA = np.conj(np.swapaxes(GR, -1, -2))
        D = GR - GA
        out["dos"] = out.get("dos", 0) - np.einsum("q,qkii->", w, GR).imag / np.pi / nkpt
        for name, j in (("c", V), ("s", J)):
            if j is not None:
                acc[name, "KG"] = acc.get((name, "KG"), 0) - tr(j, D, V, D, w).real / (4 * np.pi)
                acc[name, "I"] = acc.get((name, "I"), 0) + (tr(j, D, V, GA, w) - tr(j, GR, V, D, w)).real / (4 * np.pi)
    for q in range(0, len(en), 64):
        GR, w = green(en[q:q + 64]), wn[q:q + 64]
        GA = np.conj(np.swapaxes(GR, -1, -2))
        D = GR - GA
        for name, j in (("c", V), ("s", J)):
            if j is not None:
                t = tr(j, -GR @ GR, V, D, w) - tr(j, D, V, -GA @ GA, w)
                acc[name, "B"] = acc.get((name, "B"), 0) - t.real / (2 * np.pi)

    def spin(X):                                                      # ((a, s), b) -> (a, b, s)
        return np.swapaxes(X.reshape(3, 3, 3), 1, 2)

    out["drude"] = C * acc["c", "KG"]
    for key, part in (("ahc", "B"), ("ahc1", "I")):
        out[key] = C * (acc["c", part] - acc["c", "KG"])
        out[key.replace("ahc", "hall_vector")] = np.array([out[key][a, b] for a, b in M.CYCLIC])
    if J is not None:
        out["spin_drude"] = C * spin(acc["s", "KG"])
        out["shc"], out["shc1"] = (C * spin(acc["s", p] - acc["s", "KG"]) for p in ("B", "I"))
    return out


# ------------------------------------------------------------------ comparisons
def _compare(m, mu, eta, sea, tol, **kw):
    temp_k = kw.pop("temp_k", 0.0)
    got = kubo(m, KUBO6, efermi=mu, eta_ev=eta, include_fermi_sea=sea, temp_k=temp_k, **kw)
    for i, x in enumerate(mu):
        ref = bastin(m, x, eta, kT=M.KB_EV * temp_k, nk=kw["nk"], shift=kw["kshift"])
        for name in KUBO6:
            key = name if sea or name not in ("ahc", "hall_vector", "shc") else name + "1"
            assert np.abs(ref[key]).max() > 0
            assert rel(got[name][i], ref[key]) < tol, (name, x)


@pytest.mark.parametrize("sea", [True, False], ids=["bastin", "streda-I"])
def test_zero_temperature(sea):
    m = M.generic_four_band()
    _compare(m, MU, 0.12, sea, 1e-10, nk=NK, kshift=SHIFT)
    a, b = (kubo(m, "ahc", efermi=MU, eta_ev=0.12, include_fermi_sea=s, nk=NK)["ahc"] for s in (True, False))
    assert rel(a, b) > 0.05                                           # the two definitions do differ here


@pytest.mark.parametrize("sea", [True, False], ids=["bastin", "streda-I"])
@pytest.mark.parametrize("temp_k", [300.0, 2000.0], ids=["kT<eta", "kT>eta"])
def test_finite_temperature(sea, temp_k):
    _compare(M.generic_four_band(), [-0.6, 0.7], 0.06, sea, 1e-9, nk=(2, 1, 2), kshift=SHIFT, temp_k=temp_k)


def _with_spectrum(m, kfrac, energies):
    """`m` with an on-site term chosen so that H(k) has exactly these eigenvalues at one k."""
    k = m.cartesian(np.atleast_2d(kfrac))
    H = m.bloch(k)[0]
    U = np.linalg.eigh(H)[1]
    ph = np.exp(1j * (k @ (m.tau @ m.lattice).T))[0]
    Hr = m.H.copy()
    Hr[np.flatnonzero(~m.R.any(axis=1))[0]] += ph[:, None] * ((U * energies) @ U.conj().T - H) * ph.conj()[None, :]
    return M.replace(m, H=Hr)


@pytest.mark.parametrize("sea", [True, False], ids=["bastin", "streda-I"])
def test_near_degenerate_pair(sea):
    """|E_1 - E_2| = 1e-5 eta: the Hall kernel is a 0/0 limit there."""
    eta, kf = 0.1, (0.1, 0.2, 0.3)
    m = _with_spectrum(M.generic_four_band(), kf, [0.1, 0.1 + 1e-5 * eta, 0.9, 1.4])
    gap = np.diff(np.linalg.eigvalsh(m.bloch(m.cartesian(np.atleast_2d(kf)))[0]))[0]
    assert abs(gap / (1e-5 * eta) - 1) < 1e-6
    _compare(m, [0.05, 0.1, 0.4], eta, sea, 1e-10, nk=(1, 1, 1), kshift=kf)
    # two bands only: the whole Hall signal (about 1e-5 of drude) is that pair
    m = _with_spectrum(M.tilted_dirac(), kf, [0.1, 0.1 + 1e-5 * eta])
    got = kubo(m, ("ahc", "drude"), efermi=0.05, eta_ev=eta, include_fermi_sea=sea, nk=(1, 1, 1), kshift=kf)
    ref = bastin(m, 0.05, eta, nk=(1, 1, 1), shift=kf)
    ahc = ref["ahc" if sea else "ahc1"]
    assert 1e-8 < np.abs(ahc).max() / np.abs(ref["drude"]).max() < 1e-3
    assert rel(got["ahc"][0], ahc) < 1e-8
    assert np.abs(got["ahc"][0] - ahc).max() < 1e-10 * np.abs(ref["drude"]).max()


def test_clean_limit_approaches_boltzmann_and_berry():
    """eta -> 0 at k_B T >> eta: kubo_streda -> compute_responses with tau = hbar / (2 eta)."""
    m, names = M.generic_four_band(), ("drude", "spin_drude", "ahc", "shc")
    kw = dict(efermi=[-0.6, 0.7], nk=(3, 3, 2), kshift=SHIFT, temp_k=2000.0)
    err = {n: [] for n in names}
    for eta in (0.1, 0.01, 0.003):
        a = kubo(m, names, eta_ev=eta, include_fermi_sea=True, **kw)
        b = static(m, names, tau_fs=M.HBAR_EV_FS / (2 * eta), **kw)
        for n in names:
            err[n].append(rel(a[n], b[n]))
    for n in names:
        assert err[n][0] > err[n][1] > err[n][2], (n, err[n])
        assert err[n][2] < 0.01 and err[n][2] < 0.1 * err[n][0], (n, err[n])


def test_boundary_fermi_surface_term_misses_the_chern_plateau():
    """DOCUMENTED LIMIT: in a gap the Streda-I term alone vanishes with eta; the quantized -C e^2/h is all Fermi sea."""
    m = M.qwz(u=-1.0)
    kw = dict(efermi=0.0, nk=(40, 40, 1), kshift=(0.5, 0.5, 0.0))
    sheet = m.lattice[2, 2] * 1e-8 / M.G0                             # S/cm -> e^2/h per layer
    surf = [kubo(m, "ahc", eta_ev=e, include_fermi_sea=False, **kw)["ahc"][0, 0, 1] * sheet for e in (0.1, 0.01, 0.001)]
    sea = [kubo(m, "ahc", eta_ev=e, include_fermi_sea=True, **kw)["ahc"][0, 0, 1] * sheet for e in (0.1, 0.01, 0.001)]
    assert abs(surf[0]) > abs(surf[1]) > abs(surf[2]) and abs(surf[2]) < 2e-3
    assert abs(sea[0] + 1) > abs(sea[1] + 1) and abs(sea[2] + 1) < 1e-4
