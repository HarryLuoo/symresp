"""Shared response kernels, exact thermal cluster weights and Bloch diagonalization.

There is no separate engine here: `compute_responses` evaluates every static tensor through
WannierBerri 26.11, and this module holds what its `ExactThermalStaticCalculator` and `kubo_streda`
share. `OBSERVABLE_KERNELS` maps each observable to its trace, its weight (f, -df/dE or the orbital
magnetization pair) and its unit constant; `clusters` groups degenerate states; `occupation_weights`
gives exact Fermi-Dirac, Gaussian or step weights at the cluster mean energies; `ClusterAccumulator`
holds the running sums. `mesh` and `bloch` give the k mesh and the Convention-I Bloch data of
`kubo_streda`. The module never imports WannierBerri.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.constants import angstrom, e as elementary_charge, electron_mass, hbar, k as k_boltzmann
from scipy.constants import physical_constants
from scipy.special import expit, ndtr

# WannierBerri 26.11 conversion factors (factors.py), rebuilt here so this module never imports it
EV_AU = physical_constants['electron volt-hartree relationship'][0]
BOHR = physical_constants['Bohr radius'][0] / angstrom
BOHR_MAGNETON = elementary_charge * hbar / (2 * electron_mass)
FACTOR_MORB = EV_AU / BOHR**2                       # + eV_au / bohr^2: eV Angstrom^2 -> mu_B, sign in formula
FAC_ORB_Z = elementary_charge / 2 / hbar * angstrom**2
FAC_SPIN_Z = hbar / (2 * electron_mass)
FACTOR_AHC = -(elementary_charge**2 / hbar / angstrom)
FACTOR_OHMIC = elementary_charge**2 / hbar / angstrom * 1e-15 * elementary_charge / hbar     # tau = 1 fs
FACTOR_GME_ORB = (-(elementary_charge * angstrom**2) * elementary_charge / (2 * hbar) / BOHR_MAGNETON
                  * BOHR_MAGNETON / angstrom**2)
FACTOR_GME_SPIN = -BOHR_MAGNETON / angstrom**2
FACTOR_LFAHE_SPIN = FACTOR_AHC * hbar / (2 * electron_mass)
KB_EV = k_boltzmann / elementary_charge             # eV / K

ALPHA = (1, 2, 0)
BETA = (2, 0, 1)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
_HERMITE_X, _HERMITE_W = np.polynomial.hermite.hermgauss(64)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)
# thermal coordinate q on [-64, 0] and [0, 64], each split into 4 panels of 64 Gauss-Legendre points,
# times the kernel expit(q) expit(-q). The spec's [-36, 36] drops a kernel tail e^-36 that is ~1e-9
# relative in deep Gaussian tails; e^-64 is not. Panels of width 16 resolve the kernel poles at +-i pi.
_Q_EDGES = np.linspace(-64.0, 64.0, 9)
_THERMAL_Q = np.concatenate([0.5 * (b - a) * _GL_X + 0.5 * (a + b) for a, b in zip(_Q_EDGES[:-1], _Q_EDGES[1:])])
_THERMAL_W = (np.concatenate([0.5 * (b - a) * _GL_W for a, b in zip(_Q_EDGES[:-1], _Q_EDGES[1:])])
              * expit(_THERMAL_Q) * expit(-_THERMAL_Q))

# obs -> (trace key, weight kind, constant(V, tau_fs)); the constant multiplies sum_k / N_k.
# Per-cell quantities carry no 1/V; intensive ones carry 1/V (Angstrom^-3).
OBSERVABLE_KERNELS = {
    "dos": ("count", "w", lambda V, tau: 1.0),
    "electrons": ("count", "f", lambda V, tau: 1.0),
    "spin": ("spin", "f", lambda V, tau: 1.0),
    "morb": ("morb", "morb", lambda V, tau: FACTOR_MORB),
    "hall_vector": ("omega", "f", lambda V, tau: FACTOR_AHC / 100 / V),
    "shc": ("spinomega", "f", lambda V, tau: -FACTOR_AHC / 2 / 100 / V),
    "lfahe_spin_fsea": ("pert", "f", lambda V, tau: FACTOR_LFAHE_SPIN / 100 / V),
    "quantum_metric_sea": ("qm_sea", "f", lambda V, tau: 1.0 / V),
    "drude": ("velvel", "w", lambda V, tau: FACTOR_OHMIC * tau / 100 / V),
    "spin_drude": ("spinvelvel", "w", lambda V, tau: -FACTOR_OHMIC / 2 * tau / 100 / V),
    "bcd": ("velomega", "w", lambda V, tau: 1.0 / V),
    "gme_orb": ("velmorb", "w", lambda V, tau: FACTOR_GME_ORB / V),
    "gme_spin": ("velspin", "w", lambda V, tau: FACTOR_GME_SPIN / V),
    "meeo_orb": ("omegamorb", "w", lambda V, tau: -FAC_ORB_Z * FACTOR_AHC / 100 / V),
    "meeo_spin": ("omegaspin", "w", lambda V, tau: -FAC_SPIN_Z * FACTOR_AHC / 100 / V),
    "quantum_metric": ("qm_band", "w", lambda V, tau: 1.0 / V),
}
DERIVED = {"ahc": ("hall_vector",), "lfahe_spin": ("meeo_spin", "lfahe_spin_fsea")}
TRACE_SHAPES = {"count": (), "spin": (3,), "omega": (3,), "hminus": (3,), "spinomega": (3, 3, 3),
                "pert": (3, 3), "qm_sea": (3, 3), "velvel": (3, 3), "spinvelvel": (3, 3, 3),
                "velomega": (3, 3), "velmorb": (3, 3), "velspin": (3, 3), "omegamorb": (3, 3),
                "omegaspin": (3, 3), "qm_band": (3, 3)}


def base_observables(observables):
    """The directly evaluated observables needed for `observables` (derived ones expanded)."""
    out = []
    for name in observables:
        for b in DERIVED.get(name, (name,)):
            if b not in out:
                out.append(b)
    return out


def trace_keys(base):
    keys = set()
    for name in base:
        key = OBSERVABLE_KERNELS[name][0]
        keys.update(("hminus", "omega") if key == "morb" else (key,))
    return keys


def hall_to_ahc(O):
    """sigma_ab = eps_abk O_k for O of shape (..., 3)."""
    A = np.zeros(O.shape[:-1] + (3, 3))
    for k in range(3):
        a, b = ALPHA[k], BETA[k]
        A[..., a, b] = O[..., k]
        A[..., b, a] = -O[..., k]
    return A


# ------------------------------------------------------------------ clusters and weights
def clusters(E, degen_thresh):
    """Contiguous blocks [i0, i1) of sorted energies, split wherever E[i+1] - E[i] > degen_thresh."""
    cuts = np.flatnonzero(np.diff(E) > degen_thresh) + 1
    edges = np.concatenate(([0], cuts, [len(E)]))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def _fermi(Ebar, mu, kT):
    x = (mu[None, :] - Ebar[:, None]) / kT
    f = expit(x)
    w = f * expit(-x) / kT
    L = kT * np.logaddexp(0.0, x)
    return f, w, L


def _gauss(u, s):
    """Gaussian occupation, -df/dE and grand-potential primitive at u = mu - E for std s."""
    f = ndtr(u / s)
    w = np.exp(-0.5 * (u / s)**2) / (np.sqrt(2 * np.pi) * s)
    return f, w, u * f + s**2 * w


def extended_thresholds(efermi, dE):
    """[ef[0] - dE, *ef, ef[-1] + dE]: the T = 0 occupation thresholds of a uniform grid."""
    ef = np.asarray(efermi, float)
    return np.concatenate(([ef[0] - dE], ef, [ef[-1] + dE]))


def occupation_weights(Ebar, efermi, *, temp_k, eta_ev, dE=None):
    """(f, w, L) of shape (n_clusters, nE) at the cluster mean energies `Ebar`.

    `temp_k > 0`: Fermi-Dirac; `eta_ev > 0`: Gaussian of standard deviation sigma = eta_ev. Both
    positive: the exact convolution, by 64-point Gauss-Hermite over the Fermi expressions when
    sigma <= kT, else by composite 64-point Gauss-Legendre in q = (mu' - mu)/kT on [-64, 0] and [0, 64]
    over the Gaussian expressions against expit(q) expit(-q). Both zero: the step occupation and,
    for a uniform grid of spacing dE, the centered two-bin derivative, both read off ONE mask
    Ebar <= ef_ext over the extended thresholds, so dos[i] == (electrons[i+1] - electrons[i-1]) / (2 dE)
    holds exactly.
    """
    Ebar = np.asarray(Ebar, float)
    mu = np.asarray(efermi, float)
    if temp_k > 0 and eta_ev == 0:
        return _fermi(Ebar, mu, KB_EV * temp_k)
    if temp_k == 0 and eta_ev > 0:
        return _gauss(mu[None, :] - Ebar[:, None], eta_ev)
    if temp_k > 0 and eta_ev > 0:
        kT, s = KB_EV * temp_k, eta_ev
        u0 = (mu[None, :] - Ebar[:, None])[..., None]
        if s <= kT:                    # narrow Gaussian: Gauss-Hermite over the Fermi expressions
            x = (u0 + np.sqrt(2) * s * _HERMITE_X) / kT
            wq = _HERMITE_W / np.sqrt(np.pi)
            fq = expit(x)
            parts = (fq, fq * expit(-x) / kT, kT * np.logaddexp(0.0, x))
        else:                          # wide Gaussian: Gauss-Legendre in q over the Gaussian expressions
            wq = _THERMAL_W
            parts = _gauss(u0 + kT * _THERMAL_Q, s)
        return tuple(p @ wq for p in parts)
    d = mu[None, :] - Ebar[:, None]
    L = np.maximum(d, 0.0)
    if dE is None:
        return (Ebar[:, None] <= mu[None, :]).astype(float), None, L
    M = (Ebar[:, None] <= extended_thresholds(mu, dE)[None, :]).astype(float)
    return M[:, 1:-1], (M[:, 2:] - M[:, :-2]) / (2.0 * dE), L


class ClusterAccumulator:
    """Running sums sum_k sum_C weight_C(mu) trace_C per base observable; `values` applies the constants."""

    def __init__(self, base, efermi, *, temp_k, eta_ev, dE):
        self.base, self.efermi = list(base), np.asarray(efermi, float)
        self.temp_k, self.eta_ev, self.dE = temp_k, eta_ev, dE
        nE = len(self.efermi)
        self.sums = {}
        for name in self.base:
            key = OBSERVABLE_KERNELS[name][0]
            shape = (3,) if key == "morb" else TRACE_SHAPES[key]
            self.sums[name] = np.zeros((nE,) + shape)

    def values(self, nk, volume, tau_fs):
        return {name: self.sums[name] * OBSERVABLE_KERNELS[name][2](volume, tau_fs) / nk for name in self.base}


# ------------------------------------------------------------------ Bloch data
def mesh(nk, kshift):
    """Fractional k-points (n + kshift) / nk of the full mesh."""
    n = np.array(list(itertools.product(*(range(int(m)) for m in nk))), float)
    return (n + np.asarray(kshift, float)[None, :]) / np.asarray(nk, float)[None, :]


def bloch(R, H, frac_centres, lattice, kpts, *, SS_R=None, need_spin: bool = True):
    """Energies (nk, n), eigenvectors, velocity V (nk, n, n, 3) in eV Angstrom and spin S (or None)."""
    L = np.asarray(lattice, float)
    tau = np.asarray(frac_centres, float)
    Rc = R @ L                                                      # Cartesian R
    tc = tau @ L
    phase = np.exp(2j * np.pi * kpts @ R.T)                         # (nk, nR)
    H2 = np.einsum('kr,rmn->kmn', phase, H)                         # Convention II
    dH2 = np.einsum('kr,ra,rmn->kmna', phase, 1j * Rc, H)
    d = np.exp(2j * np.pi * kpts @ tau.T)                           # (nk, n)
    gauge = np.conj(d)[:, :, None] * d[:, None, :]
    H1 = gauge * H2
    dtau = 1j * (tc[None, :, :] - tc[:, None, :])                   # i (tau_n - tau_m), (n, n, 3)
    dH1 = gauge[..., None] * dH2 + dtau[None] * H1[..., None]
    H1 = 0.5 * (H1 + np.conj(np.swapaxes(H1, 1, 2)))
    E, U = np.linalg.eigh(H1)
    Ud = np.conj(np.swapaxes(U, 1, 2))
    V = np.einsum('kim,kmna,knj->kija', Ud, dH1, U)
    if not need_spin:
        return E, U, V, None
    n = H.shape[1]
    if SS_R is None:
        sig = np.stack([np.kron(np.eye(n // 2), PAULI[s]) for s in range(3)], axis=-1)
        S = np.einsum('kim,mna,knj->kija', Ud, sig, U)
    else:
        S2 = np.einsum('kr,rmna->kmna', phase, SS_R)
        S1 = gauge[..., None] * S2
        S1 = 0.5 * (S1 + np.conj(np.swapaxes(S1, 1, 2)))
        S = np.einsum('kim,kmna,knj->kija', Ud, S1, U)
    return E, U, V, S
