"""Blinded sum-over-states (SOS) reference oracles for all 18 static observables (Law A).

Pure NumPy/SciPy + `tests/physics/models.py` only — ZERO imports from `symresp`.

Conventions (from `README.md` and `docs/_source/reference/conventions.md`):
- Electron charge is `-e` with `e > 0`; energies in eV, lengths in Angstrom, temperature in K,
  relaxation time in fs, magnetic field in T.
- Convention-I Bloch Hamiltonian H(k), velocity operator v^a = dH/dk_a (in eV*Ang, i.e., hbar*v_phys),
  and Pauli-normalized spin operator S^s(k) (eigenvalues +-1 for a bare spin).
- Non-degenerate point-like RModel (internal terms only; external position matrices vanish).
- Berry curvature: Omega^n_{ab} = -2 Im Q^n_{ab}, with Q^n_{ab} = sum_{m!=n} v^a_{nm} v^b_{mn} / (E_n - E_m)^2.
- Hall vector and AHC: sigma_{ab} = eps_{abc} O_c (so sigma_{xz} = -O_y).
- Bulk 3D units throughout; all 18 static observables return arrays of shape `(len(efermi), *tensor_shape)`.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import angstrom, e as E_CH, electron_mass, hbar
from scipy.special import erfc, expit

try:
    from .models import CYCLIC, HBAR_EV_FS, KB_EV, MU_B_EV, MU_B_SI, RModel, SIGMA0, mesh
except ImportError:
    from models import CYCLIC, HBAR_EV_FS, KB_EV, MU_B_EV, MU_B_SI, RModel, SIGMA0, mesh

# ------------------------------------------------------------------ SI conversion factors
# Orbital magnetic moment prefactors from reduced m_tilde (eV * Ang^2):
#   m_orb [J/T]  = (e / hbar) * (e * Ang^2) * m_tilde = (e^2 * Ang^2 / hbar) * m_tilde
#   m_orb [eV/T] = (e * Ang^2 / hbar) * m_tilde
#   m_orb [mu_B] = (2 m_e e * Ang^2 / hbar^2) * m_tilde
_ORB_EV_PER_T = E_CH * angstrom**2 / hbar                         # (eV / T) / (eV * Ang^2)
_ORB_MUB = 2.0 * electron_mass * E_CH * angstrom**2 / hbar**2     # mu_B / (eV * Ang^2)
_GME_ORB_A = E_CH**2 / hbar                                       # A * Ang^3 / (eV * Ang^3)
_GME_SPIN_A = MU_B_SI / angstrom**2                               # A * Ang^3 / Ang^3

ALL_STATIC_OBSERVABLES = (
    "dos",
    "electrons",
    "spin",
    "drude",
    "spin_drude",
    "ahc",
    "hall_vector",
    "morb",
    "shc",
    "bcd",
    "gme_orb",
    "gme_spin",
    "meeo_orb",
    "meeo_spin",
    "lfahe_spin_fsea",
    "lfahe_spin",
    "quantum_metric",
    "quantum_metric_sea",
)

# Levi-Civita tensor eps_{cab}
_EPS = np.zeros((3, 3, 3), dtype=float)
for _c, (_a, _b) in enumerate(CYCLIC):
    _EPS[_c, _a, _b] = 1.0
    _EPS[_c, _b, _a] = -1.0


def _smearing_weights(
    E: np.ndarray,
    efermi: np.ndarray,
    *,
    temp_k: float = 0.0,
    eta_ev: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(f, mdf_dE, L)` of shape `(n_ef, nk, nb)` for Fermi-Dirac or Gaussian smearing.

    - `f`:      occupation f(E - mu)
    - `mdf_dE`: Fermi-surface delta weight -df/dE = df/dmu (1/eV)
    - `L`:      thermal grand-potential factor int_{-inf}^{mu} f(E - mu') dmu' (eV),
                satisfying dL/dmu = f and L -> (mu - E) theta(mu - E) as T, eta -> 0.
    """
    # x = E - mu, shape (n_ef, nk, nb)
    x = E[None, :, :] - efermi[:, None, None]

    if eta_ev > 0.0:
        # Gaussian smearing: delta(x) = exp(-x^2 / (2 sigma^2)) / (sqrt(2 pi) sigma), sigma = eta_ev
        s = float(eta_ev)
        u = x / (np.sqrt(2.0) * s)
        f = 0.5 * erfc(u)
        mdf_dE = np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(2.0 * np.pi) * s)
        L = (-x) * f + (s**2) * mdf_dE
        return f, mdf_dE, L

    if temp_k > 0.0:
        # Fermi-Dirac smearing: f = 1 / (1 + exp(x/kT)), L = kT * log(1 + exp(-x/kT))
        kT = KB_EV * float(temp_k)
        y = -x / kT
        f = expit(y)
        # Stable -df/dE = f(1 - f) / kT using expit(y) * expit(-y)
        mdf_dE = (f * expit(-y)) / kT
        L = kT * np.logaddexp(0.0, y)
        return f, mdf_dE, L

    # Zero temperature, zero broadening (exact step function)
    f = (x < 0.0).astype(float)
    mdf_dE = np.zeros_like(f)
    L = np.maximum(-x, 0.0)
    return f, mdf_dE, L


def _eigen_quantities(model: RModel, kfrac: np.ndarray, degen_thresh: float = 1e-6) -> dict[str, np.ndarray]:
    """Compute band-resolved eigenbasis quantities on a k-mesh for a point-like RModel."""
    assert not model.ext, "Law A SOS oracle applies to point-like (internal-terms-only) RModel"

    kcart = model.cartesian(kfrac)
    Hk = model.bloch(kcart, "H", der=0)          # (nk, nb, nb)
    dHk = model.bloch(kcart, "H", der=1)         # (nk, nb, nb, 3)

    # Diagonalize H(k): H U = U diag(E)
    E, U = np.linalg.eigh(Hk)                    # E: (nk, nb), U: (nk, nb, nb)
    Ud = np.conj(np.swapaxes(U, -1, -2))         # (nk, nb, nb)

    # Velocity in eigenbasis: v_{nm}^a = <u_n | d_a H | u_m> (eV * Ang)
    v = np.einsum("kni,kija,kjm->knma", Ud, dHk, U)
    v_diag = np.diagonal(v, axis1=1, axis2=2).real.transpose(0, 2, 1)  # (nk, nb, 3)

    # Inverse energy differences W_{nm} = 1 / (E_n - E_m) for |E_n - E_m| > degen_thresh
    dE = E[:, :, None] - E[:, None, :]           # (nk, nb, nb)
    mask = np.abs(dE) > degen_thresh
    W = np.zeros_like(dE)
    W[mask] = 1.0 / dE[mask]
    W2 = W * W
    W3 = W2 * W

    # Pairwise velocity product P_{nm}^{ab} = v_{nm}^a v_{mn}^b
    vv = np.einsum("knma,kmnb->knmab", v, v)

    # Quantum geometric tensor Q_{nm}^{ab} = v_{nm}^a v_{mn}^b / (E_n - E_m)^2
    Q_pair = vv * W2[:, :, :, None, None]
    g_pair = Q_pair.real                                           # (nk, nb, nb, 3, 3)
    g_band = np.sum(g_pair, axis=2)                                # (nk, nb, 3, 3)

    # Berry curvature: Omega^n_{ab} = -2 Im sum_{m!=n} Q_{nm}^{ab} = -(Im Q_{ab} - Im Q_{ba})
    # (antisymmetrizing eliminates O(1e-15) floating-point noise on the identically zero diagonal).
    # Axial vector:    Omega^{n,c}  = (1/2) eps_{cab} Omega^n_{ab} = -eps_{cab} Im sum_{m!=n} Q_{nm}^{ab}
    omega_mat = -np.sum(Q_pair.imag - np.swapaxes(Q_pair.imag, -1, -2), axis=2)  # (nk, nb, 3, 3)
    omega_vec = 0.5 * np.einsum("cab,knab->knc", _EPS, omega_mat)                # (nk, nb, 3)

    # Reduced orbital magnetic moment (eV * Ang^2):
    #   m_tilde^{n,c} = -(1/2) eps_{cab} Im sum_{m!=n} v_{nm}^a v_{mn}^b / (E_n - E_m)
    m_pair = vv.imag * W[:, :, :, None, None]
    m_tilde = -0.5 * np.einsum("cab,knmab->knc", _EPS, m_pair)     # (nk, nb, 3)

    out = {
        "E": E,
        "v": v,
        "v_diag": v_diag,
        "W": W,
        "W2": W2,
        "W3": W3,
        "g_pair": g_pair,
        "g_band": g_band,
        "omega_mat": omega_mat,
        "omega_vec": omega_vec,
        "m_tilde": m_tilde,
    }

    if model.S is not None:
        Sk = model.bloch(kcart, "S", der=0)      # (nk, nb, nb, 3)
        dSk = model.bloch(kcart, "S", der=1)     # (nk, nb, nb, 3, 3) -> (k, i, j, s, a)

        # Spin in eigenbasis: S_{nm}^s = <u_n | sigma_s | u_m>
        S = np.einsum("kni,kijs,kjm->knms", Ud, Sk, U)
        S_diag = np.diagonal(S, axis1=1, axis2=2).real.transpose(0, 2, 1)  # (nk, nb, 3)

        # d_c S_b in eigenbasis: dS_{nm}^{b,c} = <u_n | d_c sigma_b | u_m>
        dS = np.einsum("kni,kijbc,kjm->knmbc", Ud, dSk, U)

        # Conventional spin-velocity matrix (Pauli-normalized, eV * Ang):
        #   J_{nm}^{a,s} = (1/2) (v^a S^s + S^s v^a)_{nm}
        J = 0.5 * (
            np.einsum("knla,klms->knmas", v, S)
            + np.einsum("knls,klma->knmas", S, v)
        )
        J_diag = np.diagonal(J, axis1=1, axis2=2).real.transpose(0, 3, 1, 2)  # (nk, nb, 3, 3) -> (k, n, a, s)

        # Spin Berry curvature (Ang^2):
        #   Omega^{n,s}_{ab} = -Im sum_{m!=n} J_{nm}^{a,s} v_{mn}^b / (E_n - E_m)^2
        #   (Factor 1/2 from s = hbar/2 * sigma cancels the factor 2 in -2 Im.)
        spin_omega = -np.einsum("knmas,kmnb,knm->knabs", J, v, W2).imag  # (nk, nb, 3, 3, 3)

        # First-order Zeeman perturbation of Berry curvature under H + mu_B B_b sigma_b:
        #   X_{nl}^b = S_{nl}^b / (E_n - E_l)  (l != n; anti-Hermitian)
        #   delta_b v^c = d_c S_b + [X^b, v^c]
        #   delta_b Omega^{n,a} = -2 eps_{acd} Im sum_{m!=n} [
        #       (delta_b v^c)_{nm} v_{mn}^d / (E_n - E_m)^2
        #       - (S_{nn}^b - S_{mm}^b) v_{nm}^c v_{mn}^d / (E_n - E_m)^3
        #   ]
        X = S * W[:, :, :, None]                                           # (nk, nb, nb, 3) -> (k, n, l, b)
        dv = (
            dS
            + np.einsum("knlb,klmc->knmbc", X, v)
            - np.einsum("knlc,klmb->knmbc", v, X)
        )                                                                  # (nk, nb, nb, b, c)
        dS_diag = S_diag[:, :, None, :] - S_diag[:, None, :, :]            # (nk, nb, nb, b)

        term1 = np.einsum("knmbc,kmnd,knm->knmbcd", dv, v, W2).imag
        term2 = np.einsum("knmb,knmcd,knm->knmbcd", dS_diag, vv.imag, W3)
        domega_dB_unscaled = -2.0 * np.einsum("acd,knmbcd->knab", _EPS, term1 - term2)  # (nk, nb, a, b)

        out.update(
            {
                "S_diag": S_diag,
                "J_diag": J_diag,
                "spin_omega": spin_omega,
                "domega_dB": MU_B_EV * domega_dB_unscaled,
            }
        )

    return out


def compute_all(
    model: RModel,
    observables=ALL_STATIC_OBSERVABLES,
    *,
    efermi,
    nk=(6, 6, 6),
    kshift=(0.0, 0.0, 0.0),
    temp_k: float = 0.0,
    eta_ev: float = 0.0,
    tau_fs: float = 1.0,
    degen_thresh: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Evaluate any subset of the 18 static observables via explicit sum-over-states.

    Parameters mirror `symresp.compute_responses` (bulk 3D units, raw unprojected).
    """
    ef = np.atleast_1d(np.asarray(efermi, dtype=float))
    kfrac = mesh(nk, shift=kshift)
    nk_tot = len(kfrac)
    vol = model.volume

    q = _eigen_quantities(model, kfrac, degen_thresh=degen_thresh)
    f, mdf_dE, L = _smearing_weights(q["E"], ef, temp_k=temp_k, eta_ev=eta_ev)

    inv_nk = 1.0 / nk_tot
    inv_vnk = 1.0 / (vol * nk_tot)
    drude_pref = SIGMA0 * (float(tau_fs) / HBAR_EV_FS) * inv_vnk

    obs_set = set(observables)
    res: dict[str, np.ndarray] = {}

    # 1. dos: (1/Nk) sum_{k,n} (-df_n/dE)  [1/(eV*cell)]
    if "dos" in obs_set:
        res["dos"] = inv_nk * np.einsum("ekn->e", mdf_dE)

    # 2. electrons: (1/Nk) sum_{k,n} f_n  [1/cell]
    if "electrons" in obs_set:
        res["electrons"] = inv_nk * np.einsum("ekn->e", f)

    # 3. spin: (1/Nk) sum_{k,n} f_n <sigma_a>_n  [1/cell]
    if "spin" in obs_set:
        res["spin"] = inv_nk * np.einsum("ekn,kna->ea", f, q["S_diag"])

    # 4. drude: (e^2/hbar) (tau/hbar) (1/(V Nk)) sum (-df_n/dE) v_n^a v_n^b  [S/cm]
    if "drude" in obs_set:
        res["drude"] = drude_pref * np.einsum("ekn,kna,knb->eab", mdf_dE, q["v_diag"], q["v_diag"])

    # 5. spin_drude: -(1/2) (e^2/hbar) (tau/hbar) (1/(V Nk)) sum (-df_n/dE) J_{nn}^{a,s} v_n^b  [(hbar/e) S/cm]
    if "spin_drude" in obs_set:
        res["spin_drude"] = -0.5 * drude_pref * np.einsum(
            "ekn,knas,knb->eabs", mdf_dE, q["J_diag"], q["v_diag"]
        )

    # 6. ahc: -(e^2/hbar) (1/(V Nk)) sum f_n Omega^n_{ab}  [S/cm]
    if "ahc" in obs_set:
        res["ahc"] = -SIGMA0 * inv_vnk * np.einsum("ekn,knab->eab", f, q["omega_mat"])

    # 7. hall_vector: -(e^2/hbar) (1/(V Nk)) sum f_n Omega^{n,c}  [S/cm]
    if "hall_vector" in obs_set:
        res["hall_vector"] = -SIGMA0 * inv_vnk * np.einsum("ekn,knc->ec", f, q["omega_vec"])

    # 8. morb: (2 m_e e Ang^2 / hbar^2) (1/Nk) sum [f_n m_tilde^{n,c} + L_n Omega^{n,c}]  [mu_B/cell]
    if "morb" in obs_set:
        res["morb"] = _ORB_MUB * inv_nk * (
            np.einsum("ekn,knc->ec", f, q["m_tilde"])
            + np.einsum("ekn,knc->ec", L, q["omega_vec"])
        )

    # 9. shc: +(e^2/hbar) (1/(V Nk)) sum f_n Omega^{n,s}_{ab}  [(hbar/e) S/cm]
    if "shc" in obs_set:
        res["shc"] = SIGMA0 * inv_vnk * np.einsum("ekn,knabs->eabs", f, q["spin_omega"])

    # 10. bcd: (1/(V Nk)) sum (-df_n/dE) v_n^a Omega^{n,b}  [1]
    if "bcd" in obs_set:
        res["bcd"] = inv_vnk * np.einsum("ekn,kna,knb->eab", mdf_dE, q["v_diag"], q["omega_vec"])

    # 11. gme_orb: +(e^2/hbar) (1/(V Nk)) sum (-df_n/dE) v_n^a m_tilde^{n,b}  [A]
    #     K_{ab} = -int (df/dk_a) m_orb^b = +int (-df/dE) v_a m_orb^b (Zhong-Moore-Souza / Tsirkin-Puente-Souza)
    if "gme_orb" in obs_set:
        res["gme_orb"] = _GME_ORB_A * inv_vnk * np.einsum("ekn,kna,knb->eab", mdf_dE, q["v_diag"], q["m_tilde"])

    # 12. gme_spin: -(mu_B/Ang^2) (1/(V Nk)) sum (-df_n/dE) v_n^a S_n^b  [A]
    #     K_{ab} = +int (-df/dE) v_a m_spin^b with electron spin moment m_spin = -mu_B sigma
    if "gme_spin" in obs_set:
        res["gme_spin"] = -_GME_SPIN_A * inv_vnk * np.einsum("ekn,kna,knb->eab", mdf_dE, q["v_diag"], q["S_diag"])

    # 13. meeo_orb: dO_a/dB_b (FS, E_n -> E_n - m_orb . B)  [S/(cm*T)]
    if "meeo_orb" in obs_set:
        res["meeo_orb"] = (
            -SIGMA0 * _ORB_EV_PER_T * inv_vnk * np.einsum("ekn,kna,knb->eab", mdf_dE, q["omega_vec"], q["m_tilde"])
        )

    # 14. meeo_spin: dO_a/dB_b (FS, E_n -> E_n + mu_B S . B)  [S/(cm*T)]
    if "meeo_spin" in obs_set or "lfahe_spin" in obs_set:
        meeo_spin = (
            SIGMA0 * MU_B_EV * inv_vnk * np.einsum("ekn,kna,knb->eab", mdf_dE, q["omega_vec"], q["S_diag"])
        )
        if "meeo_spin" in obs_set:
            res["meeo_spin"] = meeo_spin

    # 15. lfahe_spin_fsea: dO_a/dB_b (Fermi sea, -(e^2/hbar) sum f_n dOmega^{n,a}/dB_b)  [S/(cm*T)]
    if "lfahe_spin_fsea" in obs_set or "lfahe_spin" in obs_set:
        lfahe_fsea = -SIGMA0 * inv_vnk * np.einsum("ekn,knab->eab", f, q["domega_dB"])
        if "lfahe_spin_fsea" in obs_set:
            res["lfahe_spin_fsea"] = lfahe_fsea

    # 16. lfahe_spin: total spin Zeeman Hall derivative = meeo_spin + lfahe_spin_fsea  [S/(cm*T)]
    if "lfahe_spin" in obs_set:
        res["lfahe_spin"] = meeo_spin + lfahe_fsea

    # 17. quantum_metric: (1/(V Nk)) sum (-df_n/dE) g^n_{ab}  [1/(eV*Ang)]
    if "quantum_metric" in obs_set:
        res["quantum_metric"] = inv_vnk * np.einsum("ekn,knab->eab", mdf_dE, q["g_band"])

    # 18. quantum_metric_sea: thermal convolution of occupied-subspace metric  [1/Ang]
    #     At T=0: sum_{E_n < mu < E_m} g^{nm}_{ab}; smeared: sum_{E_n < E_m} (f_n - f_m) g^{nm}_{ab}
    if "quantum_metric_sea" in obs_set:
        E = q["E"]
        # Band-antisymmetrized weight: sgn(E_m - E_n) for |E_m - E_n| > degen_thresh
        dE_mn = E[:, None, :] - E[:, :, None]  # E_m - E_n
        sgn = np.where(dE_mn > degen_thresh, 1.0, np.where(dE_mn < -degen_thresh, -1.0, 0.0))
        g_sea_band = np.einsum("knm,knmab->knab", sgn, q["g_pair"])
        res["quantum_metric_sea"] = inv_vnk * np.einsum("ekn,knab->eab", f, g_sea_band)

    return res
