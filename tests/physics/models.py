"""Deterministic lattice models for `tests/physics/`: pure NumPy/SciPy, never importing the package under test.

Conventions
-----------
* Every model is an `RModel`: real-space blocks `X[iR, m, n] = <m 0| X |n R>` (eV, Angstrom).
* Bloch matrices are Convention I, `X_mn(k) = sum_R X_mn(R) exp(i k.(R + tau_n - tau_m))`.
* `S[..., s]` are the spin matrices (dimensionless, Pauli normalisation: eigenvalues +-1 for a bare spin).
* `ext` holds the position-dependent matrices of a *non-point-like* basis |w_n>, with d_a = d/dk_a:

      AA[a]     = i <w|d_a w>            BB[a]     = i <w|H|d_a w>
      CC[c]     = i eps_cab <d_a w|H|d_b w>      FF[a, b]  = <d_a w|d_b w>
      SH[s]     = <w|s H|w>              SR[a, s]  = SA[a, s]  = i <w|s|d_a w>
      SHR[a, s] = SHA[a, s] = i <w|s H|d_a w>

  For a point-like (tight-binding) basis all of them vanish except SH, and `ext` is empty.

`embed` is the workhorse. From a point-like parent and ANY finite-range isometry W(k) it returns the model in the
basis |w_n> = sum_i |i> W_in(k) with every matrix above exact (finite Fourier series: no k mesh, no
disentanglement error). A square W is a gauge transformation; a rectangular one is a truncated Wannier subspace.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.constants import angstrom, e as E_CH, electron_mass, hbar, k as K_B

# ------------------------------------------------------------------ SI constants (CODATA via SciPy)
KB_EV = K_B / E_CH                                  # eV / K
HBAR_EV_FS = hbar / E_CH * 1e15                     # eV fs
MU_B_EV = hbar / (2 * electron_mass)                # Bohr magneton, eV / T
MU_B_SI = E_CH * hbar / (2 * electron_mass)         # J / T = A m^2
G0 = E_CH**2 / (2 * np.pi * hbar)                   # e^2 / h, S
SIGMA0 = E_CH**2 / hbar / angstrom / 100            # e^2 / hbar per Angstrom, S / cm
FLUX_QUANTUM_A2 = 2 * np.pi * hbar / E_CH / angstrom**2      # h / e, T Angstrom^2

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
S0 = np.eye(2, dtype=complex)
CYCLIC = ((1, 2), (2, 0), (0, 1))                   # (a, b) of each axial component c

TRICLINIC = np.array([[3.1, 0.0, 0.0], [0.55, 3.4, 0.0], [-0.4, 0.65, 3.8]])


# ------------------------------------------------------------------ container
@dataclass(frozen=True)
class RModel:
    """Real-space model; see the module docstring for the conventions. `S is None` means spinless."""
    lattice: np.ndarray                 # (3, 3), rows, Angstrom
    tau: np.ndarray                     # (n, 3), fractional centres
    R: np.ndarray                       # (nR, 3), int, closed under R -> -R
    H: np.ndarray                       # (nR, n, n), eV
    S: np.ndarray | None = None         # (nR, n, n, 3)
    ext: dict = field(default_factory=dict)

    @property
    def nb(self):
        return self.H.shape[1]

    @property
    def volume(self):
        return abs(np.linalg.det(self.lattice))

    def blocks(self, name="H"):
        X = self.H if name == "H" else self.S if name == "S" else self.ext[name]
        return {tuple(int(v) for v in r): x for r, x in zip(self.R, X)}

    def cartesian(self, kfrac):
        """Cartesian k (1/Angstrom) of fractional k."""
        return np.asarray(kfrac) @ (2 * np.pi * np.linalg.inv(self.lattice).T)

    def bloch(self, kcart, name="H", der=0):
        """Convention-I X(k) at Cartesian k (nk, 3); `der=1` appends the d/dk_a axis."""
        X = self.H if name == "H" else self.S if name == "S" else self.ext[name]
        kcart = np.atleast_2d(kcart)
        t = self.tau @ self.lattice
        d = (self.R @ self.lattice)[:, None, None, :] + t[None, None, :, :] - t[None, :, None, :]
        ph = np.exp(1j * np.einsum("ka,rmna->krmn", kcart, d))
        tail = "xyz"[:X.ndim - 3]
        if der == 0:
            return np.einsum(f"krmn,rmn{tail}->kmn{tail}", ph, X)
        return np.einsum(f"krmn,rmn{tail},rmna->kmn{tail}a", ph, X, 1j * d)


def mesh(nk, shift=(0.0, 0.0, 0.0)):
    """Fractional k-points (n + shift) / nk."""
    g = np.stack(np.meshgrid(*[np.arange(m) for m in nk], indexing="ij"), axis=-1).reshape(-1, 3)
    return (g + np.asarray(shift, float)) / np.asarray(nk, float)


# ------------------------------------------------------------------ Fourier-series algebra (dict R -> block)
def _dag(A):
    return {tuple(-x for x in r): np.conj(np.swapaxes(a, 0, 1)) for r, a in A.items()}


def _mul(A, B):
    out = {}
    for ra, a in A.items():
        for rb, b in B.items():
            r = tuple(x + y for x, y in zip(ra, rb))
            out[r] = out.get(r, 0) + a @ b
    return out


def _lin(*terms):
    out = {}
    for c, A in terms:
        for r, a in A.items():
            out[r] = out.get(r, 0) + c * a
    return out


def _stack(parts):
    """Stack dicts along new trailing axes."""
    keys = sorted({r for p in parts for r in p})
    zero = np.zeros_like(next(iter(parts[0].values())))
    return {r: np.stack([p.get(r, zero) for p in parts], axis=-1) for r in keys}


def _pack(lattice, tau, mats):
    """RModel from named block dicts on their common, inversion-closed R list."""
    keys = {r for X in mats.values() for r in X} | {(0, 0, 0)}
    keys = sorted(keys | {tuple(-x for x in r) for r in keys})
    arr = {}
    for name, X in mats.items():
        shape = next(iter(X.values())).shape
        arr[name] = np.array([X.get(r, np.zeros(shape)) for r in keys], dtype=complex)
    H, S = arr.pop("H"), arr.pop("S", None)
    return RModel(np.asarray(lattice, float), np.asarray(tau, float), np.array(keys, int), H, S, arr)


def hermitian_blocks(half, onsite):
    """{0: onsite, R: T, -R: T^dagger} from the half-space hoppings `half`."""
    out = {(0, 0, 0): np.asarray(onsite, complex)}
    for r, T in half.items():
        out[r] = out.get(r, 0) + np.asarray(T, complex)
        m = tuple(-x for x in r)
        out[m] = out.get(m, 0) + np.conj(np.swapaxes(np.asarray(T, complex), 0, 1))
    return out


def phase_unitary(V1, shifts, V2):
    """U(k) = V1 diag(exp(i k.R_j)) V2 as a finite Fourier series."""
    out = {}
    for j, r in enumerate(shifts):
        out[tuple(r)] = out.get(tuple(r), 0) + np.outer(V1[:, j], V2[j, :])
    return out


def embed(parent, W, centres=None):
    """The model spanned by |w_n> = sum_i |i> W_in(k), with exact `ext` matrices (module docstring).

    `parent` must be point-like; `W` is {R: (n_parent, n)} with W^dagger W = 1 for every k, written in the
    lattice-periodic gauge. `centres` defaults to the true Wannier centres <w_n 0|r|w_n 0>, so AA(R=0) has zero
    diagonal.
    """
    assert not parent.ext, "embed needs a point-like parent"
    Wd = _dag(W)
    tp = parent.tau @ parent.lattice
    one = _mul(Wd, W)
    n = next(iter(W.values())).shape[1]
    assert max(np.abs(x - (np.eye(n) if r == (0, 0, 0) else 0)).max() for r, x in one.items()) < 1e-13

    def ket_derivative(tc):                  # |d_a w_n> in the parent basis: i (R - tau_i + tau'_n)_a W_in(R)
        return [{r: 1j * (np.asarray(r) @ parent.lattice[:, a] - tp[:, a, None] + tc[None, :, a]) * w
                 for r, w in W.items()} for a in range(3)]

    if centres is None:
        X = ket_derivative(np.zeros((n, 3)))
        centres = np.stack([np.diag(1j * _mul(Wd, X[a])[(0, 0, 0)]).real for a in range(3)], axis=-1)
        centres = centres @ np.linalg.inv(parent.lattice)
    X = ket_derivative(np.asarray(centres) @ parent.lattice)
    H = parent.blocks("H")
    HW, HX = _mul(H, W), [_mul(H, x) for x in X]
    Xd = [_dag(x) for x in X]
    mats = {"H": _mul(Wd, HW),
            "AA": _stack([_lin((1j, _mul(Wd, X[a]))) for a in range(3)]),
            "BB": _stack([_lin((1j, _mul(Wd, HX[a]))) for a in range(3)]),
            "CC": _stack([_lin((1j, _mul(Xd[a], HX[b])), (-1j, _mul(Xd[b], HX[a]))) for a, b in CYCLIC]),
            "FF": _stack([_stack([_mul(Xd[a], X[b]) for a in range(3)]) for b in range(3)])}
    if parent.S is not None:
        sig = [{r: x[..., s] for r, x in parent.blocks("S").items()} for s in range(3)]
        WS = [_mul(Wd, x) for x in sig]
        mats["S"] = _stack([_mul(ws, W) for ws in WS])
        mats["SH"] = _stack([_mul(ws, HW) for ws in WS])
        mats["SR"] = _stack([_stack([_lin((1j, _mul(ws, X[a]))) for a in range(3)]) for ws in WS])
        mats["SHR"] = _stack([_stack([_lin((1j, _mul(ws, HX[a]))) for a in range(3)]) for ws in WS])
        mats["SA"], mats["SHA"] = mats["SR"], mats["SHR"]
    return _pack(parent.lattice, centres, mats)


# ------------------------------------------------------------------ operations on point-like models
def inversion(m):
    """P H: r -> -r. Orbitals move to -tau, H(R) -> H(-R); spin is axial and stays."""
    return replace(m, tau=-m.tau, R=-m.R)


def time_reversal(m):
    """T H with T = K in this basis: H(R) -> H(R)*, and every spin matrix S(R) -> -S(R)*."""
    return replace(m, H=m.H.conj(), S=None if m.S is None else -m.S.conj())


def zeeman(m, B):
    """H + mu_B B.sigma: the electron moment is -mu_B sigma and H_Z = -m.B. `B` in tesla."""
    return replace(m, H=m.H + MU_B_EV * m.S @ np.asarray(B, float))


def shift_home_cells(m, N):
    """Re-label each orbital's home cell, tau_m -> tau_m + N_m: same crystal, other bookkeeping."""
    N = np.asarray(N, int)
    mats = {}
    for name in ["H"] + (["S"] if m.S is not None else []):
        out = {}
        for r, x in m.blocks(name).items():
            for i in range(m.nb):
                for j in range(m.nb):
                    q = tuple(int(v) for v in np.array(r) - N[j] + N[i])
                    out.setdefault(q, np.zeros_like(x))[i, j] += x[i, j]
        mats[name] = out
    return _pack(m.lattice, m.tau + N, mats)


def rotate_basis(m, V):
    """Constant unitary change of basis; V may only mix orbitals that share a centre."""
    H = np.einsum("im,rij,jn->rmn", V.conj(), m.H, V)
    return replace(m, H=H, S=None if m.S is None else np.einsum("im,rijs,jn->rmns", V.conj(), m.S, V))


def with_height(m, c_vector):
    """The same Cartesian layer in a cell with another third lattice vector."""
    assert not np.any(m.R[:, 2]), "only for decoupled layers"
    L = np.array([m.lattice[0], m.lattice[1], c_vector], float)
    return replace(m, lattice=L, tau=m.tau @ m.lattice @ np.linalg.inv(L))


# ------------------------------------------------------------------ deterministic matrices
def _rand(rs, shape):
    return rs.standard_normal(shape) + 1j * rs.standard_normal(shape)


def _herm(X):
    return 0.5 * (X + np.conj(np.swapaxes(X, 0, 1)))


def _unitary(rs, n):
    return np.linalg.qr(_rand(rs, (n, n)))[0]


def _spin_blocks(n):
    return np.stack([np.kron(np.eye(n // 2), p) for p in PAULI], axis=-1)


# ------------------------------------------------------------------ models
def generic_four_band(*, planar=False, offsite_spin=0.06):
    """Generic triclinic 4-band spinful model: no symmetry at all, four distinct off-centre orbitals.

    H and S do not commute, S has off-site blocks, and all matrix elements (occupied-occupied and empty-empty
    included) are active, so each of the static and Kubo-Streda observables is non-zero. `planar=True`
    removes every hop along a3 (a decoupled buckled layer).
    """
    rs = np.random.RandomState(20261216)
    tau = np.array([[0.07, 0.11, -0.05], [0.31, -0.13, 0.22], [-0.21, 0.27, 0.09], [0.43, 0.36, -0.17]])
    half = [(1, 0, 0), (0, 1, 0), (1, 1, 0)] + ([] if planar else [(0, 0, 1), (1, 0, -1)])
    H = hermitian_blocks({r: 0.13 * _rand(rs, (4, 4)) for r in half},
                         np.diag([-1.1, -0.35, 0.4, 1.15]) + 0.12 * _herm(_rand(rs, (4, 4))))
    V = _unitary(rs, 4)
    S = hermitian_blocks({r: offsite_spin * _rand(rs, (4, 4, 3)) for r in half[:2]},
                         np.einsum("im,ijs,jn->mns", V.conj(), _spin_blocks(4), V))
    return _pack(TRICLINIC, tau, {"H": H, "S": S})


def generic_gauge(n=4):
    """U(k) = V1 diag(1, e^{ik.R1}, 1, e^{ik.R2}) V2, generic constant unitaries."""
    rs = np.random.RandomState(7)
    return phase_unitary(_unitary(rs, n), [(0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 1, -1)], _unitary(rs, n))


def qwz(*, u=-1.0, t=1.0, e1=0.0, a=3.0, c=5.0):
    """Two-band square-lattice Chern insulator, spinless, both orbitals on the lattice site:

    H = t [sin(kx a) s_x + sin(ky a) s_y + (u + cos kx a + cos ky a) s_z] + 2 e1 (cos kx a + cos ky a).
    `e1` breaks particle-hole symmetry. Gap closes at u = 0, +-2.
    """
    hop = {(1, 0, 0): t * (-0.5j * PAULI[0] + 0.5 * PAULI[2]) + e1 * S0,
           (0, 1, 0): t * (-0.5j * PAULI[1] + 0.5 * PAULI[2]) + e1 * S0}
    return _pack(np.diag([a, a, c]), np.zeros((2, 3)), {"H": hermitian_blocks(hop, t * u * PAULI[2])})


def peierls_spectrum(m, p, q, nkx, nky):
    """Eigenvalues (nk, n q) of a site-centred square-lattice model with p/q flux quanta h/e per cell, B || +z.

    A = (0, B x, 0); an electron (charge -e) hopping r' -> r gains exp[-i (e / hbar) int_{r'}^{r} A.dl].
    """
    assert not np.any(m.tau) and not np.any(m.R[:, 2])
    k1, k2 = np.meshgrid((np.arange(nkx) + 0.5) / (nkx * q), (np.arange(nky) + 0.5) / nky, indexing="ij")
    k1, k2, n = k1.ravel(), k2.ravel(), m.nb
    H = np.zeros((len(k1), q, n, q, n), complex)
    for (r1, r2, _), h in m.blocks("H").items():
        for x in range(q):                             # <x| H |x + r1, r2>: from column x + r1 to column x
            xm = x + 0.5 * r1
            flux = np.exp(2j * np.pi * p / q * xm * r2)          # int A.dl = -B xm r2 a^2, times -e / hbar
            H[:, x, :, (x + r1) % q, :] += (np.exp(2j * np.pi * (k1 * r1 + k2 * r2)) * flux)[:, None, None] * h
    return np.linalg.eigvalsh(H.reshape(len(k1), q * n, q * n))


def eight_band_parent():
    """A gapped 8-band parent and finite-range Wannier bases of its low-energy space.

    H = U(k) [h_low(k) + h_up(k)] U(k)^dagger, with U(k) a generic finite-range 8x8 unitary. Returns
    `(parent, W4, W6)`:

    * W4 spans exactly the 4 lower bands (an isolated group). The space is H-invariant, so BB = H.AA and
      SH = S.H are identities there, while CC, FF, SR and SHR still carry the 4 remote bands.
    * W6 spans the 4 lower bands plus 2 fixed combinations of the 4 upper ones: a frozen window inside a
      disentangled space. It is not H-invariant, so BB != H.AA and SH != S.H as well.
    """
    rs = np.random.RandomState(88)
    half = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    low = hermitian_blocks({r: 0.09 * _rand(rs, (4, 4)) for r in half},
                           np.diag([-2.1, -1.5, -0.9, -0.3]) + 0.1 * _herm(_rand(rs, (4, 4))))
    up = hermitian_blocks({r: 0.09 * _rand(rs, (4, 4)) for r in half},
                          np.diag([3.2, 3.7, 4.3, 4.9]) + 0.1 * _herm(_rand(rs, (4, 4))))
    z = np.zeros((4, 4))
    h = {r: np.block([[low.get(r, z), z], [z, up.get(r, z)]]) for r in low}
    U = phase_unitary(_unitary(rs, 8), [(0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 1, 0), (0, 0, 0), (0, 0, 1),
                                        (0, 0, 0), (0, 0, 0)], _unitary(rs, 8))
    tau = np.repeat([[0.05, 0.1, -0.08], [0.45, 0.3, 0.2], [-0.2, 0.4, 0.35], [0.3, -0.25, 0.15]], 2, axis=0)
    parent = _pack(TRICLINIC, tau, {"H": _mul(_mul(U, h), _dag(U)), "S": {(0, 0, 0): _spin_blocks(8)}})
    iso = np.zeros((8, 6), complex)
    iso[:4, :4] = np.eye(4)
    iso[4:, 4:] = _unitary(rs, 4)[:, :2]
    return parent, {r: u[:, :4] for r, u in U.items()}, {r: u @ iso for r, u in U.items()}


def exact_doublet(delta=0.0, *, coupled=False):
    """Four bands whose lowest two are e1(k) and e1(k) + delta: an exact doublet at every k for delta = 0.

    `coupled=False`: the partners live in two decoupled orbital sectors, so the interband connection A_12
    between them vanishes and splitting them is harmless. `coupled=True`: a generic U(k) gives A_12 != 0.
    Returns `(model, W)`, where column n of W(k) is the exact eigenvector of band n.
    """
    rs = np.random.RandomState(4)

    def band(e0, tx, ty, tz, n):
        P = np.zeros((4, 4))
        P[n, n] = 1
        return hermitian_blocks({(1, 0, 0): tx * P, (0, 1, 0): ty * P, (0, 0, 1): tz * P}, e0 * P)

    e1 = (-0.5, 0.11 + 0.05j, 0.08 - 0.06j, 0.07 + 0.04j)
    D = _lin((1, band(*e1, 0)), (1, band(e1[0] + delta, *e1[1:], 1)),
             (1, band(0.9, 0.05, 0.07j, -0.06, 2)), (1, band(1.4, -0.06j, 0.05, 0.04, 3)))

    def twist(n, r1, r2):                              # two non-commuting factors: a single one has zero curvature
        o = [(0, 0, 0)] * (n - 1)
        return _mul(phase_unitary(_unitary(rs, n), [*o, r1], _unitary(rs, n)),
                    phase_unitary(np.eye(n), [r2, *o], _unitary(rs, n)))

    if coupled:
        W = twist(4, (1, 0, 0), (0, 1, 1))
    else:                                              # sector A: bands 0, 2; sector B: bands 1, 3
        W = {}
        for (i, j), shifts in (((0, 2), ((1, 0, 0), (0, 1, 0))), ((1, 3), ((0, 1, 1), (1, 0, -1)))):
            for r, u in twist(2, *shifts).items():
                W.setdefault(r, np.zeros((4, 4), complex))[np.ix_((i, j), (i, j))] += u
    V = _unitary(rs, 4)
    S = np.einsum("im,ijs,jn->mns", V.conj(), _spin_blocks(4), V)
    tau = np.tile([[0.1, 0.2, -0.15]], (4, 1))
    return _pack(TRICLINIC, tau, {"H": _mul(_mul(W, D), _dag(W)), "S": {(0, 0, 0): S}}), W


def pt_magnet():
    """PT-symmetric 2-sublattice antiferromagnet (layer): every band is a Kramers doublet at every k.

    Basis (A up, A down, B up, B down); H_AA = e + c(k).sigma, H_BB = e - c(k).sigma, with c the staggered
    exchange plus sublattice-odd spin-orbit coupling. PT = tau_x i sigma_y K acts at fixed k.
    """
    d = 0.2
    tau = np.array([[d, 0.1, 0.04]] * 2 + [[-d, -0.1, -0.04]] * 2)
    tz = np.diag([1.0, -1.0])
    up = np.array([[0, 1], [0, 0]])                              # <A| ... |B>
    onsite = np.kron(tz, np.einsum("s,sij->ij", [0.35, 0.1, 0.2], PAULI)) + 0.55 * np.kron(up + up.T, S0)
    hop = {(1, 0, 0): -0.12 * np.eye(4) + np.kron(tz, -0.5j * 0.45 * PAULI[1] + 0.12 * PAULI[2]),
           (0, 1, 0): -0.10 * np.eye(4) + np.kron(tz, 0.5j * 0.40 * PAULI[0] + 0.09 * PAULI[1])}
    H = hermitian_blocks(hop, onsite)
    for r, t in (((1, 0, 0), 0.25), ((0, 1, 0), 0.18)):          # <A 0|H|B R> and its conjugate partner
        H = _lin((1, H), (1, hermitian_blocks({r: t * np.kron(up, S0)}, np.zeros((4, 4)))))
    return _pack(np.diag([3.2, 3.6, 12.0]), tau, {"H": H, "S": {(0, 0, 0): _spin_blocks(4)}})


def cosine_band(*, t=(0.30, 0.22, 0.17), abc=(2.9, 3.3, 4.1), split=None):
    """One orbital with E(k) = -2 sum_i t_i cos(k_i a_i). `split`: exchange vector (eV) adding split.sigma.

    Without `split` the model is spinless (1 band); `t[2] = 0` gives a decoupled layer.
    """
    one = np.eye(1) if split is None else S0
    hop = {tuple(int(i == j) for j in range(3)): -t[i] * one for i in range(3) if t[i]}
    mats = {"H": hermitian_blocks(hop, 0 * one if split is None else np.einsum("s,sij->ij", split, PAULI))}
    if split is not None:
        mats["S"] = {(0, 0, 0): np.moveaxis(PAULI, 0, -1)}
    return _pack(np.diag(abc), np.zeros((len(one), 3)), mats)


def rashba(*, mass=0.5, alpha=0.4, a=1.0, c=7.0):
    """Lattice Rashba layer; small k: H = k^2 / (2 mass) + alpha (k_y s_x - k_x s_y), mass in 1/(eV A^2)."""
    t = 1 / (2 * mass * a**2)
    hop = {(1, 0, 0): -t * S0 + 0.5j * alpha / a * PAULI[1], (0, 1, 0): -t * S0 - 0.5j * alpha / a * PAULI[0]}
    return _pack(np.diag([a, a, c]), np.zeros((2, 3)),
                 {"H": hermitian_blocks(hop, 4 * t * S0), "S": {(0, 0, 0): np.moveaxis(PAULI, 0, -1)}})


def tilted_dirac(*, v=1.0, gap=0.5, tilt=0.1, wilson=1.0, a=1.0, c=7.0):
    """Lattice Sodemann-Fu model; small k: H = v (k_x s_x + k_y s_y) + gap s_z + tilt k_x (one gapped valley)."""
    hop = {(1, 0, 0): -0.5j * v / a * PAULI[0] - 0.5j * tilt / a * S0 - 0.5 * wilson * PAULI[2],
           (0, 1, 0): -0.5j * v / a * PAULI[1] - 0.5 * wilson * PAULI[2]}
    return _pack(np.diag([a, a, c]), np.zeros((2, 3)),
                 {"H": hermitian_blocks(hop, (gap + 2 * wilson) * PAULI[2])})


SCREW_LATTICE = np.array([[3.3, 0.0, 0.0], [0.0, 4.2, 0.0], [-0.7, 0.0, 3.9]])
SCREW_SITE = np.array([0.13, 0.08, 0.21])


def screw_two_site():
    """Two spinful s sites related by the 2_1 screw {C2y | 0 1/2 0} of a monoclinic ferrimagnet (P2_1)."""
    rs = np.random.RandomState(21)
    W = np.diag([-1, 1, -1])
    A = SCREW_SITE
    tau = np.array([A, A, W @ A + [0, 0.5, 0], W @ A + [0, 0.5, 0]])
    half = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1)]
    raw = hermitian_blocks({r: 0.16 * _rand(rs, (4, 4)) for r in half}, 0.5 * _herm(_rand(rs, (4, 4))))
    D, H = -1j * PAULI[1], {}
    for r, h in raw.items():
        H[r] = H.get(r, 0) + 0.5 * h
        for i in (0, 1):
            for j in (0, 1):                           # the bond (j, R) -> (i, 0) maps to (1-j, R') -> (1-i, 0)
                d = W @ (np.array(r) + tau[2 * j] - tau[2 * i])
                q = d - tau[2 * (1 - j)] + tau[2 * (1 - i)]
                qi = tuple(int(x) for x in np.round(q))
                assert np.allclose(q, qi)
                blk = np.zeros((4, 4), complex)
                I, J = 2 * (1 - i), 2 * (1 - j)
                blk[I:I + 2, J:J + 2] = D @ h[2 * i:2 * i + 2, 2 * j:2 * j + 2] @ D.conj().T
                H[qi] = H.get(qi, 0) + 0.5 * blk
    return _pack(SCREW_LATTICE, tau, {"H": H, "S": {(0, 0, 0): _spin_blocks(4)}})
