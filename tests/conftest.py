"""Shared fixtures, CWD isolation, and independent physics oracles for symresp 1.0.0 pytest suite."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from scipy.constants import angstrom, electron_mass, elementary_charge as E_CH, hbar, k as KB_SI, physical_constants
from scipy.spatial.transform import Rotation
from scipy.special import expit, ndtr

SYMRESP_REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
ALPHA_STRUCTS = FIXTURES / "structures"
POLISH_FIXTURES = FIXTURES
BRICK1_ANCHORS = FIXTURES / "structures"
SYMRESP_RUNS = FIXTURES / "symresp-runs"
MOSE2_TARGET = SYMRESP_RUNS / "mose2/mose2_target.json"
MN3SN_POSCAR = FIXTURES / "structures/Mn3Sn.poscar"
VAC_MOS2_V10 = FIXTURES / "structures/vac_MoS2_P-6m2_v10.cif"
VAC_MOS2_V25 = FIXTURES / "structures/vac_MoS2_P-6m2_v25.cif"

_EXTERNAL_ROOT = (
    Path(os.environ["SYMRESP_EXTERNAL_DATA"])
    if os.environ.get("SYMRESP_EXTERNAL_DATA")
    else None
)


def _external_path(rel: str, local_fallback: Path) -> Path:
    if _EXTERNAL_ROOT is not None:
        return _EXTERNAL_ROOT / rel
    return local_fallback


def require_external(*paths: Path, label: str = "external DFT fixture") -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"{label} not present (set SYMRESP_EXTERNAL_DATA to enable): {missing[0]}")


PT_SEED = _external_path(
    "pt/Pt",
    Path("/Users/harry/.agents/runs/2026-12-13-symresp-v1-polish/fixtures/pt/Pt"),
)
TE_NPZ_DIR = _external_path(
    "te/system",
    Path("/Users/harry/.agents/runs/2026-12-13-symresp-v1-polish/fixtures/te/system"),
)
TE_WIN = _external_path(
    "te/tellurium.win",
    Path("/Users/harry/.agents/runs/2026-12-13-symresp-v1-polish/fixtures/te/tellurium.win"),
)
FE_SEED = _external_path(
    "fe/Fe",
    Path("/Users/harry/.agents/runs/2026-12-12-symresp-literature-blitz/data/squad2/mcloud_wberri/reference/Fe"),
)
MN3SN_DIR = _external_path(
    "mn3sn",
    Path("/Users/harry/.agents/runs/2026-12-12-symresp-literature-blitz/data/squad2/github_wb_Mn3Sn"),
)
TAAS_DIR = _external_path(
    "taas",
    Path("/Users/harry/Documents/PHD/projects/symresp_workspace/symham/resources/taas-example"),
)

# Physical constants for independent pure-NumPy static & Kubo oracles
BOHR_MAGNETON = E_CH * hbar / (2.0 * electron_mass)
BOHR_ANG = physical_constants["Bohr radius"][0] / angstrom
EV_AU = physical_constants["electron volt-hartree relationship"][0]
FACTOR_MORB_TO_MUB = -(E_CH * angstrom**2) * E_CH / (2.0 * hbar) / BOHR_MAGNETON
FAC_ORB_Z = E_CH / 2.0 / hbar * angstrom**2
FAC_SPIN_Z = hbar / (2.0 * electron_mass)
FACTOR_GME_ORB = FACTOR_MORB_TO_MUB * BOHR_MAGNETON / angstrom**2
FACTOR_GME_SPIN = -BOHR_MAGNETON / angstrom**2
FACTOR_AHC = -(E_CH**2 / hbar / angstrom)
FACTOR_OHMIC = E_CH**2 / hbar / angstrom * 1e-15 * E_CH / hbar
QUANTUM_G0 = E_CH**2 / (2.0 * math.pi * hbar)   # e^2 / h in S (also e / (2*pi) in (hbar/e) S)
KB_EV = KB_SI / E_CH

PAULI = np.array(
    [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
    dtype=np.complex128,
)
ALPHA_IDX = (1, 2, 0)
BETA_IDX = (2, 0, 1)


def magnetictb_hashes() -> dict[str, str]:
    import magnetictb

    base = Path(magnetictb.__file__).resolve().parent
    out = {}
    for fname in ("tight_binding.py", "linear_algebra.py", "_core.abi3.so"):
        fpath = base / fname
        if fpath.is_file():
            out[fname] = hashlib.sha256(fpath.read_bytes()).hexdigest()[:12]
    return out


def pytest_report_header(config):
    import symresp as sr

    hashes = magnetictb_hashes()
    return [
        f"symresp.__file__: {sr.__file__}",
        f"magnetictb hashes: {hashes}",
    ]


@pytest.fixture(autouse=True)
def isolated_tmp_cwd(tmp_path):
    """Run every test inside its own ephemeral working directory so no repo ever receives logs."""
    prev = os.getcwd()
    work = tmp_path / "_cwd"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    try:
        yield work
    finally:
        os.chdir(prev)


# ------------------------------------------------------------------ RuO2 helper
def make_ruo2_crystal_and_roig_params(axis: str = "x"):
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.30558, 0.30558, 0.0],
        [0.69442, 0.69442, 0.0],
        [0.80558, 0.19442, 0.5],
        [0.19442, 0.80558, 0.5],
    ]
    if axis == "x":
        moments = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * 4
    elif axis == "z":
        moments = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] + [[0.0, 0.0, 0.0]] * 4
    else:
        raise ValueError(f"unsupported axis {axis}")
    crystal = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    val_file = POLISH_FIXTURES / f"mtb_J{axis}_values.txt"
    vals = {}
    for ln in val_file.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if parts and not parts[0].startswith("#"):
            vals[parts[0]] = float(parts[1])
    return crystal, vals


RUO2_3SHELL_JX_PARAMS = dict(
    e1=0.2, e2=-0.25, e3=0.0, t1=0.0, t2=0.35, t3=0.0,
    r1=0.2125, r2=-0.0125, r3=0.0125, r4=0.2125, r5=0.0, r6=0.0125, r7=0.0125, r8=0.0,
)


# ------------------------------------------------------------------ Independent symmetry representation D(g)
_SX, _SY, _SZ = sp.symbols("x y z", real=True)
_S3 = sp.sqrt(3)
_POLY = {
    "s": sp.Integer(1),
    "px": _SX,
    "py": _SY,
    "pz": _SZ,
    "dz2": 2 * _SZ**2 - _SX**2 - _SY**2,
    "dx2-y2": _S3 * (_SX**2 - _SY**2),
    "dxy": 2 * _S3 * _SX * _SY,
    "dyz": 2 * _S3 * _SY * _SZ,
    "dxz": 2 * _S3 * _SX * _SZ,
}
_POLYF = {k: sp.lambdify((_SX, _SY, _SZ), v, "numpy") for k, v in _POLY.items()}
_SAMPLE_PTS = np.random.default_rng(20261214).standard_normal((48, 3))


def _eval_poly(name: str, pts: np.ndarray) -> np.ndarray:
    v = _POLYF[name](pts[:, 0], pts[:, 1], pts[:, 2])
    return np.broadcast_to(np.asarray(v, dtype=np.float64), (pts.shape[0],)).copy()


def _orb_rep(names: list[str], R_cart: np.ndarray) -> np.ndarray:
    F = np.stack([_eval_poly(n, _SAMPLE_PTS) for n in names], axis=1)
    G = np.stack([_eval_poly(n, _SAMPLE_PTS @ np.linalg.inv(R_cart).T) for n in names], axis=1)
    D, *_ = np.linalg.lstsq(F, G, rcond=None)
    assert float(np.max(np.abs(F @ D - G))) < 1e-12
    return D


def _su2_rep(R_cart: np.ndarray) -> np.ndarray:
    Rp = R_cart * np.sign(np.linalg.det(R_cart))
    x, y, z, w = Rotation.from_matrix(Rp).as_quat()
    U = w * np.eye(2) - 1j * (x * PAULI[0] + y * PAULI[1] + z * PAULI[2])
    for j in range(3):
        lhs = U @ PAULI[j] @ U.conj().T
        rhs = sum(Rp[i, j] * PAULI[i] for i in range(3))
        assert np.allclose(lhs, rhs, atol=1e-10)
    return U


def model_covariance_error(model, params: dict, kpts: np.ndarray) -> float:
    """Independent check of D(g) H(k) D(g)^{-1} = H(g k) (with conjugation for antiunitary g)."""
    A = np.asarray(model.crystal.lattice, dtype=np.float64)
    labels = list(model.orbital_labels)
    fc = np.asarray(model.frac_centres, dtype=np.float64)
    sites: list[tuple[np.ndarray, list[int]]] = []
    for i in range(model.num_wann):
        if sites and np.allclose(sites[-1][0], fc[i], atol=1e-9):
            sites[-1][1].append(i)
        else:
            sites.append((fc[i], [i]))

    Hs = model.hamiltonian_k(kpts, params)
    worst = 0.0
    for op in model.crystal.mtb_ops:
        _, W_raw, t_raw, anti = op.to_tuple()
        W = np.array([[float(v) for v in row] for row in W_raw], dtype=np.float64)
        t = np.array([float(v) for v in t_raw], dtype=np.float64)
        R_cart = A.T @ W @ np.linalg.inv(A.T)
        U = _su2_rep(R_cart)
        if anti:
            U = U @ (-1j * PAULI[1])
        D = np.zeros((model.num_wann, model.num_wann), dtype=np.complex128)
        for tau, rows in sites:
            tp = W @ tau + t
            tgt = [s for s in sites if np.allclose(((s[0] - tp) + 0.5) % 1.0 - 0.5, 0.0, atol=1e-6)]
            assert len(tgt) == 1
            trows = tgt[0][1]
            names = [labels[r][:-2] for r in rows[::2]]
            Do = _orb_rep(names, R_cart)
            D[np.ix_(trows, rows)] = np.kron(Do, U)
        kp = ((-1.0 if anti else 1.0) * (kpts @ np.linalg.inv(W)))
        Hp = model.hamiltonian_k(kp, params)
        for Hk, Hgk in zip(Hs, Hp):
            rhs = D @ (Hk.conj() if anti else Hk) @ D.conj().T
            denom = max(1.0, float(np.max(np.abs(Hgk))))
            worst = max(worst, float(np.max(np.abs(Hgk - rhs))) / denom)
    return worst


# ------------------------------------------------------------------ WannierBerri System_R helper
def make_wb_system(
    lattice,
    centres_red,
    blocks: dict[tuple[int, int, int], np.ndarray],
    *,
    extra: dict[str, np.ndarray] | None = None,
    spin: str | None = "interlaced",
    periodic=(True, True, True),
    internal_only: bool = True,
):
    from symresp.wb_bridge import wb_context

    with wb_context() as wb:
        from wannierberri.fourier.rvectors import Rvectors
        from wannierberri.system import System_R

        L = np.asarray(lattice, dtype=np.float64)
        tau = np.asarray(centres_red, dtype=np.float64)
        R = np.array(list(blocks.keys()), dtype=np.int64)
        H = np.array(list(blocks.values()), dtype=np.complex128)
        s = System_R(
            force_internal_terms_only=internal_only,
            silent=True,
            spinor=(spin is not None),
            periodic=list(periodic),
        )
        s.real_lattice = L
        s.num_wann = int(H.shape[1])
        s.set_wannier_centers(wannier_centers_red=tau)
        s.rvec = Rvectors(lattice=L, iRvec=R, shifts_left_red=tau)
        s.set_R_mat("Ham", H)
        for k, v in (extra or {}).items():
            s.set_R_mat(k, np.asarray(v, dtype=np.complex128))
        if spin == "interlaced":
            s.set_spin_interlaced()
        s.check_periodic(warn=False)
        s.pointgroup = wb.symmetry.point_symmetry.PointGroup([], real_lattice=L)
        return s


# ------------------------------------------------------------------ Pure-NumPy static & Kubo checks
def parse_hr_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as fh:
        fh.readline()
        n = int(fh.readline())
        nr = int(fh.readline())
        deg: list[int] = []
        while len(deg) < nr:
            deg.extend(int(x) for x in fh.readline().split())
        data = np.loadtxt(fh)
    data = data.reshape(nr, n * n, 7)
    R = data[:, 0, :3].astype(int)
    H = np.zeros((nr, n, n), dtype=np.complex128)
    ii = data[..., 3].astype(int) - 1
    jj = data[..., 4].astype(int) - 1
    for r in range(nr):
        H[r, ii[r], jj[r]] = data[r, :, 5] + 1j * data[r, :, 6]
    deg_arr = np.array(deg, dtype=np.int64)
    return R, H / deg_arr[:, None, None], deg_arr


def parse_centres_file(path: Path, n: int) -> np.ndarray:
    rows = path.read_text(encoding="utf-8").splitlines()[2 : 2 + n]
    return np.array([[float(v) for v in r.split()[1:4]] for r in rows], dtype=np.float64)


def oracle_occupation_weights(E: np.ndarray, mu: np.ndarray, temp_k: float = 0.0, eta_ev: float = 0.0):
    mu = np.atleast_1d(np.asarray(mu, dtype=np.float64))
    E = np.atleast_1d(np.asarray(E, dtype=np.float64))
    diff = mu[:, None] - E[None, :]
    kt = KB_EV * temp_k

    def _g(u):
        f = ndtr(u / eta_ev)
        w = np.exp(-0.5 * (u / eta_ev) ** 2) / (math.sqrt(2.0 * math.pi) * eta_ev)
        return f, w, u * f + (eta_ev**2) * w

    def _t(u):
        t = u / kt
        return expit(t), expit(t) * expit(-t) / kt, kt * np.logaddexp(0.0, t)

    if temp_k == 0.0 and eta_ev == 0.0:
        if len(mu) > 1:
            step = (mu[-1] - mu[0]) / (len(mu) - 1)
            ext = np.r_[mu[0] - step, mu, mu[-1] + step]
            mask = (ext[:, None] >= E[None, :]).astype(np.float64)
            return mask[1:-1], (mask[2:] - mask[:-2]) / (2.0 * step), np.maximum(diff, 0.0)
        f = (diff >= 0.0).astype(np.float64)
        return f, np.full_like(f, np.nan), np.maximum(diff, 0.0)
    if temp_k == 0.0:
        return _g(diff)
    if eta_ev == 0.0:
        return _t(diff)
    if eta_ev <= kt:
        x, w = np.polynomial.hermite.hermgauss(64)
        vals = _t(diff[..., None] + math.sqrt(2.0) * eta_ev * x)
        w = w / math.sqrt(math.pi)
    else:
        x, w = np.polynomial.legendre.leggauss(64)
        edges = np.linspace(-64.0, 64.0, 9)
        q = np.concatenate([0.5 * (b - a) * x + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
        wq = np.concatenate([0.5 * (b - a) * w for a, b in zip(edges[:-1], edges[1:])])
        vals = _g(diff[..., None] + kt * q)
        w = wq * expit(q) * expit(-q)
    return tuple(a @ w for a in vals)
