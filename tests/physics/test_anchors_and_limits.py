"""Law D: absolute numbers. Closed forms, quantized values, literature results, sheet units, sum rules, continuity."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0, j1

import models as M
import symresp as sr
from _wannier import ALL18, TENSOR_REGISTRY, kubo, rel, static

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")      # coarse-mesh advice: identities hold per k


# ------------------------------------------------------------------ cosine band: exact Bessel integrals
def _bessel(mu, kT, t, kind):
    """Fermi averages of E = -2 sum_i t_i cos(k_i), without any k mesh.

    <exp(2i s t cos k)> = J0(2 s t) and -f' has Fourier transform h(s) = pi kT s / sinh(pi kT s), so
      dos       = (1/pi) int_0^inf cos(mu s) h(s) prod_i J0(2 t_i s) ds
      electrons = 1/2 + (1/pi) int_0^inf sin(mu s) / s h(s) prod_i J0(2 t_i s) ds
      <sin^2 k_i (-f')>: the same as dos with J0(2 t_i s) -> J1(2 t_i s) / (2 t_i s) on axis i.
    """
    def h(s):
        x = np.pi * kT * s
        return x / np.sinh(x) if x > 1e-12 else 1.0

    def f(s):
        z = [2 * x * s for x in t]
        p = [j0(x) for x in z]
        if isinstance(kind, int):
            p[kind] = j1(z[kind]) / z[kind] if z[kind] > 1e-9 else 0.5
        osc = mu * np.sinc(mu * s / np.pi) if kind == "electrons" else np.cos(mu * s)
        return osc * h(s) * np.prod(p)

    val = quad(f, 0, 40 / (np.pi * kT), epsabs=1e-13, epsrel=1e-12, limit=400)[0] / np.pi
    return val + 0.5 if kind == "electrons" else val


def _cosine_drude(mu, kT, t, abc, tau):
    """sigma_ii = e^2 tau / (hbar^2 V) (2 t_i a_i)^2 <sin^2 k_i (-f')>, S/cm."""
    return np.array([M.SIGMA0 * tau / M.HBAR_EV_FS / np.prod(abc) * (2 * t[i] * abc[i])**2
                     * (_bessel(mu, kT, t, i) if t[i] else 0.0) for i in range(3)])


@pytest.mark.parametrize("two_d", [False, True], ids=["3D", "2D"])
def test_cosine_band_closed_form(two_d):
    t, abc, T, mu = (0.30, 0.22, 0.0 if two_d else 0.17), (2.9, 3.3, 4.1), 3000.0, [-0.7, 0.0, 0.45]
    nk, scale = ((24, 24, 1), 4.1 * 1e-8) if two_d else ((22, 20, 18), 1.0)
    m, kT = M.cosine_band(t=t, abc=abc), M.KB_EV * T
    kw = dict(efermi=mu, nk=nk, temp_k=T, two_d=two_d)
    v = static(m, ("dos", "electrons", "drude"), tau_fs=7.0, **kw)
    for i, x in enumerate(mu):
        assert abs(v["dos"][i] / _bessel(x, kT, t, "dos") - 1) < 1e-8
        assert abs(v["electrons"][i] / _bessel(x, kT, t, "electrons") - 1) < 1e-8
        want = np.diag(_cosine_drude(x, kT, t, abc, 7.0)) * scale
        assert rel(v["drude"][i], want) < 1e-8
    assert rel(static(m, "drude", tau_fs=21.0, **kw)["drude"], 3 * v["drude"]) < 1e-14


def test_exchange_split_cosine_band_spin_and_spin_current():
    """E = eps(k) +- |D|: spin = -(n_low - n_high) D/|D| per cell (Pauli units), and each channel carries its drude.

    spin_drude = -(1/2) sum_s s sigma_s: a spin +hbar/2 electron moving along +x is charge current along -x.
    """
    D, t, abc, T, mu = np.array([0.12, -0.2, 0.31]), (0.30, 0.22, 0.17), (2.9, 3.3, 4.1), 3000.0, 0.2
    m, kT, size = M.cosine_band(t=t, abc=abc, split=D), M.KB_EV * T, np.linalg.norm(D)
    v = static(m, ("spin", "spin_drude", "electrons"), efermi=mu, nk=(22, 20, 18), temp_k=T, tau_fs=3.0)
    n = {s: _bessel(mu - s * size, kT, t, "electrons") for s in (1, -1)}
    sig = {s: _cosine_drude(mu - s * size, kT, t, abc, 3.0) for s in (1, -1)}
    assert abs(v["electrons"][0] - n[1] - n[-1]) < 1e-8
    assert rel(v["spin"][0], (n[1] - n[-1]) * D / size) < 1e-8
    want = -0.5 * np.einsum("a,ab,s->abs", sig[1] - sig[-1], np.eye(3), D / size)
    assert rel(v["spin_drude"][0], want) < 1e-8


# ------------------------------------------------------------------ 3D -> sheet
# one SI unit of the sheet quantity per (one 3D unit x Angstrom), from the unit strings alone
_CM = {"S/cm": ("S", 1e-8), "(hbar/e) S/cm": ("(hbar/e) S", 1e-8), "S/(cm*T)": ("S/T", 1e-8), "1": ("Ang", 1.0),
       "A": ("A*m", 1e-10), "1/(eV*Ang)": ("1/eV", 1.0), "1/Ang": ("1", 1.0)}
PER_CELL = ("dos", "electrons", "spin", "morb")


def test_sheet_units_and_vacuum_independence():
    """A decoupled layer: sheet value = bulk value x h_z, whatever the vacuum height or the tilt of a3."""
    layer = M.generic_four_band(planar=True)
    kw = dict(efermi=[-0.6, 0.3], nk=(5, 4, 1), kshift=(0.1, 0.2, 0.0), temp_k=1200.0)
    c = layer.lattice[2]
    h = layer.volume / np.linalg.norm(np.cross(layer.lattice[0], layer.lattice[1]))
    bulk, sheet = static(layer, ALL18, **kw), static(layer, ALL18, two_d=True, **kw)
    taller = static(M.with_height(layer, 2 * c + 0.3 * layer.lattice[0]), ALL18, two_d=True, **kw)
    assert len(ALL18) - len(PER_CELL) == 14
    for name in ALL18:
        spec = TENSOR_REGISTRY[name]
        if name in PER_CELL:
            assert spec.unit_2d == spec.unit_3d
            factor = 1.0
        else:
            unit, si = _CM[spec.unit_3d]
            assert spec.unit_2d == unit, name
            factor = h * si
        assert np.abs(bulk[name]).max() > 0
        assert rel(sheet[name], factor * bulk[name]) < 1e-12, name
        assert rel(taller[name], sheet[name]) < 1e-12, name
    a, b = (kubo(layer, ("drude", "ahc", "shc", "spin_drude"), two_d=d, eta_ev=0.1, **kw) for d in (False, True))
    for name in a:
        assert rel(b[name], h * 1e-8 * a[name]) < 1e-12, name


# ------------------------------------------------------------------ literature anchors
def _chern(m, n=24):
    """Lower-band Chern number by Fukui-Hatsugai-Suzuki link variables, int Omega_z d^2k / 2 pi."""
    u = np.linalg.eigh(m.bloch(m.cartesian(M.mesh((n, n, 1)))))[1][:, :, 0].reshape(n, n, 2)
    ux, uy = np.roll(u, -1, 0), np.roll(u, -1, 1)
    uxy = np.roll(ux, -1, 1)
    loop = [np.einsum("xyi,xyi->xy", a.conj(), b) for a, b in ((u, ux), (ux, uxy), (uxy, uy), (uy, u))]
    return -np.angle(np.prod(loop, axis=0)).sum() / (2 * np.pi)


@pytest.mark.parametrize("u", [-1.0, 1.0, 3.0])
def test_quantized_hall_conductivity(u):
    """sigma_xy = -C e^2/h per layer (TKNN); stacked layers give -C e^2/(h c)."""
    m = M.qwz(u=u, c=5.0)
    C = _chern(m)
    assert abs(C - round(C)) < 1e-10 and round(C) == {-1.0: 1, 1.0: -1, 3.0: 0}[u]
    kw = dict(efermi=[-0.05, 0.0, 0.05], nk=(40, 40, 1))
    sheet = static(m, "ahc", two_d=True, **kw)["ahc"]
    bulk = static(m, "ahc", **{**kw, "nk": (40, 40, 2)})["ahc"]
    for i in range(3):                                                # S, then S/cm with c in cm
        assert abs(sheet[i, 0, 1] / M.G0 + C) < 1e-6 and abs(sheet[i, 1, 0] / M.G0 - C) < 1e-6
        assert abs(bulk[i, 0, 1] * 5.0e-8 / M.G0 + C) < 1e-6


def _two_band(m, k):
    """Closed forms of H = e + d.sigma for s = +-1: E, v, spin s d/|d|, Omega_z = -s d.(d_x d x d_y d) / 2|d|^3."""
    H, dH = m.bloch(k), m.bloch(k, der=1)
    e, d = 0.5 * np.einsum("kii->k", H).real, 0.5 * np.einsum("kij,sji->ks", H, M.PAULI).real
    de, dd = 0.5 * np.einsum("kiia->ka", dH).real, 0.5 * np.einsum("kija,sji->ksa", dH, M.PAULI).real
    D, s = np.linalg.norm(d, axis=1), np.array([1, -1])
    n = d / D[:, None]
    E = e[:, None] + s * D[:, None]
    v = de[:, None] + s[:, None] * np.einsum("ks,ksa->ka", n, dd)[:, None]
    om = -0.5 * s * (np.einsum("ks,ks->k", d, np.cross(dd[..., 0], dd[..., 1])) / D**3)[:, None]
    return E, v, s[:, None] * n[:, None], om


def _minus_df(E, mu, kT):
    return 0.25 / kT / np.cosh(0.5 * (E - mu) / kT)**2


def _small_pocket(m, f, kmax, n=900):
    """int d^2k / (2 pi)^2 f over |k_x|, |k_y| < kmax; the integrand must vanish at the edge."""
    g = (np.arange(n) + 0.5) / n * 2 * kmax - kmax
    k = np.stack([*np.meshgrid(g, g, indexing="ij"), np.zeros((n, n))], axis=-1).reshape(-1, 3)
    return sum(f(*_two_band(m, part)) for part in np.array_split(k, 8)) * (2 * kmax / n / (2 * np.pi))**2


def test_rashba_edelstein_gme_spin():
    """Edelstein: for E = k^2/2m +- alpha k and mu > 0, sum <v_x s_y delta(E - mu)> = +m alpha / 2 pi, for every mu.

    Step 1: symresp equals the closed-form two-band lattice sum. Step 2: that sum tends to the continuum value.
    """
    mass, alpha = 0.5, 0.4
    m = M.rashba(mass=mass, alpha=alpha, a=1.0)
    kw = dict(efermi=[0.8, 2.0], nk=(20, 20, 1), kshift=(0.5, 0.5, 0.0), temp_k=3000.0)
    got = static(m, "gme_spin", two_d=True, **kw)["gme_spin"]
    E, v, s, _ = _two_band(m, m.cartesian(M.mesh(kw["nk"], kw["kshift"])))
    for i, mu in enumerate(kw["efermi"]):
        lattice = np.einsum("knac,kn->ac", v[..., None] * s[:, :, None, :], _minus_df(E, mu, M.KB_EV * 3000.0)) / len(E)
        assert rel(got[i], -M.MU_B_SI * lattice * 1e10) < 1e-12       # A m, unit-cell area 1 A^2
        assert got[i, 0, 1] < 0 < got[i, 1, 0]
    fine, exact = M.rashba(mass=mass, alpha=alpha, a=0.05), mass * alpha / (2 * np.pi)
    for mu in (0.5, 1.0):
        T = _small_pocket(fine, lambda E, v, s, o: np.einsum(
            "kna,kns,kn->as", v, s, _minus_df(E, mu, 0.02)), 2.2)
        assert abs(T[0, 1] / exact - 1) < 2e-3 and abs(T[1, 0] / exact + 1) < 2e-3
        assert np.abs([T[0, 0], T[1, 1]]).max() < 1e-12


def test_sodemann_fu_berry_curvature_dipole():
    """Sodemann-Fu (PRL 115, 216806): H = v k.sigma + gap s_z + tilt k_x has, to first order in the tilt and at T = 0,

        D_xz = int d^2k/(2 pi)^2 (d_x E) Omega_z delta(E - mu) = -(3 / 8 pi) tilt gap (mu^2 - gap^2) / mu^4 ,

    one valley and one spin. Same two steps as above. D is a length (A) in 2D.
    """
    v, gap, tilt = 1.0, 0.5, 0.1
    m = M.tilted_dirac(v=v, gap=gap, tilt=tilt)
    kw = dict(efermi=[0.8, 1.2], nk=(20, 20, 1), kshift=(0.5, 0.5, 0.0), temp_k=3000.0)
    got = static(m, "bcd", two_d=True, **kw)["bcd"]
    E, vel, _, om = _two_band(m, m.cartesian(M.mesh(kw["nk"], kw["kshift"])))
    for i, mu in enumerate(kw["efermi"]):
        lattice = np.einsum("kna,kn,kn->a", vel, om, _minus_df(E, mu, M.KB_EV * 3000.0)) / len(E)
        assert np.abs(got[i][:, 2] - lattice).max() < 1e-12 * np.abs(lattice).max() and got[i, 0, 2] < 0
        assert np.abs(got[i][:, :2]).max() < 1e-12
    tilt, fine = 0.01, M.tilted_dirac(v=v, gap=gap, tilt=0.01, wilson=0.0, a=0.02)
    for mu in (0.6, 0.8):
        D = _small_pocket(fine, lambda E, vel, s, o: np.einsum(
            "kna,kn,kn->a", vel, o, _minus_df(E, mu, 0.004)), 0.9)
        assert abs(D[0] / (-3 * tilt * gap * (mu**2 - gap**2) / (8 * np.pi * mu**4)) - 1) < 0.01


# ------------------------------------------------------------------ degenerate clusters
THRESH = 1e-6
DKW = dict(efermi=[-0.5, -0.2], nk=(3, 3, 3), kshift=(0.1, 0.2, 0.3), temp_k=900.0, degen_thresh=THRESH)
SMOOTH = ("drude", "ahc", "shc", "gme_spin", "quantum_metric")


def test_splitting_a_doublet_across_the_threshold_is_smooth():
    """E_2 - E_1 = delta at every k. Merged (delta <= thresh) or separate, the tensors move by O(delta) only."""
    m0, _ = M.exact_doublet(0.0)
    ref = static(m0, SMOOTH, **DKW)
    for name in SMOOTH:
        assert np.abs(ref[name]).max() > 1e-6
    V = M._unitary(np.random.RandomState(3), 4)                        # makes eigh return other doublet states
    turned = static(M.rotate_basis(m0, V), SMOOTH, **DKW)
    for name in SMOOTH:
        assert rel(turned[name], ref[name]) < 1e-12, name
    for x in (0.5, 2.0, 10.0):
        m, _ = M.exact_doublet(x * THRESH)
        for model in (m, M.rotate_basis(m, V)):
            got = static(model, SMOOTH, **DKW)
            for name in SMOOTH:
                assert rel(got[name], ref[name]) < 20 * x * THRESH, (name, x)


def test_boundary_metric_and_shc_jump_when_partners_are_connected():
    """DOCUMENTED LIMIT: if the split partners have A_12 != 0, two of the five tensors are NOT continuous.

    Resolving the doublet adds the transitions inside it. With v_21 = i delta A_21 and f_1 - f_2 = -f' delta, the
    factors of delta cancel and a finite Fermi-surface jump survives for arbitrarily small delta:
      quantum_metric   + (2 / V) <-f' Re(A_12^a A_21^b)>
      shc              - (e^2 / hbar V) <-f' Re(J_12^{a s} A_21^b)>,   J = {s, v} / 2.
    """
    (m0, W), (m1, _) = M.exact_doublet(0.0, coupled=True), M.exact_doublet(10 * THRESH, coupled=True)
    a, b = static(m0, SMOOTH, **DKW), static(m1, SMOOTH, **DKW)
    for name in ("drude", "ahc", "gme_spin"):
        assert np.abs(a[name]).max() > 1e-6 and rel(b[name], a[name]) < 200 * THRESH, name
    merged = static(M.exact_doublet(0.5 * THRESH, coupled=True)[0], SMOOTH, **DKW)
    for name in SMOOTH:                                               # below the threshold the pair stays one cluster
        assert rel(merged[name], a[name]) < 10 * THRESH, name
    k = m0.cartesian(M.mesh(DKW["nk"], DKW["kshift"]))
    A = M.embed(m0, W, centres=m0.tau).bloch(k, "AA")[:, 1, 0]        # A_21: the columns of W(k) are the band states
    U = sum(np.exp(1j * k @ (np.array(r) @ m0.lattice))[:, None, None] * w for r, w in W.items())
    V, S = m0.bloch(k, der=1), m0.bloch(k, "S")
    J = 0.5 * (np.einsum("kijs,kjla->kilas", S, V) + np.einsum("kija,kjls->kilas", V, S))
    J = np.einsum("ki,kijas,kj->kas", U[:, :, 0].conj(), J, U[:, :, 1])                              # J_12
    E = np.linalg.eigvalsh(m0.bloch(k))[:, 0]
    for i, mu in enumerate(DKW["efermi"]):
        w = _minus_df(E, mu, M.KB_EV * DKW["temp_k"]) / len(k) / m0.volume
        jump = {"quantum_metric": 2 * np.einsum("k,ka,kb->ab", w, A.conj(), A).real,
                "shc": -M.SIGMA0 * np.einsum("k,kas,kb->abs", w, J, A).real}
        for name, x in jump.items():
            assert np.abs(x).max() > 0.05 * np.abs(a[name][i]).max(), name
            assert rel(b[name][i] - a[name][i], x) < 1e-3, name


# ------------------------------------------------------------------ sum rules and bookkeeping
def test_filled_bands_carry_nothing():
    """mu above a complete set of bands: no net Berry curvature, moment, spin Hall, metric, or Fermi surface."""
    m = M.generic_four_band()
    kw = dict(nk=(4, 4, 3), kshift=(0.1, 0.2, 0.3), temp_k=300.0)
    full, part = static(m, ALL18, efermi=6.0, **kw), static(m, ALL18, efermi=0.1, **{**kw, "temp_k": 1200.0})
    assert abs(full.pop("electrons")[0] - m.nb) < 1e-12
    for name, v in full.items():                                      # `spin` too: Tr sigma = 0
        assert np.abs(v).max() < 1e-12 * max(1.0, np.abs(part[name]).max()), name
        assert np.abs(part[name]).max() > 1e-7


def test_screw_axis_full_mesh_wedge_and_home_cells():
    """P2_1 with two sites per cell: full mesh = irreducible wedge = relabelled home cells, all 18 observables.

    The model is symmetrized by hand (models.py), so a small raw residual is itself a check of the group action.
    """
    m, C2 = M.screw_two_site(), np.diag([-1, 1, -1])
    mom = np.array([0.4, 1.1, -0.3])
    crystal = sr.prepare_crystal_from_arrays(m.lattice, m.tau[::2], ["Fe", "Fe"], [mom, C2 @ mom])
    ops = [op.to_tuple() for op in crystal.mtb_ops]
    assert len(ops) == 2 and not any(op[3] for op in ops)
    assert any(np.allclose(np.array(op[2], float) % 1, [0, 0.5, 0]) for op in ops)                   # 2_1, not 2
    kw = dict(efermi=[-0.4, 0.3], nk=(4, 4, 4), temp_k=1500.0)
    raw = static(m, ALL18, crystal, **kw)
    proj = static(m, ALL18, crystal, symmetry="project", **kw)
    wedge = static(m, ALL18, crystal, symmetry="project", use_irred_kpt=True, **kw)
    shifted = M.shift_home_cells(m, [[1, 0, 0], [1, 0, 0], [0, -1, 2], [0, -1, 2]])
    moved = static(shifted, ALL18, crystal, symmetry="project", use_irred_kpt=True, **kw)
    for name in ALL18:
        assert np.abs(raw[name]).max() > 0
        assert rel(proj[name], raw[name]) < 1e-11, name
        assert rel(wedge[name], raw[name]) < 1e-11, name
        assert rel(moved[name], raw[name]) < 1e-11, name
