"""Brick 2: a prepared crystal -> a spinful tight-binding model, parameter fits, Wannier90 files.

`build_model` hands the active Wyckoff orbits, their spinor orbitals and the full magnetic group
to MagneticTB, and keeps MagneticTB's symmetric Hamiltonian as numeric hopping blocks
t(R; p), linear in the parameters p. `fit_bands` fits band energies with MagneticTB's
Levenberg-Marquardt fit; `fit_bands_traces` fits band energies plus cluster traces of Hermitian
operators with SciPy's trust-region fit; `fit_eigenpairs` solves the linear least-squares problem
for reference eigenpairs; `export_wannier90` writes an exactly Hermitian `_hr.dat`, `.win` and
`_centres.xyz` from those blocks.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import linalg as scipy_linalg, sparse
import magnetictb as mtb
from magnetictb import ExplicitPolynomialBasis, MagneticTBError, root_of_unity, symbol
from pymatgen.core import Lattice

from .crystal import PreparedCrystal

_MAX_TB_BLOCK_BYTES = 2 * 1024**3   # 2 GiB cap on dense Jacobian or per-k Hamiltonian-basis allocations
_MAX_AUTO_SHELLS = 128              # cap on automatic max_dist -> MagneticTB bond-shell expansion
_QUAD_BASIS = (1.0, math.sqrt(2.0), math.sqrt(3.0), math.sqrt(6.0))

_X, _Y, _Z = symbol('x'), symbol('y'), symbol('z')
_S3 = root_of_unity(12, 1) + root_of_unity(12, 11)        # exact sqrt(3); magnetictb refuses sqrt here
# real orbitals with equal L^2(S^2) norm inside each l-shell, in Brick 1's Cartesian frame
POLYNOMIALS = {
    's': 1, 'px': _X, 'py': _Y, 'pz': _Z,
    'dz2': 2 * _Z**2 - _X**2 - _Y**2, 'dx2-y2': _S3 * (_X**2 - _Y**2),
    'dxy': 2 * _S3 * _X * _Y, 'dyz': 2 * _S3 * _Y * _Z, 'dxz': 2 * _S3 * _X * _Z,
}
SHELLS = {'s': ('s',), 'p': ('px', 'py', 'pz'), 'd': ('dz2', 'dx2-y2', 'dxy', 'dyz', 'dxz')}
SPINS = (('up', (1, 0)), ('dn', (0, 1)))


@dataclass(frozen=True)
class TBModel:
    r"""A symmetric tight-binding model (spinful by default, or spinless with `spinful=False`): hopping
    amplitudes linear in the parameters that the magnetic space group leaves free, with Bloch Hamiltonians
    in Convention I.

    ## Attributes

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `crystal` | `PreparedCrystal` | | the crystal whose group the model obeys |
    | `num_wann` | int | | number of states $n$ (for `spinful=True`, each orbital carries a spin-up and a spin-down copy; for `spinful=False`, one scalar state per orbital) |
    | `max_shell` | int | | the model holds the hoppings of the 1st to `max_shell`-th neighbours |
    | `orbital_labels` | tuple of n str | | state labels: orbital name plus `up` or `dn` (spin copies interlaced) when `spinful=True`, or bare orbital names when `spinful=False` |
    | `frac_centres` | float, (n, 3) | | fractional position $\boldsymbol\tau_m$ of each state's atom |
    | `cart_centres` | float, (n, 3) | Å | the same positions in Cartesian coordinates |
    | `param_names` | tuple of P str | | the free parameters, in the order MagneticTB gives them |
    | `spinful` | bool | | True for a two-component spinor basis (default); False for a spinless scalar orbital basis |
    | `hamiltonian_k(kpoints_frac, params)` | method | eV | $H(\mathbf k; p)$, complex, (n, n) for one k or (nk, n, n) |
    | `bands(kpoints_frac, params)` | method | eV | sorted eigenvalues of $H(\mathbf k; p)$, (n,) or (nk, n) |

    `kpoints_frac` holds fractional coordinates of $\mathbf k$ in the reciprocal basis, and `params` is a
    dict keyed by `param_names` or a 1-D sequence/array in `param_names` order. The Hamiltonian is

    $$H_{mn}(\mathbf k; p) = \sum_{\mathbf R} \sum_j p_j\, t^{(j)}_{mn}(\mathbf R)\,
    e^{2\pi i\,\mathbf k \cdot (\mathbf R + \boldsymbol\tau_n - \boldsymbol\tau_m)} .$$

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    params = dict(e1=0.2, e2=-0.25, e3=0.0, t1=0.0, t2=0.35, t3=0.0, r1=0.2125, r2=-0.0125,
                  r3=0.0125, r4=0.2125, r5=0.0, r6=0.0125, r7=0.0125, r8=0.0)   # eV
    print(model.num_wann, model.orbital_labels, model.param_names)
    print(model.bands([0.25, 0.1, 0.3], params).round(4))
    ```
    """
    crystal: PreparedCrystal
    num_wann: int
    max_shell: int
    orbital_labels: tuple
    frac_centres: np.ndarray
    cart_centres: np.ndarray
    param_names: tuple
    _hamiltonian: object            # MagneticTB Hamiltonian, shells 1..max_shell
    _R: np.ndarray                  # (nR, 3) integer lattice vectors (float64, read-only)
    _coo: tuple                     # (r, p, m, q, v): sparse COO hopping entries (int32 x4, complex128, read-only)
    spinful: bool = True

    def hamiltonian_k(self, kpoints_frac, params):
        """Convention-I Bloch Hamiltonian H(k; p), complex128 (n, n) for k of shape (3,) or (nk, n, n)."""
        k, single = _kpoints(kpoints_frac, allow_single=True)
        H = self._evaluate(k, param_vector(self, params))
        return H[0] if single else H

    def bands(self, kpoints_frac, params):
        """Sorted eigenvalues of H(k; p) in eV, (n,) for k of shape (3,) or (nk, n)."""
        k, single = _kpoints(kpoints_frac, allow_single=True)
        E = np.linalg.eigvalsh(self._evaluate(k, param_vector(self, params))).astype(np.float64)
        return E[0] if single else E

    def _evaluate(self, k, p):
        """Convention I: H_mn(k) = sum_R t_mn(R) exp(2 pi i k.(R + tau_n - tau_m))."""
        return _bloch(k, self._R, _eval_blocks(self, p), self.frac_centres)


def _eval_blocks(model: TBModel, p: np.ndarray) -> np.ndarray:
    """Evaluate hopping blocks t_mn(R; p) of shape (nR, n, n) complex128 via deterministic bincount."""
    nR = len(model._R)
    n = int(model.num_wann)
    r_idx, p_idx, m_idx, q_idx, v_arr = model._coo
    total = nR * n * n
    if total == 0 or len(v_arr) == 0:
        return np.zeros((nR, n, n), dtype=np.complex128)
    flat = (r_idx.astype(np.int64) * n + m_idx.astype(np.int64)) * n + q_idx.astype(np.int64)
    w = v_arr * p[p_idx]
    re = np.bincount(flat, weights=w.real, minlength=total)
    im = np.bincount(flat, weights=w.imag, minlength=total)
    return (re + 1j * im).reshape(nR, n, n)


def _bloch(k: np.ndarray, R: np.ndarray, blocks: np.ndarray, tau: np.ndarray | None = None) -> np.ndarray:
    """Convention-I Bloch Hamiltonian H_mn(k) = sum_R blocks_mn(R) exp(2 pi i k.(R + tau_n - tau_m))."""
    ph = np.exp(2j * np.pi * (k @ R.T))
    H = np.einsum('kr,rmn->kmn', ph, blocks)
    if tau is not None:
        d = np.exp(2j * np.pi * (k @ tau.T))
        H = np.conj(d)[:, :, None] * H * d[:, None, :]
    return H.astype(np.complex128, copy=False)


@dataclass(frozen=True)
class FitResult:
    r"""The parameters returned by `fit_bands`, `fit_bands_traces` or `fit_eigenpairs`, with the band misfit they leave.

    ## Attributes

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `params` | dict | eV | fitted parameters keyed by `TBModel.param_names` |
    | `fitted_bands` | float, (nk, n) | eV | all bands of the fitted model at the fitted k-points |
    | `rms_error` | float | eV | root-mean-square energy misfit over the active (k, band) entries, without weights |
    | `max_abs_error` | float | eV | largest energy misfit over the active entries |
    | `converged` | bool | | `fit_bands` / `fit_bands_traces`: the optimizer met its tolerance; `fit_eigenpairs`: the linear design matrix had full column rank $P$ (does not by itself prove generalization between k-points) |
    | `weight_rms_error` | float or None | | `fit_bands_traces`: rms of the cluster-trace residuals (unit of the operators); `fit_eigenpairs`: $\sqrt{\langle \|H\mathbf a - E\mathbf a\|^2 \rangle / n}$ in eV; None for `fit_bands` |

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    params = dict(e1=0.2, e2=-0.25, e3=0.0, t1=0.0, t2=0.35, t3=0.0, r1=0.2125, r2=-0.0125,
                  r3=0.0125, r4=0.2125, r5=0.0, r6=0.0125, r7=0.0125, r8=0.0)   # eV
    k = np.random.default_rng(0).random((20, 3))
    energies, vectors = np.linalg.eigh(model.hamiltonian_k(k, params))
    fit = sr.fit_eigenpairs(model, k, energies, np.swapaxes(vectors, 1, 2))
    print(fit.converged, f"{fit.rms_error:.1e} eV", f"{fit.weight_rms_error:.1e}", fit.fitted_bands.shape)
    ```
    """
    params: dict
    fitted_bands: np.ndarray
    rms_error: float
    max_abs_error: float
    converged: bool
    weight_rms_error: float | None = None


# ------------------------------------------------------------------ build_model
def build_model(crystal, orbitals, *, max_shell=None, max_dist=None, spinful: bool = True) -> TBModel:
    r"""Build the symmetric tight-binding model of a crystal for the given orbitals (spinful by default, or
    spinless with `spinful=False`), out to the `max_shell`-th neighbour shell or a physical cutoff distance
    `max_dist`, with MagneticTB.

    ## Physics

    MagneticTB (Zhang et al. 2022) writes the most general Hamiltonian that the magnetic space group
    allows: for each operation $g$, $D(g)\,H(\mathbf k)\,D(g)^{-1} = H(g\mathbf k)$, with complex conjugation
    for an operation combined with time reversal, where $D(g)$ acts on the orbitals (and on spin when
    `spinful=True`). With `spinful=True` (default), each orbital carries a spin-up and a spin-down copy, so
    spin-orbit coupling enters through hoppings the group allows; with `spinful=False`, each orbital is a
    single-component scalar basis function (no spin index). The hopping amplitudes are linear in the free
    parameters $p_j$, $t_{mn}(\mathbf R; p) = \sum_j p_j\, t^{(j)}_{mn}(\mathbf R)$; `build_model` keeps
    these blocks as numbers on integer lattice vectors $\mathbf R$ and evaluates $H(\mathbf k)$ in
    Convention I (see `TBModel`).
    Note that MagneticTB counts the zero-distance onsite block as shell `1`; `max_dist` selects every shell whose
    Cartesian bond length is at most `max_dist` (so `max_dist=0.0` gives the onsite-only `max_shell=1` model).
    The real orbitals are $s$, $p_x, p_y, p_z$ and $d_{z^2}, d_{x^2-y^2}, d_{xy}, d_{yz}, d_{xz}$ in the
    Cartesian frame of `crystal.lattice`, with equal norms within each shell.

    ## Parameters

    | name | type | meaning |
    |---|---|---|
    | `crystal` | `PreparedCrystal` | must have `mtb_lattice` (a frame aligned with the crystal axes) |
    | `orbitals` | dict or sequence | by element, e.g. `{"Ru": ["dxy"]}`, or one entry per orbit in the order of `crystal.orbit_species`; tokens are orbital names or the shells `'s'`, `'p'`, `'d'` |
    | `max_shell` | int $\geq 1$ or None | keep shells `1..max_shell` (shell `1` is onsite; defaults to `3` when both `max_shell` and `max_dist` are None) |
    | `max_dist` | float $\geq 0$ or None | physical distance cutoff in Å, mutually exclusive with `max_shell`; resolved to `TBModel.max_shell` via MagneticTB's exact bond shells |
    | `spinful` | bool | True (default) for a two-component spinor basis with interlaced `'up'`/`'dn'` copies; False for a spinless scalar orbital basis |

    ## Returns

    `TBModel`. States are ordered by orbit, atom and orbital, with the spin-up and spin-down copies of
    each orbital interlaced when `spinful=True` (or one scalar state per orbital when `spinful=False`).

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_dist=3.6)
    print(model.max_shell, model.num_wann, len(model.param_names), model.param_names)
    print(model.orbital_labels, model.frac_centres[::2])
    ```

    ## Check

    The one-orbital model of RuO$_2$ by Roig et al. (Ru $d_{xy}$ with spin, nine neighbour shells,
    `ruo2/roig/`) lies in the span of the 9-shell model: `fit_eigenpairs` on its eigenpairs at 16 random
    k-points recovers its $H(\mathbf k)$ to a relative error of 4e-15.

    ## Limits

    - Real orbitals up to $d$ only; no $f$ orbitals. Spinless models (`spinful=False`) cannot evaluate spin
      observables or `WannierModel.project_eigenpairs`.
    - It refuses a crystal whose frame is rotated away from the crystal axes (`mtb_lattice` None).
    - The number of parameters grows quickly with `max_shell` or `max_dist`; hopping entries are stored
      sparsely in `TBModel._coo`, while evaluating real-space blocks (`to_wannierberri`, `export_wannier90`,
      `compute_responses`) allocates dense $O(n_R n^2)$ blocks, and automatic `max_dist` expansions past 128
      shells raise `ValueError`.
    - It gives the form of the model, not the values of the parameters: see `fit_bands`, `fit_bands_traces`, `fit_eigenpairs`.
    """
    if not isinstance(crystal, PreparedCrystal):
        raise ValueError('crystal must be a PreparedCrystal')
    if not isinstance(spinful, bool):
        raise ValueError(f'spinful must be a Python bool, got {spinful!r}')
    if crystal.mtb_lattice is None:
        raise ValueError('build_model requires a crystal aligned with standard crystallographic axes '
                         '(crystal.mtb_lattice is None for SO(3)-rotated frames)')
    if max_shell is not None and max_dist is not None:
        raise ValueError('specify at most one of max_shell and max_dist')
    if max_shell is None and max_dist is None:
        max_shell = 3
    if max_shell is not None:
        if isinstance(max_shell, (bool, np.bool_)) or not isinstance(max_shell, (int, np.integer)) or int(max_shell) < 1:
            raise ValueError('max_shell must be a positive int')
        max_shell = int(max_shell)
        d_cut = None
    else:
        if not _is_real(max_dist) or float(max_dist) < 0.0:
            raise ValueError('max_dist must be a finite real >= 0 (in Angstrom)')
        d_cut = float(max_dist)
    per_orbit = _orbitals_per_orbit(crystal, orbitals)
    active = [i for i, orb in enumerate(per_orbit) if orb]
    if not active:
        raise ValueError('the basis is empty: no orbit carries an orbital')

    bases = []
    for i in active:
        if spinful:
            functions, labels = [], []
            for name in per_orbit[i]:
                for spin, (u, d) in SPINS:
                    f = POLYNOMIALS[name]
                    functions.append((f if u else 0, f if d else 0))
                    labels.append(name + spin)
            bases.append(ExplicitPolynomialBasis(functions, labels))
        else:
            bases.append(ExplicitPolynomialBasis(
                [POLYNOMIALS[name] for name in per_orbit[i]],
                list(per_orbit[i]),
            ))

    wyckoff = tuple(crystal.wyckoff_seeds[i] for i in active)
    if d_cut is not None:
        init_shells = _estimate_shells_for_dist(crystal, active, d_cut)
    else:
        init_shells = max_shell

    try:
        pm = mtb.prepare_model(lattice=crystal.mtb_lattice, wyckoffposition=wyckoff,
                               symminformation=crystal.mtb_ops, basis_functions=tuple(bases),
                               generate_symmetry_group=False, initial_bond_shells=init_shells)
        if d_cut is not None:
            tol_d = d_cut * (1.0 + 1e-11) + 1e-11
            if d_cut == 0.0:
                max_shell = 1
            else:
                while _shell_distance(pm.bond_shells[-1]) <= tol_d:
                    if len(pm.bond_shells) > _MAX_AUTO_SHELLS:
                        raise ValueError(
                            f'max_dist={d_cut:g} A exceeds {_MAX_AUTO_SHELLS} bond shells; '
                            'reduce max_dist or pass an explicit max_shell'
                        )
                    pm = mtb.prepare_model(lattice=crystal.mtb_lattice, wyckoffposition=wyckoff,
                                           symminformation=crystal.mtb_ops, basis_functions=tuple(bases),
                                           generate_symmetry_group=False,
                                           initial_bond_shells=len(pm.bond_shells) + 2)
                max_shell = sum(1 for bs in pm.bond_shells if _shell_distance(bs) <= tol_d)
                if max_shell < 1:
                    max_shell = 1
        hs = [pm.hamiltonian(shell) for shell in range(1, max_shell + 1)]
    except MagneticTBError as error:
        raise ValueError(f'MagneticTB refused the model: {error}') from error

    rows = pm.orbital_table
    n = len(rows)
    order = [(r.wyckoff_orbit, r.equivalent_atom, r.local_orbital) for r in rows]
    if order != sorted(order) or any(h.shape != (n, n) for h in hs):
        raise RuntimeError('MagneticTB returned rows out of orbit/site/orbital order')
    tau = [tuple(_exact(v) % 1 for v in r.fractional_position) for r in rows]
    _check_centres(crystal, active, tau, spinful=spinful)
    frac = np.array([[float(v) for v in t] for t in tau])

    names_list = []
    name_to_idx = {}
    for h in hs:
        for nm in h.parameter_names:
            if nm not in name_to_idx:
                name_to_idx[nm] = len(names_list)
                names_list.append(nm)
    names = tuple(names_list)
    if not names:
        raise RuntimeError('MagneticTB returned a Hamiltonian without parameters')
    P = len(names)

    entries = []
    R_set = set()
    for h in hs:
        mat = h.matrix
        for m in range(n):
            row = mat[m]
            tm = tau[m]
            for q in range(n):
                contribs = row[q].contributions
                if not contribs:
                    continue
                tq = tau[q]
                for c in contribs:
                    v = _numeric(c.coefficient)
                    if v == 0:
                        continue
                    disp = [_exact(x) for x in c.displacement]
                    R_frac = [disp[i] - (tq[i] - tm[i]) for i in range(3)]
                    if any(x.denominator != 1 for x in R_frac):
                        raise RuntimeError(f'bond {disp} between rows {m}, {q} is not a lattice vector')
                    R = (int(R_frac[0]), int(R_frac[1]), int(R_frac[2]))
                    R_set.add(R)
                    entries.append((R, name_to_idx[c.parameter_name], m, q, v))
    Rs = sorted(R_set)
    R_idx = {R: i for i, R in enumerate(Rs)}
    acc: dict[tuple[int, int, int, int], complex] = {}
    for R, p_i, m, q, v in entries:
        key = (R_idx[R], p_i, m, q)
        acc[key] = acc.get(key, 0j) + v
    items = [(k, val) for k, val in sorted(acc.items()) if val != 0]
    if items:
        r_arr = np.array([k[0] for k, _ in items], dtype=np.int32)
        p_arr = np.array([k[1] for k, _ in items], dtype=np.int32)
        m_arr = np.array([k[2] for k, _ in items], dtype=np.int32)
        q_arr = np.array([k[3] for k, _ in items], dtype=np.int32)
        v_arr = np.array([val for _, val in items], dtype=np.complex128)
    else:
        r_arr = np.empty(0, dtype=np.int32)
        p_arr = np.empty(0, dtype=np.int32)
        m_arr = np.empty(0, dtype=np.int32)
        q_arr = np.empty(0, dtype=np.int32)
        v_arr = np.empty(0, dtype=np.complex128)

    if len(hs) == 1:
        ham_obj = hs[0]
    elif len({h.field for h in hs}) == 1:
        ham_obj = tuple(
            tuple(
                mtb.HamiltonianExpression(tuple(c for h in hs for c in h.matrix[m][q].contributions))
                for q in range(n)
            )
            for m in range(n)
        )
    else:
        ham_obj = hs[0]
        for h in hs[1:]:
            ham_obj = ham_obj + h

    cart = frac @ crystal.lattice
    R_arr = np.array(Rs, dtype=np.float64).reshape(-1, 3)
    for arr in (frac, cart, R_arr, r_arr, p_arr, m_arr, q_arr, v_arr):
        arr.flags.writeable = False

    return TBModel(crystal=crystal, num_wann=n, max_shell=max_shell,
                   orbital_labels=tuple(r.basis_function for r in rows),
                   frac_centres=frac, cart_centres=cart, param_names=names,
                   _hamiltonian=ham_obj, _R=R_arr,
                   _coo=(r_arr, p_arr, m_arr, q_arr, v_arr),
                   spinful=spinful)


def _quad_float(value) -> float:
    if isinstance(value, (int, float, Fraction, np.number)):
        return float(value)
    return float(sum(float(c) * b for c, b in zip(value.coefficients, _QUAD_BASIS)))


def _shell_distance(bond_shell) -> float:
    return math.sqrt(max(0.0, _quad_float(bond_shell[0].squared_distance)))


def _active_orbit_atoms(crystal: PreparedCrystal, active: list[int]):
    atoms = set()
    for i in active:
        x = crystal.wyckoff_seeds[i][0]
        for _, W, t, _ in crystal.mtb_ops:
            atoms.add(tuple((sum(W[a][b] * x[b] for b in range(3)) + t[a]) % 1 for a in range(3)))
    return atoms


def _estimate_shells_for_dist(crystal: PreparedCrystal, active: list[int], d_cut: float) -> int:
    if d_cut == 0.0:
        return 1
    atoms = _active_orbit_atoms(crystal, active)
    atoms_frac = np.array([[float(v) for v in a] for a in sorted(atoms)], dtype=np.float64)
    vol = max(abs(float(np.linalg.det(crystal.lattice))), 1e-12)
    if len(atoms_frac) * (4.2 * (d_cut ** 3) / vol) > 200_000:
        raise ValueError(
            f'max_dist={d_cut:g} A encompasses too many periodic neighbours (> {_MAX_AUTO_SHELLS} shells); '
            'reduce max_dist or pass an explicit max_shell'
        )
    lat = Lattice(crystal.lattice)
    d_query = d_cut * (1.0 + 1e-9) + 1e-6
    d2_parts = []
    for s_frac in atoms_frac:
        _, dists, _, _ = lat.get_points_in_sphere(atoms_frac, s_frac @ crystal.lattice, d_query, zip_results=False)
        if len(dists):
            d2_parts.append(dists * dists)
    if not d2_parts:
        return 2
    d2_sorted = np.sort(np.concatenate(d2_parts))
    tol_d = d_cut * (1.0 + 1e-11) + 1e-11
    unique_d2 = [float(d2_sorted[0])]
    for val in d2_sorted[1:]:
        fv = float(val)
        if fv - unique_d2[-1] > 1e-9 * max(1.0, fv, unique_d2[-1]):
            unique_d2.append(fv)
    est = sum(1 for d2 in unique_d2 if math.sqrt(max(0.0, d2)) <= tol_d)
    if est > _MAX_AUTO_SHELLS:
        raise ValueError(
            f'max_dist={d_cut:g} A resolves to >= {est} bond shells (> {_MAX_AUTO_SHELLS}); '
            'reduce max_dist or pass an explicit max_shell'
        )
    return max(2, est + 1)


def _orbitals_per_orbit(crystal, orbitals):
    species = list(crystal.orbit_species)
    if isinstance(orbitals, Mapping):
        unknown = [s for s in orbitals if s not in species]
        if unknown:
            raise ValueError(f'orbitals names species not in the crystal: {unknown}')
        entries = [orbitals.get(s, ()) for s in species]
    elif isinstance(orbitals, Sequence) and not isinstance(orbitals, (str, bytes)):
        if len(orbitals) != len(species):
            raise ValueError(f'orbitals must give one entry per Wyckoff orbit ({len(species)})')
        entries = list(orbitals)
    else:
        raise ValueError('orbitals must be a mapping by species or a sequence per Wyckoff orbit')
    result = []
    for entry in entries:
        if not isinstance(entry, Sequence) or isinstance(entry, (str, bytes)):
            raise ValueError(f'each orbital entry must be a non-string sequence, got {entry!r}')
        names = []
        for token in entry:
            if not isinstance(token, str) or (token not in SHELLS and token not in POLYNOMIALS):
                raise ValueError(f'unknown orbital token {token!r}')
            names.extend(SHELLS.get(token, (token,)))
        if len(set(names)) != len(names):
            raise ValueError(f'duplicate orbitals on one orbit: {names}')
        result.append(names)
    return result


def _check_centres(crystal, active, tau, *, spinful: bool = True):
    """The distinct centres must be the atoms of the active orbits, exactly, modulo the lattice."""
    if spinful and tau[0::2] != tau[1::2]:
        raise RuntimeError('MagneticTB split a spin pair over two centres')
    if set(tau) != _active_orbit_atoms(crystal, active):
        raise RuntimeError('the orbital centres of MagneticTB are not the atoms of the active orbits')


def _exact(value) -> Fraction:
    """A rational MagneticTB coordinate (Fraction, CyclotomicElement or QuadraticNumber)."""
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    coeffs = value.coefficients
    if any(c != 0 for c in coeffs[1:]):
        raise RuntimeError(f'MagneticTB returned an irrational coordinate {value}')
    return Fraction(coeffs[0])


def _numeric(value) -> complex:
    """sum_j c_j exp(2 pi i j / conductor) for a CyclotomicElement."""
    if isinstance(value, (int, Fraction)):
        return complex(value)
    z = np.exp(2j * np.pi * np.arange(len(value.coefficients)) / value.conductor)
    return complex(np.dot([float(c) for c in value.coefficients], z))


# ------------------------------------------------------------------ validation
def _is_real(v) -> bool:
    return (isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, (bool, np.bool_)) and math.isfinite(v))


def _real_array(value, name) -> np.ndarray:
    """Array-like of finite reals (no bool, no complex, no object-dtype array), as float64."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        raise ValueError(f'{name} must be a numeric array, not an object-dtype array')
    try:
        obj = np.asarray(value, dtype=object)
    except (ValueError, TypeError) as error:
        raise ValueError(f'{name} must be an array of finite reals') from error
    if obj.size == 0 and obj.ndim == 0:
        raise ValueError(f'{name} must be an array of finite reals')
    if not all(_is_real(v) for v in obj.ravel()):
        raise ValueError(f'{name} must hold finite reals (no bool, complex, NaN or Inf)')
    return obj.astype(np.float64)


def _kpoints(value, *, allow_single):
    k = _real_array(value, 'kpoints_frac')
    if allow_single and k.shape == (3,):
        return k[None, :], True
    if k.ndim != 2 or k.shape[1] != 3 or k.shape[0] < 1:
        raise ValueError(f'kpoints_frac must have shape {"(3,) or " if allow_single else ""}(Nk, 3), '
                         f'got {k.shape}')
    return k, False


def param_vector(model, params) -> np.ndarray:
    """Parameter vector from a mapping keyed by `model.param_names` or a 1-D sequence/array in order."""
    if isinstance(params, Mapping):
        if set(params) != set(model.param_names):
            raise ValueError('params keys must equal model.param_names exactly')
        for name in model.param_names:
            if not _is_real(params[name]):
                raise ValueError(f'parameter {name!r} must be a finite real, got {params[name]!r}')
        return np.array([float(params[name]) for name in model.param_names], dtype=np.float64)
    if isinstance(params, (str, bytes)) or not isinstance(params, (Sequence, np.ndarray)):
        raise ValueError('params must be a mapping keyed by model.param_names or a sequence of reals')
    if isinstance(params, np.ndarray) and params.ndim != 1:
        raise ValueError('params as an array must be one-dimensional')
    values = list(np.asarray(params, dtype=object).ravel()) if isinstance(params, np.ndarray) else list(params)
    if len(values) != len(model.param_names):
        raise ValueError(f'params needs {len(model.param_names)} values, got {len(values)}')
    for name, v in zip(model.param_names, values):
        if not _is_real(v):
            raise ValueError(f'parameter {name!r} must be a finite real, got {v!r}')
    return np.array([float(v) for v in values], dtype=np.float64)


# ------------------------------------------------------------------ fit_bands
def _fit_targets_checked(ref, nk, n, band_indices, weights, energy_window, sel=None):
    """Validated (m, idx, target, w, active) shared by `fit_bands` and `fit_eigenpairs`."""
    m = n if sel is None else len(sel)              # number of fitted model bands
    if ref.ndim != 2 or ref.shape[0] != nk or ref.shape[1] < 1:
        raise ValueError(f'ref_bands must have shape ({nk}, Nb), got {ref.shape}')
    if np.any(np.diff(ref, axis=1) < 0):
        raise ValueError('each row of ref_bands must be non-decreasing')
    idx = None
    if band_indices is None:
        if ref.shape[1] != m:
            raise ValueError(f'without band_indices, ref_bands needs {m} columns, got {ref.shape[1]}')
        target = ref
    else:
        if not isinstance(band_indices, Sequence) or isinstance(band_indices, (str, bytes)):
            raise ValueError('band_indices must be a sequence of int')
        idx = list(band_indices)
        if (len(idx) != m or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in idx)
                or any(not 0 <= i < ref.shape[1] for i in idx) or any(a >= b for a, b in zip(idx, idx[1:]))):
            raise ValueError(f'band_indices must be {m} strictly increasing ints in [0, {ref.shape[1]})')
        idx = [int(i) for i in idx]
        target = ref[:, idx]
    w = np.ones((nk, m))
    if weights is not None:
        w = _real_array(weights, 'weights')
        if w.shape != (nk, m) or np.any(w < 0):
            raise ValueError(f'weights must have shape ({nk}, {m}) with entries >= 0')
    active = w > 0
    if energy_window is not None:
        if (not isinstance(energy_window, Sequence) or isinstance(energy_window, (str, bytes))
                or len(energy_window) != 2 or not all(_is_real(v) for v in energy_window)
                or not energy_window[0] < energy_window[1]):
            raise ValueError('energy_window must be (emin, emax) of finite reals with emin < emax')
        emin, emax = float(energy_window[0]), float(energy_window[1])
        active &= (target >= emin) & (target <= emax)
    return m, idx, target, w, active


def _band_axis_array(value, name, nk, Nb, m, idx, last, *, allow_complex):
    """A finite numeric 3D array (nk, Nb, last) sliced to (nk, m, last) by `idx`, or already (nk, m, last)
    when `band_indices` was given and m != Nb."""
    a = _numeric_array(value, name, allow_complex=allow_complex)
    if a.ndim != 3 or a.shape[0] != nk or a.shape[2] != last:
        raise ValueError(f'{name} must have shape ({nk}, {Nb}, {last}), got {a.shape}')
    if a.shape[1] == Nb:
        return a if idx is None else a[:, idx]
    if idx is not None and m != Nb and a.shape[1] == m:
        return a
    raise ValueError(f'{name} must have shape ({nk}, {Nb}, {last})'
                     + (f' or ({nk}, {m}, {last})' if idx is not None and m != Nb else '') + f', got {a.shape}')


def _numeric_array(value, name, *, allow_complex):
    """A finite real (or, with `allow_complex`, complex) array, as float64 or complex128; no bool or object."""
    a = value if isinstance(value, np.ndarray) else None
    if a is None:
        try:
            obj = np.asarray(value, dtype=object)
        except (ValueError, TypeError) as error:
            raise ValueError(f'{name} must be a numeric array') from error
        kinds = (int, float, np.integer, np.floating) + ((complex, np.complexfloating) if allow_complex else ())
        if obj.size == 0 or not all(isinstance(v, kinds) and not isinstance(v, (bool, np.bool_)) for v in obj.ravel()):
            raise ValueError(f'{name} must hold finite {"real or complex" if allow_complex else "real"} numbers '
                             '(no bool or object)')
        a = obj.astype(np.complex128 if allow_complex else np.float64)
    elif (a.dtype == object or a.dtype == bool or not np.issubdtype(a.dtype, np.number)
          or (np.iscomplexobj(a) and not allow_complex)):
        raise ValueError(f'{name} must be a {"real or complex" if allow_complex else "real"} numeric array '
                         f'(no bool or object), got dtype {a.dtype}')
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be non-empty and finite (no NaN or Inf)')
    return np.array(a, dtype=np.complex128 if allow_complex else np.float64)


def _hamiltonian_basis(model, k):
    """H_j(k) for p_j = delta_ij, shape (nk, P, n, n): H(k; p) = sum_j p_j H_j(k), Convention I."""
    nk = k.shape[0]
    P = len(model.param_names)
    n = int(model.num_wann)
    if P * n * n * 16 > _MAX_TB_BLOCK_BYTES or nk * P * n * n * 16 > _MAX_TB_BLOCK_BYTES:
        raise ValueError(
            f'Hamiltonian basis ({nk} x {P} x {n} x {n} complex128) exceeds '
            f'{_MAX_TB_BLOCK_BYTES / 1024**3:.2f} GiB limit; reduce max_shell / max_dist or use fit_eigenpairs'
        )
    r_idx, p_idx, m_idx, q_idx, v_arr = model._coo
    ph = np.exp(2j * np.pi * (k @ model._R.T))                           # (nk, nR)
    d = np.exp(2j * np.pi * (k @ model.frac_centres.T))                  # (nk, n)
    Hb = np.zeros((nk, P, n, n), dtype=np.complex128)
    if len(v_arr) > 0:
        flat = (p_idx.astype(np.int64) * n + m_idx.astype(np.int64)) * n + q_idx.astype(np.int64)
        total = P * n * n
        for ik in range(nk):
            w = ph[ik, r_idx] * v_arr
            re = np.bincount(flat, weights=w.real, minlength=total)
            im = np.bincount(flat, weights=w.imag, minlength=total)
            Hb[ik] = (re + 1j * im).reshape(P, n, n)
    return (np.conj(d)[:, None, :, None] * Hb * d[:, None, None, :]).astype(np.complex128)


def fit_bands(model, kpoints_frac, ref_bands, init_params, *, band_indices=None, energy_window=None,
              weights=None, max_iter=100, tol=1e-8, model_band_indices=None) -> FitResult:
    r"""Fit the parameters to reference band energies by nonlinear least squares (`MagneticTB.fittingTB`).

    ## Physics

    MagneticTB's Levenberg-Marquardt fit (`fittingTB`) minimizes
    $\sum_{(\mathbf k, b)} w_{\mathbf k b}^2 \big(E_b(\mathbf k; p) - E^{\rm ref}_{\mathbf k b}\big)^2$
    over the active entries. Band energies alone do not fix a magnetic domain or sublattice gauge: a
    time-reversed partner or a sublattice swap can give the exact same bands with the opposite Hall
    conductivity. When you have Bloch eigenvectors use `fit_eigenpairs`; when you have site-resolved spin
    or orbital expectations without full eigenvectors use `fit_bands_traces`.

    ## Parameters

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `model` | `TBModel` | | the model |
    | `kpoints_frac` | float, (nk, 3) | | fractional k-points |
    | `ref_bands` | float, (nk, Nb) | eV | reference energies, each row non-decreasing |
    | `init_params` | dict or 1-D sequence | eV | starting parameters keyed by `model.param_names` or in `param_names` order |
    | `band_indices` | m ints or None | | reference columns fitted, strictly increasing; None needs Nb = m |
    | `energy_window` | (emin, emax) or None | eV | fit only reference energies inside the window |
    | `weights` | float, (nk, m), $\geq 0$, or None | 1/eV | energy weights $w$; 0 drops an entry |
    | `max_iter` | int | | iteration limit passed to `MagneticTB.fittingTB` |
    | `tol` | float > 0 | | `FitTolerance` of MagneticTB |
    | `model_band_indices` | m ints or None | | model bands fitted (m of the n); None fits all n |

    ## Returns

    `FitResult` with `weight_rms_error=None`.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    params = dict(e1=0.2, e2=-0.25, e3=0.0, t1=0.0, t2=0.35, t3=0.0, r1=0.2125, r2=-0.0125,
                  r3=0.0125, r4=0.2125, r5=0.0, r6=0.0125, r7=0.0125, r8=0.0)   # eV
    k = np.random.default_rng(1).random((30, 3))
    energies = model.bands(k, params)
    start = {name: val + 0.02 for name, val in params.items()}
    fit = sr.fit_bands(model, k, energies, start)
    print(fit.converged, f"band rms = {fit.rms_error:.1e} eV", fit.weight_rms_error)
    ```

    ## Check

    Starting within the right basin on the 3-shell RuO$_2$ model (20 meV parameter offset across all 14
    parameters, 30 random k-points), `fit_bands` recovers the reference bands to within the solver tolerance
    (`tol`, typically $\sim 10^{-9}\text{ eV}$ at the default `tol=1e-8`).

    ## Limits

    - A local nonlinear fit: it finds a minimum near `init_params` and can trap in wrong-sign or wrong-domain
      basins even when `converged=True`. Always check held-out k-points and compare multiple starts, or use
      `fit_eigenpairs` / `fit_bands_traces`.
    """
    if not isinstance(model, TBModel):
        raise ValueError('model must be a TBModel')
    k, _ = _kpoints(kpoints_frac, allow_single=False)
    p0 = param_vector(model, init_params)
    ref = _real_array(ref_bands, 'ref_bands')
    nk, n = k.shape[0], model.num_wann
    sel = None if model_band_indices is None else _model_band_indices(model_band_indices, n)
    m, idx, target, w, active = _fit_targets_checked(ref, nk, n, band_indices, weights, energy_window, sel)
    if active.sum() < len(model.param_names):
        raise ValueError(f'{int(active.sum())} active entries cannot fix {len(model.param_names)} parameters')
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError('max_iter must be an int >= 1')
    if not _is_real(tol) or tol <= 0:
        raise ValueError('tol must be a finite real > 0')

    if sel is None:
        full_target, full_weights = target, np.where(active, w, 0.0)
    else:
        full_target, full_weights = _pad_target(target, sel, n), np.zeros((nk, n))
        full_weights[:, sel] = np.where(active, w, 0.0)
    try:
        fit = mtb.fittingTB(model._hamiltonian, [(list(kk), list(e)) for kk, e in zip(k, full_target)],
                            list(range(1, nk + 1)), dict(zip(model.param_names, p0.tolist())),
                            MaxIterations=max_iter, TimeConstraint=None, FitTolerance=float(tol),
                            ResidualWeights=full_weights.tolist())
    except MagneticTBError as error:
        raise ValueError(f'MagneticTB refused the fit: {error}') from error
    params = {name: float(fit.fitted_parameters[name]) for name in model.param_names}
    bands = model.bands(k, params)
    r = ((bands if sel is None else bands[:, sel]) - target)[active]
    return FitResult(params=params, fitted_bands=bands, rms_error=float(np.sqrt(np.mean(r**2))),
                     max_abs_error=float(np.abs(r).max()), converged=bool(fit.converged))


_GAP_SOFTENING = 0.3   # eV; gap scale below which the first trace-fit pass softens 1/(E_b - E_l)


def _check_unfitted_degeneracy(E_arr: np.ndarray, cols: np.ndarray, active: np.ndarray, n: int, stage: str) -> None:
    out = np.setdiff1d(np.arange(n), cols)
    if len(out):
        gap = np.abs(E_arr[:, out][:, None, :] - E_arr[:, cols][:, :, None]).min(axis=2)
        bad = np.argwhere(active & (gap <= 1e-9))
        if len(bad):
            ik, b = (int(x) for x in bad[0])
            raise ValueError(f'model band {cols[b]} at k index {ik} is degenerate (<= 1e-9 eV) with a model '
                             f'band outside model_band_indices ({stage}); include the whole degenerate set')


def fit_bands_traces(model, kpoints_frac, ref_bands, init_params, ref_weights, weight_ops, *,
                     band_indices=None, energy_window=None, weights=None, max_iter=100, tol=1e-8,
                     model_band_indices=None, degen_thresh=0.03) -> FitResult:
    r"""Fit the parameters to reference band energies and cluster traces of Hermitian operators such as
    site-resolved spin or orbital weights.

    ## Physics

    For each fixed contiguous cluster $\mathcal C$ of active bands at $\mathbf k$ and each Hermitian operator
    $O_\alpha$, `fit_bands_traces` forms the gauge-invariant signed trace residual

    $$r_{\mathbf k \mathcal C \alpha} = \mathrm{Re}\,\mathrm{Tr}\big(P_{\mathcal C}(\mathbf k)\, O_\alpha\big) -
    \sum_{b \in \mathcal C} t_{\mathbf k b \alpha}, \qquad P_{\mathcal C}(\mathbf k) = \sum_{b \in \mathcal C}
    |u_b(\mathbf k; p)\rangle\langle u_b(\mathbf k; p)| ,$$

    and minimizes $\sum w^2 (E - E^{\rm ref})^2 + \sum r^2$ with SciPy's trust-region reflective method and
    the first-order projector perturbation Jacobian on separated clusters. A first pass softens inter-cluster
    inverse gaps $1/(E_b - E_l)$ to $\Delta E/(\Delta E^2 + \delta^2)$ ($\delta = 0.3\text{ eV}$) to step
    across domain-flip crossings, followed by an unsoftened polish (keeping a direct unsoftened run from
    `init_params` when its cost is lower). Clusters join neighbouring contiguous bands whose reference or
    initial model energies differ by at most `degen_thresh`; traces are invariant under unitary mixing within
    each cluster.

    ## Parameters

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `model` | `TBModel` | | the model |
    | `kpoints_frac` | float, (nk, 3) | | fractional k-points |
    | `ref_bands` | float, (nk, Nb) | eV | reference energies, each row non-decreasing |
    | `init_params` | dict or 1-D sequence | eV | starting parameters keyed by `model.param_names` or in `param_names` order |
    | `ref_weights` | float, (nk, Nb, nO) or (nk, m, nO) | unit of $O$ | per-band operator expectations $t_{\mathbf k b \alpha}$, e.g. $\langle\psi_b\vert O_\alpha\vert\psi_b\rangle$ or PROCAR weights; sliced by `band_indices` |
    | `weight_ops` | complex, (nO, n, n) | | Hermitian operators $O_\alpha$ on the model's states, e.g. $P_{\rm site} \otimes \sigma_x$ built from `model.orbital_labels` |
    | `band_indices` | m ints or None | | reference columns fitted, strictly increasing; None needs Nb = m |
    | `energy_window` | (emin, emax) or None | eV | fit only reference energies inside the window |
    | `weights` | float, (nk, m), $\geq 0$, or None | 1/eV | energy weights $w$; 0 drops an entry (only clusters whose members are all active enter the trace sum) |
    | `max_iter` | int | | iteration scale (`max_nfev = max(100, max_iter * (P + 1))`) |
    | `tol` | float > 0 | | `ftol = xtol = gtol` of `scipy.optimize.least_squares` |
    | `model_band_indices` | m ints or None | | model bands fitted (m of the n); None fits all n |
    | `degen_thresh` | float $\geq 0$ | eV | cluster joining threshold |

    ## Returns

    `FitResult` with `weight_rms_error` equal to the root-mean-square cluster-trace residual.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    params = dict(e1=0.2, e2=-0.25, e3=0.0, t1=0.0, t2=0.35, t3=0.0, r1=0.2125, r2=-0.0125,
                  r3=0.0125, r4=0.2125, r5=0.0, r6=0.0125, r7=0.0125, r8=0.0)   # eV
    k = np.random.default_rng(1).random((40, 3))
    energies, vectors = np.linalg.eigh(model.hamiltonian_k(k, params))
    start = dict(params, e1=-params["e1"] + 0.01)      # near the time-reversed partner (only e1 flips)
    sigma = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
    ops = np.array([np.kron(np.diag(site), s) for site in ([1.0, 0.0], [0.0, 1.0]) for s in sigma])
    targets = np.einsum("kib,aij,kjb->kba", vectors.conj(), ops, vectors).real
    bands_only = sr.fit_bands(model, k, energies, start)
    with_spin = sr.fit_bands_traces(model, k, energies, start, targets, ops)
    for name, fit in (("bands only", bands_only), ("with spin", with_spin)):
        print(f"{name:10s} e1 = {fit.params['e1']:+.4f}  band rms = {fit.rms_error:.1e} eV")
    ```

    ## Check

    On the 3-shell RuO$_2$ model (Néel vector along $x$), starting from six noisy copies of the
    time-reversed partner, `fit_bands` keeps the wrong domain ($\sigma_{xz} = -55.4$ instead of $+55.4$ S/cm
    at 116 K, 24³ shifted mesh), while `fit_bands_traces` with site-resolved spin $P_{\rm site} \otimes
    \boldsymbol\sigma$ recovers $+55.4$ S/cm from all six, and from 20 of 20 random starts (1 to 20 meV
    parameter noise, 30 to 60 random k-points). Rotating the reference states inside each degenerate cluster
    changes the residual by 1e-15 (ours).

    ## Limits

    - Nonlinear local optimization: past ~20 parameters multiple minima can remain even with spin traces;
      check `weight_rms_error`, held-out k-points, and multiple random starts (or use `fit_eigenpairs` when
      Bloch eigenvectors are available).
    - Supported on separated cluster projectors: if `weights`/`energy_window` leave zero active clusters, or if
      a selected band is degenerate ($\leq 10^{-9}\text{ eV}$) with an unselected band or across a fixed cluster
      boundary at the start or final solution, `ValueError` is raised.
    - Total spin does not fix a sublattice swap; site-resolved spin does. Diagonal orbital weights do not
      tell $d_{x^2-y^2} \pm i d_{xy}$ apart.
    """
    from scipy.optimize import least_squares
    if not isinstance(model, TBModel):
        raise ValueError('model must be a TBModel')
    k, _ = _kpoints(kpoints_frac, allow_single=False)
    p0 = param_vector(model, init_params)
    ref = _real_array(ref_bands, 'ref_bands')
    nk, n = k.shape[0], model.num_wann
    sel = None if model_band_indices is None else _model_band_indices(model_band_indices, n)
    m, idx, target, w, active = _fit_targets_checked(ref, nk, n, band_indices, weights, energy_window, sel)
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError('max_iter must be an int >= 1')
    if not _is_real(tol) or tol <= 0:
        raise ValueError('tol must be a finite real > 0')
    if not _is_real(degen_thresh) or degen_thresh < 0.0:
        raise ValueError('degen_thresh must be a finite real >= 0')
    if ref_weights is None or weight_ops is None:
        raise ValueError('ref_weights and weight_ops are both required for fit_bands_traces')

    ops = _numeric_array(weight_ops, 'weight_ops', allow_complex=True)
    if ops.ndim != 3 or ops.shape[0] < 1 or ops.shape[1:] != (n, n):
        raise ValueError(f'weight_ops must have shape (nO, {n}, {n}) with nO >= 1, got {ops.shape}')
    herm = np.abs(ops - np.conj(np.swapaxes(ops, 1, 2))).max(axis=(1, 2))
    if np.any(herm > 1e-10):
        a = int(np.argmax(herm))
        raise ValueError(f'weight_ops[{a}] is not Hermitian: max |O - O^dagger| = {herm[a]:.3e} > 1e-10')
    ops = 0.5 * (ops + np.conj(np.swapaxes(ops, 1, 2)))
    nO = ops.shape[0]
    t = _band_axis_array(ref_weights, 'ref_weights', nk, ref.shape[1], m, idx, nO, allow_complex=False)
    cols = np.arange(n) if sel is None else np.array(sel, dtype=int)

    E_init = model.bands(k, dict(zip(model.param_names, p0.tolist())))
    if sel is not None:
        _check_unfitted_degeneracy(E_init, cols, active, n, 'at initial parameters')

    # fixed contiguous clusters: the union of the target and initial-model near-degeneracies
    join = np.abs(np.diff(target, axis=1)) <= float(degen_thresh)
    join |= np.abs(np.diff(E_init[:, cols], axis=1)) <= float(degen_thresh)
    join &= (np.diff(cols) == 1)[None, :]
    cl_by_k = [[] for _ in range(nk)]            # per-k list of (start, end, c_idx) for active clusters
    boundaries_by_k = [[] for _ in range(nk)]    # per-k boundary indices `start` touching an active cluster
    label = np.full((nk, n), m)                  # cluster label; m for unselected states
    t_list = []
    for ik in range(nk):
        start = 0
        raw_spans = []
        for b in range(1, m + 1):
            if b == m or not join[ik, b - 1]:
                label[ik, cols[start:b]] = start
                is_act = bool(active[ik, start:b].all())
                raw_spans.append((start, b, is_act))
                if is_act:
                    c_idx = len(t_list)
                    cl_by_k[ik].append((start, b, c_idx))
                    t_list.append(t[ik, start:b].sum(axis=0))
                start = b
        for (s0, e0, a0), (s1, e1, a1) in zip(raw_spans[:-1], raw_spans[1:]):
            if a0 or a1:
                boundaries_by_k[ik].append(s1)

    n_clusters = len(t_list)
    if n_clusters == 0:
        raise ValueError('no active trace clusters remain after weights and energy_window; '
                         'use fit_bands for energy-only fitting')
    P = len(p0)
    n_energy = int(active.sum())
    n_eq = n_energy + n_clusters * nO
    if n_eq < P:
        raise ValueError(f'{n_eq} active energy+trace equations cannot fix {P} parameters')
    if n_eq * P * 8 > _MAX_TB_BLOCK_BYTES:
        raise ValueError(f'fit_bands_traces Jacobian ({n_eq} x {P} float64) exceeds 2.00 GiB limit')
    if P * n * n * 16 > _MAX_TB_BLOCK_BYTES:
        raise ValueError(
            f'fit_bands_traces per-k Hamiltonian basis ({P} x {n} x {n} complex128) exceeds '
            f'{_MAX_TB_BLOCK_BYTES / 1024**3:.2f} GiB limit; reduce max_shell / max_dist or use fit_eigenpairs'
        )

    t_cluster = np.array(t_list, dtype=np.float64)                   # (n_clusters, nO)
    same = label[:, :, None] == label[:, None, :]                    # (nk, n, n)
    wa = w[active]
    ta = target[active]
    k_chunk = max(1, min(_MAX_TB_BLOCK_BYTES, 64 * 1024 * 1024) // max(1, P * n * n * 16))

    def _eval_chunk(i0, i1, blocks):
        return np.linalg.eigh(_bloch(k[i0:i1], model._R, blocks, model.frac_centres))

    def residual(p):
        blocks = _eval_blocks(model, p)
        e_res = np.empty(n_energy, dtype=np.float64)
        r_T = np.empty((n_clusters, nO), dtype=np.float64)
        e_pos = 0
        for i0 in range(0, nk, k_chunk):
            i1 = min(nk, i0 + k_chunk)
            E_c, U_c = _eval_chunk(i0, i1, blocks)
            act_c = active[i0:i1]
            ne_c = int(act_c.sum())
            if ne_c:
                e_res[e_pos:e_pos + ne_c] = E_c[:, cols][act_c]
                e_pos += ne_c
            Us_c = U_c[:, :, cols]
            diag_c = np.einsum('kib,aij,kjb->kba', Us_c.conj(), ops, Us_c).real
            for ik_loc in range(i1 - i0):
                for s0, e0, c_idx in cl_by_k[i0 + ik_loc]:
                    r_T[c_idx] = diag_c[ik_loc, s0:e0].sum(axis=0) - t_cluster[c_idx]
        return np.concatenate((wa * (e_res - ta), r_T.ravel()))

    def jacobian(p, delta=0.0):
        blocks = _eval_blocks(model, p)
        J_E = np.empty((n_energy, P), dtype=np.float64)
        J_T = np.empty((n_clusters, nO, P), dtype=np.float64)
        e_pos = 0
        for i0 in range(0, nk, k_chunk):
            i1 = min(nk, i0 + k_chunk)
            E_c, U_c = _eval_chunk(i0, i1, blocks)
            Hb_c = _hamiltonian_basis(model, k[i0:i1])
            Ud = np.conj(np.swapaxes(U_c, 1, 2))
            Hj = np.einsum('kim,kpmn,knj->kpij', Ud, Hb_c, U_c)
            Oa = np.einsum('kim,amn,knj->kaij', Ud, ops, U_c)
            dE = E_c[:, :, None] - E_c[:, None, :]
            skip = same[i0:i1] | (np.abs(dE) < 1e-12)
            inv = np.where(skip, 0.0, dE / np.where(skip, 1.0, dE**2 + delta**2))
            act_c = active[i0:i1]
            ne_c = int(act_c.sum())
            if ne_c:
                J_E[e_pos:e_pos + ne_c] = np.einsum('kpbb->kbp', Hj).real[:, cols][act_c]
                e_pos += ne_c
            dT_c = 2.0 * np.einsum('kabl,kplb,kbl->kbap', Oa, Hj, inv).real[:, cols]
            for ik_loc in range(i1 - i0):
                for s0, e0, c_idx in cl_by_k[i0 + ik_loc]:
                    J_T[c_idx] = dT_c[ik_loc, s0:e0].sum(axis=0)
        J_E *= wa[:, None]
        return np.vstack((J_E, J_T.reshape(-1, P)))

    opts = dict(ftol=float(tol), xtol=float(tol), gtol=float(tol), max_nfev=max(100, max_iter * (P + 1)))
    soft = least_squares(residual, p0, jac=lambda p: jacobian(p, _GAP_SOFTENING), method='trf', **opts)
    res = least_squares(residual, soft.x, jac=jacobian, method='trf', **opts)
    direct = least_squares(residual, p0, jac=jacobian, method='trf', **opts)
    if direct.cost < res.cost:
        res = direct
    params = {name: float(v) for name, v in zip(model.param_names, res.x)}
    bands = model.bands(k, params)
    if sel is not None:
        _check_unfitted_degeneracy(bands, cols, active, n, 'at fitted parameters')
    for ik in range(nk):
        for bnd in boundaries_by_k[ik]:
            if abs(float(bands[ik, cols[bnd]] - bands[ik, cols[bnd - 1]])) <= 1e-9:
                raise ValueError(f'fitted bands at k index {ik} split a degeneracy (<= 1e-9 eV) across fixed '
                                 f'cluster boundary ({cols[bnd - 1]}, {cols[bnd]}); increase degen_thresh')
    r = ((bands if sel is None else bands[:, sel]) - target)[active]
    r_T = residual(res.x)[n_energy:]
    rms_e = float(np.sqrt(np.mean(r**2))) if len(r) else 0.0
    max_e = float(np.abs(r).max()) if len(r) else 0.0
    return FitResult(params=params, fitted_bands=bands, rms_error=rms_e,
                     max_abs_error=max_e, converged=bool(res.success),
                     weight_rms_error=float(np.sqrt(np.mean(r_T**2))))


# ------------------------------------------------------------------ fit_eigenpairs
def fit_eigenpairs(model, kpoints_frac, ref_bands, ref_vectors, *, band_indices=None, energy_window=None,
                   weights=None, model_band_indices=None) -> FitResult:
    r"""Fit the parameters to reference eigenpairs (energies and state amplitudes) by one linear least-squares
    solve, with no starting values.

    ## Physics

    $H(\mathbf k; p) = \sum_j p_j H_j(\mathbf k)$ is linear in the parameters (Convention I, see `TBModel`),
    so for reference energies $E_{\mathbf k b}$ and amplitudes $\mathbf a_{\mathbf k b}$ on the model's
    states the eigenvalue equation gives the linear problem

    $$\min_{p \in \mathbb R^P} \sum_{(\mathbf k, b)} w_{\mathbf k b}^2\,
    \big\| H(\mathbf k; p)\,\mathbf a_{\mathbf k b} - E_{\mathbf k b}\,\mathbf a_{\mathbf k b} \big\|^2 ,$$

    solved with real and imaginary parts stacked (`numpy.linalg.lstsq`). It has one global minimum. With
    all $n$ eigenpairs at enough k-points it equals the projection of a reference Hamiltonian
    $H^{\rm ref}(\mathbf k)$ onto the symmetric model, $\sum_{\mathbf k} \|H(\mathbf k; p) - H^{\rm ref}(\mathbf k)\|_F^2$:
    the route from a published or downfolded model (`WannierModel.hamiltonian_k`) to the parameters. A
    unitary mixing of the amplitudes of exactly degenerate bands leaves the objective unchanged.

    ## Parameters

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `model` | `TBModel` | | the model |
    | `kpoints_frac` | float, (nk, 3) | | fractional k-points |
    | `ref_bands` | float, (nk, Nb) | eV | reference energies, each row non-decreasing |
    | `ref_vectors` | complex, (nk, Nb, n) or (nk, m, n) | | amplitude of each reference band on the n model states (rows, not columns), in the state order of `model.orbital_labels` and in Convention I; norm $\geq$ 1e-12 |
    | `band_indices` | m ints or None | | reference bands used, strictly increasing |
    | `energy_window` | (emin, emax) or None | eV | use only reference energies inside the window |
    | `weights` | float, (nk, m), $\geq 0$, or None | | weights $w$; 0 drops an entry |
    | `model_band_indices` | m ints or None | | the model bands that `rms_error` compares with the targets |

    ## Returns

    `FitResult`: `converged` is True when the stacked design matrix has full column rank $P$ (note that
    full rank on the training points does not by itself guarantee generalization between k-points), and False
    with a `UserWarning` naming the rank when rank < $P$ (the minimum-norm solution is returned); `rms_error`
    compares the fitted model's bands with the targets; `weight_rms_error` is
    $\sqrt{\langle \|H\mathbf a - E\mathbf a\|^2 \rangle / n}$ in eV.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    roig = sr.load_wannier90("ruo2/roig/RuO2_roig_Jx_hr.dat", crystal_x, spin_order="interlaced")
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    k = np.random.default_rng(0).random((16, 3))
    energies, vectors = np.linalg.eigh(roig.hamiltonian_k(k))
    fit = sr.fit_eigenpairs(model, k, energies, np.swapaxes(vectors, 1, 2))
    print(fit.converged, f"band rms of the 3-shell model: {fit.rms_error:.3f} eV")
    print({name: round(v, 4) for name, v in dict(fit.params).items() if abs(v) > 1e-9})
    ```

    ## Check

    The Roig et al. model of RuO$_2$ lies in the span of the 9-shell model; from its eigenpairs at 16
    random k-points, `fit_eigenpairs` returns a 9-shell model whose $H(\mathbf k)$ matches to a relative
    Frobenius error of 4e-15. The 3-shell model above cannot hold the far hoppings and reports the
    truncation honestly (0.29 eV band rms). On MoSe$_2$ (`mose2/mose2_target.json`, four bands with
    amplitudes on Mo $d_{z^2}, d_{xy}, d_{x^2-y^2}$) it gives the start from which `fit_bands_traces` recovers the
    signs of all four valley Berry curvatures (ours).

    ## Limits

    - It needs amplitudes on the model's own states in the model's state order and phase convention; use
      `WannierModel.project_eigenpairs` on a projection-gauge Wannier90 model or map a reference basis onto
      `model.orbital_labels` before the call.
    - `converged=True` means only that the linear system had full column rank on the training points, NOT
      that the fit generalizes between k-points: a few random k-points can alias the Fourier basis even when
      $\text{rows} \ge 3\text{–}5\,P$. On a non-exact fit ($\text{band RMS} > 10^{-6}$ eV), `fit_eigenpairs`
      emits a `UserWarning` when the active k-points fail to resolve the model's real-space hopping range
      `max(|R|)`.
    - Bands of the reference that leak out of the model's states give a biased fit; refine with `fit_bands`
      or `fit_bands_traces`.
    - Row-chunked QR keeps memory low even for thousands of parameters, while runtime scales as
      $O(\text{rows}\cdot P^2)$ where $\text{rows} = 2\,N_{\rm active}\,n$; for large $P$, subsample bands
      (`band_indices`) rather than collapsing `kpoints_frac`: keep a uniform Monkhorst–Pack k-grid fine
      enough to resolve `max_dist`, and always check held-out k-points.
    """
    if not isinstance(model, TBModel):
        raise ValueError('model must be a TBModel')
    k, _ = _kpoints(kpoints_frac, allow_single=False)
    ref = _real_array(ref_bands, 'ref_bands')
    nk, n = k.shape[0], model.num_wann
    sel = None if model_band_indices is None else _model_band_indices(model_band_indices, n)
    m, idx, target, w, active = _fit_targets_checked(ref, nk, n, band_indices, weights, energy_window, sel)
    vecs = _band_axis_array(ref_vectors, 'ref_vectors', nk, ref.shape[1], m, idx, n, allow_complex=True)
    norms = np.linalg.norm(vecs, axis=2)
    if np.any(norms[active] < 1e-12):
        raise ValueError('every active row of ref_vectors needs Euclidean norm >= 1e-12')
    n_active = int(active.sum())
    if n_active == 0:
        raise ValueError('no active (k, band) entries: check weights and energy_window')

    P = len(model.param_names)
    M_total = 2 * n_active * n
    r_idx, p_idx, m_idx, q_idx, v_arr = model._coo
    if len(v_arr) > 0:
        mpq_keys = (m_idx.astype(np.int64) * P + p_idx.astype(np.int64)) * n + q_idx.astype(np.int64)
        uniq_keys, inv_slot = np.unique(mpq_keys, return_inverse=True)
        n_uniq = len(uniq_keys)
        u_row = (uniq_keys // n).astype(np.int32)
        u_col = (uniq_keys % n).astype(np.int32)
        indptr = np.empty(n * P + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(np.bincount(u_row, minlength=n * P), out=indptr[1:])
    else:
        n_uniq = 0
        inv_slot = np.empty(0, dtype=np.int64)
        u_col = np.empty(0, dtype=np.int32)
        indptr = np.zeros(n * P + 1, dtype=np.int64)

    target_rows = max(2 * n, min(max(2 * P, 256), (128 * 1024 * 1024) // max(1, (P + 1) * 8)))
    b_cap = max(1, min(max(1, target_rows // (2 * n)), (64 * 1024 * 1024) // max(1, n * P * 16)))

    R_aug = np.zeros((0, P + 1), dtype=np.float64)
    chunks: list[np.ndarray] = []
    buf_rows = 0

    def _flush_qr():
        nonlocal R_aug, chunks, buf_rows
        if not chunks:
            return
        stacked = np.vstack((R_aug, *chunks)) if R_aug.shape[0] else (chunks[0] if len(chunks) == 1 else np.vstack(chunks))
        R_full = np.linalg.qr(stacked, mode='r')
        R_aug = R_full[:min(R_full.shape[0], P), :]
        chunks = []
        buf_rows = 0

    for ik in range(nk):
        ib_list = np.flatnonzero(active[ik])
        if len(ib_list) == 0:
            continue
        k_vec = k[ik]
        d_k = np.exp(2j * np.pi * (model.frac_centres @ k_vec))
        d_k_conj = np.conj(d_k)
        if n_uniq > 0:
            ph_k = np.exp(2j * np.pi * (model._R @ k_vec))
            w_coo = ph_k[r_idx] * v_arr
            data_k = (
                np.bincount(inv_slot, weights=w_coo.real, minlength=n_uniq)
                + 1j * np.bincount(inv_slot, weights=w_coo.imag, minlength=n_uniq)
            )
            S_k = sparse.csr_matrix((data_k, u_col, indptr), shape=(n * P, n), copy=False)
        else:
            S_k = None

        for b0 in range(0, len(ib_list), b_cap):
            ib_sub = ib_list[b0:b0 + b_cap]
            nb = len(ib_sub)
            a_sub = vecs[ik, ib_sub]                                 # (nb, n)
            w_sub = w[ik, ib_sub]                                    # (nb,)
            t_sub = target[ik, ib_sub]                               # (nb,)
            if S_k is not None:
                Y = S_k @ (a_sub * d_k[None, :]).T                   # (n * P, nb)
                A_c = (
                    Y.reshape(n, P, nb).transpose(2, 0, 1)
                    * (d_k_conj[None, :, None] * w_sub[:, None, None])
                ).reshape(nb * n, P)
            else:
                A_c = np.zeros((nb * n, P), dtype=np.complex128)
            b_c = (t_sub[:, None] * a_sub * w_sub[:, None]).ravel()  # (nb * n,)
            nr = nb * n
            blk = np.empty((2 * nr, P + 1), dtype=np.float64)
            blk[:nr, :P] = A_c.real
            blk[:nr, P] = b_c.real
            blk[nr:, :P] = A_c.imag
            blk[nr:, P] = b_c.imag
            chunks.append(blk)
            buf_rows += 2 * nr
            if buf_rows >= target_rows:
                _flush_qr()
    _flush_qr()

    R_acc = R_aug[:, :P]
    rhs_acc = R_aug[:, P]
    U_s, s_vals, Vt_s = _svd_with_gesvd_fallback(R_acc, compute_uv=True)
    if len(s_vals) == 0 or s_vals[0] == 0.0:
        rank = 0
        x = np.zeros(P, dtype=np.float64)
    else:
        cutoff = np.finfo(np.float64).eps * max(M_total, P) * s_vals[0]
        keep = s_vals > cutoff
        rank = int(np.sum(keep))
        x = Vt_s[keep].T @ ((U_s[:, keep].T @ rhs_acc) / s_vals[keep])

    converged = bool(rank >= P)
    if not converged:
        warnings.warn(f'fit_eigenpairs: the design matrix has rank {rank} < {P} parameters; the reference '
                      'eigenpairs do not fix every parameter (minimum-norm solution returned)',
                      UserWarning, stacklevel=2)
    params = {name: float(v) for name, v in zip(model.param_names, x)}
    blocks = _eval_blocks(model, x)
    bands = np.empty((nk, n), dtype=np.float64)
    vec_sq_sum = 0.0
    eval_chunk = max(1, (64 * 1024 * 1024) // max(1, n * n * 16))
    for i0 in range(0, nk, eval_chunk):
        i1 = min(nk, i0 + eval_chunk)
        H_c = _bloch(k[i0:i1], model._R, blocks, model.frac_centres)
        bands[i0:i1] = np.linalg.eigvalsh(H_c).astype(np.float64)
        act_c = active[i0:i1]
        if np.any(act_c):
            ik_c, ib_c = np.nonzero(act_c)
            a_c = vecs[i0 + ik_c, ib_c]
            t_c = target[i0 + ik_c, ib_c]
            diff_c = np.einsum('kmn,kn->km', H_c[ik_c], a_c) - t_c[:, None] * a_c
            vec_sq_sum += float(np.sum(diff_c.real**2 + diff_c.imag**2))
    r_E = ((bands if sel is None else bands[:, sel]) - target)[active]
    band_rms = float(np.sqrt(np.mean(r_E**2)))
    n_R = int(len(model._R))
    if band_rms > 1e-6 and n_R > 1:
        k_act = k[np.any(active, axis=1)]
        nk_act = int(k_act.shape[0])
        r_max_int = tuple(int(r) for r in np.max(np.abs(model._R), axis=0))
        min_axis_k = max((2 * r + 1 for r in r_max_int if r > 0), default=1)
        f_rank = _fourier_basis_rank(k_act, model._R)
        if f_rank < n_R or nk_act < min_axis_k:
            warnings.warn(
                f'fit_eigenpairs: Fourier aliasing risk — {nk_act} active k-point(s) give Fourier basis '
                f'rank {f_rank} < {n_R} real-space R-vectors (max(|R|) = {r_max_int}, Nyquist min axis '
                f'count {min_axis_k}) on a non-exact fit (band RMS = {band_rms:.3e} eV); converged=True '
                'only means full column rank on the training points. Use a uniform Monkhorst-Pack k-grid '
                'fine enough to resolve max(|R|) and check held-out k-points',
                UserWarning, stacklevel=2,
            )
    return FitResult(params=params, fitted_bands=bands, rms_error=band_rms,
                     max_abs_error=float(np.max(np.abs(r_E))), converged=converged,
                     weight_rms_error=float(np.sqrt((vec_sq_sum / n_active) / n)))


def _svd_with_gesvd_fallback(mat: np.ndarray, *, compute_uv: bool = True):
    """Run fast LAPACK gesdd via NumPy, falling back to QR-iteration gesvd on LinAlgError."""
    try:
        return np.linalg.svd(mat, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        return scipy_linalg.svd(mat, full_matrices=False, compute_uv=compute_uv, lapack_driver="gesvd")


def _fourier_basis_rank(k_act: np.ndarray, R: np.ndarray) -> int:
    """Numerical column rank of F[ik, ir] = exp(2 pi i k_act[ik] . R[ir])."""
    nk_a, n_r = int(k_act.shape[0]), int(R.shape[0])
    if nk_a < n_r:
        return nk_a
    if nk_a * n_r <= 500_000:
        F = np.exp(2j * np.pi * (k_act @ R.T))
        s = _svd_with_gesvd_fallback(F, compute_uv=False)
    else:
        chunk = max(n_r, 500_000 // max(1, n_r))
        R_acc = np.zeros((0, n_r), dtype=np.complex128)
        for i0 in range(0, nk_a, chunk):
            F_c = np.exp(2j * np.pi * (k_act[i0:i0 + chunk] @ R.T))
            blk = np.vstack((R_acc, F_c)) if R_acc.shape[0] else F_c
            R_acc = np.linalg.qr(blk, mode='r')[:min(blk.shape[0], n_r), :]
        s = _svd_with_gesvd_fallback(R_acc, compute_uv=False)
    if len(s) == 0 or s[0] == 0.0:
        return 0
    tol = np.finfo(np.float64).eps * max(nk_a, n_r) * s[0]
    return int(np.sum(s > tol))


def _model_band_indices(value, n):
    """A non-empty, strictly increasing sequence of ints (no bool) in [0, n)."""
    if not isinstance(value, (Sequence, np.ndarray)) or isinstance(value, (str, bytes)) or np.ndim(value) != 1:
        raise ValueError('model_band_indices must be a sequence of int')
    idx = list(value)
    if (not idx or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in idx)
            or any(not 0 <= i < n for i in idx) or any(a >= b for a, b in zip(idx, idx[1:]))):
        raise ValueError(f'model_band_indices must be a non-empty strictly increasing sequence of ints in [0, {n})')
    return [int(i) for i in idx]


def _pad_target(target, sel, n):
    """Full (Nk, n) target: the selected columns, and each unselected model band copies the nearest
    selected band below it (the lowest selected band below the first one), so rows stay non-decreasing.
    These dummy columns carry weight 0."""
    src = np.searchsorted(np.array(sel), np.arange(n), side='right') - 1
    full = target[:, np.maximum(src, 0)]
    full[:, sel] = target
    return full


# ------------------------------------------------------------------ export_wannier90
def export_wannier90(model, params, seed_path, *, digits=16):
    r"""Write a model at fixed parameters as the Wannier90 files `<seed>_hr.dat`, `<seed>.win` and
    `<seed>_centres.xyz`.

    ## Physics

    `_hr.dat` lists $H_{mn}(\mathbf R) = \sum_j p_j t^{(j)}_{mn}(\mathbf R)$ on every lattice vector and its
    partner $-\mathbf R$, written so that $H(-\mathbf R) = H(\mathbf R)^\dagger$ holds exactly in the decimal
    text (each pair is averaged, then the partner is written as the conjugate transpose of the same
    strings). With the centres $\boldsymbol\tau_m$ of `_centres.xyz` and the lattice of `.win`, the
    Convention-I Bloch Hamiltonian $\sum_{\mathbf R} H(\mathbf R)\, e^{2\pi i \mathbf k \cdot (\mathbf R +
    \boldsymbol\tau_n - \boldsymbol\tau_m)}$ is that of `TBModel.hamiltonian_k`.

    ## Parameters

    | name | type | meaning |
    |---|---|---|
    | `model` | `TBModel` | the model |
    | `params` | dict or 1-D sequence | parameters keyed by `model.param_names` or in `param_names` order, eV |
    | `seed_path` | str or Path | directory and seed name, e.g. `out/RuO2`; the directory must exist |
    | `digits` | int, 6 to 100 | decimal digits of every number written |

    ## Returns

    tuple of three `Path`: the `_hr.dat`, `.win` and `_centres.xyz` written (existing files are overwritten).

    ## Example

    ```python
    import os
    import tempfile
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    model = sr.build_model(crystal_x, {"Ru": ["dxy"]}, max_shell=3)
    params = dict(e1=0.2, e2=-0.25, e3=0.0, t1=0.0, t2=0.35, t3=0.0, r1=0.2125, r2=-0.0125,
                  r3=0.0125, r4=0.2125, r5=0.0, r6=0.0125, r7=0.0125, r8=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        files = sr.export_wannier90(model, params, os.path.join(tmp, "RuO2_Jx"))
        back = sr.load_wannier90(files[0], crystal_x, spin_order="interlaced")
        k = np.random.default_rng(2).random((5, 3))
        print([f.name for f in files])
        print(np.abs(back.hamiltonian_k(k) - model.hamiltonian_k(k, params)).max())
    ```

    ## Check

    Reloading the files with `load_wannier90(..., spin_order="interlaced")` gives a `WannierModel` whose
    `hamiltonian_k` equals `TBModel.hamiltonian_k` at arbitrary fractional k to within 1e-12 eV (exactly, at
    the default 16 digits, for the model above).

    ## Limits

    - Internal terms only: no position (`AA`) or spin (`SS`) matrices; a reloaded model takes its spin from
      `spin_order`.
    - Every degeneracy weight in `_hr.dat` is 1 (no Wigner-Seitz folding).
    """
    if not isinstance(model, TBModel):
        raise ValueError('model must be a TBModel')
    p = param_vector(model, params)
    if not isinstance(seed_path, (str, Path)) or str(seed_path) == '':
        raise ValueError('seed_path must be a nonempty path')
    seed = Path(seed_path)
    if seed.name == '' or seed.is_dir():
        raise ValueError(f'seed_path {seed_path!r} names a directory, not a seed')
    if not seed.parent.is_dir():
        raise ValueError(f'the directory {seed.parent} does not exist')
    if isinstance(digits, bool) or not isinstance(digits, int) or not 6 <= digits <= 100:
        raise ValueError('digits must be an int with 6 <= digits <= 100')

    from .wb_bridge import hopping_blocks
    R_arr, H_arr, _ = hopping_blocks(model, p, two_d=False)
    n = model.num_wann
    H = {tuple(int(v) for v in Ri): blk for Ri, blk in zip(R_arr, H_arr)}
    Rs = sorted(H)

    def fmt(v):
        s = f'{v:.{digits}f}'
        return s[1:] if s.startswith('-') and not s.strip('-0.') else s

    def neg(s):
        return s if not s.strip('-0.') else (s[1:] if s.startswith('-') else '-' + s)

    out = {}
    for R in Rs:
        if R in out:
            continue
        mR = tuple(-v for v in R)
        A = H[R]
        S = np.empty((n, n, 2), dtype=object)
        for m in range(n):
            for q in range(n):
                if R == (0, 0, 0) and q < m:
                    S[m, q] = (S[q, m][0], neg(S[q, m][1]))
                else:
                    S[m, q] = (fmt(A[m, q].real), fmt(0.0 if R == (0, 0, 0) and m == q else A[m, q].imag))
        out[R] = S
        if mR != R:
            M = np.empty_like(S)
            for m in range(n):
                for q in range(n):
                    M[q, m] = (S[m, q][0], neg(S[m, q][1]))
            out[mR] = M

    hr = seed.parent / f'{seed.name}_hr.dat'
    win = seed.parent / f'{seed.name}.win'
    xyz = seed.parent / f'{seed.name}_centres.xyz'
    degen = [' '.join(['1'] * len(Rs[i:i + 15])) for i in range(0, len(Rs), 15)]
    body = [f'{R[0]} {R[1]} {R[2]} {m + 1} {q + 1} {out[R][m, q][0]} {out[R][m, q][1]}'
            for R in Rs for q in range(n) for m in range(n)]
    _write(hr, ['Generated by symresp; exactly Hermitian', str(n), str(len(Rs)), *degen, *body])
    row_fmt = lambda row: ' '.join(f'{v:.{digits}f}' for v in row)
    _write(win, [f'num_wann = {n}', 'begin unit_cell_cart',
                 *(row_fmt(row) for row in model.crystal.lattice), 'end unit_cell_cart'])
    _write(xyz, [str(n), f'Wannier centres (Angstrom) of {model.crystal.bns}',
                 *(f'X {row_fmt(c)}' for c in model.cart_centres)])
    return hr, win, xyz


def _write(path, lines):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
