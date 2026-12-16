"""Brick 1: a crystal file -> its magnetic space group, idealized, in the form MagneticTB reads.

`prepare_crystal` keeps the cell and the Cartesian frame of the file. It finds the magnetic
space group with spglib, makes the operations exact, moves the lattice, the atoms and the
moments onto exact symmetry, and refuses when that move exceeds a tolerance.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import spglib
import sympy
from magnetictb import SymmetryOperation, sqrt
from pymatgen.core import Element

from ._cif import is_nonmagnetic_path, read_structure

RATIONAL_DEN = 10**6      # largest denominator for a continuous coordinate made exact
TRANSLATION_DEN = 24      # largest denominator for a translation at the standard origin
SITE_RADIUS = 0.5         # A; images of a site closer than this count as the site itself
SQRT3 = np.sqrt(3.0)
# Cartesian rotation entries of a crystallographic frame, as (p, q) for p + q*sqrt(3)
_NICE = [(Fraction(p), Fraction(q)) for p, q in
         [(0, 0), (1, 0), (-1, 0), ('1/2', 0), ('-1/2', 0), (0, '1/2'), (0, '-1/2')]]


class MTBOperation(SymmetryOperation):
    """A MagneticTB operation whose tuple view is `(label, W, t, antiunitary_bool)`."""

    def to_tuple(self):
        return (self.label, self.rotation, tuple(self.translation), self.antiunitary)


@dataclass(frozen=True)
class PreparedCrystal:
    r"""A magnetic crystal on exact symmetry: its cell, atoms, moments and magnetic space group, in the form
    that `build_model` hands to MagneticTB.

    ## Attributes

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `bns` | str | | BNS number of the magnetic space group, e.g. `'136.499'` |
    | `msg_type` | int | | type of the magnetic space group: 1 (no time reversal), 2 (gray, nonmagnetic), 3 or 4 |
    | `lattice` | float, (3, 3) | Å | rows are the lattice vectors $\mathbf a_1, \mathbf a_2, \mathbf a_3$ in the Cartesian frame of the input |
    | `species` | list of str, N | | element symbol of each atom |
    | `cart_positions` | float, (N, 3) | Å | atom positions on exact symmetry |
    | `cart_moments` | float, (N, 3) | $\mu_B$ | magnetic moments on exact symmetry |
    | `max_pos_shift` | float | Å | largest move of an atom made by the idealization |
    | `max_moment_shift` | float | $\mu_B$ | largest change of a moment made by the idealization |
    | `max_metric_strain` | float | | largest relative change of the metric $LL^{\mathsf T}$ |
    | `mtb_lattice` | tuple or None | Å | the exact lattice that MagneticTB reads; None when some symmetry rotation, written in the Cartesian frame, has an entry outside $\{0, \pm\tfrac12, \pm 1, \pm\tfrac{\sqrt 3}{2}\}$ (e.g. tetragonal at 15°/30°/60°, hexagonal at 15°/45°); a 45° tetragonal frame is supported |
    | `orbit_species` | list of str | | element of each orbit, in the order of `wyckoff_seeds` |
    | `wyckoff_seeds` | tuple | | one exact `(fractional position, fractional moment)` pair per orbit |
    | `mtb_ops` | list | | the symmetry operations; each has the tuple view `(label, W, t, antiunitary)` with integer $W$ and rational $\mathbf t$ acting on fractional coordinates |

    ## Example

    ```python
    import symresp as sr

    crystal = sr.prepare_crystal("structures/RuO2_MAGNDATA-0.607.mcif")
    label, W, t, antiunitary = crystal.mtb_ops[2]
    print(crystal.bns, crystal.msg_type, len(crystal.mtb_ops), crystal.orbit_species)
    print(label, W, [str(x) for x in t], antiunitary)
    ```
    """
    bns: str
    msg_type: int
    lattice: np.ndarray
    species: list
    cart_positions: np.ndarray
    cart_moments: np.ndarray
    max_pos_shift: float
    max_moment_shift: float
    max_metric_strain: float
    mtb_lattice: tuple | None
    orbit_species: list
    wyckoff_seeds: tuple
    mtb_ops: list


def _pos_real(value, name: str) -> float:
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(float(value)) or float(value) <= 0.0):
        raise ValueError(f'{name} must be a finite real > 0, got {value!r}')
    return float(value)


def _real_2d_array(value, name: str, shape_desc: str) -> np.ndarray:
    try:
        obj = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must be a finite real array of shape {shape_desc}') from error
    if obj.ndim != 2 or obj.size == 0:
        raise ValueError(f'{name} must be a finite real array of shape {shape_desc}, got {obj.shape}')
    for v in obj.ravel():
        if (isinstance(v, (bool, np.bool_))
                or not isinstance(v, (int, float, np.integer, np.floating))
                or not math.isfinite(float(v))):
            raise ValueError(f'{name} must hold finite reals (no bool, complex, NaN or Inf)')
    return obj.astype(np.float64)


class _OffAxisFrameError(ValueError):
    """Raised when the input Cartesian frame cannot be represented by MagneticTB's crystallographic axes."""


def _spglib_call(fn, *args, **kwargs):
    err_cls = getattr(spglib, 'SpglibError', ())
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*OLD_ERROR_HANDLING.*', category=DeprecationWarning)
        try:
            return fn(*args, **kwargs)
        except err_cls:
            return None


def _prepare_crystal_core(L, frac, species, mcart, *, symprec: float, mag_symprec: float,
                          metric_tol: float, require_nonmagnetic: bool = False,
                          validate_elements: bool = True) -> PreparedCrystal:
    L, frac, mcart = (np.asarray(a, float) for a in (L, frac, mcart))
    if np.linalg.det(L) <= 1e-12:
        raise ValueError('the lattice of the file is left-handed or degenerate')

    if validate_elements:
        numbers = [Element(s).Z for s in species]
    else:
        species_ids: dict[str, int] = {}
        numbers = [species_ids.setdefault(s, len(species_ids) + 1) for s in species]
    ds = _spglib_call(spglib.get_magnetic_symmetry_dataset, (L, frac, numbers, mcart),
                      symprec=symprec, mag_symprec=mag_symprec)
    if ds is None:
        raise ValueError('spglib found no magnetic space group')
    msg_type = int(ds.msg_type)
    if require_nonmagnetic and msg_type != 2:
        raise ValueError(f'a nonmagnetic crystal must have a type-2 group, spglib found type {msg_type}')
    sg_type = _spglib_call(spglib.get_magnetic_spacegroup_type, ds.uni_number)
    if sg_type is None:
        raise ValueError(f'spglib found no magnetic space-group type for uni_number={ds.uni_number}')
    bns = sg_type.bns_number

    ops = _exact_ops(ds, L, symprec)
    tol_frame = max(symprec, metric_tol * float(np.max(np.abs(L))))
    try:
        A, B = _exact_lattice(L, ops)
        L_cand = (A + SQRT3 * B).T.astype(float)
        if float(np.max(np.abs(L_cand - L))) <= tol_frame:
            L_new, mtb_lattice = L_cand, _mtb_matrix(A.T, B.T)
        else:
            L_new, mtb_lattice = _idealize_metric_lattice(L, ops), None
    except _OffAxisFrameError:
        L_new, mtb_lattice = _idealize_metric_lattice(L, ops), None
    strain = float(np.abs(L_new @ L_new.T - L @ L.T).max() / np.abs(L @ L.T).max())
    if strain > metric_tol:
        raise ValueError(f'idealizing the lattice strains its metric by {strain:.2e} > metric_tol')

    mfrac = np.linalg.solve(L_new.T, mcart.T).T          # m_cart = sum_i m_frac_i a_i
    seeds, orbit_species, new_frac, new_mfrac = [], [], np.empty_like(frac), np.empty_like(mfrac)
    eq = np.asarray(ds.equivalent_atoms)
    for rep in sorted(set(eq.tolist())):
        orbit = np.flatnonzero(eq == rep)
        x, m = _exact_seed(rep, frac, mfrac, species, ops, L_new)
        for j, y, mj in _regenerate(x, m, ops, orbit, frac, species, L_new):
            new_frac[j], new_mfrac[j] = y, mj
        seeds.append((tuple(x), tuple(m)))
        orbit_species.append(species[rep])

    pos_shift = float(np.linalg.norm((new_frac - frac) @ L_new, axis=1).max())
    new_mcart = new_mfrac @ L_new
    mom_shift = float(np.linalg.norm(new_mcart - mcart, axis=1).max())
    if pos_shift > symprec:
        raise ValueError(f'idealizing moves an atom by {pos_shift:.2e} A > symprec')
    if mom_shift > mag_symprec:
        raise ValueError(f'idealizing changes a moment by {mom_shift:.2e} mu_B > mag_symprec')

    return PreparedCrystal(
        bns=bns, msg_type=msg_type, lattice=L_new, species=list(species),
        cart_positions=new_frac @ L_new, cart_moments=new_mcart,
        max_pos_shift=pos_shift, max_moment_shift=mom_shift, max_metric_strain=strain,
        mtb_lattice=mtb_lattice, orbit_species=orbit_species,
        wyckoff_seeds=tuple(seeds),
        mtb_ops=[MTBOperation(f'{k + 1}:{_symbol(W)}' + ("'" if tr else ''),
                              tuple(tuple(int(v) for v in row) for row in W), tuple(t), tr)
                 for k, (W, t, tr) in enumerate(ops)])


def prepare_crystal(path, *, symprec=1e-3, mag_symprec=1e-2, metric_tol=1e-3) -> PreparedCrystal:
    r"""Read a structure file, find its magnetic space group and move the cell, atoms and moments onto exact
    symmetry.

    ## Physics

    spglib (`get_magnetic_symmetry_dataset`) finds the symmetry operations $g = (W_g, \mathbf t_g, \theta_g)$
    of the crystal with its moments: in fractional coordinates each maps every atom onto an atom of the same
    element, $\mathbf x \mapsto W_g \mathbf x + \mathbf t_g$, and the moment of the atom onto the moment of
    its image, $\mathbf m \mapsto (-1)^{\theta_g} \det(W_g)\, W_g \mathbf m$; $\theta_g = 1$ marks an
    operation combined with time reversal. `prepare_crystal` then makes each $\mathbf t_g$ an exact
    fraction, projects the lattice onto exact symmetry so that the metric $G = LL^{\mathsf T}$ obeys
    $W_g^{\mathsf T} G W_g = G$, and rebuilds each orbit from one exact atom and moment (its Wyckoff seed).
    It keeps the cell and the Cartesian frame of the file.

    ## Parameters

    | name | type | unit | meaning |
    |---|---|---|---|
    | `path` | str or Path | | a `.cif` (nonmagnetic), a MAGNDATA `.mcif`, or a VASP `POSCAR`, `CONTCAR`, `.vasp` or `.poscar` (nonmagnetic) |
    | `symprec` | float > 0 | Å | position tolerance of spglib, and the largest move of an atom that the idealization may make |
    | `mag_symprec` | float > 0 | $\mu_B$ | moment tolerance of spglib, and the largest change of a moment |
    | `metric_tol` | float > 0 | | largest relative change of the metric $LL^{\mathsf T}$ |

    ## Returns

    `PreparedCrystal`: the crystal on exact symmetry, its BNS number and its operations in the form
    MagneticTB reads.

    ## Example

    ```python
    import symresp as sr

    crystal = sr.prepare_crystal("structures/RuO2_MAGNDATA-0.607.mcif")
    print(crystal.bns, len(crystal.mtb_ops), crystal.max_pos_shift)
    print(crystal.cart_moments[:2])
    ```

    ## Check

    MAGNDATA entry 0.607 gives RuO$_2$ with moments along $c$ the magnetic space group $P4_2'/mnm'$,
    BNS 136.499, whose 16 operations are the 16 of $P4_2/mnm$, half of them combined with time reversal.
    `prepare_crystal` returns the same number and 16 operations.

    ## Limits

    - It refuses partial occupancies and incommensurate structures, and it reads a `.cif` or a POSCAR as
      nonmagnetic (spglib must then find a type-2 group).
    - It keeps the cell and Cartesian frame of the file: it neither reduces it to a primitive cell nor
      moves it to a standard setting. When that frame is rotated away from the crystal axes (e.g. a
      primitive rhombohedral CIF or a rotated POSCAR), `mtb_lattice` is None and `build_model` refuses the
      crystal, while `allowed_tensors` and `load_wannier90` work in that frame.
    - It refuses when the idealization would move an atom by more than `symprec`, change a moment by
      more than `mag_symprec`, or strain the metric by more than `metric_tol`. The result depends on these
      tolerances; for a relaxed structure, compare `bns` over several values of `symprec`.
    """
    symprec = _pos_real(symprec, 'symprec')
    mag_symprec = _pos_real(mag_symprec, 'mag_symprec')
    metric_tol = _pos_real(metric_tol, 'metric_tol')
    path = Path(path)
    L, frac, species, mcart = read_structure(path, symprec, mag_symprec)
    return _prepare_crystal_core(L, frac, species, mcart, symprec=symprec, mag_symprec=mag_symprec,
                                 metric_tol=metric_tol, require_nonmagnetic=is_nonmagnetic_path(path))


def prepare_crystal_from_arrays(
    lattice,
    frac_coords,
    species,
    cart_moments=None,
    *,
    symprec: float = 1e-3,
    mag_symprec: float = 1e-2,
    metric_tol: float = 1e-3,
    check_elements: bool = True,
) -> PreparedCrystal:
    r"""Find the magnetic space group of a crystal given as arrays and move it onto exact symmetry, keeping the
    Cartesian frame of `lattice`.

    ## Physics

    The same symmetry search and idealization as `prepare_crystal`, on the cell, atoms and moments given
    directly. The Cartesian frame of `lattice` is kept whenever an exact lattice lies within the
    tolerance; this is the frame of a Wannier90 model, in which `load_wannier90` compares the lattice and
    reads the Wannier centres. A moment $\mathbf m_j$ transforms as an axial, time-odd vector,
    $\mathbf m \mapsto (-1)^{\theta_g} \det(W_g)\, W_g \mathbf m$.

    ## Parameters

    | name | type and shape | unit | meaning |
    |---|---|---|---|
    | `lattice` | float, (3, 3) | Å | rows are $\mathbf a_1, \mathbf a_2, \mathbf a_3$; right-handed |
    | `frac_coords` | float, (N, 3) | | fractional atom positions |
    | `species` | sequence of N str | | element symbols, or arbitrary non-empty site labels when `check_elements=False` |
    | `cart_moments` | float, (N, 3), or None | $\mu_B$ | Cartesian moments; None for a nonmagnetic crystal |
    | `symprec`, `mag_symprec`, `metric_tol` | float > 0 | Å, $\mu_B$, 1 | as in `prepare_crystal` |
    | `check_elements` | bool | | when True (default), validate each `species` entry as a periodic-table element; when False, accept any non-empty stripped string (e.g. `'A'`, `'B'`, `'M1'`) for toy models |

    ## Returns

    `PreparedCrystal`. Its `mtb_lattice` is None when the frame of `lattice` is not aligned with the
    crystal axes (the lattice is then idealized through its metric alone, keeping its orientation).

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])          # RuO2 cell of Roig et al., Angstrom
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4    # Neel vector along x, mu_B
    crystal = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    print(crystal.bns, len(crystal.mtb_ops), crystal.mtb_lattice is not None)
    ```

    ## Check

    Turning the moments of RuO$_2$ from $c$ to $a$ lowers the group from $P4_2'/mnm'$ (BNS 136.499, 16
    operations) to $Pnn'm'$ (BNS 58.398, 8 operations); this is the domain whose anomalous Hall
    conductivity $\sigma_{xz}$ Roig et al. compute.

    ## Limits

    - The same tolerances and refusals as `prepare_crystal`, without the file readers.
    - It does not check that the moments are physical; zero moments on some atoms of an orbit lower the
      symmetry like any other moment pattern.
    - With `check_elements=False`, unique species labels are assigned deterministic positive integer IDs
      in order of first appearance for spglib without checking the periodic table; file-based
      `prepare_crystal` always validates element symbols strictly.
    """
    if not isinstance(check_elements, bool):
        raise ValueError(f'check_elements must be a Python bool, got {check_elements!r}')
    symprec = _pos_real(symprec, 'symprec')
    mag_symprec = _pos_real(mag_symprec, 'mag_symprec')
    metric_tol = _pos_real(metric_tol, 'metric_tol')
    L = _real_2d_array(lattice, 'lattice', '(3, 3)')
    if L.shape != (3, 3):
        raise ValueError(f'lattice must have shape (3, 3), got {L.shape}')
    frac = _real_2d_array(frac_coords, 'frac_coords', '(N, 3)')
    if frac.shape[1] != 3 or frac.shape[0] < 1:
        raise ValueError(f'frac_coords must have shape (N, 3) with N >= 1, got {frac.shape}')
    n = frac.shape[0]
    if (isinstance(species, (str, bytes)) or not isinstance(species, (Sequence, np.ndarray))
            or getattr(species, 'ndim', 1) != 1 or len(species) != n):
        raise ValueError(f'species must be a 1D sequence of {n} element symbols')
    clean_species = []
    for s in species:
        if not isinstance(s, str):
            raise ValueError(f'species entries must be element symbol strings, got {s!r}')
        sym = s.strip()
        if check_elements:
            try:
                el = Element(sym)
            except ValueError as error:
                raise ValueError(f'unknown element symbol {s!r}') from error
            clean_species.append(el.symbol)
        else:
            if not sym:
                raise ValueError(f'species entries must be non-empty strings, got {s!r}')
            clean_species.append(sym)
    if cart_moments is None:
        mcart = np.zeros((n, 3), dtype=np.float64)
    else:
        mcart = _real_2d_array(cart_moments, 'cart_moments', f'({n}, 3)')
        if mcart.shape != (n, 3):
            raise ValueError(f'cart_moments must have shape ({n}, 3), got {mcart.shape}')
    return _prepare_crystal_core(L, frac, clean_species, mcart, symprec=symprec, mag_symprec=mag_symprec,
                                 metric_tol=metric_tol, require_nonmagnetic=False,
                                 validate_elements=check_elements)


# ------------------------------------------------------------------ operations
def _rational(x) -> Fraction:
    return Fraction(float(x)).limit_denominator(RATIONAL_DEN)


def _exact_ops(ds, L, symprec):
    """spglib's operations with exact translations, identity first; checked unique and closed."""
    s = np.linalg.solve(ds.transformation_matrix, ds.origin_shift)    # input origin -> standard origin
    s_exact = [_rational(v) for v in s]
    tol = symprec / np.linalg.norm(L, axis=1).min()
    ops = []
    for W, t, tr in zip(ds.rotations, ds.translations, ds.time_reversals):
        W = np.array(W, int)
        t_std = (t + s - W @ s) % 1.0                                   # translation at the standard origin
        t_std_exact = []
        for v in t_std:
            f = Fraction(float(v)).limit_denominator(TRANSLATION_DEN)
            if abs(float(f) - v) > tol:
                raise ValueError(f'translation component {v:.6f} is not a fraction with denominator '
                                 f'<= {TRANSLATION_DEN} at the standard origin')
            t_std_exact.append(f)
        t_exact = tuple((t_std_exact[i] - s_exact[i] + sum(int(W[i, j]) * s_exact[j] for j in range(3))) % 1
                        for i in range(3))
        ops.append((W, t_exact, bool(tr)))

    keys = {_key(op) for op in ops}
    if len(keys) != len(ops):
        raise ValueError('spglib returned operations that coincide modulo the lattice')
    for a in ops:
        for b in ops:
            if _key(_compose(a, b)) not in keys:
                raise ValueError('the exact operations do not close into a group')
    ident = next(i for i, (W, t, tr) in enumerate(ops)
                 if (W == np.eye(3, dtype=int)).all() and not any(t) and not tr)
    return [ops[ident]] + ops[:ident] + ops[ident + 1:]


def _key(op):
    W, t, tr = op
    return (tuple(W.ravel().tolist()), tuple(v % 1 for v in t), tr)


def _compose(a, b):
    (Wa, ta, ra), (Wb, tb, rb) = a, b
    t = tuple(sum(int(Wa[i, j]) * tb[j] for j in range(3)) + ta[i] for i in range(3))
    return (Wa @ Wb, t, ra != rb)


def _apply(op, x, m):
    """Image of an exact position and fractional moment: m -> (-1)^theta det(W) W m."""
    W, t, tr = op
    sign = (-1 if tr else 1) * round(np.linalg.det(W))
    y = tuple(sum(int(W[i, j]) * x[j] for j in range(3)) + t[i] for i in range(3))
    mm = tuple(sign * sum(int(W[i, j]) * m[j] for j in range(3)) for i in range(3))
    return y, mm


def _symbol(W):
    det = round(np.linalg.det(W))
    P, M, order = det * W, det * W, 1
    while not (M == np.eye(3, dtype=int)).all():
        M, order = M @ P, order + 1
    return {(1, 1): '1', (-1, 1): '-1', (-1, 2): 'm'}.get((det, order), ('-' if det < 0 else '') + str(order))


# ------------------------------------------------------------------ lattice
def _exact_lattice(L, ops):
    """Project the lattice onto exact symmetry in the file's frame.

    The columns X = L^T must satisfy X W = R X for every operation, where R is the
    Cartesian rotation. R is snapped to entries in {0, +-1/2, +-1, +-sqrt(3)/2}; X is
    sought as A + sqrt(3) B with rational A, B. Returns (A, B) as Fraction arrays.
    """
    X = L.T
    Ws = {tuple(W.ravel().tolist()): W for W, _, _ in ops}.values()
    rots = []
    for W in Ws:
        R = X @ W @ np.linalg.inv(X)
        R0, R1 = np.empty((3, 3), object), np.empty((3, 3), object)
        for idx, v in np.ndenumerate(R):
            p, q = min(_NICE, key=lambda n: abs(float(n[0]) + SQRT3 * float(n[1]) - v))
            if abs(float(p) + SQRT3 * float(q) - v) > 0.05:
                raise _OffAxisFrameError('the Cartesian frame is not aligned with the crystal axes, so the '
                                         'rotations are not exact (e.g. a rhombohedral cell in rhombohedral axes)')
            R0[idx], R1[idx] = p, q
        rots.append((W, R0, R1))
    for W, R0, R1 in rots:
        d = round(np.linalg.det(W))
        P0, P1 = d * R0, d * R1                                  # proper part, exact
        if sum(P0[i, i] for i in range(3)) == -1 and sum(P1[i, i] for i in range(3)) == 0:   # 2-fold
            S0 = P0 + np.eye(3, dtype=int)
            if any(S0[i, j] != 0 and P1[i, j] != 0 for i in range(3) for j in range(3)):
                raise _OffAxisFrameError(
                    "a two-fold axis is not representable in MagneticTB's spin gauge "
                    "(rotate the frame so the 2-fold axes lie at multiples of 30° in-plane)"
                )
    use_sqrt3 = any(v != 0 for _, _, R1 in rots for v in R1.ravel())
    n = 18 if use_sqrt3 else 9

    def var(k, i, j):                       # index of A[i, j] (k=0) or B[i, j] (k=1)
        return 9 * k + 3 * i + j

    rows = []
    for W, R0, R1 in rots:
        for k in (0, 1) if use_sqrt3 else (0,):
            for i in range(3):
                for j in range(3):
                    # (A W - R0 A - 3 R1 B)[i, j] = 0  and  (B W - R0 B - R1 A)[i, j] = 0
                    row = [Fraction(0)] * n
                    for l in range(3):
                        row[var(k, i, l)] += int(W[l, j])
                        row[var(k, l, j)] -= R0[i, l]
                        if use_sqrt3:
                            row[var(1 - k, l, j)] -= (3 if k == 0 else 1) * R1[i, l]
                    rows.append(row)
    null = sympy.Matrix([[sympy.Rational(v.numerator, v.denominator) for v in r] for r in rows]).nullspace()
    basis = [np.array([Fraction(int(v.p), int(v.q)) for v in vec], object) for vec in null]

    def value(v):
        A = v[:9].reshape(3, 3)
        B = v[9:].reshape(3, 3) if use_sqrt3 else np.zeros((3, 3), object)
        return (A.astype(float) + SQRT3 * B.astype(float)).ravel()

    chosen = []                              # real-independent subset, in nullspace order
    for v in basis:
        trial = chosen + [v]
        if np.linalg.matrix_rank(np.array([value(u) for u in trial]), tol=1e-9) == len(trial):
            chosen = trial
    if not chosen:
        raise _OffAxisFrameError('no lattice is compatible with the operations')
    if use_sqrt3:                            # make the first nonzero entry of L rational: (A, B) -> sqrt(3)(A, B)
        order = [var(0, i, j) for j in range(3) for i in range(3)]
        for k, u in enumerate(chosen):
            first = next(i for i in order if u[i] != 0 or u[i + 9] != 0)
            if u[first] == 0:
                chosen[k] = np.concatenate([3 * u[9:], u[:9]])
    coef, *_ = np.linalg.lstsq(np.array([value(u) for u in chosen]).T, X.ravel(), rcond=None)
    v = sum((_rational(c) * u for c, u in zip(coef, chosen)), np.zeros(n, object) + Fraction(0))
    A = v[:9].reshape(3, 3)
    B = v[9:].reshape(3, 3) if use_sqrt3 else np.full((3, 3), Fraction(0), object)
    return A, B


def _idealize_metric_lattice(L, ops):
    """Idealize lattice metric G = L L^T under W^T G W = G, preserving L's SO(3) orientation."""
    Ws = list({tuple(W.ravel().tolist()): W for W, _, _ in ops}.values())
    G0 = L @ L.T
    G0 = 0.5 * (G0 + G0.T)
    G_exact = sum((W.T @ G0 @ W for W in Ws), np.zeros((3, 3), dtype=np.float64)) / len(Ws)
    G_exact = 0.5 * (G_exact + G_exact.T)
    w0, v0 = np.linalg.eigh(G0)
    we, ve = np.linalg.eigh(G_exact)
    if w0.min() <= 0.0 or we.min() <= 0.0:
        raise ValueError('the idealized lattice metric is not positive definite')
    G0_inv_sqrt = (v0 / np.sqrt(w0)) @ v0.T
    Ge_sqrt = (ve * np.sqrt(we)) @ ve.T
    return Ge_sqrt @ G0_inv_sqrt @ L


def _mtb_matrix(A, B):
    s3 = sqrt(3)
    return tuple(tuple(a if b == 0 else (b * s3 if a == 0 else a + b * s3) for a, b in zip(ra, rb))
                 for ra, rb in zip(A, B))


# ------------------------------------------------------------------ atoms
def _nearest(y, frac, species, sp, L):
    d = frac - np.array([float(v) for v in y])
    d -= np.round(d)
    dist = np.linalg.norm(d @ L, axis=1)
    dist[[s != sp for s in species]] = np.inf
    return int(np.argmin(dist))


def _exact_seed(rep, frac, mfrac, species, ops, L):
    """An exact position and fractional moment for atom `rep`, invariant under its site group."""
    x0 = frac[rep]
    xs, ms = [], []
    for W, t, tr in ops:                     # pull every image back onto rep and average
        j = _nearest(W @ x0 + np.array(t, float), frac, species, species[rep], L)
        Winv = np.linalg.inv(W)
        x = Winv @ (frac[j] - np.array(t, float))
        xs.append(x - np.round(x - x0))
        ms.append((-1 if tr else 1) * np.linalg.det(W) * (Winv @ mfrac[j]))
    x = tuple(_rational(v) for v in np.mean(xs, axis=0))
    m = tuple(_rational(v) for v in np.mean(ms, axis=0))

    images_x, images_m = [], []              # exact average over the site group
    for op in ops:
        y, mm = _apply(op, x, m)
        shift = [round(float(y[i] - x[i])) for i in range(3)]
        if np.linalg.norm(np.array([float(y[i] - x[i]) - shift[i] for i in range(3)]) @ L) < SITE_RADIUS:
            images_x.append(tuple(y[i] - shift[i] for i in range(3)))
            images_m.append(mm)
    x = tuple((sum(p[i] for p in images_x) / len(images_x)) % 1 for i in range(3))
    m = tuple(sum(p[i] for p in images_m) / len(images_m) for i in range(3))
    return x, m


def _regenerate(x, m, ops, orbit, frac, species, L):
    """Apply every operation to the seed; match the exact images one-to-one with the orbit."""
    images = {}
    for op in ops:
        y, mm = _apply(op, x, m)
        y = tuple(v % 1 for v in y)
        if y in images and images[y] != mm:
            raise ValueError('the seed moment is not invariant under its site group')
        images[y] = mm
    matched = {}
    for y, mm in images.items():
        j = _nearest(y, frac, species, species[orbit[0]], L)
        if j not in orbit or j in matched:
            raise ValueError('the exact orbit does not match the atoms of the file one to one')
        yf = np.array([float(v) for v in y])
        matched[j] = (yf + np.round(frac[j] - yf), np.array([float(v) for v in mm]))
    if len(matched) != len(orbit):
        raise ValueError(f'the exact orbit has {len(matched)} atoms, the file has {len(orbit)}')
    return [(j, y, mm) for j, (y, mm) in matched.items()]
