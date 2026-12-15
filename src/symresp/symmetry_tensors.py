"""Brick 3: response tensors, their magnetic point-group constraints and symmetry residuals.

`TENSOR_REGISTRY` names each response tensor with its rank, its axial and time-odd parity, an
optional intrinsic index symmetry, its Fermi-sea/surface character and its units. The Neumann
projector of a tensor is the group average

    P_grp = 1/|G| sum_g (-1)^(t * u_g) det(Q_g)^p Q_g^{(x) r},     Q_g = L^T W_g L^{-T},

over the operations `(W_g, u_g)` of `crystal.mtb_ops`, deduplicated by `(Q_g, u_g)`, composed with
the symmetric or antisymmetric projector of a rank-2 tensor: P = P_int P_grp P_int.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .tb import _is_real

INTRINSIC = ("none", "symmetric", "antisymmetric")
MAX_RANK = 6
IMAG_TOL = 1e-12


@dataclass(frozen=True)
class TensorSpec:
    r"""The symmetry character and units of one response tensor: its rank, whether it is axial and
    time-odd, its intrinsic index symmetry, and whether it is a Fermi-sea or Fermi-surface quantity.

    ## Attributes

    | name | type | meaning |
    |---|---|---|
    | `name` | str | registry name, or `'custom'` for a tensor built from `(rank, axial, t_odd, intrinsic)` |
    | `rank` | int, 0 to 6 | number of Cartesian indices |
    | `axial` | bool | True for an axial tensor: an improper rotation adds the factor $\det Q_g = -1$ |
    | `t_odd` | bool | True for a tensor that changes sign under time reversal |
    | `intrinsic` | str | `'none'`, `'symmetric'` or `'antisymmetric'` (rank 2 only) |
    | `fder` | int or None | 0 for a Fermi-sea quantity (weight $f$), 1 for a Fermi-surface one (weight $-\partial f/\partial E$), None when it is a constraint only |
    | `unit_3d`, `unit_2d` | str | unit of `compute_responses` for a bulk crystal and for `two_d=True` |
    | `evaluable` | bool | False when `compute_responses` cannot evaluate it (`polarization`) |
    | `description` | str | one line on the quantity and its index order |

    ## Example

    ```python
    import symresp as sr

    for name in ("ahc", "spin", "shc", "drude"):
        s = sr.TENSOR_REGISTRY[name]
        print(f"{name:6s} rank {s.rank} axial {s.axial!s:5} t_odd {s.t_odd!s:5} {s.intrinsic:13s} {s.unit_3d}")
    ```
    """
    name: str
    rank: int                # 0 <= rank <= 6 for dense projectors
    axial: bool              # p = 1 if axial else 0
    t_odd: bool              # t = 1 if T-odd else 0
    intrinsic: str = "none"  # "none" | "symmetric" | "antisymmetric"
    fder: int | None = None  # 0 (sea), 1 (surface), or None (constraint-only)
    unit_3d: str = ""
    unit_2d: str = ""
    evaluable: bool = True
    description: str = ""

    def __post_init__(self):
        # NumPy (or other int-subclass) ranks become a Python int; bools and non-ints stay for validation
        r = self.rank
        if isinstance(r, (int, np.integer)) and not isinstance(r, (bool, np.bool_)) and type(r) is not int:
            object.__setattr__(self, "rank", int(r))


def _spec(name, rank, axial, t_odd, intrinsic, fder, unit_3d, unit_2d, evaluable, description):
    return name, TensorSpec(name, rank, axial, t_odd, intrinsic, fder, unit_3d, unit_2d, evaluable, description)


TENSOR_REGISTRY = dict([
    _spec("dos", 0, False, False, "none", 1, "1/(eV*cell)", "1/(eV*cell)", True,
          "Density of states per cell"),
    _spec("electrons", 0, False, False, "none", 0, "1/cell", "1/cell", True,
          "Integrated state count per cell (CumDOS)"),
    _spec("polarization", 1, False, False, "none", None, "e*Ang/cell", "e*Ang/cell", False,
          "Electric dipole per cell; constraint only (compute_responses refuses it)"),
    _spec("spin", 1, True, True, "none", 0, "1/cell", "1/cell", True,
          "Pauli expectation <sigma_a> per cell (not mu_B)"),
    _spec("morb", 1, True, True, "none", 0, "mu_B/cell", "mu_B/cell", True,
          "Modern orbital magnetization per cell (Xiao-Shi-Niu)"),
    _spec("hall_vector", 1, True, True, "none", 0, "S/cm", "S", True,
          "Hall vector O_k = eps_ijk sigma_ij / 2 (WB AHC / 100)"),
    _spec("ahc", 2, False, True, "antisymmetric", 0, "S/cm", "S", True,
          "Anomalous Hall conductivity sigma_ab = eps_abk O_k"),
    _spec("drude", 2, False, False, "symmetric", 1, "S/cm", "S", True,
          "Symmetric (Drude) conductivity, tau = tau_fs; finite-eta in kubo_streda"),
    _spec("shc", 3, True, False, "none", 0, "(hbar/e) S/cm", "(hbar/e) S", True,
          "Spin Hall conductivity [current_dir, e_field_dir, spin_pol], WB SHC('simple') / 100"),
    _spec("spin_drude", 3, True, True, "none", 1, "(hbar/e) S/cm", "(hbar/e) S", True,
          "T-odd spin conductivity [current_dir, e_field_dir, spin_pol], WB SpinOhmic_FermiSurf / 100"),
    _spec("bcd", 2, True, False, "none", 1, "1", "Ang", True,
          "Berry curvature dipole bcd[a, b] = int dk d_a E Omega_b (-df/dE)"),
    _spec("gme_orb", 2, True, False, "none", 1, "A", "A*m", True,
          "Orbital gyrotropic tensor gme_orb[a, b] = <v_a m_b^orb>"),
    _spec("gme_spin", 2, True, False, "none", 1, "A", "A*m", True,
          "Spin gyrotropic tensor gme_spin[a, b] = <v_a s_b>"),
    _spec("meeo_orb", 2, False, False, "none", 1, "S/(cm*T)", "S/T", True,
          "Fermi-surface orbital Zeeman Hall-vector derivative (-AHC_Zeeman_orb / 100)"),
    _spec("meeo_spin", 2, False, False, "none", 1, "S/(cm*T)", "S/T", True,
          "Fermi-surface spin Zeeman Hall-vector derivative (LFAHE_spin_fsurf / 100)"),
    _spec("lfahe_spin_fsea", 2, False, False, "none", 0, "S/(cm*T)", "S/T", True,
          "Fermi-sea spin Zeeman Hall-vector derivative (LFAHE_spin_fsea / 100)"),
    _spec("lfahe_spin", 2, False, False, "none", 0, "S/(cm*T)", "S/T", True,
          "Total spin Zeeman Hall-vector derivative meeo_spin + lfahe_spin_fsea"),
    _spec("quantum_metric", 2, False, False, "symmetric", 1, "1/(eV*Ang)", "1/eV", True,
          "Fermi-surface band-resolved quantum metric int dk sum_C g_C (-df/dE)"),
    _spec("quantum_metric_sea", 2, False, False, "symmetric", 0, "1/Ang", "1", True,
          "Occupied-subspace Fermi-sea quantum metric (WB QuantumMetric_FermiSea)"),
])

FERMI_SEA_OBSERVABLES = ("electrons", "spin", "morb", "hall_vector", "ahc", "shc", "lfahe_spin_fsea",
                         "quantum_metric_sea")
FERMI_SURFACE_OBSERVABLES = ("dos", "drude", "spin_drude", "bcd", "gme_orb", "gme_spin", "meeo_orb",
                             "meeo_spin", "quantum_metric")
DEFAULT_OBSERVABLES = ("electrons", "spin", "morb", "hall_vector", "ahc", "shc", "quantum_metric_sea")
ALL_OBSERVABLES = tuple(k for k, v in TENSOR_REGISTRY.items() if v.evaluable)
KUBO_STREDA_OBSERVABLES = ("dos", "drude", "ahc", "hall_vector", "shc", "spin_drude")


@dataclass(frozen=True)
class TensorConstraint:
    r"""The tensors that the magnetic point group of a crystal allows for one `TensorSpec`: the projector onto
    them, an orthonormal basis, their number and the components they can carry.

    ## Attributes

    | name | type and shape | meaning |
    |---|---|---|
    | `spec` | `TensorSpec` | the tensor constrained |
    | `projector` | float, $(3^r, 3^r)$, read-only | the Neumann projector $P$ acting on the row-major vector $\mathrm{vec}(T)$ |
    | `basis` | float, $(n_{\rm free}, 3^r)$, read-only | orthonormal rows spanning the allowed tensors |
    | `n_free` | int | number of independent allowed tensors, the rank of $P$ |
    | `allowed_components` | tuple of index tuples | the components $T_{ij\ldots}$ that some allowed tensor can carry |

    ## Example

    ```python
    import symresp as sr

    crystal = sr.prepare_crystal("structures/RuO2_MAGNDATA-0.607.mcif")
    c = sr.tensor_constraint(crystal, "drude")
    print(c.n_free, c.allowed_components, c.projector.shape)
    print(c.basis.reshape(-1, 3, 3).round(3))
    ```
    """
    spec: TensorSpec
    projector: np.ndarray            # (3**r, 3**r)
    basis: np.ndarray                # (n_free, 3**r), orthonormal rows
    n_free: int
    allowed_components: tuple        # multi-indices that some allowed tensor can carry


# ------------------------------------------------------------------ validation helpers (shared by Brick 3)
def _is_int(v) -> bool:
    """A Python or NumPy integer, never a bool or `np.bool_`."""
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _check_bool(v, name) -> bool:
    """A strict Python `bool` (`np.bool_` and ints are rejected)."""
    if not isinstance(v, bool):
        raise ValueError(f"{name} must be a Python bool, got {v!r}")
    return v


def _check_real(v, name, *, minimum=None, positive=False) -> float:
    """A finite real (no bool, `np.bool_` or complex), optionally >= minimum or > 0, as float."""
    if not _is_real(v):
        raise ValueError(f"{name} must be a finite real (not bool or complex), got {v!r}")
    v = float(v)
    if positive and not v > 0:
        raise ValueError(f"{name} must be > 0, got {v}")
    if minimum is not None and v < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {v}")
    return v


def resolve_tensor_spec(spec_or_name=None, *, rank=None, axial=None, t_odd=None, intrinsic="none") -> TensorSpec:
    """A registry name, a `TensorSpec`, or a custom `(rank, axial, t_odd, intrinsic)` tensor."""
    if spec_or_name is not None:
        if rank is not None or axial is not None or t_odd is not None or intrinsic != "none":
            raise ValueError("give either spec_or_name or (rank, axial, t_odd, intrinsic), not both")
        if isinstance(spec_or_name, TensorSpec):
            spec = spec_or_name
        elif isinstance(spec_or_name, str):
            if spec_or_name not in TENSOR_REGISTRY:
                raise ValueError(f"unknown tensor {spec_or_name!r}; known: {tuple(TENSOR_REGISTRY)}")
            return TENSOR_REGISTRY[spec_or_name]
        else:
            raise ValueError(f"spec_or_name must be a registry name or a TensorSpec, got {spec_or_name!r}")
        rank, axial, t_odd, intrinsic = spec.rank, spec.axial, spec.t_odd, spec.intrinsic
    else:
        if rank is None or axial is None or t_odd is None:
            raise ValueError("a custom tensor needs rank, axial and t_odd")
        spec = None
    if not _is_int(rank) or not 0 <= rank <= MAX_RANK:
        raise ValueError(f"rank must be an int with 0 <= rank <= {MAX_RANK}, got {rank!r}")
    rank = int(rank)
    _check_bool(axial, "axial")
    _check_bool(t_odd, "t_odd")
    if not isinstance(intrinsic, str) or intrinsic not in INTRINSIC:
        raise ValueError(f"intrinsic must be one of {INTRINSIC}, got {intrinsic!r}")
    if intrinsic != "none" and rank != 2:
        raise ValueError(f"intrinsic={intrinsic!r} requires rank == 2, got rank {rank}")
    if spec is not None:
        return replace(spec, rank=rank) if type(spec.rank) is not int else spec
    return TensorSpec(name="custom", rank=int(rank), axial=bool(axial), t_odd=bool(t_odd), intrinsic=intrinsic,
                      fder=None, evaluable=False, description="custom constraint-only tensor")


# ------------------------------------------------------------------ group operations
def cartesian_ops(crystal):
    """Deduplicated `(Q_g, antiunitary)` of `crystal.mtb_ops`, with Q_g = L^T W_g L^{-T}."""
    L = np.asarray(crystal.lattice, dtype=float)
    LT, LTinv = L.T, np.linalg.inv(L.T)
    ops, seen = [], set()
    for op in crystal.mtb_ops:
        _, W, _, anti = op
        W = np.array([[float(x) for x in row] for row in W])
        Q = LT @ W @ LTinv
        if np.linalg.norm(Q.T @ Q - np.eye(3)) >= 1e-7:
            raise ValueError(f"operation {op[0]!r} is not orthogonal in Cartesian axes")
        key = (tuple(np.round(Q, 9).ravel() + 0.0), bool(anti))
        if key not in seen:
            seen.add(key)
            ops.append((Q, bool(anti)))
    return ops


def _kron_power(Q, r):
    M = np.ones((1, 1))
    for _ in range(r):
        M = np.kron(M, Q)
    return M


def _intrinsic_projector(intrinsic):
    I = np.eye(9)
    swap = np.eye(9)[[3 * j + i for i in range(3) for j in range(3)]]      # vec(T) -> vec(T^T)
    return {"symmetric": 0.5 * (I + swap), "antisymmetric": 0.5 * (I - swap)}[intrinsic]


class _GroupKey:
    """Hashable group descriptor: equal when the rounded lattice and sorted rounded (Q_g, u_g) agree.

    It holds only immutable tuples (the exact Q_g of the first caller, for the arithmetic), never
    the crystal, so a cached constraint keeps no crystal alive.
    """
    __slots__ = ("key", "ops")

    def __init__(self, crystal):
        L = np.asarray(crystal.lattice, dtype=float)
        ops = cartesian_ops(crystal)
        rounded = sorted((tuple(np.round(Q, 9).ravel() + 0.0), anti) for Q, anti in ops)
        self.key = (tuple(np.round(L, 9).ravel() + 0.0), tuple(rounded))
        self.ops = tuple((tuple(Q.ravel().tolist()), anti) for Q, anti in ops)

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return isinstance(other, _GroupKey) and self.key == other.key


@lru_cache(maxsize=256)
def _constraint_arrays(group, rank, axial, t_odd, intrinsic):
    """Read-only (projector, basis), n_free and allowed components for one group and parity."""
    r, p, t = int(rank), int(axial), int(t_odd)
    P = np.zeros((3**r, 3**r))
    for Qflat, anti in group.ops:
        Q = np.array(Qflat).reshape(3, 3)
        sign = (-1.0) ** (t * int(anti)) * np.sign(np.linalg.det(Q)) ** p
        P += sign * _kron_power(Q, r)
    P /= len(group.ops)
    if intrinsic != "none":
        Pi = _intrinsic_projector(intrinsic)
        P = Pi @ P @ Pi
    P = 0.5 * (P + P.T)                    # orthogonal Q: P is symmetric up to roundoff
    lam, vec = np.linalg.eigh(P)
    basis = vec[:, lam > 1 - 1e-8].T.copy()
    P = basis.T @ basis if basis.size else np.zeros_like(P)
    n_free = basis.shape[0]
    mask = np.abs(basis).max(axis=0) > 1e-10 if n_free else np.zeros(3**r, bool)
    allowed = tuple(tuple(int(i) for i in np.unravel_index(j, (3,) * r)) for j in np.flatnonzero(mask))
    P.flags.writeable = False
    basis.flags.writeable = False
    return P, basis, n_free, allowed


def tensor_constraint(crystal, spec_or_name=None, *, rank=None, axial=None, t_odd=None,
                      intrinsic="none") -> TensorConstraint:
    r"""The projector onto the tensors that the magnetic point group allows, for a registry tensor or a
    custom `(rank, axial, t_odd, intrinsic)` tensor.

    ## Physics

    Neumann's principle: a response tensor $T$ of the crystal is invariant under every operation of its
    magnetic point group, $T = g \cdot T$. With $Q_g = L^{\mathsf T} W_g L^{-\mathsf T}$ the Cartesian rotation
    of the operation and $u_g = 1$ when it is combined with time reversal, the group average

    $$P_{\rm grp} = \frac{1}{|G|} \sum_{g} (-1)^{t\,u_g} (\det Q_g)^{p}\, Q_g^{\otimes r}$$

    over the distinct $(Q_g, u_g)$ projects onto the invariant tensors, where $r$ is the rank, $p = 1$ for
    an axial tensor and $t = 1$ for a time-odd one. For `intrinsic='symmetric'` or `'antisymmetric'` the
    projector is $P = P_{\rm int} P_{\rm grp} P_{\rm int}$ with $P_{\rm int}$ the projector onto symmetric or
    antisymmetric rank-2 tensors. The allowed tensors are the image of $P$.

    ## Parameters

    | name | type | meaning |
    |---|---|---|
    | `crystal` | `PreparedCrystal` | supplies `lattice` and `mtb_ops` |
    | `spec_or_name` | str or `TensorSpec` | a key of `TENSOR_REGISTRY`, or a spec; leave None to give the next four |
    | `rank` | int, 0 to 6 | number of Cartesian indices of a custom tensor |
    | `axial`, `t_odd` | bool | parities of a custom tensor |
    | `intrinsic` | str | `'none'`, `'symmetric'` or `'antisymmetric'` (rank 2) |

    ## Returns

    `TensorConstraint` with read-only `projector` and `basis`. Results are cached per group and parity.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    c = sr.tensor_constraint(crystal_x, "ahc")
    print(c.n_free, c.allowed_components)
    print(c.basis.reshape(3, 3).round(4))
    print(sr.tensor_constraint(crystal_x, rank=2, axial=False, t_odd=True).n_free)
    ```

    ## Check

    For RuO$_2$ with the Néel vector along $x$ (BNS 58.398) the anomalous Hall conductivity has one free
    component, $\sigma_{xz} = -\sigma_{zx}$, the component that Roig et al. compute; with the Néel vector
    along $z$ (BNS 136.499) it has none. The projector is symmetric and idempotent, $P^2 = P$.

    ## Limits

    - It uses the point-group parts $(W_g, \theta_g)$ only; translations never enter a uniform response.
    - Rank 6 at most (the projector is a dense $3^r \times 3^r$ matrix).
    - It says which components may be nonzero, not that they are: an allowed component can still vanish
      for a given model.
    """
    spec = resolve_tensor_spec(spec_or_name, rank=rank, axial=axial, t_odd=t_odd, intrinsic=intrinsic)
    P, basis, n_free, allowed = _constraint_arrays(_GroupKey(crystal), int(spec.rank), spec.axial, spec.t_odd,
                                                   spec.intrinsic)
    P, basis = P.copy(), basis.copy()      # detached: a caller's writeable=True never reaches the cache
    P.flags.writeable = False
    basis.flags.writeable = False
    return TensorConstraint(spec, P, basis, n_free, allowed)


def allowed_tensors(crystal, observables=None) -> dict:
    r"""`TensorConstraint` of each named registry tensor for the magnetic point group of a crystal.

    ## Physics

    For each name, `tensor_constraint` with the rank, parities and intrinsic symmetry of
    `TENSOR_REGISTRY[name]`: the Neumann projector $P$ and the tensors $T = PT$ that the magnetic point
    group allows.

    ## Parameters

    | name | type | meaning |
    |---|---|---|
    | `crystal` | `PreparedCrystal` | the crystal |
    | `observables` | str, sequence of str, or None | registry names; None gives all 19 |

    ## Returns

    dict `{name: TensorConstraint}` in the order of `observables`.

    ## Example

    ```python
    import symresp as sr

    crystal = sr.prepare_crystal("structures/RuO2_MAGNDATA-0.607.mcif")
    for name, c in sr.allowed_tensors(crystal, ["ahc", "spin", "drude", "shc"]).items():
        print(f"{name:6s} n_free = {c.n_free}")
    ```

    ## Check

    RuO$_2$ with moments along $c$ (BNS 136.499) is an altermagnet with no net magnetization: `spin` and
    `ahc` have no free component, while the Drude conductivity keeps the two of a tetragonal crystal
    ($\sigma_{xx} = \sigma_{yy}$ and $\sigma_{zz}$).

    ## Limits

    The same as `tensor_constraint`. `polarization` is listed as a constraint only; `compute_responses`
    cannot evaluate it.
    """
    names = tuple(TENSOR_REGISTRY) if observables is None else _names(observables, TENSOR_REGISTRY, "allowed_tensors")
    return {name: tensor_constraint(crystal, name) for name in names}


def _names(observables, allowed, what="this function"):
    """A name or non-empty sequence of unique registry names, all in `allowed` (shared by Brick 3)."""
    if isinstance(observables, str):
        observables = (observables,)
    if isinstance(observables, (bytes, Mapping)) or not isinstance(observables, Sequence):
        raise ValueError("observables must be a name or a non-empty sequence of names")
    names = list(observables)
    if not names:
        raise ValueError("observables must not be empty")
    if not all(isinstance(n, str) for n in names):
        raise ValueError("observables must be strings")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate observables in {names}")
    for n in names:
        if n not in TENSOR_REGISTRY:
            raise ValueError(f"unknown observable {n!r}; known: {tuple(TENSOR_REGISTRY)}")
        if n not in allowed:
            raise ValueError(f"{n!r} cannot be evaluated by {what}")
    return tuple(names)


# ------------------------------------------------------------------ projection and residuals
def _as_batch(tensor, r):
    """Return (real array of shape (B, 3**r), leading shape)."""
    try:
        a = np.asarray(tensor)
    except (TypeError, ValueError) as error:
        raise ValueError("tensor must be a numeric array") from error
    if a.dtype == object or a.dtype == bool or not np.issubdtype(a.dtype, np.number):
        raise ValueError("tensor must be a numeric (non-bool) array")
    if a.size == 0:
        raise ValueError("tensor must not be empty")
    if not np.all(np.isfinite(a)):
        raise ValueError("tensor must be finite")
    if np.iscomplexobj(a):
        if np.max(np.abs(a.imag)) > IMAG_TOL:
            raise ValueError(f"tensor has an imaginary part above {IMAG_TOL}")
        a = a.real
    a = a.astype(np.float64)
    if r == 0:                                    # (), (N,) or (..., 1)
        if a.ndim <= 1 or a.shape[-1] == 1:
            return a.reshape(-1, 1), a.shape
        raise ValueError(f"a rank-0 tensor must have shape (), (N,) or (..., 1), got {a.shape}")
    if a.ndim < r or a.shape[a.ndim - r:] != (3,) * r:
        raise ValueError(f"a rank-{r} tensor must end in shape {(3,) * r}, got {a.shape}")
    lead = a.shape[:a.ndim - r]
    if any(n == 0 for n in lead):
        raise ValueError("empty batch")
    return a.reshape(-1, 3**r), a.shape


def project_tensor(crystal, tensor, spec_or_name=None, *, rank=None, axial=None, t_odd=None,
                   intrinsic="none") -> np.ndarray:
    r"""Project each tensor of a batch onto the tensors that the magnetic point group allows.

    ## Physics

    $T \mapsto P\,T$ on the row-major vector $\mathrm{vec}(T)$, with $P$ the Neumann projector of
    `tensor_constraint`. $PT$ is the allowed tensor closest to $T$ in the Frobenius norm; symmetry-forbidden
    components become zero.

    ## Parameters

    | name | type and shape | meaning |
    |---|---|---|
    | `crystal` | `PreparedCrystal` | the crystal |
    | `tensor` | real array, $(\ldots, 3, \ldots, 3)$ with $r$ trailing axes of length 3 | one tensor or a batch; a rank-0 tensor has shape `()`, `(N,)` or `(..., 1)`; a complex array is accepted when its imaginary part is below 1e-12 |
    | `spec_or_name`, `rank`, `axial`, `t_odd`, `intrinsic` | | as in `tensor_constraint` |

    ## Returns

    float64 array of the shape of `tensor`.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    lattice = np.diag([4.4968, 4.4968, 3.1049])
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
            [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
    moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
    crystal_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
    T = np.arange(9.0).reshape(3, 3)
    print(sr.project_tensor(crystal_x, T, "ahc"))
    ```

    ## Check

    For the antisymmetric `ahc` of RuO$_2$ with the Néel vector along $x$, only
    $\sigma_{xz} = -\sigma_{zx} = (T_{xz} - T_{zx})/2$ survives: $(2 - 6)/2 = -2$ for the tensor above.
    Projecting twice gives the same tensor.

    ## Limits

    It removes the forbidden part without saying how large it was; `symmetry_violation` measures that.
    """
    c = tensor_constraint(crystal, spec_or_name, rank=rank, axial=axial, t_odd=t_odd, intrinsic=intrinsic)
    X, shape = _as_batch(tensor, c.spec.rank)
    return (X @ c.projector.T).reshape(shape)


def _atol_array(atol, batch_len: int) -> np.ndarray:
    """Validate scalar or length-`batch_len` 1D finite real array with entries >= 0."""
    if isinstance(atol, (str, bytes)):
        raise ValueError(f"atol must be a finite real >= 0 or 1D array of length {batch_len}, got {atol!r}")
    if np.ndim(atol) == 0:
        val = atol.item() if isinstance(atol, np.ndarray) else atol
        return np.full(batch_len, _check_real(val, "atol", minimum=0.0), dtype=np.float64)
    try:
        obj = np.asarray(atol, dtype=object)
    except (TypeError, ValueError) as error:
        raise ValueError(f"atol must be a finite real >= 0 or 1D array of length {batch_len}") from error
    if obj.ndim != 1 or len(obj) != batch_len:
        raise ValueError(f"atol array must be 1D of length {batch_len}, got shape {obj.shape}")
    out = np.empty(batch_len, dtype=np.float64)
    for i, v in enumerate(obj):
        out[i] = _check_real(v, f"atol[{i}]", minimum=0.0)
    return out


def symmetry_violation(crystal, tensor, spec_or_name=None, *, atol=1e-12, rank=None, axial=None, t_odd=None,
                       intrinsic="none") -> float:
    r"""The relative size of the symmetry-forbidden part of each tensor of a batch, largest over the batch.

    ## Physics

    $$v = \max_i \frac{\| (1 - P)\,\mathrm{vec}(T_i) \|}{\| \mathrm{vec}(T_i) \|},$$

    with $P$ the Neumann projector of `tensor_constraint`. An item whose absolute residual
    $\|(1 - P)\,\mathrm{vec}(T_i)\|$ is at most `atol[i]` counts as 0, so a tensor that the group forbids
    and that is zero up to roundoff does not report a violation of order 1. Each item is divided by
    $s_i = \max |T_i|$ before the norms, so neither 1e-200 nor 1e200 underflows or overflows.

    ## Parameters

    | name | type and shape | meaning |
    |---|---|---|
    | `crystal` | `PreparedCrystal` | the crystal |
    | `tensor` | real array | as in `project_tensor` |
    | `spec_or_name`, `rank`, `axial`, `t_odd`, `intrinsic` | | as in `tensor_constraint` |
    | `atol` | float $\geq 0$, or 1D array of length B | absolute floor per item, in the unit of the tensor; B is the flattened batch length |

    ## Returns

    float in $[0, 1]$: 0 for an allowed tensor, 1 for a tensor that is entirely forbidden.

    ## Example

    ```python
    import numpy as np
    import symresp as sr

    crystal = sr.prepare_crystal("structures/RuO2_MAGNDATA-0.607.mcif")
    T = np.diag([1.0, 1.0, 2.0])
    T[0, 1] = 0.1
    print(sr.symmetry_violation(crystal, T, "drude"))
    print(sr.symmetry_violation(crystal, sr.project_tensor(crystal, T, "drude"), "drude"))
    ```

    ## Check

    The group allows only $\sigma_{xx} = \sigma_{yy}$ and $\sigma_{zz}$, so for the tensor above
    $(1 - P)T$ is the single entry $T_{xy} = 0.1$ and $v = 0.1/\sqrt{6.01} = 0.0408$. A projected tensor
    gives 0.

    ## Limits

    It reports the worst item of a batch only. `compute_responses` passes a per-energy `atol` built from
    `symmetry_abs_tol` and a roundoff estimate; a caller must choose `atol` in the unit of the tensor.
    """
    c = tensor_constraint(crystal, spec_or_name, rank=rank, axial=axial, t_odd=t_odd, intrinsic=intrinsic)
    X, _ = _as_batch(tensor, c.spec.rank)
    atols = _atol_array(atol, len(X))
    v = [0.0]
    for x, a_i in zip(X, atols):
        s = float(np.max(np.abs(x)))
        if s == 0.0:
            continue
        y = x / s
        res = float(np.linalg.norm(y - c.projector @ y))
        if s * res > a_i:
            v.append(res / float(np.linalg.norm(y)))
    return float(max(v))
