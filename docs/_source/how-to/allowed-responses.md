# How to find which responses a magnetic order allows

The allowed components of a response tensor follow from the crystal and the directions of its magnetic
moments alone, without a tight-binding model or parameter values. In the steps below, we use `ruo2_x`
(RuO₂ with its two Ru moments along $+x$ and $-x$) from step 3 of
[RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2).

## Before you begin

A `PreparedCrystal` with the moments of the order you study, from `prepare_crystal` or
`prepare_crystal_from_arrays` ([How to read a structure file from MAGNDATA](#how-to-magndata)).

## 1. Ask for every registered response

Call `allowed_tensors` without names to inspect all 19 responses registered in `TENSOR_REGISTRY`; we
list each response's rank, spatial and time-reversal parities, and units in
[Conventions](#reference-conventions).

```python
for name, allowed in sr.allowed_tensors(ruo2_x).items():
    print(f"{name:18s} {allowed.n_free} free  {allowed.allowed_components}")
```

- `n_free`: the number of independent components; 0 means that the symmetry forbids the response.
- The tuples: the index sets $(a, b, \dots)$ of the entries that may be nonzero, counted from 0 for
  $x, y, z$. `ahc` allows $(0, 2)$ and $(2, 0)$, which is $\sigma_{xz}=-\sigma_{zx}$.
- `polarization`, the Berry curvature dipole (`bcd`), and the two gyrotropic magnetic effect tensors
  (`gme_orb`, `gme_spin`) have no free component because the crystal has inversion symmetry.

## 2. Ask for a tensor that has no name

Call `tensor_constraint` with `rank` (the number of Cartesian indices), `axial` (`True` for an axial
tensor, which carries an extra factor of $\det R$ under improper rotations like a magnetic field;
`False` for a polar tensor, like a position vector), `t_odd` (`True` if the tensor changes sign under
time reversal), and for rank 2 `intrinsic` (`'symmetric'`, `'antisymmetric'`, or `'none'`).

```python
second_order = sr.tensor_constraint(ruo2_x, rank=3, axial=False, t_odd=False)
odd_symmetric = sr.tensor_constraint(ruo2_x, rank=2, axial=False, t_odd=True, intrinsic="symmetric")
print(second_order.n_free, second_order.basis.shape)
print(odd_symmetric.n_free, odd_symmetric.allowed_components)
```

- `0 (0, 27)`: a polar, time-even tensor of rank 3, such as a second-order conductivity without
  magnetic order, is forbidden; `basis` has one row of $3^3$ entries per free component.
- `1 ((0, 2), (2, 0))`: a symmetric, time-odd tensor of rank 2 may have $T_{xz}=T_{zx}$.

## 3. Project a tensor onto the allowed form

`project_tensor` removes the symmetry-forbidden part of a tensor—for example, one computed by another
program or read from a paper—and `symmetry_violation` returns the Frobenius norm of that removed part
divided by the Frobenius norm of the original tensor.

```python
measured = np.array([[1.0, 0.2, 27.0], [0.0, 1.0, 0.0], [-26.0, 0.0, 2.0]])
print(sr.project_tensor(ruo2_x, measured, "ahc"))
print(f"forbidden part: {sr.symmetry_violation(ruo2_x, measured, 'ahc'):.3f}")
```

- The projection keeps $\sigma_{xz}=-\sigma_{zx}=(27+26)/2=26.5$ and sets every other entry to zero.
- `forbidden part`: 0.068, the norm of the removed part over the norm of the tensor.

## 4. Compare several magnetic orders

Build one crystal per magnetic order and repeat step 1. In the loop below, we point the two opposite
Ru moments along $x$, $y$, $z$, and the diagonal $[110]$.

```python
ru_frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
           [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
for axis, m in [("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1)), ("[110]", (1, 1, 0))]:
    order = sr.prepare_crystal_from_arrays(np.diag([4.4968, 4.4968, 3.1049]), ru_frac,
                                           ["Ru", "Ru", "O", "O", "O", "O"],
                                           [list(m), [-v for v in m]] + [[0, 0, 0]] * 4)
    ahc = sr.allowed_tensors(order, ["ahc"])["ahc"]
    print(f"{axis:6s} BNS {order.bns:8s} ahc: {ahc.n_free} free {ahc.allowed_components}")
```

- Each line: the moment direction, the magnetic space group, and the allowed Hall components.
  Moments along $y$ allow $\sigma_{yz}$, the image of $\sigma_{xz}$ under the fourfold axis; moments
  along $z$ allow none; moments along $[110]$ allow both $\sigma_{xz}$ and $\sigma_{yz}$, tied together
  into one free parameter.

Symmetry tells you only which components may be nonzero; to compute their values, build a model and fit
its parameters ([How to take parameter values from a published model](#how-to-values-from-a-published-model)).
