# spglib

The library spglib takes the lattice, the atoms, the magnetic moments and two tolerances, and returns
the symmetry operations of the crystal, the serial number of its magnetic space group and its orbits.

- **Version.** 2.7.0 on the computer that built this page; the Example prints the version in use.
- **Where.** The Python package `spglib`, which `pip install .` installs as a dependency of symresp
  (`pyproject.toml` requires version 2.5 or later).
- **Called by.** `prepare_crystal` and `prepare_crystal_from_arrays`, and no other function of symresp.
- **Documents.** The documentation of version 2.7.0 at `spglib.readthedocs.io/en/v2.7.0` and the
  docstrings of the installed package, cited as (spglib documentation, "page or function").

## Physics

An operation $g$ maps a fractional position $\mathbf r$ to $W_g\mathbf r+\mathbf t_g$, where $W_g$ is a
rotation or reflection matrix and $\mathbf t_g$ is a translation vector (spglib documentation,
"Definitions and conventions"). On a magnetic moment $\mathbf m$ (an axial vector), spglib applies

$$(W_g,\mathbf t_g)\circ\mathbf m=(\det W_g)\,W_g\,\mathbf m,\qquad 1'\circ\mathbf m=-\mathbf m ,$$

where $1'$ is time reversal (spglib documentation, "Flags to control action of magnetic symmetry
operations", the case `tensor_rank=1`, `is_axial=true`). With $\theta_g=1$ for an operation that includes
time reversal and $\theta_g=0$ otherwise, each returned operation maps every atom $i$ onto an atom $j$ of
the same element,

$$W_g\mathbf r_i+\mathbf t_g=\mathbf r_j+\mathbf n,\qquad(\det W_g)\,(-1)^{\theta_g}\,W_g\,\mathbf m_i=\mathbf m_j ,$$

within the tolerances, where $\mathbf n$ is a lattice vector of the input cell. spglib returns one
operation for each set that differs only by such an $\mathbf n$.

## Parameters

`prepare_crystal` and `prepare_crystal_from_arrays` call
`spglib.get_magnetic_symmetry_dataset((lattice, positions, numbers, magmoms), symprec=symprec,
mag_symprec=mag_symprec)`. For a crystal of $N$ atoms they pass:

| argument | value passed | type and shape | unit | meaning |
|---|---|---|---|---|
| `lattice` | the lattice of the file or of the arrays | array `(3, 3)` | Å | one lattice vector per row |
| `positions` | the fractional positions | array `(N, 3)` | lattice vectors | the position of each atom |
| `numbers` | the atomic numbers (or distinct positive integers per label when `check_elements=False`) | list of $N$ integers | | atoms with different numbers are different kinds |
| `magmoms` | the Cartesian moments; zeros for a nonmagnetic file | array `(N, 3)` | $\mu_B$ | the moment of each atom |
| `symprec` | `symprec`, $10^{-3}$ by default | number | Å | two positions closer than `symprec` count as one (spglib documentation, "Variables"); spglib's own default is $10^{-5}$ |
| `mag_symprec` | `mag_symprec`, $10^{-2}$ by default | number | $\mu_B$ | two moments closer than `mag_symprec` count as one (spglib documentation, "get_magnetic_symmetry") |

`is_axial` and `angle_tolerance` stay at spglib's defaults: for moments of shape `(N, 3)` spglib sets
`is_axial` to true, which selects the rule under Physics.

## Returns

A `SpglibMagneticDataset`, or `None` if the search fails, in which case symresp raises a `ValueError`.
symresp reads these fields, for $n$ operations and $N$ atoms:

| field | type and shape | meaning | what symresp makes of it |
|---|---|---|---|
| `rotations` | integer array `(n, 3, 3)` | $W_g$ in the basis of the lattice vectors | the rotation part of each entry of `PreparedCrystal.mtb_ops` |
| `translations` | array `(n, 3)` | $\mathbf t_g$ in lattice vectors, as floating-point numbers | exact fractions with denominator up to 24, found at spglib's standard origin and moved back to the origin of the input |
| `time_reversals` | array `(n,)` | $\theta_g$ | the time-reversal flag of each operation |
| `transformation_matrix`, `origin_shift` | `(3, 3)`, `(3,)` | $P$ and $\mathbf p$ of $\mathbf x_s=P\mathbf x+\mathbf p$, the map to spglib's standard setting | the standard origin, where the translations are simple fractions |
| `equivalent_atoms` | integer array `(N,)` | atoms with equal entries form one orbit | one exact atom and moment per orbit, `wyckoff_seeds`, from which `prepare_crystal` rebuilds the orbit on exact symmetry |
| `uni_number`, `msg_type` | integers | the serial number (1 to 1651) and the type (1 to 4) of the magnetic space group | `PreparedCrystal.msg_type`; `spglib.get_magnetic_spacegroup_type(uni_number).bns_number` gives `PreparedCrystal.bns` |

## Example

The call with the arrays of RuO₂ with moments along $+x$ and $-x$, as in step 3 of
[RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2) (ours).

```python
import spglib

ru_lattice = np.diag([4.4968, 4.4968, 3.1049])
ru_positions = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
                [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
ru_moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
ds = spglib.get_magnetic_symmetry_dataset((ru_lattice, ru_positions, [44, 44, 8, 8, 8, 8], ru_moments),
                                          symprec=1e-3, mag_symprec=1e-2)
print(spglib.__version__, ds.uni_number, ds.msg_type, ds.n_operations, ds.equivalent_atoms)
for rot, tra, rev in zip(ds.rotations, ds.translations, ds.time_reversals):
    print(np.diag(rot), tra, rev)
print(spglib.get_magnetic_spacegroup_type(ds.uni_number).bns_number)
```

- `2.7.0`: the version. `496 3 8`: the serial number of the group, its type, and the number of operations.
  `[0 0 2 2 2 2]`: the two Ru atoms form one orbit and the four O atoms another.
- The eight lines: the diagonal of $W_g$ (every $W_g$ is diagonal here), $\mathbf t_g$ and $\theta_g$.
  `[-1  1 -1] [0.5 0.5 0.5] 0` is a twofold rotation about $y$ with a translation, without time reversal;
  it moves the Ru atom at the origin to $(\tfrac12,\tfrac12,\tfrac12)$ and turns its moment $(1,0,0)$
  into $(-1,0,0)$, the moment of the Ru atom there.
- `58.398`: the BNS number, as `PreparedCrystal.bns` reports it.

## Check

Liu et al. count 230, 230, 674 and 517 magnetic space groups of types I, II, III and IV (Liu et al. 2023,
p. 2; `literature/Liu_2023_MSGCorep.pdf`). spglib's table of the 1651 groups must hold the same counts.

```python
from collections import Counter

types = Counter(spglib.get_magnetic_spacegroup_type(u).type for u in range(1, 1652))
print(sorted(types.items()))
assert types == {1: 230, 2: 230, 3: 674, 4: 517}
```

Each MAGNDATA `.mcif` file records its BNS group number in `_space_group_magn.number_BNS`, and
`prepare_crystal` reproduces it for the entries in [Validation cases](#reference-validation-cases).

## Limits

- The result depends on `symprec` and `mag_symprec`: an atom farther than `symprec` from the position
  that an operation requires removes that operation
  ([How to read a structure file from MAGNDATA](#how-to-magndata), step 6).
- spglib takes one cell with one moment per atom, so it describes a magnetic order that repeats with that
  cell; you cannot pass an incommensurate order to it.
- spglib returns no exact positions for the orbits; `prepare_crystal` rebuilds them from
  `equivalent_atoms` and the exact operations, and raises a `ValueError` if rebuilding moves any atom by
  more than `symprec`.
- The spglib authors mark the magnetic dataset API as experimental (spglib documentation, "Magnetic
  Spglib dataset (Experimental)").
