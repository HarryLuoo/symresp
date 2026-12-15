# How to read a structure file from MAGNDATA

MAGNDATA, the collection of measured magnetic structures at the Bilbao Crystallographic Server, provides
each structure as a magnetic CIF file (`.mcif`) that `prepare_crystal` can read. Follow these steps to
find an entry, download its `.mcif` file, read it with `prepare_crystal`, check how the magnetic space
group depends on the symmetry tolerance, and build a crystal in the Cartesian frame of a DFT
calculation. We use RuO₂ from
[RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2) as the example.

## Before you begin

A Python session in the folder `resources/symresp-runs/`, as in Before you begin of
[RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2).

## 1. Find the entry

Open `https://www.cryst.ehu.eus/magndata/` in a browser; the site may first ask you to confirm that you
are a person. Type the elements of the material, separated by spaces, into "Element search", keep "AND",
and click "Search". If you know the label of the entry, type it into "Enter the label of the structure"
instead.

Searching for `Ru O` returns 20 entries; RuO₂ is entry 0.607. Each row contains the entry label, the
propagation vector $\mathbf q$ (the wavevector describing how the magnetic moments modulate from cell
to cell), the parent space group, the magnetic space group with its Belov–Neronova–Smirnova (BNS)
number, the magnetic point group, and the experimental reference. For RuO₂, you find propagation
vector `(0, 0, 0)`, parent group $P4_2/mnm$ (136), magnetic group $P4_2'/mnm'$ (136.499), and Berlijn
et al., Phys. Rev. Lett. 118, 077201 (2017).

## 2. Check the label

The prefix of the MAGNDATA label tells you whether the magnetic order is commensurate (repeats on a
finite supercell) or incommensurate (never repeats periodically), which determines how
`prepare_crystal` handles the file:

| label | magnetic order | symresp |
|---|---|---|
| 0.n | commensurate, propagation vector zero | supported: `prepare_crystal` reproduces the BNS groups of the 25 `0.n` entries in `resources/symresp-runs/magndata_survey.txt` |
| 1.0.n, 1.n, 2.n, 3.n | commensurate, one or more non-zero propagation vectors; the file stores the magnetic supercell | experimental: `prepare_crystal` reads the magnetic supercell like any other `.mcif`, though we have not yet built a full model from one |
| 1.1.n, 2.1.n, 3.1.n | incommensurate | not implemented: `prepare_crystal` raises a `ValueError` |

A magnetic supercell multiplies the number of orbitals, and the time and memory of MagneticTB grow fast
with it ([MagneticTB](#reference-magnetictb), Limits).

## 3. Read the entry page

Click the label and check these items before you use the file:

- **Reference, "Atomic positions from", Experiment Temperature**: verify that the authors measured the
  magnetic phase you want. For RuO₂, positions and moments come from Berlijn et al., at 295 K.
- **"Transformation from parent structure"**: the cell of the file. `prepare_crystal` keeps it, and every
  component of a response tensor refers to the Cartesian axes of that cell
  ([Conventions](#reference-conventions)). For RuO₂ it is `(a, b, c; 0, 0, 0)`, the parent cell itself.
- **BNS Magnetic Space Group**: 136.499 for RuO₂. You will compare `PreparedCrystal.bns` against this
  number in step 5.
- **"Symmetry-adapted form of material tensors"**: the components that the program MTENSOR allows, which
  you can compare against `allowed_tensors`.

## 4. Download the file

Click "Download mcif file" and save the file in `structures/`, or fetch it with the label in place of
`LABEL`:

```sh
curl -o structures/FORMULA_MAGNDATA-LABEL.mcif https://www.cryst.ehu.eus/magndata/mcif/LABEL.mcif
```

## 5. Read the file and compare the group

Read the file with `prepare_crystal` and compare `bns` against the number on the entry page. You can
pass a `.cif` file or a VASP structure file (`POSCAR`, `CONTCAR`, `.vasp`, or `.poscar`) in the same
way; `prepare_crystal` reads it with zero magnetic moments and preserves the file's reconstructed cell
frame (when that frame is rotated away from standard crystal axes, such as a primitive rhombohedral
`.cif` or `.mcif`, `mtb_lattice` is `None`, which `allowed_tensors` and `load_wannier90` accept while
`build_model` requires crystal-axis alignment).

```python
import numpy as np
import symresp as sr

for path in ("structures/RuO2_MAGNDATA-0.607.mcif", "structures/RuO2_MAGNDATA-0.607.vasp"):
    read = sr.prepare_crystal(path)
    print(f"{path:38s} BNS {read.bns:8s} type {read.msg_type}  {len(read.mtb_ops)} operations")
```

- The `.mcif` file: `136.499`, the number on the entry page.
- The POSCAR file of the same cell carries no moments: its group is the grey group 136.496 (type 2), the
  32 operations of $P4_2/mnm$ with and without time reversal.

If `read.bns` differs from the entry page, check the Limits section of `prepare_crystal`: the usual
causes are the symmetry tolerances (`symprec`, `mag_symprec`) or a non-standard cell setting.

## 6. Test the group against the tolerance

The group of a relaxed or measured structure can depend on `symprec`, the largest distance in Å by which
`prepare_crystal` may move an atom onto exact symmetry. Sweep several values of `symprec` and keep a
group that holds over a range of tolerances. In the loop below, we displace one O atom in RuO₂ by
0.0005 of the first lattice vector (about 0.002 Å) and call `prepare_crystal_from_arrays` at four
tolerances; pass `symprec=tol` to `prepare_crystal(path, symprec=tol)` in the same way for a file.

```python
frac_moved = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
                       [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]])
frac_moved[2, 0] += 0.0005
for tol in (1e-1, 1e-2, 1e-3, 1e-4):
    moved = sr.prepare_crystal_from_arrays(np.diag([4.4968, 4.4968, 3.1049]), frac_moved,
                                           ["Ru", "Ru", "O", "O", "O", "O"],
                                           [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4, symprec=tol)
    n_ahc = sr.allowed_tensors(moved, ["ahc"])["ahc"].n_free
    print(f"symprec {tol:.0e} A: BNS {moved.bns:7s} {len(moved.mtb_ops)} operations, "
          f"largest move {moved.max_pos_shift:.1e} A, ahc {n_ahc} free")
```

- At $10^{-1}$ and $10^{-2}$ Å the atom moves back by 0.0017 Å and the group is 58.398, with one free
  Hall component.
- At $10^{-3}$ Å and below, the displacement counts as real: the group drops to 6.20, with two operations
  and two free Hall components.

On a relaxed TaIrTe₄ structure, `prepare_crystal` finds BNS 6.19 at tighter tolerances and BNS 11.51
at $10^{-3}$ Å (ours; `code/symresp/README.md`). Because the two groups allow different response
tensors, report `symprec` alongside your result.

## 7. Give a crystal in the frame of a DFT calculation

`load_wannier90` reads a Wannier90 model in the Cartesian frame of its DFT cell, which is often a
primitive cell oriented differently from the MAGNDATA file (a `.cif` or `.mcif` encodes cell lengths and
angles rather than an arbitrary DFT rotation matrix, and an ordinary `.cif` supplies zero magnetic
moments). Pass that DFT cell directly as arrays:
lattice vectors as rows in Å, fractional positions, species, and Cartesian moments in Bohr magnetons.
`prepare_crystal_from_arrays` preserves that frame. Below we build bcc Fe in the primitive cell of a
DFT run, with its moment along $-z$.

```python
a = 5.4235 * 0.529177210903                          # Angstrom
fe_lattice = np.array([[a / 2, a / 2, a / 2], [-a / 2, a / 2, a / 2], [-a / 2, -a / 2, a / 2]])
fe = sr.prepare_crystal_from_arrays(fe_lattice, [[0, 0, 0]], ["Fe"], [[0, 0, -2.31]])
print(fe.bns, len(fe.mtb_ops), fe.mtb_lattice is not None)
print(sr.allowed_tensors(fe, ["ahc"])["ahc"].allowed_components)
```

- `139.537 16`: the group $I4/mm'm'$ of a cubic ferromagnet with its moment along $z$.
- `True`: the frame is aligned with the crystal axes, so `build_model` accepts the crystal.
- `((0, 1), (1, 0))`: only $\sigma_{xy}$ is allowed, in the axes of the DFT cell.

You can now pass this `PreparedCrystal` to `build_model` or `load_wannier90`
([How to load a Wannier90 model](#how-to-load-a-wannier90-model)).
