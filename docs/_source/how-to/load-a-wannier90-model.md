# How to load a Wannier90 model

Follow these steps to load a DFT Wannier90 model as a `WannierModel`, check how closely it obeys the
crystal's magnetic symmetry, choose the response terms that your Wannier90 files support, and project
a projection-gauge Wannier90 model onto a symmetric `TBModel` with `WannierModel.project_eigenpairs`. We
use the TaAs model in `resources/taas-example/` and Roig et al.'s RuO₂ model as examples.

## Before you begin

- The files of the Wannier90 run, in one of the three formats of step 2.
- A `PreparedCrystal` in the frame of the run: either read from a structure file whose reconstructed
  frame matches the run (`prepare_crystal` preserves off-axis frames with `mtb_lattice=None`; note an
  ordinary `.cif` carries zero magnetic moments), or built from the lattice (`unit_cell_cart`),
  fractional positions, and DFT moments via `prepare_crystal_from_arrays`
  ([How to read a structure file from MAGNDATA](#how-to-magndata), step 7).

## 1. Build the crystal in the frame of the run

Copy the lattice and the fractional positions from the `.win` file, and pass the magnetic moments from the
converged DFT calculation. TaAs is nonmagnetic, so we omit `moments`.

```python
taas_crystal = sr.prepare_crystal_from_arrays(
    np.diag([3.463018369, 3.463018469, 11.727409367]),
    [[0.5, 0, 0.5001660047], [0.5, 0.5, 0.2501659594], [0, 0.5, 1.0001658524], [0, 0, 0.7501659553],
     [0.5, 0, 0.0824334395], [0, 0, 0.3324334165], [0, 0.5, 0.5824335004], [0.5, 0.5, 0.8324335291]],
    ["Ta"] * 4 + ["As"] * 4)
print(taas_crystal.bns, len(taas_crystal.mtb_ops))
```

- `109.240 32`: the grey magnetic space group of $I4_1md$ (all crystallographic operations both with
  and without time reversal). Because the cell is the conventional body-centred cell, the 32 operations
  are the 8 operations of $4mm$, each with and without time reversal, and each also combined with the
  centring translation $(\tfrac12,\tfrac12,\tfrac12)$.

## 2. Choose the format

`load_wannier90` takes a seed or one file of the run, and picks the format from the files it finds
(`format="auto"`), or uses the format you name. The files you supply determine whether
`compute_responses` can include only *internal* terms (computed from the Hamiltonian $H(\mathbf R)$
alone, as for point-like orbitals) or also *external* terms (which add the finite-spread position
matrix elements $\mathbf A(\mathbf R)$ of the Wannier functions).

| `format` | files | matrices read | what it enables |
|---|---|---|---|
| `"w90"` | `SEED.chk`, `SEED.eig`, and when present `SEED.mmn`, `.spn`, `.uHu`, `.uIu`, `.sHu`, `.sIu` | `Ham`; `AA` from `.mmn`; `SS` from `.spn`; the orbital and spin-current matrices from the others | every observable with `external_terms=True`; `spin_current_type="qiao"` or `"ryoo"` |
| `"tb"` | `SEED_tb.dat` | `Ham`, `AA` | external terms of the Berry curvature |
| `"hr"` | `SEED_hr.dat` or `SEED_hr.dat.xz`, `SEED_centres.xyz`, and the lattice of `SEED.win` | `Ham` (and `SS` from the spin order) | internal terms only, like a `TBModel` |

Pass `skip` to leave out matrix files that you do not need—for example `skip=("uHu", "uIu")`—to save
memory on large runs.

## 3. Load the model with its spin order

`spin_order` tells symresp how the spin of each Wannier function is stored. It is required, and symresp
never guesses it.

| `spin_order` | the Wannier functions run as |
|---|---|
| `"interlaced"` | orbital 1 up, orbital 1 down, orbital 2 up, … (Quantum ESPRESSO with spin-orbit coupling) |
| `"blocked"` | all orbitals spin up, then all spin down |
| `"spn"` | any order; requires `format="w90"` with `SEED.spn` |
| `"spinless"` | no spin |

When `format="w90"` finds `SEED.spn` (and `"spn"` is not in `skip`) with `spin_order != "spinless"`,
`load_wannier90` preserves the ab-initio spin matrix `SS` from `SEED.spn` automatically even when
`spin_order` is `"interlaced"` or `"blocked"`. Only when no `.spn` file is loaded (such as `format="hr"`
or `"tb"`) does `"interlaced"` or `"blocked"` synthesize ideal Pauli `SS` on spin pairs whose unwrapped
Wannier-centre separation is at most 0.05 Å; read the order from the projections of the DFT interface so
any synthesized `SS` pairs the right states.

```python
taas = sr.load_wannier90("../taas-example/TaAs_hr.dat.xz", taas_crystal, spin_order="interlaced")
print(taas.num_wann, sorted(taas.available_matrices), f"{taas.band_symmetry_defect:.1e} eV")
```

- `64`: Wannier functions. `['Ham', 'SS']`: the Hamiltonian, and the spin matrices that the interlaced
  order defines.
- The band symmetry defect, $1.1\times10^{-3}$ eV: the largest change of a band energy between a
  $\mathbf k$ point and its images under the group.

## 4. Decide whether the symmetry defect is acceptable

Wannier functions from a DFT run break the crystal symmetry slightly. `band_symmetry_defect` measures
that breaking, and every response tensor inherits it: a 1 meV band defect can produce raw symmetry
violations well above floating-point rounding. `load_wannier90` warns above $10^{-2}$ eV; set
`max_band_defect_ev` to reject a model above your own threshold with a `ValueError`.

```python
try:
    sr.load_wannier90("../taas-example/TaAs_hr.dat.xz", taas_crystal, spin_order="interlaced",
                      max_band_defect_ev=1e-4)
except ValueError as error:
    print("refused:", str(error)[:90], "...")
roig_check = sr.load_wannier90("ruo2/roig/RuO2_roig_Jx_hr.dat", ruo2_x, spin_order="interlaced")
print(f"RuO2 (Roig et al.): {roig_check.band_symmetry_defect:.0e} eV")
```

- `load_wannier90` rejects the TaAs model at `max_band_defect_ev=1e-4`. By contrast, Roig et al.'s
  analytic model obeys the crystal symmetry to floating-point rounding (`1e-15 eV`).

On a `WannierModel`, `compute_responses` and `kubo_streda` default to `symmetry="auto"`, which resolves
to `symmetry="project"` on the full mesh (`use_irred_kpt=False`): it records raw `symmetry_violations`
without raising and projects the tensors onto the allowed form. Pass `symmetry="enforce"` with a
`symmetry_atol` matched to the defect to raise on larger violations, or `symmetry="raw"` to return
unprojected tensors.

## 5. Choose the response terms

By default (`external_terms=False`), `compute_responses` computes Berry curvature and orbital moments
from the Hamiltonian alone (internal terms), treating each orbital as point-like just as for a
`TBModel`. With `external_terms=True`, `compute_responses` also includes the Wannier position matrix
elements (external terms), which requires the `AA` matrix from the `w90` or `tb` format (and `BB`/`CC`
from `.uHu`+`.mmn` or `FF` from `.uIu`+`.mmn` for orbital-moment and quantum-metric observables). The
spin Hall conductivity takes one of three forms:

| `spin_current_type` | spin current | needs |
|---|---|---|
| `"simple"` | the conventional spin current, from the Hamiltonian and `SS` (ab-initio `.spn` `SS` when loaded, else synthetic Pauli `SS`) | any spinful model |
| `"qiao"` | WannierBerri's `SpinOmega` with the Qiao et al. spin-current matrices | `external_terms=True` and ab-initio `.spn` (`format="w90"`); `AA`, `SS`, `SH`, `SR`, `SHR` from `.spn`, `.mmn`, `.eig` |
| `"ryoo"` | WannierBerri's `SpinOmega` with the Ryoo et al. spin-current matrices | `external_terms=True` and ab-initio `.spn` (`format="w90"`); `AA`, `SS`, `SH`, `SA`, `SHA` from `.spn`, `.sHu`, `.sIu`, `.mmn`, `.eig` |

Thermal and Gaussian smearing in `compute_responses` are controlled directly by `temp_k` and `eta_ev`
(`ResponseResult.broadening` reports `"gaussian"` when `eta_ev > 0` and `"fermi"` when `eta_ev == 0`).
`use_irred_kpt=False` (the default) evaluates on the full $\mathbf k$ mesh; setting `use_irred_kpt=True`
(unshifted mesh `kshift=(0, 0, 0)`) integrates on the irreducible wedge with commuting FFT tiles and
emits a `UserWarning` on `WannierModel` because wedge integration does not check full-grid operator
covariance.

The snippet below shows a `w90` run for bcc Fe, whose files are not in the repository (we do not execute
this block during the documentation build); it uses the crystal `fe` from step 7 of
[How to read a structure file from MAGNDATA](#how-to-magndata).

```text
fe_model = sr.load_wannier90("path/to/Fe", fe, spin_order="interlaced")
res = sr.compute_responses(fe_model, observables=("ahc", "shc"), efermi=17.6277, nk=(48, 48, 48),
                           temp_k=300.0, external_terms=True, spin_current_type="ryoo")
```

If the loaded `WannierModel` lacks a matrix required by your settings, `compute_responses` raises a
`ValueError` naming the missing matrices.

## 6. Project a projection-gauge Wannier90 model onto a `TBModel`

For a projection-gauge (`num_iter=0`) Wannier90 model (spinful or spinless, matching `model.spinful`) with `wm.num_wann == model.num_wann` whose
`SEED.nnkp` or `SEED.win` (or an explicit `win_path`, which accepts either `.win` or `.nnkp`) specifies
standard crystal-frame $s$, $p$, or $d$ projections, call
`WannierModel.project_eigenpairs(model, kpoints_frac, *, win_path=None, max_centre_drift=0.45)` to map
the Wannier states onto `TBModel.orbital_labels` and unwrapped Convention-I centres for `fit_eigenpairs`.
Each Wannier centre must lie within `min(max_centre_drift, d_nn / 2)` Å of its TB site (default
`max_centre_drift=0.45` Å, capped at half the shortest distance between TB sites, periodic images of the
same site included (`d_nn / 2`), to prevent
jumping onto a neighboring atom); for diffuse $s$ orbitals that sit further than 0.45 Å from the nucleus
yet still inside `d_nn / 2`, opt in explicitly with `max_centre_drift=...`, or fit with `fit_bands` /
`fit_bands_traces`. When `spin_order="blocked"` (common for VASP), `project_eigenpairs` maps interlaced
`.win`/`.nnkp` projection records into blocked Wannier-function order and checks the Hamiltonian against
onsite symmetry (and against `SS[R=0]` z-signs when `.spn` is present). When `num_iter > 0` (spread
minimization active), `project_eigenpairs` warns because unitary MLWF rotations can mix same-site
orbitals; it refuses bare `_hr.dat` files without projection metadata, `random` or `select_projections`,
hybrids (`sp3d2`), rotated local `z=/x=` or `spin-axis`, site-drift ties, or `wm.num_wann != model.num_wann`
(in which case build `TBModel` on Wannier90's full orbital set, disentangle in Wannier90 onto the smaller
subset, or fit with `fit_bands` / `fit_bands_traces` using `band_indices`).

Before fitting a DFT Wannier90 model to a truncated `TBModel`, run three up-front checks: (1) *orbital
mixing near $E_F$* (whether active bands stay inside a compact orbital set or hybridize across many
orbitals), (2) *hopping decay $|H(\mathbf R)|$* beyond 5–7 Å using the public recipe
`sys = sr.to_wannierberri(wm); R = sys.rvec.iRvec; H_R = sys.get_R_mat("Ham")`, and (3) *response
delicacy / `.uHu` share* (whether `external_terms=True` changes the target observable strongly). Materials
with compact manifolds and short-range hoppings sit comfortably inside `TBModel` (Zone 1: e.g., `RuO2`,
`fcc Pt`); materials with moderate range or strong `.uHu` dependence sit on the boundary (Zone 2: e.g.,
`2H-MoS2`, `Bi2Se3`, `1T'-MoS2`/`WSe2`, `bcc Fe`, `alpha-MnTe`, `Co3Sn2S2`, `Te`); and large
multi-atom cells or delicate Weyl/Dirac metals are best evaluated directly as a `WannierModel` (Zone 3:
e.g., `TaAs`, `Td-WTe2`, `WP2`, `MnBi2Te4`).

```python
import tempfile

win_text = """num_iter = 0
spinors = true
begin unit_cell_cart
4.4968 0.0 0.0
0.0 4.4968 0.0
0.0 0.0 3.1049
end unit_cell_cart
begin atoms_frac
Ru 0.0 0.0 0.0
Ru 0.5 0.5 0.5
end atoms_frac
begin projections
Ru : dxy
end projections
"""
with tempfile.NamedTemporaryFile("w", suffix=".win") as win_file:
    win_file.write(win_text)
    win_file.flush()
    k_proj = np.random.default_rng(4).random((16, 3))
    e_proj, vec_proj = roig_check.project_eigenpairs(md, k_proj, win_path=win_file.name)
proj_fit = sr.fit_eigenpairs(md, k_proj, e_proj, vec_proj)
print(e_proj.shape, vec_proj.shape, f"band rms {proj_fit.rms_error:.0e} eV")
```

- `(16, 4) (16, 4, 4)`: the target energies and aligned Convention-I amplitudes in the order of
  `md.orbital_labels`, ready for `fit_eigenpairs`.
