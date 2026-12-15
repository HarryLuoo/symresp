# How to take parameter values from a published model

Follow these steps to take the parameter values of a symmetric model from a published tight-binding
model or from a downfolded model (a DFT band structure projected onto a small orbital basis), and check
how closely the two models agree. We use Roig et al.'s RuO₂ model and the 9-shell model `md` from
step 4 of [RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2).

## Before you begin

- **The symmetric model**: a `TBModel` from `build_model`, built for the same crystal and orbitals as
  the published model.
- **The published model as Wannier90 files** in the frame of that crystal: `SEED_hr.dat` with
  `SEED_centres.xyz` and `SEED.win`, or another format that `load_wannier90` supports
  ([How to load a Wannier90 model](#how-to-load-a-wannier90-model)). When authors publish an analytic
  formula for $H(\mathbf k)$ rather than Wannier90 files, write a short script to export its hopping
  amplitudes in Wannier90 format. For Roig et al.'s RuO₂ model (Phys. Rev. B 110, 144412, p. 3,
  Eq. (1); Table V, p. 15), we do this with `resources/ruo2-runs/roig_model_files.py` and save the
  output in `resources/symresp-runs/ruo2/roig/` (ours).

## 1. Read the published model

Load the Wannier90 model with `load_wannier90` and check its state count and symmetry defect:

```python
roig_model = sr.load_wannier90("ruo2/roig/RuO2_roig_Jx_hr.dat", ruo2_x, spin_order="interlaced")
print(roig_model.num_wann, roig_model.spin_order, f"{roig_model.band_symmetry_defect:.0e} eV")
```

- `4`: the number of states; it must equal `md.num_wann`.
- `interlaced`: spin up, then spin down, for each orbital. Give the order of your files; symresp never
  guesses it.
- `1e-15 eV` (`band_symmetry_defect`): the largest change in band energy between a test $\mathbf k$
  point and its symmetry images under `ruo2_x`. Floating-point rounding here shows that the published
  model obeys the symmetry of `ruo2_x`; a value above about $10^{-6}$ eV means that the published model
  breaks an operation of `ruo2_x`, for example because its moments point along another axis.

## 2. Compare the order of the states

`fit_eigenpairs` pairs state 1 of the symmetric model with state 1 of the published model, state 2 with
state 2, and so on. Print the two lists side by side.

```python
for label, ours, theirs in zip(md.orbital_labels, md.frac_centres, roig_model.frac_centres):
    print(f"{label:6s} at {ours}, published state at {theirs}")
```

- Each row: the label of a state in `md`, its fractional position, and the position of the
  corresponding state in the published model. Both positions must agree, and each paired orbital and
  spin must match; Wannier90 files do not store orbital or spin labels, so check them against the
  script or DFT projection input that generated the files. If the orders differ, permute the amplitudes
  of step 3 into the order of `md.orbital_labels`—or, for a projection-gauge (`num_iter=0`) DFT
  Wannier90 run with `.nnkp` or `.win` $s, p, d$ projection metadata, call
  `WannierModel.project_eigenpairs` ([How to load a Wannier90 model](#how-to-load-a-wannier90-model),
  step 6).

## 3. Sample the eigenpairs of the published model

Evaluate the published $H(\mathbf k)$ at random points and diagonalize it. Sample more than $P/n$
points (where $P$ is the number of parameters and $n$ is the number of states) so that the linear system
fixes every parameter.

```python
k_pub = np.random.default_rng(1).random((24, 3))
e_pub, u_pub = np.linalg.eigh(roig_model.hamiltonian_k(k_pub))
amplitudes = np.swapaxes(u_pub, 1, 2)          # (nk, band, state)
print(e_pub.shape, amplitudes.shape)
```

## 4. Fit

Call `fit_eigenpairs` to solve for the parameters by linear least squares, then compare the fitted
$H(\mathbf k)$ against the published one:

```python
from_roig = sr.fit_eigenpairs(md, k_pub, e_pub, amplitudes)
h_err = (np.linalg.norm(md.hamiltonian_k(k_pub, from_roig.params) - roig_model.hamiltonian_k(k_pub))
         / np.linalg.norm(roig_model.hamiltonian_k(k_pub)))
print(from_roig.converged, f"band rms {from_roig.rms_error:.1e} eV, H(k) relative error {h_err:.1e}")
```

- `True`: the data fix all 53 parameters.
- `band rms`, `H(k) relative error`: about $10^{-15}$. The published model is a member of the symmetric
  model's family, and `from_roig.params` holds its 53 values in eV.

## 5. If the misfit is not zero

A misfit well above rounding means that the published model contains terms that the symmetric model
lacks. The commonest cause is hopping that reaches farther than `max_shell` (or `max_dist` in Å in
`build_model`). Build the model with a
growing number of shells and keep the first one at which the misfit drops to rounding.

```python
for shells in (3, 5, 7, 8):
    shorter = sr.build_model(ruo2_x, {"Ru": ["dxy"]}, max_shell=shells)
    trial = sr.fit_eigenpairs(shorter, k_pub, e_pub, amplitudes)
    print(f"max_shell {shells}: {len(shorter.param_names):2d} parameters, band rms {trial.rms_error:.3f} eV")
print(f"max_shell 9: {len(md.param_names)} parameters, band rms {from_roig.rms_error:.0e} eV")
```

- The misfit drops only at nine shells, the reach of Roig et al.'s model (7.07 Å). With too few shells,
  `fit_eigenpairs` returns the least-squares projection of the published Hamiltonian onto the shorter
  model, and `rms_error` measures the resulting band-energy error.

When more shells do not help, check two more causes (ours):

| cause | what to do |
|---|---|
| the states come in different orders or with different phases | recheck step 2; amplitudes must follow Convention I, where the Bloch phase $e^{2\pi i\,\mathbf k\cdot(\mathbf R+\boldsymbol\tau_n-\boldsymbol\tau_m)}$ includes the orbital positions $\boldsymbol\tau$ ([Conventions](#reference-conventions)) |
| the published model lacks an operation of the crystal | recheck step 1 for a large `band_symmetry_defect`, and rebuild the crystal with the magnetic moments of the published model |

Pass the fitted parameters to `compute_responses`, as in step 6 of the tutorial.
