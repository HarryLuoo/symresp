# RuO₂: from a MAGNDATA file to an anomalous Hall conductivity

Starting from the measured magnetic structure of RuO₂, we compute in eight steps the anomalous Hall
conductivity $\sigma_{xz}=+27.0$ S/cm of a four-state model. The anomalous Hall conductivity is the
antisymmetric part of the conductivity tensor $\sigma_{ab}$ that persists at zero magnetic field. We
supply three inputs by hand from Roig et al. (Phys. Rev. B 110, 144412, 2024): the direction of the
magnetic moments, the orbitals together with the hopping range, and the parameter values taken from
their tight-binding model in Wannier90 format.

## Before you begin

- We need symresp installed together with MagneticTB (which `build_model` calls in step 4) and
  WannierBerri (which `load_wannier90` and `compute_responses` call in steps 5 to 7):
  [How to install symresp](#how-to-install).
- We start Python in the folder `resources/symresp-runs/` of the repository; all file paths below are
  relative to that folder.

```sh
cd resources/symresp-runs
~/.cache/symresp/venv/bin/python
```

## 1. Read the measured structure

MAGNDATA, the collection of measured magnetic structures at the Bilbao Crystallographic Server, has one
entry for RuO₂, number 0.607. We keep a copy of its magnetic CIF (`.mcif`) file in the repository
(follow [How to read a structure file from MAGNDATA](#how-to-magndata) to fetch another material).
`prepare_crystal` reads the file, finds the magnetic space group with [spglib](#reference-spglib), and
moves the atoms onto exact symmetry positions.

```python
import numpy as np
import symresp as sr

ruo2_z = sr.prepare_crystal("structures/RuO2_MAGNDATA-0.607.mcif")
print(ruo2_z.bns, len(ruo2_z.mtb_ops), ruo2_z.species)
print(ruo2_z.cart_moments[:2])
```

- `136.499`: the number of the magnetic space group $P4_2'/mnm'$ in the tables of Belov, Neronova and
  Smirnova (BNS). `16`: its symmetry operations, half of them combined with time reversal.
- The two rows: the two Ru atoms carry opposite moments of 0.05 Bohr magnetons along $z$, the $c$
  axis. Berlijn et al. measured these moments by neutron diffraction (Phys. Rev. Lett. 118, 077201,
  2017).

## 2. Ask what this symmetry allows

A response of the crystal must equal its own image under every operation of the group (Neumann's
principle). `allowed_tensors` returns, for each named response, the components that pass this test.

```python
for name, allowed in sr.allowed_tensors(ruo2_z, ["ahc", "spin", "drude"]).items():
    print(f"{name:6s} {allowed.n_free} free: {allowed.allowed_components}")
```

- `ahc 0 free`: with the moments along $z$, the symmetry forbids the anomalous Hall conductivity.
  Roig et al. reach the same conclusion from the mirror planes of the crystal (their Section IV.B). No
  model and no parameter can change this result.
- `spin 0 free`: no net magnetization either; RuO₂ in this domain is an altermagnet (an antiferromagnet
  with zero net magnetization whose symmetry still allows spin-split bands).
- `drude 2 free`: the ordinary conductivity has the three nonzero entries listed, with
  $\sigma_{xx}=\sigma_{yy}$, so two numbers fix it. We list the meaning of each index in
  [Conventions](#reference-conventions).

## 3. Turn the moments and ask again

The symmetry depends on the direction of the moments. Roig et al. find that moments along $x$ allow
$\sigma_{xz}$, so we point the two moments along $+x$ and $-x$; this choice is our first input by
hand. We pass the cell as arrays using the lattice from the Wannier90 file of step 5
(`ruo2/roig/RuO2_roig_Jx.win`), because `load_wannier90` reads a Wannier90 model in the Cartesian frame
of its own lattice.

```python
lattice = np.diag([4.4968, 4.4968, 3.1049])            # Angstrom, from RuO2_roig_Jx.win
frac = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
        [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
moments = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4     # Bohr magnetons, Cartesian
ruo2_x = sr.prepare_crystal_from_arrays(lattice, frac, ["Ru", "Ru", "O", "O", "O", "O"], moments)
ahc_x = sr.allowed_tensors(ruo2_x, ["ahc"])["ahc"]
print(ruo2_x.bns, len(ruo2_x.mtb_ops))
print(ahc_x.n_free, ahc_x.allowed_components)
```

- `58.398 8`: the smaller group $Pnn'm'$; eight of the 16 operations survive.
- `1 ((0, 2), (2, 0))`: one free component, $\sigma_{xz}=-\sigma_{zx}$. It is the only Hall
  component that can be nonzero.

Symmetry allows a nonzero $\sigma_{xz}$, but it cannot fix its value. To compute that value, we build a
Hamiltonian in the next two steps.

## 4. Build the symmetric model

We keep one orbital on each Ru atom, $d_{xy}$, with both spins: four states. Roig et al. use this
minimal model for RuO₂, and choosing the orbitals and hopping range is our second input by hand.
`build_model` calls [MagneticTB](#reference-magnetictb) to construct the most general Hamiltonian on
these four states that all eight symmetry operations leave invariant,
$H(\mathbf k)=\sum_p x_p H_p(\mathbf k)$, where each $H_p(\mathbf k)$ is a fixed matrix and each
$x_p$ is a free real parameter.

```python
md = sr.build_model(ruo2_x, {"Ru": ["dxy"]}, max_shell=9)
print(md.num_wann, len(md.param_names), md.orbital_labels)
```

- `4`: the number of states. `53`: the free parameters that symmetry leaves open, with bonds up to the
  ninth distinct length, 7.07 Å; the model of Roig et al. reaches this far.
- The matrix rows follow the order in `orbital_labels`: spin up and spin down of $d_{xy}$ on the first
  Ru atom, then on the second.

## 5. Give the parameters values

Symmetry does not fix the parameter values, so we supply them by hand as our third input. Roig et al.
publish a model of this form: eight hopping amplitudes and a chemical potential fitted to the bands of
RuO₂ (their Table V), a magnetic splitting $J=0.2$ eV that they choose, and a spin-orbit coupling
$\lambda=0.1$ eV that they estimate from a first-principles band structure. We store their model as
Wannier90 files in `ruo2/roig/`. `load_wannier90` reads those files and checks their bands against
`ruo2_x`; `fit_eigenpairs` then finds the parameter values whose eigenpairs match those of the Wannier
model at 16 random $\mathbf k$ points, in one linear least-squares solve.

```python
wm = sr.load_wannier90("ruo2/roig/RuO2_roig_Jx_hr.dat", ruo2_x, spin_order="interlaced")
k_fit = np.random.default_rng(0).random((16, 3))
energies, states = np.linalg.eigh(wm.hamiltonian_k(k_fit))
fitted = sr.fit_eigenpairs(md, k_fit, energies, np.swapaxes(states, 1, 2))
values = fitted.params
print(f"band symmetry defect {wm.band_symmetry_defect:.0e} eV, band rms {fitted.rms_error:.0e} eV")
print(sum(abs(v) > 1e-12 for v in values.values()), "of", len(values), "values are nonzero")
```

- `band symmetry defect`: the largest band-energy difference between a test $\mathbf k$ point and its
  images under the eight operations of step 3; `1e-15 eV` is floating-point rounding.
- `band rms`: the root-mean-square energy misfit between the fitted model and the Wannier file, again
  at floating-point rounding. Roig et al.'s model is one member of our 53-parameter family.
- The values include the chemical potential of Roig et al., so the energy zero of the model is their
  Fermi level.

## 6. Compute the response

`compute_responses` sums the Berry curvature of the occupied states over a mesh of $\mathbf k$ points
through [WannierBerri](#reference-wannierberri), and measures how far the result departs from the
allowed form of step 3.

```python
result = sr.compute_responses(md, values, ("ahc",), efermi=0.0, nk=(48, 48, 48),
                              kshift=(0.5, 0.5, 0.5), temp_k=116.0)
sigma = result.values["ahc"][0]
print(f"sigma_xz = {sigma[0, 2]:+.2f} {result.units['ahc']}")
print("raw symmetry violation:", result.symmetry_violations["ahc"])
```

- `nk`, `kshift`: $48^3$ points, shifted by half a step off $\Gamma$. `efermi`: the Fermi energy in eV.
  `temp_k`: 116 K is $k_BT=0.01$ eV, the temperature of Roig et al.'s Fig. 6.
- `sigma_xz = +27.01 S/cm`: the one allowed component.
- `raw symmetry violation`: the norm of the symmetry-forbidden part of the computed tensor divided by
  the norm of the full tensor, measured before any symmetrization; here it is `0.0`.

## 7. Add a broadening

`kubo_streda` computes the same conductivity with a constant level broadening $\eta$, using the
Kubo–Středa formula: a Fermi-surface term from states near the Fermi energy plus a Fermi-sea term from
all occupied states. We use a coarse mesh to keep this step fast and compare against
`compute_responses` on the same mesh, so that the difference isolates the effect of $\eta$.

```python
coarse = dict(efermi=0.0, nk=(24, 24, 24), kshift=(0.5, 0.5, 0.5), temp_k=116.0)
clean = sr.compute_responses(md, values, ("ahc",), **coarse).values["ahc"][0, 0, 2]
broad = sr.kubo_streda(md, values, ("ahc",), eta_ev=0.01, include_fermi_sea=True, **coarse)
print(f"24^3 points: clean {clean:.1f} S/cm, eta = 10 meV {broad.values['ahc'][0, 0, 2]:.1f} S/cm")
```

- A broadening of 10 meV lowers $\sigma_{xz}$ by 2% on this mesh.
- The two numbers differ from step 6 because $24^3$ points do not resolve the band crossings; we test
  mesh convergence in [How to check a result](#how-to-check-a-result).

## 8. Compare with what we know

We run three checks: two verify which tensor components can be nonzero, and the third compares our
magnitude with Roig et al.

- **Symmetry.** The computed tensor has only $\sigma_{xz}=-\sigma_{zx}$, the one component that step 3
  allowed, and its raw symmetry violation is zero.
- **A published argument.** Roig et al. conclude from the mirror planes that moments along $x$ allow
  $\sigma_{xz}$ and moments along $z$ forbid any Hall effect (their Section IV.B). Our symmetry results
  in steps 2 and 3 match their conclusion.
- **The size, against the paper.** We get 27.0 S/cm. Roig et al. plot about 6 S/cm for this model at
  $\lambda=0.1$ eV, $J=0.2$ eV and $k_BT=0.01$ eV (Phys. Rev. B 110, 144412, p. 10, Fig. 6(e)). We
  trace the difference to their analytic Berry curvature (ours; nobody else has confirmed it).

## What we supplied by hand

We supplied three inputs by hand, and each one changes the answer:

1. **The direction of the moments** (step 3). In MAGNDATA entry 0.607, Berlijn et al. report moments
   along $z$, for which the anomalous Hall conductivity vanishes.
2. **The orbitals and the range of the hopping** (step 4): one $d_{xy}$ orbital per Ru, nine shells.
3. **The 53 parameter values** (step 5), taken from Roig et al., including their chosen $J$ and their
   estimated $\lambda$.

The mesh, the temperature and the broadening of steps 6 and 7 are numerical settings of the calculation;
we test convergence with the mesh in [How to check a result](#how-to-check-a-result).
