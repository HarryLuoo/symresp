# How to check a result

A computed response is ready to report after four tests: its raw symmetry violation is small, it has
stopped changing with the $\mathbf k$ mesh, no single band crossing dominates the sum, and the stages it
rests on reproduce the [Validation cases](#reference-validation-cases). In the steps below, we use `md`
and `values` from [RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2).

## 1. Measure the raw symmetry violation on the full mesh

`compute_responses` defaults to the full $\mathbf k$ mesh (`use_irred_kpt=False`), which lets it measure
the raw symmetry violation before projecting; setting `use_irred_kpt=True` sums over the *irreducible
wedge* (one symmetry-inequivalent sector of the Brillouin zone, using commuting FFT tiles to run faster
by applying symmetry directly rather than testing it). Run the full mesh with `symmetry="enforce"` (the
`"auto"` default on `TBModel`) so that `compute_responses` raises an error if the raw violation exceeds
`symmetry_atol` (or pass `symmetry="raw"` to inspect unprojected tensors without mesh-closure checks).

```python
same = dict(efermi=0.0, nk=(24, 24, 24), temp_k=116.0)
full = sr.compute_responses(md, values, ("ahc",), symmetry="enforce", use_irred_kpt=False, **same)
wedge = sr.compute_responses(md, values, ("ahc",), symmetry="project", use_irred_kpt=True, **same)
for label, r in (("full mesh", full), ("irreducible", wedge)):
    print(f"{label:11s} sigma_xz = {r.values['ahc'][0, 0, 2]:.3f} S/cm, raw violation {r.symmetry_violations['ahc']}")
```

- The two sums agree. On the full mesh, `compute_responses` measures a raw violation of `0.0`; with
  `use_irred_kpt=True`, it reports `None` because it applies symmetry on the wedge instead of testing it.
- A `WannierModel` breaks the symmetry by its `band_symmetry_defect`, so expect a raw violation above
  rounding there (`symmetry="auto"` defaults to `"project"` on the full mesh, and `use_irred_kpt=True`
  emits a `UserWarning` because wedge integration does not check full-grid operator covariance;
  [How to load a Wannier90 model](#how-to-load-a-wannier90-model), step 4).
  On a `WannierModel` with nonzero symmetry defect, `use_irred_kpt=True` evaluates only one representative
  per star and skips raw symmetry-violation checks, so final or paper numbers should still be confirmed on
  a shifted full mesh (`kshift=(0.5, 0.5, 0.5), use_irred_kpt=False`).
  `use_irred_kpt=True` requires an unshifted mesh (`kshift=(0, 0, 0)`).

## 2. Compare two meshes

You cannot tell from a single mesh whether a $\mathbf k$-space sum has converged. Repeat the calculation
with roughly 1.5 times as many points along each axis, or on a half-shifted mesh, and compare the two
values.

```python
coarse_pair = [sr.compute_responses(md, values, ("ahc",), efermi=0.0, nk=(n, n, n), kshift=(0.5, 0.5, 0.5),
                                    temp_k=116.0).values["ahc"][0, 0, 2] for n in (16, 24)]
fine = sr.compute_responses(md, values, ("ahc",), efermi=0.0, nk=(72, 72, 72), kshift=(0.5, 0.5, 0.5),
                            temp_k=116.0).values["ahc"][0, 0, 2]
print(f"16^3 {coarse_pair[0]:.1f}  24^3 {coarse_pair[1]:.1f}  change {coarse_pair[1] / coarse_pair[0] - 1:+.0%}")
tutorial_48 = result.values["ahc"][0, 0, 2]
print(f"48^3 {tutorial_48:.1f}  72^3 {fine:.1f}  change {fine / tutorial_48 - 1:+.0%}")
```

- From $16^3$ to $24^3$ points the value changes by $-13\%$: neither mesh has converged, and $16^3$ is
  60% above the converged value without any warning. From $48^3$, the mesh of the tutorial, to $72^3$ it
  changes by 3%.

## 3. Read the hotspot warning

On both the full mesh (`use_irred_kpt=False`) and the irreducible wedge (`use_irred_kpt=True`, weighting
each visited tile by its symmetry-star multiplicity), `compute_responses` warns when a few $\mathbf k$
points carry most of the sum, which happens when a band crossing sits near a mesh point. Because the
documentation build suppresses Python warnings by default, we capture them explicitly below with
`warnings.catch_warnings`.

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    hot = sr.compute_responses(md, values, ("ahc",), efermi=0.0, nk=(16, 16, 16), temp_k=116.0)
print(f"16^3 unshifted: sigma_xz = {hot.values['ahc'][0, 0, 2]:+.1f} S/cm")
for w in caught:
    print(w.category.__name__ + ":", w.message)
```

- The unshifted $16^3$ mesh gives the wrong sign, and the warning names the observable, the Fermi energy,
  the number of points, and their share of the symmetry-projected tensor (or of the raw tensor when
  `symmetry="raw"`; $g$ is the number of operations in the magnetic point group).
- When this warning fires, repeat the run on a denser or shifted mesh and recheck convergence as in step
  2. Because the warning is a heuristic, silence does not guarantee convergence—for instance, the shifted
  $16^3$ mesh in step 2 triggered no warning yet still sat 60% above $72^3$.

## 4. Point hotspots in two dimensions: an exploratory recipe

A gapped 2D Dirac or Weyl point concentrates a Fermi-surface response in a region far smaller than any
uniform mesh spacing: for a 10.5 meV Dirac gap, the orbital Zeeman Hall derivative `meeo_orb` falls as
$1/N^2$ with the mesh and does not converge (ours). You can try WannierBerri's adaptive refinement
(`adpt_num_iter`) on the system that `to_wannierberri` returns, under three restrictions: one observable
per run, the full mesh, and no raw symmetry check. `compute_responses` omits adaptive refinement for two
reasons. First, WannierBerri places refined points according to the first observable and Fermi energy in
the batch, which couples results across observables and energies (on RuO₂, $\sigma_{xz}$ shifts between
`+25.4`, `+27.6`, and `+28.8` S/cm across three runs that differ only in which other observables are
requested alongside `ahc`). Second, adaptive refinement breaks the point-group symmetry of the mesh, so
the raw symmetry check fails and the full-mesh and irreducible-wedge sums disagree (`+25.4` against
`+18.4` S/cm) (ours). Because neither adaptive refinement nor a uniform mesh has converged the Dirac
case, treat any number from this recipe as exploratory.

Run this recipe inside a temporary folder so that WannierBerri's output files do not clutter your working
directory; we do not execute this block during the documentation build.

```text
import os, tempfile
a = 2.5
hbn = sr.prepare_crystal_from_arrays([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]],
                                     [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]], ["B", "N"])
dirac = sr.build_model(hbn, {"B": ["pz"], "N": ["pz"]}, max_shell=2)
p = {"e1": 0.00525, "e2": -0.00525, "t1": -2.7}             # 10.5 meV gap at K
here = os.getcwd()
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    try:
        import wannierberri as wb
        system = sr.to_wannierberri(dirac, p, two_d=True)
        for n_iter in (0, 10, 40):
            calc = {"meeo_orb": wb.calculators.static.AHC_Zeeman_orb(
                Efermi=np.linspace(0.0, 0.04, 9), kwargs_formula={"external_terms": False})}
            out = wb.run(system, wb.Grid(system, NK=(48, 48, 1)), calc, adpt_num_iter=n_iter,
                         use_irred_kpt=False, symmetrize=False, parallel=False)
            print(n_iter, out.results["meeo_orb"].data[:, 2, 2])
    finally:
        os.chdir(here)
```

- `out.results[...].data` is in WannierBerri's units, without the 2D sheet factor of `compute_responses`
  ([Conventions](#reference-conventions)). Compare runs with each other, not with `compute_responses`.

## 5. Inspect real-space hopping decay before truncating a `WannierModel`

Before fitting a `WannierModel` to a truncated `TBModel` (step 6 of
[How to load a Wannier90 model](#how-to-load-a-wannier90-model)), inspect the real-space decay of
$|H(\mathbf R)|$ through the public `to_wannierberri` bridge:

```python
sys = sr.to_wannierberri(taas)
R = sys.rvec.iRvec
H_R = sys.get_R_mat("Ham")
R_dist = np.linalg.norm(R @ taas.lattice, axis=1)
far = R_dist > 6.5
print(f"TaAs: {len(R)} R-vectors, max |H(R)| beyond 6.5 A = {np.max(np.abs(H_R[far])):.3f} eV")
```

- Using `sys = sr.to_wannierberri(wm); R = sys.rvec.iRvec; H_R = sys.get_R_mat("Ham")` avoids private
  attributes and tells you immediately whether a 5–7 Å `TBModel` cutoff drops significant hoppings.

## 6. Compare with the validation cases

Find in [Validation cases](#reference-validation-cases) the cases that use the same stages and the same
kind of model as your result. A response that rests on a stage without a passing case has no comparison
behind it.
