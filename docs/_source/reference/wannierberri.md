# WannierBerri

WannierBerri reads Wannier90 models and sums Berry-curvature, orbital-moment, spin and conductivity
formulas over a $\mathbf k$ mesh with FFT interpolation; symresp evaluates every static response through
it while controlling the thermal weights, sign conventions, and symmetry checks itself.

- **Version.** 26.11, the minimum version required by `pyproject.toml`; `compute_responses` relies on
  its internals (`data_K`, the formula classes) and is tested with this version only.
- **Where.** The Python package `wannierberri`, installed with symresp.
- **Called by.** `load_wannier90` (`WannierData` and `System_R.from_wannierdata` with a serial `.mmn`
  reader and automatic `.spn` `SS` preservation, `from_tb_dat` and `from_hr_file`), `to_wannierberri`,
  which returns a `System_R`, and `compute_responses`, which runs `wannierberri.run` with a calculator
  of its own. `kubo_streda` does not call it.
- **Documents.** The docstrings and source of WannierBerri 26.11, cited as (WannierBerri, "module or
  class").

## Physics

For each observable, `compute_responses` passes WannierBerri one calculator,
`ExactThermalStaticCalculator`, which takes WannierBerri's gauge-covariant matrix formula (for example
`Omega` for the Berry curvature) and forms, at each $\mathbf k$, the trace over each cluster
$\mathcal C$ of degenerate states,

$$T(\mu)=\frac{c}{N_{\mathbf k}V}\sum_{\mathbf k}\sum_{\mathcal C}w\big(\bar E_{\mathcal C}-\mu\big)\,
\mathrm{Tr}_{\mathcal C}\,F(\mathbf k),$$

with $w$ the exact Fermi–Dirac occupation $f$ or its derivative $-\partial f/\partial E$ at the mean
energy $\bar E_{\mathcal C}$ of the cluster, $c$ the unit constant of the observable and $V$ the cell
volume. WannierBerri's own calculators instead bin states onto the `Efermi` grid and apply energy
smoothing (WannierBerri, `calculators.static.StaticCalculator`).

## Parameters

What symresp sets when it calls WannierBerri, and what it leaves to WannierBerri:

| quantity | symresp | WannierBerri default |
|---|---|---|
| thermal weights | Fermi–Dirac $f$ or $-\partial f/\partial E$ (`temp_k > 0, eta_ev = 0`), Gaussian of width `eta_ev` (`temp_k = 0, eta_ev > 0`), their numerical-quadrature convolution (`temp_k > 0, eta_ev > 0`), or a step (`temp_k = eta_ev = 0`), at each cluster's mean energy | energy bins with smoothing |
| `degen_thresh` | `degen_thresh` of `compute_responses`, at least $10^{-7}$ eV: WannierBerri drops $1/(E_i-E_j)$ below $10^{-7}$ eV (`data_K.py`, line 338), so a smaller threshold would split clusters whose inverse gaps it has already zeroed | $10^{-4}$ eV |
| spin matrix `SS` | when `load_wannier90(..., format="w90")` loads `SEED.spn` (`"spn"` not in `skip`, `spin_order != "spinless"`), the ab-initio `.spn` `SS` is preserved automatically even under `"interlaced"` or `"blocked"`; Pauli `SS` is synthesized only when `.spn` is absent | caller calls `set_spin_*` manually |
| sign of `meeo_orb` | the opposite sign of WannierBerri's `AHC_Zeeman_orb` constant, with the orbital moment $H-\bar E\,\Omega$ (`native_engine.py`, `OBSERVABLE_KERNELS`) | `+fac_orb_Z * factor_ahc` (WannierBerri, `AHC_Zeeman_orb`) |
| mesh | `nk` split into FFT tiles `NKFFT` and divisions `NKdiv` (filtered for point-group closure and $FG=GF$ commutation when `use_irred_kpt=True`); `kshift` moves every point by a fraction of a step on the full mesh | `NK` alone, unshifted |
| symmetry | the magnetic point group of the `PreparedCrystal` as the system's `pointgroup`; controlled by `symmetry` (`"auto"`, `"enforce"`, `"project"`, or `"raw"`) and `use_irred_kpt=False` default (raw tensors measured on the full mesh before Neumann projection) | the symmetry the user gives |
| working folder | a private temporary folder, entered under a lock (`wb_context`), so `wannierberri.out` and logs never land in the caller's folder | the current folder |

`wb_context` switches the working folder of the whole process while it holds the lock. The lock
serializes calls of symresp; another thread that reads or writes files by relative path during such a
call sees the temporary folder.

## Returns

`wannierberri.run` returns a result per calculator; symresp converts each to the units of
[Conventions](#reference-conventions), assembles the tensors and measures their raw symmetry violation.
`to_wannierberri` returns the `System_R` itself, for calculations that symresp does not offer.

## Example

Compare WannierBerri's built-in `AHC` calculator against `compute_responses` on the tutorial's RuO₂
model over the same unshifted $24^3$ mesh at zero temperature. We run `wb.run` inside a temporary folder
because WannierBerri writes log and output files into the current working directory (`compute_responses`
manages its own temporary folder).

```python
import os
import tempfile

ours = sr.compute_responses(md, values, ("ahc",), efermi=0.0, nk=(24, 24, 24), temp_k=0.0).values["ahc"][0, 0, 2]
here = os.getcwd()
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    try:
        import wannierberri as wb
        system = sr.to_wannierberri(md, values)
        out = wb.run(system, wb.Grid(system, NK=(24, 24, 24)),
                     {"ahc": wb.calculators.static.AHC(Efermi=np.array([0.0]))},
                     use_irred_kpt=False, symmetrize=False, parallel=False, print_progress_step_time=1e9)
        h_wb = out.results["ahc"].data[0]
    finally:
        os.chdir(here)
print(f"WannierBerri: Hall vector {h_wb.round(2)} S/m")
print(f"sigma_xz = -h_y / 100 = {-h_wb[1] / 100:.6f} S/cm; compute_responses: {ours:.6f} S/cm")
```

- WannierBerri returns the Hall vector $\mathbf h$, with $\sigma_{ab}=\epsilon_{abc}h_c$, in S/m.
  $\sigma_{xz}=-h_y$, and 100 S/m is 1 S/cm.
- The two values agree to the printed digits: at zero temperature the exact weights and the bins give the
  same step.

## Check

| case | what must agree | status |
|---|---|---|
| the RuO₂ model of the tutorial, the Example above | $\sigma_{xz}$ of WannierBerri's `AHC` and of `compute_responses` | done: equal to 6 digits (ours) |

## Limits

- `compute_responses` has no adaptive refinement; WannierBerri's `adpt_num_iter` is an exploratory recipe
  ([How to check a result](#how-to-check-a-result), step 4).
- symresp checks nothing that you compute yourself with the `System_R` of `to_wannierberri`.
- A WannierBerri release other than 26.11 can change the internals that `compute_responses` uses; pin the
  version.
