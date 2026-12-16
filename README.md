# `symresp` 1.1.0

[![CI](https://github.com/HarryLuoo/symresp/actions/workflows/ci.yml/badge.svg)](https://github.com/HarryLuoo/symresp/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

From a magnetic crystal structure to symmetry-verified linear-response tensors—across tight-binding, free hopping matrices, and first-principles Wannier90 models. `symresp` connects `spglib`, `MagneticTB`, and `WannierBerri 26.11` to evaluate **18 static observables** (`compute_responses`) and **6 finite-broadening Kubo–Středa conductivities** (`kubo_streda`) against **19 magnetic-symmetry tensor constraints**.

![Four-stage symresp workflow](docs/assets/fig1_pipeline.png)
*Four-stage workflow: magnetic crystal idealization (`spglib`), magnetic-point-group tensor screening, model construction (`TBModel`, `WannierModel`, or free hopping arrays), and symmetry-verified linear-response integration (`WannierBerri 26.11` / Kubo–Středa).*

## Why `symresp`?

Transport and optical pipelines usually fail silently at four seams between crystallography, tight-binding, and Brillouin-zone integration. `symresp` seals all four:

- **Frame-preserving symmetric metric deformation:** `prepare_crystal` and `prepare_crystal_from_arrays` idealize atomic positions, moments, and lattice metrics onto exact magnetic symmetry while preserving the caller's Cartesian cell frame (reporting `max_pos_shift`, `max_moment_shift`, and `max_metric_strain`), so tensor components never silently rotate into a different axis system.
- **Convention-I Bloch phase everywhere:** `TBModel.hamiltonian_k`, `WannierModel.hamiltonian_k`, `WannierModel.project_eigenpairs`, `fit_eigenpairs`, and `to_wannierberri` enforce $H_{mn}(\mathbf{k}) = \sum_{\mathbf{R}} H_{mn}(\mathbf{R}) e^{2\pi i \mathbf{k}\cdot(\mathbf{R}+\boldsymbol{\tau}_n-\boldsymbol{\tau}_m)}$ with Convention-I position diagonal $\mathbf{A}_{mm}(\mathbf{0}) = \mathbf{0}$, preventing gauge-dependent Berry-curvature corruption.
- **Explicit spinor ordering:** `load_wannier90` and `WannierModel` require `spin_order` (`"interlaced"`, `"blocked"`, `"spn"`, or `"spinless"`) and never guess it; ab-initio `.spn` matrices are preserved automatically when loaded, and synthetic Pauli spin matrices check Wannier-centre pairing within $0.05\text{ Å}$.
- **Unified 2D, broadening, symmetry, and hotspot audits:** `compute_responses` and `kubo_streda` verify closed $\mathbf{k}$-meshes, warn on band-crossing hotspots and under-broadened Fermi surfaces, apply exact interlayer thickness scaling for `two_d=True`, and record raw symmetry violations against the magnetic point group on every full-mesh run.

## Quickstart — 3 Calls from Crystal to Response

```python
import symresp as sr

# 1. Crystal structure & magnetic space group (altermagnetic RuO2, MAGNDATA 0.607, Néel || c)
crystal = sr.prepare_crystal("tests/fixtures/symresp-runs/structures/RuO2_MAGNDATA-0.607.mcif")

# 2. Symmetry-constrained tight-binding model (Ru d_xy, 3 neighbor shells)
model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)

# 3. Symmetry-checked linear response tensors
params = dict(e1=0.2, e2=-0.25, t1=0.35, t2=0.1, r1=0.2, r2=0.1, r3=0.1, r4=0.1)
res = sr.compute_responses(
    model, params, observables=("ahc", "shc", "drude"),
    efermi=0.0, nk=(32, 32, 32), kshift=(0.5, 0.5, 0.5), eta_ev=0.05,
)

print("AHC max (symmetry-forbidden):", abs(res.values["ahc"]).max())  # 0.0 S/cm
print("SHC_xz^y:", res.values["shc"][0, 0, 2, 1])                     # +531.1 (hbar/e) S/cm
print("Drude_xx:", res.values["drude"][0, 0, 0])                      #  648.8 S/cm
```

<details>
<summary><b>Alternate entry paths: First-principles Wannier90 &amp; Free hopping matrix / spinless models</b></summary>

### First-principles Wannier90 (`load_wannier90`)

Supports `format="auto" | "w90" | "tb" | "hr"` (`.chk`/`.eig`/`.mmn`/`.spn`/`.uHu`/`.uIu`/`.sHu`/`.sIu`, `_tb.dat`, or `_hr.dat`/`.hr.dat.xz` + `_centres.xyz` + `.win`):

```python
import numpy as np
import symresp as sr

# bcc Fe (.chk/.eig/.mmn) in its exact DFT primitive Cartesian frame
a = 5.4235 * 0.529177210903
L = np.array([[a / 2, a / 2, a / 2], [-a / 2, a / 2, a / 2], [-a / 2, -a / 2, a / 2]])
fe_crystal = sr.prepare_crystal_from_arrays(L, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, -2.31]])
fe_model = sr.load_wannier90("path/to/Fe", fe_crystal, spin_order="interlaced")

res = sr.compute_responses(
    fe_model, observables=("ahc", "hall_vector"),
    efermi=17.6277, nk=(48, 48, 48), temp_k=300.0, external_terms=True,
)
print("band_symmetry_defect (eV):", fe_model.band_symmetry_defect)
print("Fe AHC_xy (S/cm):", res.values["ahc"][0, 0, 1])
```

### Free hopping matrix &amp; spinless models (`WannierModel.from_arrays`, `spinful=False`)

Construct a `WannierModel` directly from real-space hopping arrays (including abstract site labels via `check_elements=False`), or build a spinless symmetry-constrained `TBModel` with `sr.build_model(crystal, orbitals, spinful=False)`:

```python
import numpy as np
import symresp as sr

# Abstract-label lattice (e.g., spinless 2D toy model on a square cell)
crystal = sr.prepare_crystal_from_arrays(
    np.diag([4.0, 4.0, 15.0]),
    [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
    ["A", "B"],
    check_elements=False,
)

# Option A: spinless symmetry-constrained TBModel
tb_spinless = sr.build_model(crystal, {"A": ["s"], "B": ["s"]}, max_shell=2, spinful=False)

# Option B: free real-space hopping matrix H(R) directly as a WannierModel
iRvec = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
t_hop = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=complex)
H_R = np.array([np.diag([0.2, -0.2]), t_hop, t_hop.conj().T, t_hop, t_hop.conj().T])
wm = sr.WannierModel.from_arrays(
    crystal, iRvec, H_R, frac_centres=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
    spin_order="spinless",
)
res = sr.compute_responses(wm, observables=("dos", "drude"), efermi=0.0, nk=(32, 32, 1), two_d=True, eta_ev=0.05)
```

</details>

## Installation

`symresp` requires Python `>= 3.12`, `WannierBerri == 26.11`, and `MagneticTB` (tag `2.0.10`, commit `3575e8356af282c9d9447bfbf03e282ef3bac77d`; note the Python package reports version `0.1.0` at tag `2.0.10`):

```sh
# 1. Install MagneticTB 2.0.10 — prebuilt GitHub release wheels (macOS arm64, Linux x86_64, Windows x64; no Rust needed)
# Download the wheel matching your platform from https://github.com/zhangzeyingvv/MagneticTB/releases/tag/2.0.10
# Example (Linux x86_64):
pip install "https://github.com/zhangzeyingvv/MagneticTB/releases/download/2.0.10/magnetictb-0.1.0-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
# Source fallback (requires Rust toolchain):
# pip install "git+https://github.com/zhangzeyingvv/MagneticTB.git@3575e8356af282c9d9447bfbf03e282ef3bac77d#subdirectory=Python-Rust-Web/python"

# 2. Install symresp from the repository root (pins wannierberri==26.11)
pip install .
```

Tested reference stack: Python 3.12, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `spglib 2.7.0`, `pymatgen 2026.10.24`, `wannierberri 26.11`, `magnetictb 0.1.0` (tag `2.0.10`).

## Public API at a Glance

Only the 29 names in `symresp.__all__` are public API (16 functions, 7 classes, and 6 observable/registry constants); internal modules such as `symresp.wb_bridge` or `symresp.native_engine` may change without notice. Every public function and class carries a full docstring and runnable reference page in [docs/symresp-docs.html](docs/symresp-docs.html).

| Stage | Function | Key parameters &amp; role |
|---|---|---|
| **Crystal** | `prepare_crystal` | `(path, *, symprec=1e-3, mag_symprec=1e-2, metric_tol=1e-3)` — read `.mcif`, `.cif`, or VASP `POSCAR`/`CONTCAR`, find BNS magnetic space group, idealize in-frame (`PreparedCrystal`). |
| | `prepare_crystal_from_arrays` | `(lattice, frac_coords, species, cart_moments=None, *, symprec=1e-3, mag_symprec=1e-2, metric_tol=1e-3, check_elements=True)` — build `PreparedCrystal` from arrays in a DFT or custom frame (set `check_elements=False` for abstract labels). |
| **Symmetry pre-check** | `allowed_tensors` | `(crystal, observables=None)` — magnetic-point-group `TensorConstraint` dict for all or selected observables. |
| | `tensor_constraint` | `(crystal, spec_or_name=None, *, rank=None, axial=None, t_odd=None, intrinsic="none")` — Neumann projector, orthonormal basis, `n_free`, and `allowed_components`. |
| | `resolve_tensor_spec` | `(spec_or_name=None, *, rank=None, axial=None, t_odd=None, intrinsic="none")` — resolve a registry name or custom symmetry character into a `TensorSpec`. |
| | `project_tensor` | `(crystal, tensor, spec_or_name=None, ...)` — project a computed tensor onto the magnetic-point-group allowed subspace. |
| | `symmetry_violation` | `(crystal, tensor, spec_or_name=None, *, atol=1e-12, ...)` — measure raw absolute and relative deviation from the allowed subspace. |
| **Model** | `build_model` | `(crystal, orbitals, *, max_shell=None, max_dist=None, spinful=True)` — symmetry-constrained `TBModel` via `MagneticTB` (spinful by default, or `spinful=False`; shell cutoff or physical distance in Å). |
| | `load_wannier90` | `(seed_or_path, crystal, *, spin_order, format="auto", skip=(), max_band_defect_ev=None, lattice_atol=1e-3, hermitize_tol=1e-5)` — load `w90`, `tb`, or `hr` Wannier90 models into a checked `WannierModel` (or build from hopping arrays with `WannierModel.from_arrays`). |
| **Fitting** | `fit_eigenpairs` | `(model, kpoints_frac, ref_bands, ref_vectors, *, band_indices=None, energy_window=None, weights=None, model_band_indices=None)` — single global linear QR+SVD solve (pair with `WannierModel.project_eigenpairs` on projection-gauge Wannier90 runs). |
| | `fit_bands` | `(model, kpoints_frac, ref_bands, init_params, *, band_indices=None, energy_window=None, weights=None, max_iter=100, tol=1e-8, model_band_indices=None)` — energy-only nonlinear least-squares fit via `MagneticTB.fittingTB`. |
| | `fit_bands_traces` | `(model, kpoints_frac, ref_bands, init_params, ref_weights, weight_ops, *, ..., degen_thresh=0.03)` — fit energies together with gauge-invariant cluster traces of Hermitian operators (e.g., site-resolved spin $P_{\text{site}}\otimes\boldsymbol{\sigma}$). |
| **Export &amp; Bridge** | `export_wannier90` | `(model, params, seed_path, *, digits=16)` — write Convention-I `_hr.dat` and `_centres.xyz` files from a `TBModel`. |
| | `to_wannierberri` | `(model, params=None, *, two_d=False, hermitize_tol=1e-10)` — build a `WannierBerri` `System_R` carrying the crystal's magnetic point group. |
| **Responses** | `compute_responses` | `(model, params=None, observables=DEFAULT_OBSERVABLES, *, efermi=0.0, nk=(8,8,8), kshift=(0,0,0), temp_k=0.0, eta_ev=0.0, tau_fs=1.0, degen_thresh=1e-6, symmetry="auto", use_irred_kpt=False, two_d=False, external_terms=False, spin_current_type="simple", ...)` — evaluate 18 static observables (`ResponseResult`). |
| | `kubo_streda` | `(model, params=None, observables=KUBO_STREDA_OBSERVABLES, *, efermi=0.0, nk=(8,8,8), kshift=(0,0,0), eta_ev=0.01, temp_k=0.0, two_d=False, include_fermi_sea=False, symmetry="auto", ...)` — finite-broadening Kubo–Středa evaluation of 6 conductivities (`dos`, `drude`, `ahc`, `hall_vector`, `shc`, `spin_drude`). |

## Validation & Choosing the Right Route

### Verified benchmarks

- **All 32 magnetic Laue classes:** Tensor projectors across 32 experimental MAGNDATA `.mcif` structures match Seemann et al.'s $\mathcal{T}$-even and $\mathcal{T}$-odd charge/spin constraints to $\le 6\times 10^{-13}$ (30 of 32 to $\le 2\times 10^{-15}$).
- **First-principles `postw90.x` & WannierBerri:** bcc Fe AHC agrees with `postw90.x` to $0.01\%\text{–}0.03\%$ with matching sign across $8^3\text{–}48^3$ meshes; fcc Pt `simple`/`qiao`/`ryoo` SHC and chiral Te `gme_orb`/`gme_spin`/`drude`/`dos` match direct WannierBerri 26.11 ($\le 3\times 10^{-6}$ on Pt, $\le 3\times 10^{-14}$ on Te).
- **Independent Kubo & eigenpair fitting:** `kubo_streda` matches an independent NumPy Kubo–Středa solver to $2\times 10^{-7}$; `fit_eigenpairs` recovers Roig et al.'s 9-shell $\text{RuO}_2$ Hamiltonian to $4\times 10^{-15}$.

### Compact `TBModel` vs. Direct `WannierModel`

Before fitting a DFT Wannier90 model to a truncated `TBModel`, run three quick checks: (1) *orbital mixing near $E_F$*, (2) *hopping decay $|H(\mathbf{R})|$* beyond $5\text{–}7\text{ Å}$ via `sys = sr.to_wannierberri(wm); R = sys.rvec.iRvec; H_R = sys.get_R_mat("Ham")`, and (3) *external-term sensitivity* (`external_terms=True` with `.mmn`/`.uHu`/`.spn`):

- **Use compact `TBModel`** when low-energy bands live in a small orbital manifold with short-range hoppings—e.g., `fcc Pt`, monolayer `2H-MoS2`, minimal `RuO2` (or boundary materials like `bcc Fe` and `Co3Sn2S2` when targeting bands or AHC only).
- **Use direct `WannierModel`** for `.uHu`-dominated observables (`bcc Fe` `morb`), long-range hoppings (`Co3Sn2S2` beyond $7\text{ Å}$), or large multi-atom Weyl semimetals (`TaAs`, `Td-WTe2`), where calling `load_wannier90` directly is faster and more accurate than fitting hundreds of parameters.

### Four habits for reliable numbers

1. **Sweep `symprec` on relaxed or measured cells** and report the tolerance alongside the BNS magnetic space group.
2. **Inspect `band_symmetry_defect` and raw `symmetry_violations`** before trusting symmetry-projected responses.
3. **Fit magnetic models with operator traces (`fit_bands_traces`)**, not energies alone—site-resolved spin $P_{\text{site}}\otimes\boldsymbol{\sigma}$ fixes the magnetic domain where energy-only fits stay trapped in a time-reversed minimum.
4. **Confirm production numbers on a shifted full mesh** (`kshift=(0.5, 0.5, 0.5)`, `use_irred_kpt=False`) and re-run at $\sim 1.5\times$ `nk`—one mesh cannot prove convergence, and unshifted grids can land on band-crossing hotspots.

## 19-Observable Convention Card (`TENSOR_REGISTRY`)

Charge is $-e$ ($e > 0$), Bloch Convention I uses $e^{+2\pi i \mathbf{k}\cdot(\mathbf{R} + \boldsymbol{\tau}_n - \boldsymbol{\tau}_m)}$, $\Omega_{ij} = -2\operatorname{Im} Q_{ij}$, $\sigma_{ij} = \epsilon_{ijk} O_k$ (so $\sigma_{xz} = -O_y$), and `two_d=True` multiplies bulk intensive quantities by $h_z \times \text{SCALE\_2D}$ ($h_z = |\det L|/|\mathbf{a}_1 \times \mathbf{a}_2|$ in Å: $10^{-8}$ for conductivities/Zeeman Hall, $1.0$ for `bcd`/`quantum_metric*`, $10^{-10}$ for `gme_*`, and $1.0$ unscaled for per-cell quantities).

| Observable | Rank | Axial | T-odd | Intrinsic | Regime (`fder`) | 3D Unit | 2D Unit | Notes |
|---|---:|---|---|---|---|---|---|---|
| `dos` | 0 | No | No | none | surface (1) | `1/(eV*cell)` | `1/(eV*cell)` | Density of states per cell |
| `electrons` | 0 | No | No | none | sea (0) | `1/cell` | `1/cell` | Integrated state count (CumDOS) |
| `polarization` | 1 | No | No | none | constraint only | `e*Ang/cell` | `e*Ang/cell` | Symmetry constraint only (not evaluable) |
| `spin` | 1 | Yes | Yes | none | sea (0) | `1/cell` | `1/cell` | Pauli $\langle\sigma_a\rangle$ per cell (not $\mu_B$) |
| `morb` | 1 | Yes | Yes | none | sea (0) | `mu_B/cell` | `mu_B/cell` | Xiao–Shi–Niu orbital magnetization (`ext`: `.uHu`+`.mmn`) |
| `hall_vector` | 1 | Yes | Yes | none | sea (0) | `S/cm` | `S` | $O_k = \epsilon_{ijk}\sigma_{ij}/2$ (`ext`: `AA`) |
| `ahc` | 2 | No | Yes | antisym | sea (0) | `S/cm` | `S` | $\sigma_{ab} = \epsilon_{abk} O_k$ (`ext`: `AA`) |
| `drude` | 2 | No | No | sym | surface (1) | `S/cm` | `S` | Symmetric conductivity (`tau = tau_fs` or Kubo `eta_ev`) |
| `shc` | 3 | Yes | No | none | sea (0) | `(hbar/e) S/cm` | `(hbar/e) S` | `[current_dir, e_field_dir, spin_pol]` (`simple`/`qiao`/`ryoo`) |
| `spin_drude` | 3 | Yes | Yes | none | surface (1) | `(hbar/e) S/cm` | `(hbar/e) S` | `[current_dir, e_field_dir, spin_pol]` (`simple`/`qiao`/`ryoo`) |
| `bcd` | 2 | Yes | No | none | surface (1) | `1` | `Ang` | `[vel, Omega]` Berry curvature dipole (`ext`: `AA`) |
| `gme_orb` | 2 | Yes | No | none | surface (1) | `A` | `A*m` | $\langle v_a m_b^{\text{orb}}\rangle$ (`ext`: `.uHu`+`.mmn`; see `.uHu` note below) |
| `gme_spin` | 2 | Yes | No | none | surface (1) | `A` | `A*m` | $\langle v_a s_b\rangle$ |
| `meeo_orb` | 2 | No | No | none | surface (1) | `S/(cm*T)` | `S/T` | Fixed-projector FS orbital Zeeman Hall derivative (`ext`: `.uHu`+`.mmn`; see note below) |
| `meeo_spin` | 2 | No | No | none | surface (1) | `S/(cm*T)` | `S/T` | FS spin Zeeman Hall derivative (`ext`: `AA`) |
| `lfahe_spin_fsea` | 2 | No | No | none | sea (0) | `S/(cm*T)` | `S/T` | Fermi-sea spin Zeeman Hall derivative (`ext`: `AA`) |
| `lfahe_spin` | 2 | No | No | none | sea + surface | `S/(cm*T)` | `S/T` | `meeo_spin` (surface) + `lfahe_spin_fsea` (sea) (`ext`: `AA`) |
| `quantum_metric` | 2 | No | No | sym | surface (1) | `1/(eV*Ang)` | `1/eV` | FS band-resolved quantum metric (`ext`: `.uIu`+`.mmn`) |
| `quantum_metric_sea` | 2 | No | No | sym | sea (0) | `1/Ang` | `1` | Occupied-subspace Fermi-sea metric (`ext`: `.uIu`+`.mmn`) |

<details>
<summary><b>Operational limits &amp; detailed recipes</b></summary>

- **`kubo_streda` scope:** Evaluates `dos`, `drude`, `ahc`, `hall_vector`, `shc`, and `spin_drude` under a constant scalar retarded self-energy $-i\,\eta_{\text{eV}}$ with bare velocity and spin vertices (no vertex corrections, no skew scattering or side jump). On `WannierModel`, `kubo_streda` uses the internal real-space `Ham(R)` and `SS(R)` matrices only (`external_terms=False` limit).
- **`qiao` and `ryoo` spin currents:** Delegated directly to WannierBerri 26.11 (`SpinOmega` / `SpinVelVel`) and fail closed with `ValueError` unless `WannierModel` has `external_terms=True`, ab-initio `.spn` provenance (loaded automatically by `load_wannier90(..., format="w90")` when `<seed>.spn` is present, or `WannierModel(..., spin_order="spn")`), and the required matrices (`qiao`: `AA, SS, SH, SR, SHR` from `.spn`+`.mmn`+`.eig`; `ryoo`: `AA, SS, SH, SA, SHA` from `.spn`+`.sHu`+`.sIu`+`.mmn`+`.eig`).
- **Orbital Edelstein & Zeeman `.uHu` note:** With `external_terms=True`, `gme_orb` and `meeo_orb` use WannierBerri's Fermi-surface formula, which can differ from WannierBerri's Fermi-sea `GME_orb_FermiSea` on `.uHu` models; check magnitudes independently when `.uHu` terms dominate.
- **Kramers conical Zeeman boundary:** `lfahe_spin` sums `meeo_spin` (Fermi surface) and `lfahe_spin_fsea` (Fermi sea). In $\mathcal{PT}$-symmetric Kramers-degenerate antiferromagnets (such as `CuMnAs`), a Zeeman field splits Kramers pairs linearly in $|\mathbf{B}|$ (conical splitting), making the $\mathbf{B}\to 0$ derivative non-analytic at $\mathbf{B} = 0$ whenever `degen_thresh` merges the Kramers pair.
- **Irreducible $\mathbf{k}$-wedge, hotspots & broadening audits:** On full grids (`use_irred_kpt=False`), `symmetry="auto"` resolves to `"enforce"` on `TBModel` and `"project"` on `WannierModel`, while `"raw"` skips mesh-closure and projection. Passing `use_irred_kpt=True` (requires `kshift=(0, 0, 0)` and `symmetry` in `"auto"`/`"project"`) integrates on the irreducible wedge with commuting FFT tiles, sets `symmetry_violations=None`, and emits a `UserWarning` on `WannierModel` because it skips full-grid covariance checks; confirm publication numbers on a shifted full mesh. Hotspot warnings fire per symmetry-allowed observable when fewer than $g + 1$ $\mathbf{k}$-points carry $\ge 50\%$ of the peak contribution and exceed $50\%$ of total $|T|$; full grids of $\ge 100\,000$ points warn when prime dimensions defeat FFT tiling (use `100` instead of `101`); and Fermi-surface observables warn when effective broadening falls below $0.2\,\Delta E_k$. Static broadening in `compute_responses` is set by `(temp_k, eta_ev)` (`broadening` reports `'gaussian'` when `eta_ev > 0`, `'fermi'` when `eta_ev == 0`, and `'lorentzian'` in `kubo_streda`).
- **Degeneracy floor:** `compute_responses` runs on WannierBerri 26.11 and requires `degen_thresh >= 1e-7` eV (`data_K.py:338` inverse-gap cutoff).
- **`symprec` tolerance sweep recipe** (e.g., relaxed `TaIrTe4` snapping `6.19 -> 11.51` at `1e-3` Å):
  ```python
  for tol in (1e-2, 1e-3, 1e-4, 1e-5):
      cr = sr.prepare_crystal("structure.cif", symprec=tol)
      print(tol, cr.bns, cr.max_pos_shift, sr.allowed_tensors(cr, ["bcd"])["bcd"].n_free)
  ```
- **Thread-safety note (`wb_context`):** All `wannierberri` imports and calls run inside `wb_context()`, which acquires a reentrant lock (`_WB_LOCK`) and temporarily calls `os.chdir` into a private `TemporaryDirectory` so `wannierberri.{log,out}` never pollute the caller's working directory. The lock serializes cooperating `symresp` calls, but does **not** isolate unrelated threads performing relative-path filesystem I/O while a `symresp` call is active.

</details>

## Paper, Documentation, Maintenance & Credits

- **Paper:** Read [docs/symresp_paper.pdf](docs/symresp_paper.pdf) (*From Crystal Symmetry to Linear Response: Tight-Binding and Wannier Pathways in `symresp`*) for the mathematical formulation, six-material benchmark study, and verified end-to-end appendix scripts.
- **Documentation:** Open [docs/symresp-docs.html](docs/symresp-docs.html) for the interactive map, step-by-step $\text{RuO}_2$ tutorial, how-to guides, and executed API reference.
- **Maintenance:** See [MAINTAINING.md](MAINTAINING.md) for dependency pinning policy, active upstream workarounds, and the release checklist.
- **Built on:** [`spglib`](https://spglib.readthedocs.io/), [`MagneticTB`](https://github.com/zhangzeyingvv/MagneticTB), [`Wannier90`](https://wannier.org/), and [`WannierBerri`](https://wannier-berri.org/).
- **License:** [MIT](LICENSE).
