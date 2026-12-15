# `symresp` 1.0.1

`symresp` connects magnetic crystal symmetry (`spglib`, `MagneticTB`) and DFT `Wannier90` models (`WannierBerri 26.11`) to symmetry-checked, signed linear response tensors across 18 static observables (`compute_responses`) and 6 finite-broadening conductivities (`kubo_streda`).

Only the 29 names in `symresp.__all__` are public API; module paths such as `symresp.native_engine` or `symresp.wb_bridge` are internal and may change. Every public function and class carries a docstring with its physics, parameters, a runnable example, a check and its limits.

## Installation

`symresp` requires Python `>= 3.12`, `WannierBerri == 26.11`, and `MagneticTB` (tag `2.0.10`, revision `3575e8356af282c9d9447bfbf03e282ef3bac77d`; note the Python package reports version `0.1.0` even at tag `2.0.10`):

```sh
# 1. Install MagneticTB 2.0.10 — prebuilt GitHub release wheels (macOS arm64, Linux x86_64, Windows x64; no Rust required)
# See https://github.com/zhangzeyingvv/MagneticTB/releases/tag/2.0.10 (or Python-Rust-Web/README.md) for the exact wheel URL for your platform.
# Source fallback (requires Rust toolchain):
pip install "git+https://github.com/zhangzeyingvv/MagneticTB.git@3575e8356af282c9d9447bfbf03e282ef3bac77d#subdirectory=Python-Rust-Web/python"

# 2. Install symresp from the repository root (pins wannierberri==26.11)
pip install .
```

Tested reference stack: Python 3.12, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `spglib 2.7.0`, `pymatgen 2026.10.24`, `wannierberri 26.11`, `magnetictb 0.1.0` (tag `2.0.10`).

## Quickstart 1 — Symmetry-Constrained Tight-Binding (`TBModel`)

```python
import numpy as np
import symresp as sr

crystal = sr.prepare_crystal_from_arrays(lattice, frac_coords, species, cart_moments)  # or prepare_crystal(path)
model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=9)                          # or max_dist=7.1 (in Angstrom)

# Parameters from a published or downfolded Wannier model: one linear solve, no starting values
wm = sr.load_wannier90("RuO2_roig_Jx_hr.dat", crystal, spin_order="interlaced")
k = np.random.default_rng(0).random((16, 3))
E, U = np.linalg.eigh(wm.hamiltonian_k(k))              # Convention I, pure NumPy (or wm.project_eigenpairs(model, k))
fit = sr.fit_eigenpairs(model, k, E, np.swapaxes(U, 1, 2))

res = sr.compute_responses(model, fit.params, ("ahc", "shc", "drude", "meeo_spin"),
                           efermi=0.0, nk=(48, 48, 48), kshift=(0.5, 0.5, 0.5), temp_k=116.0)
print("AHC_xz (S/cm):", res.values["ahc"][0, 0, 2])
```

`prepare_crystal` accepts `.cif` (nonmagnetic, zero magnetic moments), MAGNDATA `.mcif` (strict required-tag validation), and nonmagnetic VASP `POSCAR`/`CONTCAR`/`.vasp`/`.poscar` files, preserving the file's reconstructed cell frame (`mtb_lattice=None` when some symmetry rotation in the Cartesian frame has an entry outside `{0, ±1/2, ±1, ±√3/2}`, e.g. tetragonal at 15°/30°/60° or hexagonal at 15°/45° — a 45° tetragonal frame is supported; `mtb_lattice=None` works directly for `allowed_tensors` and `load_wannier90`, while `build_model` requires non-None `mtb_lattice`). To supply a separately oriented DFT Cartesian frame or custom magnetic moments (e.g., DFT primitive BCC `Fe`), use `prepare_crystal_from_arrays(lattice, frac_coords, species, cart_moments=...)`.

## Quickstart 2 — Real DFT `Wannier90` Models (`WannierModel` & `load_wannier90`)

```python
import numpy as np
import symresp as sr

# Example 1: bcc Fe (.chk/.eig/.mmn) in its exact DFT primitive Cartesian frame
a = 5.4235 * 0.529177210903
L = np.array([[a/2, a/2, a/2], [-a/2, a/2, a/2], [-a/2, -a/2, a/2]])
fe_crystal = sr.prepare_crystal_from_arrays(L, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, -2.31]])
fe_model = sr.load_wannier90("path/to/Fe", fe_crystal, spin_order="interlaced")

res = sr.compute_responses(
    fe_model,
    observables=("ahc", "hall_vector"),
    efermi=17.6277,
    nk=(48, 48, 48),
    temp_k=300.0,
    external_terms=True,
)
print("band_symmetry_defect (eV):", fe_model.band_symmetry_defect)
print("Fe AHC_xy (S/cm):", res.values["ahc"][0, 0, 1])

# Example 2: TaAs (_hr.dat.xz + _centres.xyz + .win, QE SOC interlaced spin order)
taas_model = sr.load_wannier90("path/to/TaAs_hr.dat.xz", taas_crystal, spin_order="interlaced")
```

Supported `load_wannier90` routes (`format="auto" | "w90" | "tb" | "hr"`):
- **`w90`** (`.chk` + `.eig` + optional `.mmn`, `.spn`, `.uHu`, `.uIu`, `.sHu`, `.sIu`)
- **`tb`** (`_tb.dat`, loads `Ham` + `AA`)
- **`hr`** (`_hr.dat` or `_hr.dat.xz` + `_centres.xyz` + optional `.win`, internal terms only)

`spin_order` (`"interlaced" | "blocked" | "spn" | "spinless"`) is always required explicitly and never guessed; when `format="w90"` loads `<seed>.spn` (`"spn"` not in `skip`, `spin_order != "spinless"`), `WannierModel` preserves the ab-initio `.spn` `SS` matrix automatically even when `spin_order` is `"interlaced"` or `"blocked"`. `WannierModel.hamiltonian_k(k)` returns the Convention-I Bloch Hamiltonian `sum_R H(R) exp(2πi k·(R + τ_n − τ_m))` in pure NumPy (`(3,)` → `(n, n)`, `(nk, 3)` → `(nk, n, n)`); a `System_R` whose `num_wann` is a 0-D integer array (`System_R.from_npz`) is accepted.

In `compute_responses` and `kubo_streda`, `symmetry` (`"auto" | "enforce" | "project" | "raw"`) and `use_irred_kpt: bool = False` (`compute_responses` only) control symmetry checking and projection: on full grids (`use_irred_kpt=False`, the default), `"auto"` resolves to `"enforce"` on `TBModel` (raising if a raw violation exceeds `symmetry_atol`) and `"project"` on `WannierModel` (populating `symmetry_violations` without raising and projecting onto allowed tensors), while `"raw"` skips mesh-closure and returns unprojected tensors. Passing `use_irred_kpt=True` (requires `kshift=(0, 0, 0)` and `symmetry` in `"auto"`/`"project"`) integrates on the irreducible k-wedge with commuting FFT tile speedup (`symmetry_violations` set to `None`, emitting a `UserWarning` on `WannierModel`). Static broadening in `compute_responses` is controlled directly by `temp_k` and `eta_ev` (step at `(0, 0)`, Fermi–Dirac at `(>0, 0)`, Gaussian at `(0, >0)`, numerical-quadrature convolution at `(>0, >0)`); `ResponseResult.broadening` reports `'gaussian'` when `eta_ev > 0`, `'fermi'` when `eta_ev == 0`, and `'lorentzian'` in `kubo_streda`.

## Building & Fitting Models: `build_model`, `project_eigenpairs`, `fit_eigenpairs`, `fit_bands`, `fit_bands_traces`

- **`build_model(crystal, orbitals, *, max_shell=None, max_dist=None)`** builds the symmetry-constrained spinful `TBModel` (`crystal.mtb_lattice` required). Pass either `max_shell` (default `3` when both are `None`; shell `1` is zero-distance onsite) or a mutually exclusive physical distance cutoff `max_dist` in Å (`max_dist=0.0` gives the onsite-only `max_shell=1` model). Hopping amplitudes are stored sparsely in read-only arrays (`_coo`), while evaluating real-space blocks (`to_wannierberri`, `compute_responses`, `export_wannier90`) allocates dense `O(nR * n^2)` blocks. `TBModel.hamiltonian_k`, `TBModel.bands`, `fit_bands`, `fit_bands_traces`, `export_wannier90`, `to_wannierberri`, and `compute_responses` all accept `params` as either a dict keyed by `param_names` or a 1-D numeric sequence/array in `param_names` order.
- **`wm.project_eigenpairs(model, kpoints_frac, *, win_path=None, max_centre_drift=0.45)`** maps a projection-gauge (`num_iter=0`, standard crystal-frame `s, p, d` projections in `<seed>.nnkp` or `<seed>.win`; `win_path` also accepts `.nnkp`; warns if `num_iter > 0`) `WannierModel` with `wm.num_wann == model.num_wann` onto `model.orbital_labels` and unwrapped Convention-I center phases, returning `(energies, aligned_vectors)` of shapes `(nk, n)` and `(nk, n, n)` for `fit_eigenpairs`. It enforces a Wannier-centre drift limit of `min(max_centre_drift, 0.5 * d_nn)` Å (default `0.45` Å, capped at half the shortest distance between TB sites, periodic images of the same site included, `d_nn / 2`, to prevent jumping onto a neighboring atom); for diffuse $s$ orbitals still within `0.5 * d_nn`, opt in with an explicit `max_centre_drift=...`, or use `fit_bands` / `fit_bands_traces`. When `wm.num_wann != model.num_wann`, it raises a `ValueError` naming the three working routes: (1) build `TBModel` on Wannier90's full orbital set, (2) disentangle in Wannier90 onto the smaller subset, or (3) fit with `fit_bands` / `fit_bands_traces` using `band_indices`.
- **`fit_eigenpairs(model, kpoints_frac, ref_bands, ref_vectors, *, band_indices, energy_window, weights, model_band_indices)`** solves `min_p sum w^2 ||H(k; p) a - E a||^2` by sparse row-chunked QR (`mode='r'`) + SVD (no seed, one global minimum; low memory, `O(rows * P^2)` runtime where `rows = 2 * n_active * n`). For large `P`, subsample bands (`band_indices`) rather than collapsing `kpoints_frac`: keep a uniform Monkhorst–Pack k-grid fine enough to resolve `max_dist`. `rows >= 3–5 * P` is necessary but not sufficient, because `converged=True` means only that the linear system had full column rank on the training points — NOT that the fit generalizes between k-points — and a few random k-points can alias the Fourier basis (a `UserWarning` fires on non-exact fits when active k-points fail to resolve `model._R`). Always check held-out k-points. `ref_vectors` are amplitudes on the model's states, `(nk, Nb, num_wann)`, in the order of `model.orbital_labels` and in Convention I. With all eigenpairs of `WannierModel.hamiltonian_k` (or `wm.project_eigenpairs`) it projects a Wannier model onto the symmetric basis (9-shell Roig RuO2 recovered to 4e-15). A rank-deficient design matrix warns and returns `converged=False`.
- **`fit_bands(model, kpoints_frac, ref_bands, init_params, *, band_indices=None, energy_window=None, weights=None, max_iter=100, tol=1e-8, model_band_indices=None)`** runs the pure band-energy nonlinear least-squares fit via `MagneticTB.fittingTB` (`weight_rms_error=None`).
- **`fit_bands_traces(model, kpoints_frac, ref_bands, init_params, ref_weights, weight_ops, *, band_indices=None, energy_window=None, weights=None, max_iter=100, tol=1e-8, model_band_indices=None, degen_thresh=0.03)`** fits band energies together with per-band operator targets `ref_weights` `(nk, Nb, nO)` and Hermitian operators `weight_ops` `(nO, num_wann, num_wann)`, adding the gauge-invariant signed cluster traces `Re Tr(P_C O_a) - sum_{b in C} t_{b,a}` (clusters = union of target and initial-model gaps `<= degen_thresh`, fixed at the start) via SciPy's trust-region fit (`weight_rms_error` reports the cluster-trace RMS). The traces are invariant under unitary mixing inside a cluster, so Kramers pairs need no gauge. Build operators from `model.orbital_labels`, e.g. site-resolved spin:

  ```python
  sigma = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
  ops = np.array([np.kron(np.diag(site), s) for site in np.eye(2) for s in sigma])   # 2 Ru sites, dxy, interlaced spin
  fit = sr.fit_bands_traces(model, k, ref_bands, init_params, targets, ops)
  ```

  Band energies alone do not fix a magnetic model: on RuO2 a time-reversed start keeps the wrong AHC sign with energies only (`fit_bands`), while `fit_bands_traces` with site-resolved spin `P_site ⊗ σ` recovers it from 6 of 6 starts on the 3-shell test (total spin alone does not resolve a sublattice swap). Balance energy and trace terms with `weights` (e.g. `1 / 0.3`).

## 19-Tensor Convention Card (`TENSOR_REGISTRY`)

Charge is `-e` (`e > 0`), Bloch Convention I uses `exp(+2*pi*i * k . (R + tau_n - tau_m))`, `Omega_ij = -2 Im Q_ij`, `sigma_ij = eps_ijk O_k` (so `sigma_xz = -O_y`), and `two_d=True` multiplies bulk intensive quantities by `h_z * SCALE_2D` (`h_z = |det L| / |a1 x a2|` in Å: `1e-8` for conductivities/Zeeman Hall, `1.0` for `bcd`/`quantum_metric*`, `1e-10` for `gme_*`, and `1.0` unscaled for per-cell quantities).

| Observable | Rank | Axial | T-odd | Intrinsic | Regime (`fder`) | 3D Unit | 2D Unit | Notes |
|---|---:|---|---|---|---|---|---|---|
| `dos` | 0 | No | No | none | surface (1) | `1/(eV*cell)` | `1/(eV*cell)` | Density of states per cell |
| `electrons` | 0 | No | No | none | sea (0) | `1/cell` | `1/cell` | Integrated state count (CumDOS) |
| `polarization` | 1 | No | No | none | constraint only | `e*Ang/cell` | `e*Ang/cell` | Symmetry constraint only (not evaluable) |
| `spin` | 1 | Yes | Yes | none | sea (0) | `1/cell` | `1/cell` | Pauli `<sigma_a>` per cell (not `mu_B`) |
| `morb` | 1 | Yes | Yes | none | sea (0) | `mu_B/cell` | `mu_B/cell` | Xiao–Shi–Niu orbital magnetization (`ext`: `.uHu`+`.mmn`) |
| `hall_vector` | 1 | Yes | Yes | none | sea (0) | `S/cm` | `S` | `O_k = eps_ijk sigma_ij / 2` (`ext`: `AA`) |
| `ahc` | 2 | No | Yes | antisym | sea (0) | `S/cm` | `S` | `sigma_ab = eps_abk O_k` (`ext`: `AA`) |
| `drude` | 2 | No | No | sym | surface (1) | `S/cm` | `S` | Symmetric conductivity (`tau = tau_fs` or Kubo `eta_ev`) |
| `shc` | 3 | Yes | No | none | sea (0) | `(hbar/e) S/cm` | `(hbar/e) S` | `[current_dir, e_field_dir, spin_pol]` ($\sigma^{\text{spin\_pol}}_{\text{current\_dir},\,\text{e\_field\_dir}}$, `simple`/`qiao`/`ryoo`) |
| `spin_drude` | 3 | Yes | Yes | none | surface (1) | `(hbar/e) S/cm` | `(hbar/e) S` | `[current_dir, e_field_dir, spin_pol]` ($\sigma^{\text{spin\_pol}}_{\text{current\_dir},\,\text{e\_field\_dir}}$, `simple`/`qiao`/`ryoo`) |
| `bcd` | 2 | Yes | No | none | surface (1) | `1` | `Ang` | `[vel, Omega]` Berry curvature dipole (`ext`: `AA`) |
| `gme_orb` | 2 | Yes | No | none | surface (1) | `A` | `A*m` | `<v_a m_b^orb>` (`ext`: `.uHu`+`.mmn`; with `external_terms=True` this equals WannierBerri's Fermi-surface formula, which can differ from its Fermi-sea `GME_orb_FermiSea` on `.uHu` models, so check magnitudes independently) |
| `gme_spin` | 2 | Yes | No | none | surface (1) | `A` | `A*m` | `<v_a s_b>` |
| `meeo_orb` | 2 | No | No | none | surface (1) | `S/(cm*T)` | `S/T` | Fixed-projector FS orbital Zeeman Hall derivative (`ext`: `.uHu`+`.mmn`; with `external_terms=True` this equals WannierBerri's Fermi-surface formula, which can differ from its Fermi-sea `GME_orb_FermiSea` on `.uHu` models, so check magnitudes independently) |
| `meeo_spin` | 2 | No | No | none | surface (1) | `S/(cm*T)` | `S/T` | FS spin Zeeman Hall derivative (`ext`: `AA`) |
| `lfahe_spin_fsea` | 2 | No | No | none | sea (0) | `S/(cm*T)` | `S/T` | Fermi-sea spin Zeeman Hall derivative (`ext`: `AA`) |
| `lfahe_spin` | 2 | No | No | none | sea + surface | `S/(cm*T)` | `S/T` | `meeo_spin` (surface) + `lfahe_spin_fsea` (sea) (`ext`: `AA`) |
| `quantum_metric` | 2 | No | No | sym | surface (1) | `1/(eV*Ang)` | `1/eV` | FS band-resolved quantum metric (`ext`: `.uIu`+`.mmn`) |
| `quantum_metric_sea` | 2 | No | No | sym | sea (0) | `1/Ang` | `1` | Occupied-subspace Fermi-sea metric (`ext`: `.uIu`+`.mmn`) |

## Boundaries & Operational Recipes

- **`kubo_streda` internal-terms boundary:** Evaluates `dos`, `drude`, `ahc`, `hall_vector`, `shc`, and `spin_drude` under a constant scalar retarded self-energy `-i * eta_ev` with bare velocity and spin vertices (no vertex corrections, no skew scattering/side jump). On `WannierModel`, `kubo_streda` uses the internal real-space `Ham(R)` and `SS(R)` matrices only (`external_terms=False` limit).
- **`qiao` and `ryoo` spin currents:** Delegated directly to WannierBerri 26.11 (`SpinOmega` / `SpinVelVel`) and fail closed with `ValueError` unless `WannierModel` carries `external_terms=True`, ab-initio `.spn` provenance (loaded automatically by `load_wannier90(..., format="w90")` when `<seed>.spn` is present, or `WannierModel(..., spin_order="spn")`), plus the required matrices (`qiao`: `AA, SS, SH, SR, SHR` from `.spn`+`.mmn`+`.eig`; `ryoo`: `AA, SS, SH, SA, SHA` from `.spn`+`.sHu`+`.sIu`+`.mmn`+`.eig`).
- **Choosing between `TBModel` and direct `WannierModel` (3-regime guide & 3 up-front checks):** Before fitting a DFT Wannier90 model to a truncated `TBModel`, run three quick checks: (1) *orbital mixing near $E_F$* — inspect whether the active bands are isolated in a small orbital manifold or strongly hybridized across many orbitals; (2) *hopping decay $|H(\mathbf R)|$* — inspect real-space decay beyond 5–7 Å via `sys = sr.to_wannierberri(wm); R = sys.rvec.iRvec; H_R = sys.get_R_mat("Ham")`; (3) *response delicacy / `.uHu` share* — test whether `external_terms=True` (`.mmn`/`.uHu`/`.spn`) changes the target response substantially. This separates materials into three regimes: **Zone 1 (Comfortably Inside `TBModel`)** — compact orbital manifold, fast $|H(\mathbf R)|$ decay, and modest external-term share (e.g., `RuO2`, `fcc Pt`); **Zone 2 (Boundary)** — moderate range (`6–7.5 Å`) or strong external-term sensitivity where `TBModel` captures bands/AHC well while `.uHu`-dominated quantities such as `morb` require `WannierModel` (e.g., `2H-MoS2`, `Bi2Se3`, `1T'-MoS2`/`WSe2`, `bcc Fe`, `alpha-MnTe`, `Co3Sn2S2`, `Te`); **Zone 3 (Direct `WannierModel`)** — large multi-atom cells, long-range hoppings, or delicate Weyl/Dirac crossings where using `load_wannier90` directly with `compute_responses` is more accurate and faster than fitting hundreds to thousands of TB parameters (e.g., `TaAs`, `Td-WTe2`, `WP2`, `MnBi2Te4`).
- **Zeeman Hall & `CuMnAs` Kramers conical boundary:** `lfahe_spin` sums the Fermi-surface (`meeo_spin`) and Fermi-sea (`lfahe_spin_fsea`) spin-Zeeman Hall derivatives (so its broadening check treats it as surface-sensitive). In $\mathcal P\mathcal T$-symmetric Kramers-degenerate antiferromagnets (such as `CuMnAs`), a Zeeman field lifts the Kramers degeneracy linearly in $|\mathbf B|$ (conical splitting), making the $\mathbf B \to 0$ derivative non-analytic at $\mathbf B = 0$ whenever `degen_thresh` merges the Kramers pair.
- **Mesh & hotspot warnings (`compute_responses`):** On both the full grid (`use_irred_kpt=False`) and the irreducible wedge (`use_irred_kpt=True`, weighting each visited tile by its symmetry-star multiplicity), a `UserWarning` fires per observable when, at some Fermi energy, fewer than `g + 1` k-points (`g` = number of magnetic point-group operations) each carry at least half of the largest single-k contribution and together exceed half of the symmetry-projected `|T|` (or raw `|T|` under `symmetry="raw"`; a band-crossing hotspot, e.g. RuO2 16³ unshifted gives −20.7 S/cm instead of +27). On a `WannierModel` with nonzero symmetry defect, `use_irred_kpt=True` evaluates only one representative per star and skips raw symmetry-violation checks, so final or paper numbers should still be confirmed on a shifted full mesh (`kshift=(0.5, 0.5, 0.5), use_irred_kpt=False`). Symmetry-forbidden tensors (`n_free == 0`) are skipped for both hotspot and Fermi-surface broadening warnings. On full grids, a second `UserWarning` flags grids of `>= 100 000` points whose dimensions defeat the FFT tiling (use 100 instead of 101), and a Fermi-surface broadening heuristic warns on symmetry-allowed Fermi-surface observables when the effective width is narrower than `0.2 * Delta E_k`. One mesh cannot show smooth convergence: rerun at ~1.5× `nk` or with a shifted mesh and compare. For a point hotspot (2D Dirac/Weyl), WannierBerri's `adpt_num_iter` on `sr.to_wannierberri(model, params)` is an exploratory, unsupported recipe (one observable per run, full grid, raw symmetry check off).
- **Degeneracy floor:** `compute_responses` runs exclusively on WannierBerri 26.11 and requires `degen_thresh >= 1e-7` eV (`data_K.py:338` inverse-gap cutoff).
- **`symprec` sensitivity sweep recipe** (e.g., relaxed `TaIrTe4` snapping `6.19 -> 11.51` at `1e-3` Å):
  ```python
  for tol in (1e-2, 1e-3, 1e-4, 1e-5):
      cr = sr.prepare_crystal("structure.cif", symprec=tol)
      print(tol, cr.bns, cr.max_pos_shift, sr.allowed_tensors(cr, ["bcd"])["bcd"].n_free)
  ```
- **Thread-safety note (`wb_context`):** All `wannierberri` imports and calls execute inside `wb_context()`, which holds a reentrant lock (`_WB_LOCK`) and temporarily switches the process-wide working directory (`os.chdir`) into a private `TemporaryDirectory` so `wannierberri.{log,out}` never pollute the caller's CWD. The lock serializes cooperating `symresp` calls, but does **not** isolate unrelated threads performing relative-path filesystem I/O while a `symresp` call is active.
