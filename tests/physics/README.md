# Physics tests

Each test compares `symresp` with a physical law, a closed form, or an independent calculation; none compares it with itself under another flag. `models.py` (pure NumPy) holds the lattice models, `_wannier.py` hands them to `symresp`. No result is symmetry-projected unless the projection is what is tested.

Run: `PYTHONPATH=src pytest tests/physics` (about 10 s).

| Law / Test | Equation / Principle | Observables Covered | Model | Tolerance | What It Cannot See |
|---|---|---|---|---|---|
| **A** `test_sum_over_states.py` — *exact identity* | explicit sum over states (`oracles.py`, blind to `symresp`): Fermi–Dirac, Gaussian, `tau_fs` scaling | all 18 | generic 4-band, triclinic, off-centre, [H, σ] ≠ 0 | 1e-11 | external position-matrix terms (`AA`–`SHR`), degenerate bands, 2D scaling, symmetry projection |
| **B** gauge, `test_gauge_and_PT.py` — *exact identity* | H → U†HU, A → U†AU + iU†∂U, with U(k) of finite range | all 18; `qiao`, `ryoo` for `shc`, `spin_drude` | generic 4-band, triclinic, off-centre, [H, σ] ≠ 0 | 1e-12 | overall prefactors and signs |
| **B** parity — *exact identity* | T → ± T under P and T, against hand-written physical parities | all 18, 6 Kubo–Středa, `polarization` constraint | same | 1e-12 | prefactors; errors with the right parity |
| **B** home cells — *exact identity* | τₘ → τₘ + Nₘ relabels cells; off-site S(R) follows | all 18, 6 Kubo–Středa | same | 1e-12 | prefactors |
| **C** Zeeman, `test_field_derivatives.py` — *exact identity* | ∂O_a/∂B_b with H + μ_B B·σ at fixed μ | `lfahe_spin` and its two parts | generic 4-band | 1e-4 | an error shared with `hall_vector` |
| **C** orbital Zeeman — *exact identity* | Eₙ → Eₙ − mₙ·B, with Ωₙ and mₙ from derivatives of band projectors | `meeo_orb`, `hall_vector` | generic 4-band | 1e-5 | the field's effect on the eigenvectors (not in `meeo_orb`) |
| **C** projectors — *exact identity* | v from dE/dk, m and g_ab = Re Tr[P ∂ₐP ∂_bP] from band projectors | `gme_orb`, `quantum_metric`, `quantum_metric_sea` | generic 4-band | 1e-6 | position-matrix terms |
| **C** Peierls flux — *limit* (q → ∞) | M = −∂Ω/∂B from eigenvalues at ±1/q flux quanta, q = 24, 48 | `morb`, in gap and in bands | particle-hole-broken Chern insulator | 1e-2 (gap 1e-3) | in-plane M; position-matrix terms |
| **C** Bastin, `test_kubo_bastin.py` — *exact identity* | Kubo–Bastin and Středa-I traces of G(ε ± iη), no eigenvectors | all 6 Kubo–Středa, T = 0 and T > 0, splitting 10⁻⁵ η | generic 4-band; 2-band pair | 1e-10 (T > 0: 1e-9) | vertex corrections (neither side has them) |
| **C** clean limit — *limit* (η → 0) | η → 0 at k_BT ≫ η, with τ = ħ/2η | `drude`, `spin_drude`, `ahc`, `shc` | generic 4-band | 1e-2, monotonic | O(η) interband terms |
| **Truncation**, `test_truncated_subspace.py` — *exact identity* | a 4- or 6-band Wannier space gives the 8-band answer | 14 of 18, plus `spin_drude` (`qiao`, `ryoo`); `shc` against the parent's sum over the kept bands | 8-band parent with exact AA, BB, CC, FF, SH, SR, SHR, SA, SHA | 1e-10 | the finite-difference b-vector error of real `.mmn` files; `lfahe_spin`, `lfahe_spin_fsea` |
| **D** cosine band, `test_anchors_and_limits.py` — *exact identity* | Fermi averages as Bessel integrals, no k mesh | `dos`, `electrons`, `drude`, `spin`, `spin_drude` | 3D and layer, exchange-split | 1e-8 | interband physics |
| **D** sheet units — *exact identity* | sheet = bulk × h_z × SI ratio, at any vacuum height or tilt | all 18 (14 scaled) | decoupled buckled layer | 1e-12 | errors common to bulk and sheet |
| **D** TKNN — *literature anchor* | σ_xy = −C e²/h per layer, C from link variables | `ahc`, 2D and stacked 3D | QWZ, C = +1, −1, 0 | 1e-6 | the metal |
| **D** Edelstein — *literature anchor* | Σ v_x s_y δ(E − μ) = mα/2π for μ > 0 | `gme_spin` | lattice Rashba | 1e-12 to lattice sum, 2e-3 to continuum | multiband terms |
| **D** Sodemann–Fu — *literature anchor* | D_xz = −(3/8π) t Δ(μ² − Δ²)/μ⁴ | `bcd` | tilted massive Dirac | 1e-12 to lattice sum, 1e-2 to continuum | second order in the tilt |
| **D** doublet — *limit* (δ → 0) | splitting an exact doublet across `degen_thresh` moves nothing | `drude`, `ahc`, `shc`, `gme_spin`, `quantum_metric` | doublet with A₁₂ = 0 | O(δ) | see the boundary below |
| **D** filled bands — *exact identity* | a full, complete set of bands has no response | all 18 | generic 4-band | 1e-12 | partial filling |
| **D** screw axis — *exact identity* | full mesh = irreducible wedge = relabelled cells | all 18 | two-site P2₁ magnet | 1e-11 | antiunitary and improper operations |

**Documented boundaries** (tests named `test_boundary_*`; they pin where a formula stops applying).
- *Kramers magnets:* with PT-degenerate bands the Zeeman slope is not linear in the direction of B, so `lfahe_spin` is not its derivative.
- *Středa-I alone:* `include_fermi_sea=False` gives σ_xy → 0 in a Chern gap.
- *Connected doublets:* if A₁₂ ≠ 0, `quantum_metric` and `shc` jump by a known finite amount when the doublet is resolved.

**Known defect** (strict `xfail`): with `external_terms=True` and every Wannier band occupied, `quantum_metric_sea` omits the metric of the full Wannier space and returns 0.
