# Conventions

symresp fixes one convention for each quantity below; convert any number from another program or paper to
these conventions before comparing.

| quantity | our convention | where it matters | source |
|---|---|---|---|
| charge | the electron carries $-e$, with $e>0$ | the sign of every conductivity and of the orbital moment | `code/symresp/README.md`, "19-Tensor Convention Card" |
| phase in $H(\mathbf k)$ | convention I: $H_{mn}(\mathbf k)=\sum_{\mathbf R}H_{mn}(\mathbf R)\,e^{2\pi i\,\mathbf k\cdot(\mathbf R+\boldsymbol\tau_n-\boldsymbol\tau_m)}$, with $\mathbf k$ in units of the reciprocal lattice vectors, $\mathbf R$ and $\boldsymbol\tau$ in units of the lattice vectors, and $H_{mn}(\mathbf R)=\langle m,\mathbf 0\vert H\vert n,\mathbf R\rangle$; MagneticTB uses the same phase (Zhang et al. 2022, p. 2, Eq. (4); p. 7) | `TBModel.hamiltonian_k`, `WannierModel.hamiltonian_k`, `WannierModel.project_eigenpairs` and the amplitudes that `fit_eigenpairs` reads; band energies do not depend on the phase, Berry curvatures do | `tb.py` and `wb_bridge.py`, methods `hamiltonian_k` and `project_eigenpairs` |
| Berry curvature | $\Omega_{ab}=-2\,\mathrm{Im}\,Q_{ab}$, with $Q$ the quantum geometric tensor | `hall_vector`, `ahc`, `bcd` | `code/symresp/README.md` |
| Hall vector and Hall conductivity | $\sigma_{ab}=\epsilon_{abc}O_c$, so $\sigma_{xz}=-O_y$; `values["ahc"]` holds $\sigma_{ab}$ in its last two indices, `values["hall_vector"]` holds $O_c$; WannierBerri's `AHC` returns $O$ in S/m | an allowed `hall_vector` direction $(0,1,0)$ means $\sigma_{xz}=-\sigma_{zx}$ may be nonzero | `TENSOR_REGISTRY`, entries `ahc` and `hall_vector`; [WannierBerri](#reference-wannierberri), Example |
| order of the states | `TBModel.orbital_labels`: orbit by orbit, atom by atom in MagneticTB's order, orbital by orbital, and each orbital's spin-up state followed by its spin-down state when `spinful=True` (interlaced; one state per orbital when `spinful=False`) | `fit_eigenpairs` amplitudes (or `WannierModel.project_eigenpairs` on a projection-gauge Wannier90 model); `load_wannier90` requires `spin_order` explicitly and never guesses it ([How to load a Wannier90 model](#how-to-load-a-wannier90-model)) | `tb.py`, class `TBModel` |
| coordinates | positions and $\mathbf k$ points fractional; lattice vectors (one per row), moments and every tensor component Cartesian, in the axes of the structure file or arrays (`prepare_crystal` and `prepare_crystal_from_arrays` preserve the input frame) | rotating the cell changes which physical direction $\sigma_{xz}$ refers to | `crystal.py`, class `PreparedCrystal` |
| units | energy in eV, length in Å, temperature in K; the unit of each tensor is `res.units[name]`, listed below | comparing with a paper | `TENSOR_REGISTRY`, fields `unit_3d` and `unit_2d` |
| zero of energy | that of the hopping matrices; symresp neither shifts it nor finds the Fermi level, so `efermi` is a number on that scale | in the RuO₂ model of Roig et al. the energy 0 is their Fermi level (Roig et al. 2024, p. 5, Eq. (5); p. 15, Table V) | `compute_responses`, Parameters |
| $\mathbf k$ mesh | $\mathbf k=(\mathbf n+\mathbf s)/N$ in fractional units, $n_i=0,\dots,N_i-1$, $\mathbf s$ = `kshift`, each point of weight $1/(N_1N_2N_3)$; `two_d=True` needs $N_3=1$ | an unshifted mesh contains $\Gamma$ and the high-symmetry points; a shifted one avoids them | `responses.py`, class `ShiftedGrid` |
| a single sheet | `two_d=True` multiplies a bulk value by $h_z\times$ `SCALE_2D`, where $h_z=\lvert\det L\rvert/\lvert\mathbf a_1\times\mathbf a_2\rvert$ is the interlayer thickness in Å ($L$ has rows $\mathbf a_1,\mathbf a_2,\mathbf a_3$): $10^{-8}$ for the conductivities and Zeeman Hall derivatives (S/cm·Å → S), $10^{-10}$ for `gme_orb` and `gme_spin`, 1 for `bcd` and the quantum metrics; quantities per cell stay unscaled | sheet conductance in S, comparable with a measured sheet | `responses.py`, `SCALE_2D` |

Below we print all 19 tensors registered in `TENSOR_REGISTRY`: each tensor's Cartesian rank,
whether it is axial, whether it is odd under time reversal (`T-odd`), its intrinsic index symmetry
(`intrinsic`), whether it is a Fermi-surface (`fder = 1`) or Fermi-sea (`fder = 0`) property, and its
3D bulk and 2D sheet units. `polarization` is supported only as a symmetry constraint;
`compute_responses` raises a `ValueError` if you request it. Note that `lfahe_spin` is assembled as the
sum of the Fermi-surface `meeo_spin` (`fder = 1`) and Fermi-sea `lfahe_spin_fsea` (`fder = 0`) terms, so
it combines both Fermi-surface and Fermi-sea contributions (and for $\mathcal P\mathcal T$-symmetric
Kramers-degenerate antiferromagnets such as CuMnAs, a Zeeman field causes conical splitting linear in
$|\mathbf B|$ so the $\mathbf B \to 0$ derivative is non-analytic at $\mathbf B = 0$ when `degen_thresh`
merges the Kramers partners).

```python
from symresp.symmetry_tensors import TENSOR_REGISTRY

print(f"{'name':19}{'rank':>5}{'axial':>7}{'T-odd':>7}{'intrinsic':>15}{'fder':>6}  {'bulk unit':15}sheet unit")
for spec in TENSOR_REGISTRY.values():
    print(f"{spec.name:19}{spec.rank:>5}{str(spec.axial):>7}{str(spec.t_odd):>7}{spec.intrinsic:>15}"
          f"{str(spec.fder):>6}  {spec.unit_3d:15}{spec.unit_2d}")
```
