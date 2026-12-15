# BerryTools

BerryTools is the group's own Matlab program that computes response coefficients of a material from a tight-binding model; symresp runs its routine for the anomalous Hall conductivity.

- **Version.** 1.0 (Sep 2021), the line that `main.m` prints at its start. The files are those of commit `23b9ad2` of this repository (2026-10-20), the last commit that changed the folder.
- **Where.** `code/BerryTools/` in this repository.
- **Called by.** `berrytools.run`, and no other function of symresp.
- **Documents.** The BerryTools tutorial, `resources/BerryTools_Tutorial.pdf`.
- **Runs under.** GNU Octave 11.3.0 on the Windows computer that built this page ([How to install symresp on a new computer](#how-to-install), last section). The stored run of the Example does not record its version of Octave.

## Physics

The routine `compute_sea_conductivity_energy.m` returns, for each Fermi energy $\mu$, the anomalous Hall conductivity as a sum over the $N$ points of a mesh and over the bands $n$:

$$\sigma_{ab}(\mu)=-\frac{e^2}{\hbar}\,\frac{1}{NV}\sum_{\mathbf k,n}f(E_{n\mathbf k}-\mu)\,\Omega_{n,ab}(\mathbf k),\qquad f(E)=\frac{1}{e^{E/k_BT}+1}.$$

The function `general_berry_curvature.m` supplies the Berry curvature of band $n$,

$$\Omega_{n,ab}(\mathbf k)=-2\,\mathrm{Im}\sum_{m\neq n}\frac{v_{a,nm}\,v_{b,mn}}{(E_{n\mathbf k}-E_{m\mathbf k})^2+\eta^2},\qquad v_{a,nm}=\langle n\mathbf k|\,\partial_{k_a}H(\mathbf k)\,|m\mathbf k\rangle ,$$

from the eigenvalues $E_{n\mathbf k}$ and the eigenvectors $|n\mathbf k\rangle$ of the matrix

$$H_{mn}(\mathbf k)=\sum_{\mathbf R}\frac{(H_{\mathbf R})_{mn}}{w_{\mathbf R}}\,e^{i\mathbf k\cdot(\mathbf R+\mathbf c_n-\mathbf c_m)} .$$

- $(H_{\mathbf R})_{mn}$: the hopping amplitude between orbital $m$ in the cell at the origin and orbital $n$ in the cell at the lattice vector $\mathbf R$. $w_{\mathbf R}$: the weight of $\mathbf R$ in the hopping file. $\mathbf c_n$: the Wannier centre of orbital $n$.
- $V$: the volume of the cell. $T$: the temperature. $f$: the Fermi function.
- $\eta=1$ meV and $k_B=8.617\times10^{-5}$ eV/K: constants that `general_berry_curvature.m` sets.
- $e^2/\hbar=2.4341\times10^{-4}$ S. The routine sets `ec` $=1.60217662\times10^{-19}$, the charge $e$ in coulomb, and `hbar` $=6.582119569\times10^{-16}$, $\hbar$ in eV s, and computes the prefactor as `-ec/hbar`. One eV is $e$ joule, so the quotient of these two numbers is $e^2/\hbar$ in siemens.
- $a,b$: the Cartesian directions $x,y,z$. With energies in eV and lengths in Å, $\Omega_{n,ab}$ is in Å$^2$ and $V$ in Å$^3$, so the sum divided by $NV$ is in Å$^{-1}=10^8$ cm$^{-1}$. The routine multiplies by $10^8$ and writes $\sigma_{ab}$ in S/cm: the number in front of the sum is $-2.4341\times10^{4}$.

We read these formulas from the two files, `routines/routines_wannier90/compute_sea_conductivity_energy.m` and `functions/functions_wannier90/general_berry_curvature.m` in `code/BerryTools/` (ours). The authors of the tutorial, who call BerryTools their in-house code (BerryTools tutorial, §4, PDF p. 4), describe the files and the settings of the program and print no formula. In print, Roig et al. give $\sigma_{ab}$ as an integral over the Brillouin zone (Roig et al. 2024, p. 9, Eq. (28)), and Qiao et al. give the sum over bands with $\eta$ (Qiao et al. 2018, p. 2, Eq. (2) with $\hat j_x=-e\hat v_x$). We derive the formulas in [About Berry curvature and the anomalous Hall conductivity](#explanation-berry-curvature).

## Parameters

BerryTools reads a model from three files in the format of the program Wannier90, in its folder `input_files/`, and its settings from the file `input_card.m` (BerryTools tutorial, §4, PDF pp. 4–5). The tutorial has no printed page numbers; "PDF p." counts the pages of the file from 1.

**The three files.** SEED is the common first part of their names. `tb.write` writes them from a `TB`.

| file | what BerryTools reads from it | unit |
|---|---|---|
| `SEED_hr.dat` | line 2: the number of orbitals; line 3: the number of lattice vectors; then one weight $w_{\mathbf R}$ per lattice vector; then one line per matrix element with $\mathbf R$ as three integers, the orbital numbers $m$ and $n$, and the real and imaginary parts of $(H_{\mathbf R})_{mn}$ | eV |
| `SEED.win` | the three lines after `begin unit_cell_cart`: one lattice vector per line | Å |
| `SEED_centres.xyz` | every line of four fields that begins with `X`: the Cartesian Wannier centre $\mathbf c_n$ of one orbital, in the order of the orbitals | Å |

(BerryTools, `functions/functions_wannier90/read_hr.m`, `read_lattice_vectors.m` and `read_centers.m`.)

**The settings.** `berrytools.run` appends the lines below to `input_card.m`. A later line of that file overrides an earlier one, so every setting that is not in the table keeps the value of `code/BerryTools/input_card.m`, where every other calculation is switched off (ours).

| setting | value that `berrytools.run` writes | unit | meaning |
|---|---|---|---|
| `seedname` | `'./input_files/SEED'` | | the path of the three files without their endings (BerryTools tutorial, §4, PDF p. 5) |
| `set_wannier90_calculation`, `set_toymodel_calculation` | `true`, `false` | | the model comes from files in the format of Wannier90 (BerryTools tutorial, §4, PDF p. 5) |
| `write_sea_conductivity_versus_energy` | the argument `sea` | | switch: run the routine for $\sigma_{ab}(\mu)$ |
| `charge_conductivity_components` | `true` | | switch: that routine writes the conductivity of charge |
| `spin_x_conductivity_components`, `spin_y_conductivity_components`, `spin_z_conductivity_components` | `false` | | switches: that routine writes the conductivities of spin along $x$, $y$ and $z$, which symresp does not use |
| `write_berry_dipole_energy` | the argument `dipole` | | switch: run the routine for the Berry curvature dipole |
| `NK1`, `NK2`, `NK3` | the argument `nk` | | the mesh: the $N=$ NK1 · NK2 · NK3 points $\mathbf k=\sum_i(j_i/\mathrm{NK}_i)\,\mathbf b_i$ with $j_i=0,\dots,\mathrm{NK}_i-1$ and $\mathbf b_i$ the reciprocal lattice vectors (BerryTools, `functions/functions_wannier90/generate_kmesh.m`) |
| `w` | `0.0` | | the frequency $w$ in the denominator $(E_{n\mathbf k}-E_{m\mathbf k})^2-(w+i\eta)^2$ of the program; zero gives the formula above |
| `Ef` | `0.0` | eV | the Fermi level for other routines (BerryTools tutorial, §4, PDF p. 6); this routine takes $\mu$ from the next row (ours) |
| `NE`, `Emin`, `Emax` | the arguments `ne`, `emin`, `emax` | eV | the Fermi energies $\mu$: NE values at equal steps from Emin to Emax |
| `T` | the argument `T` | K | the temperature in $f$ |

The broadening $\eta$ is not a setting of this routine: `general_berry_curvature.m` fixes it at 1 meV (ours).

## Returns

With the settings above, BerryTools writes one file into its own folder and prints its progress.

- `sea_charge_conductivity_vs_energy.dat`: a line with the date, a line with the names of the columns, then one row per Fermi energy. A row holds the energy in eV and the nine components $\sigma_{xx},\sigma_{xy},\sigma_{xz},\sigma_{yx},\dots,\sigma_{zz}$ in $\Omega^{-1}\mathrm{cm}^{-1}$, which is S/cm (BerryTools, `routines/routines_wannier90/compute_sea_conductivity_energy.m`).
- Printed lines: the coordinates of every $\mathbf k$ point, the run time, and `All done` as the last line (BerryTools, `main.m`).

`berrytools.run` reads back every file of that folder whose name ends in `.dat` and contains `sea`. From a table with ten columns it takes the first column as `'energies'` and the other nine as `'sigma'`, an array of shape `(ne, 3, 3)` with `sigma[e, a, b]` $=\sigma_{ab}$ at `energies[e]`. It copies the file into its working folder as `SEED_sea_charge_conductivity_vs_energy.dat`, keeps the last 60 printed lines there as `SEED_berrytools.log`, and stops with an error when the printed lines lack `All done`.

## Example

A run takes minutes, so we quote a stored one in place of a call: the RuO₂ model of the tutorial on $41^3$ points at $\mu=0$ and 116 K, run on 2026-11-10 from the input file `resources/symresp-runs/ruo2/RuO2_Jx.json` (ours). The folder `resources/symresp-runs/ruo2/RuO2_Jx/` holds the three files and the result. The first six lines of `RuO2_Jx_hr.dat`:

```text
RuO2_Jx: MagneticTB model through symresp
4
27
   1    1    1    1    1    1    1    1    1    1    1    1    1    1    1
   1    1    1    1    1    1    1    1    1    1    1    1
   -1   -1   -1    1    1   -0.0875000000    0.0000000000
```

- `4`, `27`: four orbitals and 27 lattice vectors.
- The two lines of `1`: the 27 weights $w_{\mathbf R}$.
- The last line: $\mathbf R=(-1,-1,-1)$, $m=1$, $n=1$, and $(H_{\mathbf R})_{11}=-0.0875$ eV.

`response.txt` holds the conductivity that `berrytools.run` read back, in the row `BerryTools`:

```text
# engine E(eV) sigma_xx xy xz yx yy yz zx zy zz (S/cm)
numpy 0.0000 -0.000000 0.000000 27.012013 0.000000 -0.000000 -0.000000 -27.012013 -0.000000 -0.000000
BerryTools 0.0000 -0.000000 0.003650 27.002853 -0.003650 -0.000000 0.011191 -27.002853 -0.011191 -0.000000
```

- `27.002853`, `-27.002853`: $\sigma_{xz}=-\sigma_{zx}$, the one component that the symmetry allows for this magnetic order.
- `0.003650`, `0.011191`: $\sigma_{xy}$ and $\sigma_{yz}$, which the symmetry forbids; we trace them to their origin in the third entry under Limits.
- The row `numpy`: the result of `kubo.responses` on the same mesh.

The last lines of `RuO2_Jx_berrytools.log`:

```text
Execution ended on     2026/11/10 19:37:57
Elapsed time   : 229.548 seconds
Total CPU time : 228.659 seconds


All done
```

## Check

The authors of the tutorial print one result, the tensor $K_{xy}(E)$ of TaAs, which comes from another routine of the program (BerryTools tutorial, §1, PDF p. 2). For the anomalous Hall conductivity the authors print no value, so the tests of this routine compare it with `kubo.responses`, which evaluates the same sum in NumPy (ours). All rows but the last are for the RuO₂ model at $\mu=0$ and 116 K, and the first three compare $\sigma_{xz}$.

| test | reference value | BerryTools | status | held in |
|---|---|---|---|---|
| $41^3$ points | 27.01 S/cm from `kubo.responses` | 27.00 S/cm | agrees to 0.03% | `resources/symresp-runs/ruo2/RuO2_Jx/report.txt` |
| $15^3$ points, on the Linux machine of the first build | the value from `kubo.responses` | within 0.001 S/cm of it | agrees | the comment block of `berrytools.run` |
| $15^3$ points, under Octave 11.3.0 on Windows | 45.48 S/cm from `kubo.responses` | 45.02 S/cm | differs by 1%; third entry under Limits | the comment block of `berrytools.run` |
| the forbidden components $\sigma_{xy}$ and $\sigma_{yz}$, $41^3$ points | zero; `kubo.responses` returns less than $10^{-14}$ S/cm | 0.004 and 0.011 S/cm | differs; third entry under Limits | `resources/symresp-runs/ruo2/RuO2_Jx/report.txt` |
| $K_{xy}(E)$ of TaAs, $201^3$ points | the tensor $K$ of the manuscript of Ascencio et al., which the figure of the tutorial displays | within 1% of it | reproduced | `resources/berrytools-tutorial-review/README.md` |

The two programs share the formula, so the first four rows test the code and not the formula (ours). We say what such a comparison establishes in [About what each check shows](#explanation-checks).

## Limits

- The spin operator of BerryTools, `kron(eye(numwann/2), sigma)`, expects an even number of orbitals in the order (orbital 1 up, orbital 1 down, orbital 2 up, ...) (BerryTools, `functions/functions_wannier90/Hamiltonian_hr.m`). The routine for the conductivity of charge does not use the spin operator; `berrytools.run` still refuses a model with an odd number of orbitals (ours).
- BerryTools takes about 231 s for one energy at $41^3$ points; `kubo.responses` takes 2 s. BerryTools diagonalizes $H(\mathbf k)$ again for every Fermi energy, so its time grows in proportion to the number of energies (ours).
- BerryTools returns components that the symmetry forbids: up to 0.4 S/cm on $15^3$ points, about 0.01 S/cm at $41^3$ points. They come from $\mathbf k$ points where two bands are degenerate. There `eig` receives a matrix that is Hermitian only up to rounding, and its eigenvectors then depend on the computer. On the Linux machine of the first build the allowed component agreed with `kubo.responses` to 0.001 S/cm on $15^3$ points. Under Octave 11.3.0 on Windows the same $\mathbf k$ points also move the allowed component: BerryTools gives $\sigma_{xz}=45.02$ S/cm where `kubo.responses` gives 45.48 S/cm. One added line before `eig`, `Hk = (Hk + Hk')/2;`, restores 45.48 S/cm and removes the forbidden components; we tested it on a copy and left `code/BerryTools` unchanged. `kubo.responses` returns zero for the forbidden components.
- With `write_berry_dipole_energy = true` BerryTools stops with an error at present (ours).
- The mesh is uniform, and the program does not test convergence. The authors tell the user to try larger meshes until the result stops changing (BerryTools tutorial, §4, PDF p. 5).
- BerryTools is Matlab code, and its authors run it in MATLAB (BerryTools tutorial, §4, PDF p. 7). symresp runs it under GNU Octave, which must be installed (ours).
