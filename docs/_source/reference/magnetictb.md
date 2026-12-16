# MagneticTB

MagneticTB takes the symmetry operations of a crystal, one atom of each orbit, the orbitals on these
atoms and a number of neighbour shells, and returns the most general tight-binding model on these
orbitals that satisfies the symmetry condition, with its free parameters named.

- **Version.** The Python package `magnetictb` 0.1.0, built from revision
  `3575e8356af282c9d9447bfbf03e282ef3bac77d` (tag `2.0.10`) of `github.com/zhangzeyingvv/MagneticTB`
  ([How to install symresp](#how-to-install)). Zhang et al. describe the Mathematica package (Zhang et
  al. 2022, p. 1); the Python package accepts the option names of the paper (ours).
- **Where.** The package `magnetictb` in the environment of symresp.
- **Called by.** `build_model`, which builds the model, and `fit_bands`, which calls MagneticTB's
  `fittingTB` for the energy-only fit (`fit_bands_traces` calls SciPy instead).
- **Documents.** Zhang et al. 2022 (`literature/Zhang_2022_MagneticTB.pdf`, the arXiv version, cited by
  its page numbers) and the MagneticTB manual of 7 September 2026 (`resources/MagneticTB_Manual.pdf`).

## Physics

For every symmetry operation $Q$ of the input, the returned matrix $H(\mathbf k)$ satisfies

$$\begin{aligned}
P(Q)^{-1}H(\mathbf k)\,P(Q)&=H(R^{-1}\mathbf k) &&\text{for }Q=\{R\vert\mathbf t\},\\
P(Q)^{-1}H(\mathbf k)\,P(Q)&=H^*(-R^{-1}\mathbf k) &&\text{for }Q=\{R\vert\mathbf t\}\mathcal T
\end{aligned}$$

(Zhang et al. 2022, p. 4, Eqs. (13), (14)).

- $H(\mathbf k)$: the matrix of the tight-binding model at crystal momentum $\mathbf k$, one row per
  orbital of the unit cell (p. 2, Eq. (4)); $H^*$ is its complex conjugate.
- $Q$: a symmetry operation with rotation or reflection $R$ and translation $\mathbf t$; $\mathcal T$: time
  reversal.
- $P(Q)$: the matrix by which $Q$ acts on the orbitals of the unit cell (p. 4, Eq. (12)).

MagneticTB starts from the tight-binding Hamiltonian allowed by lattice translations alone and applies
these two symmetry constraints to eliminate dependent parameters (p. 4).

## Parameters

`build_model` calls `magnetictb.prepare_model` and then `hamiltonian(shell)` for each shell from 1 to
`max_shell` (when `max_dist` in Å is passed instead of `max_shell`, `build_model` resolves it to the
largest shell within `max_dist`; onsite is shell 1, so `max_dist=0.0` is onsite-only).

| option | what it is physically | supplied by |
|---|---|---|
| `lattice` | the three lattice vectors, as exact numbers | `PreparedCrystal.mtb_lattice`: fractions, or fractions times $\sqrt3$ |
| `wyckoffposition` | one atom of each orbit that carries an orbital, with its moment | `PreparedCrystal.wyckoff_seeds`, exact fractions |
| `symminformation` | the operations of the magnetic space group up to lattice translations: name, rotation, translation, time-reversal flag (p. 5) | `PreparedCrystal.mtb_ops`, in the axes of the lattice vectors (manual, p. 4) |
| `basis_functions` | the orbitals on each orbit (p. 6, Table 1) | the argument `orbitals` of `build_model`; when `spinful=True` (default), each orbital gets a spin-up and a spin-down copy (set `spinful=False` for spinless models) |
| `generate_symmetry_group` | whether MagneticTB completes the group itself | `False`: the operations are already a group |
| `initial_bond_shells` | the number of neighbour distances that MagneticTB prepares, counting the distance zero as shell 1 (manual, p. 6) | `max_shell` (default 3), or the shell count resolved from `max_dist` in Å (`max_dist=0.0` gives shell 1, onsite-only) |
| `shell` in `hamiltonian(shell)` | the neighbour distance: 1 for the on-site energies (0 Å), 2 for the nearest neighbours, and so on (p. 6) | 1 to `TBModel.max_shell` |

## Returns

- `hamiltonian(shell)` returns the terms of one distance, each a named parameter times a matrix of
  phases (p. 6); the model up to a distance is the sum (manual, p. 5). `build_model` reads the sparse
  nonzero cell contributions of `hamiltonian(shell).matrix` as hopping blocks $H_p(\mathbf R)$ into a
  `TBModel`.
- MagneticTB names the parameters by their distance: `e1, e2, ...` for the on-site energies, `t1, t2, ...`
  for the nearest neighbours, `r1, r2, ...` for the second neighbours, `s1, s2, ...` for the third, and
  `pkn1, pkn2, ...` for the $(k-1)$-th neighbours (p. 7, Table 3). The parameters are independent (manual,
  p. 5).
- `orbital_table` gives the order of the states, orbit by orbit, atom by atom, orbital by orbital;
  `build_model` preserves this order in `TBModel.orbital_labels`.

## Example

The smallest matrix that Zhang et al. print is their model of graphene: two carbon atoms in one orbit,
each with a $p_z$ orbital, up to the second neighbours (Zhang et al. 2022, p. 8). The input is for
Mathematica.

```text
Needs["MagneticTB`"]
sgop = msgop[gray[191]];
init[
 lattice -> {{a,0,0},{-(a/2),(Sqrt[3] a)/2,0},{0,0,c}},
 lattpar -> {a -> 1, c -> 3},
 wyckoffposition -> {{{1/3, 2/3, 0}, {0, 0, 0}}},
 symminformation -> sgop,
 basisFunctions -> {{"pz"}}];
ham = Sum[symham[i], {i, 3}]; MatrixForm[ham]
```

The printed output is

$$\begin{bmatrix} e_1+2r_1(\cos(k_x+k_y)+\cos k_x+\cos k_y) & t_1e^{i\left(-\frac{2k_x}{3}-\frac{k_y}{3}\right)}+t_1e^{i\left(\frac{k_x}{3}-\frac{k_y}{3}\right)}+t_1e^{i\left(\frac{k_x}{3}+\frac{2k_y}{3}\right)}\\ \dagger & e_1+2r_1(\cos(k_x+k_y)+\cos k_x+\cos k_y)\end{bmatrix}$$

- `msgop[gray[191]]`: the operations of the grey group BNS 191.234 (all operations of space group 191
  with and without time reversal; p. 8). `wyckoffposition`: one carbon atom at $(\tfrac13,\tfrac23,0)$
  with zero moment; MagneticTB generates the second.
- $e_1$: the on-site energy. $t_1$: the hopping between nearest neighbours. $r_1$: between second
  neighbours (manual, p. 8). $\dagger$: the Hermitian conjugate of the upper right entry.

## Check

The same graphene from a structure file, through `build_model` (which defaults to `spinful=True` and adds spin to every orbital; pass `spinful=False` for Zhang et al.'s spinless three-parameter model):

```python
a_cc = 2.46
graphene = sr.prepare_crystal_from_arrays([[a_cc, 0, 0], [-a_cc / 2, a_cc * np.sqrt(3) / 2, 0], [0, 0, 20.0]],
                                          [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0]], ["C", "C"])
gr = sr.build_model(graphene, {"C": ["pz"]}, max_shell=3)
print(graphene.bns, gr.param_names, gr.orbital_labels)
only_r2 = dict.fromkeys(gr.param_names, 0.0) | {"r2": 0.01}
print("bands at K with r2 = 0.01 eV:", gr.bands([1 / 3, 1 / 3, 0], only_r2).round(4))
```

- `191.234` and `e1`, `t1`, `r1`: the group and the three parameters of Zhang et al.
- `r2`: a fourth parameter that spin allows, a spin-dependent hopping between second neighbours. Alone it
  gives eigenvalues $\pm 3\sqrt3\,r_2=\pm 0.052$ eV at K—a full gap of $6\sqrt3\,r_2$, the form of the
  Kane–Mele spin-orbit term (ours).

| printed result | what must agree | status |
|---|---|---|
| graphene, Zhang et al. 2022, p. 8 | the group and the parameters `e1`, `t1`, `r1` | done: the block above (ours) |
| MoS₂ with $d_{z^2}$, $d_{xy}$, $d_{x^2-y^2}$ on Mo, on-site and nearest neighbours, Zhang et al. 2022, p. 8 | eight parameters `e1`, `e2`, `t1` to `t6`, which Zhang et al. pair with the three-band model of Liu et al., Phys. Rev. B 88, 085433 (2013) | not run |
| RuO₂ with one $d_{xy}$ orbital per Ru, nine shells: the model of Roig et al., Phys. Rev. B 110, 144412 | the model of Roig et al. is one member of the model that MagneticTB returns | done: `fit_eigenpairs` recovers it to a relative error of $10^{-15}$ ([How to take parameter values from a published model](#how-to-values-from-a-published-model)) |

## Limits

- MagneticTB leaves three choices to us: the orbitals on each orbit, the hopping cutoff (`max_shell` or
  `max_dist` in Å), and the values of the parameters.
- `build_model` passes the crystal only when its frame is aligned with the crystal axes, so that the
  lattice is exact (`PreparedCrystal.mtb_lattice` is not None).
- MagneticTB checks the returned Hamiltonian against every operation of the input (p. 6). That check
  verifies only the terms present in the model; it cannot detect an allowed term omitted by a small
  `max_shell` or orbital basis (ours).
- The Python package holds the model as exact symbols, and its time and memory grow fast with the number
  of orbitals and shells, where each spin copy counts as one orbital when `spinful=True`. With 3 distances, 4 orbitals take
  0.1 s and 16 orbitals about 10 s and 1.8 GB; 32 orbitals take 43 s and 8 GB with 2 distances (ours;
  `notes/symmetry-to-response.html`, Section 4).
- `build_model` passes orbitals by name, so symresp reaches the $s$, $p$ and $d$ orbitals of Table 1 and
  no $f$ orbital (ours).
- MagneticTB uses Convention I for $H(\mathbf k)$, placing the orbital positions
  $\boldsymbol\tau_n-\boldsymbol\tau_m$ in the Bloch phase (p. 2, Eq. (4)); symresp uses the same
  convention (see [Conventions](#reference-conventions)).
