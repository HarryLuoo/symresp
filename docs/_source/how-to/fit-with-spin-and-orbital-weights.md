# How to fit with spin and orbital weights

Band energies alone often leave a magnetic or multi-orbital model undetermined: the two time-reversed
domains of an antiferromagnet share the same bands while carrying opposite Hall conductivities, and
many parameter sets fit the bands of a semiconductor while giving wrong valley Berry curvatures. Follow
these steps to pass the spin or orbital character of your reference states to `fit_bands_traces`, as
expectation values of Hermitian operators built from `TBModel.orbital_labels`. In steps 1–4 we lock the
magnetic domain of RuO₂; in steps 5–7 we recover the valley Berry curvatures of monolayer MoSe₂.

## Before you begin

- A `TBModel` and reference band energies together with eigenvectors expanded in the basis of
  `TBModel.orbital_labels`; below we use `md` and the Wannier model `wm` from
  [RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2).
- An initial parameter guess: `fit_bands_traces` refines a starting point locally rather than searching
  globally.

## 1. Build site-resolved spin operators

Build one operator $P_{\rm site}\otimes\sigma_a$ for each magnetic site and each Pauli matrix
$\sigma_a$ ($a=x,y,z$), where $P_{\rm site}$ projects onto a single site. Because `TBModel` uses
interlaced spin, each site's states sit in `(up, down)` pairs, so $P_{\rm site}$ acts on those pairs.

```python
pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
pair_sites = [tuple(c) for c in md.frac_centres[::2]]          # the site of each (up, down) pair
site_spin = np.array([np.kron(np.diag([float(s == site) for s in pair_sites]), p)
                      for site in sorted(set(pair_sites)) for p in pauli])
print(site_spin.shape, md.orbital_labels)
```

- `(6, 4, 4)`: two Ru sites times three Pauli matrices, each a $4\times4$ Hermitian matrix on the states.
  Total spin, $\sum_{\rm site} P_{\rm site}\otimes\sigma_a$, would not tell the two domains apart: they
  differ by swapping the spins of the two sublattices.

## 2. Compute the targets from the reference states

The target of band $b$ at $\mathbf k$ for operator $a$ is $t_{\mathbf k b a}=\langle u_b|O_a|u_b\rangle$,
where $|u_b\rangle$ is the reference eigenvector in the basis of the model's states.

```python
k_spin = np.random.default_rng(2).random((40, 3))
e_ref, u_ref = np.linalg.eigh(wm.hamiltonian_k(k_spin))
spin_targets = np.einsum("kib,aij,kjb->kba", u_ref.conj(), site_spin, u_ref).real
print(spin_targets.shape)
```

- `(40, 4, 6)`: k-point, band, operator. A DFT code gives the same numbers as projected spin weights,
  once mapped onto the model's states.

## 3. Start from the wrong domain

To test the spin weights, start from the time-reversed partner of the reference: the model fitted to
$U_T H(-\mathbf k)^* U_T^\dagger$, where $U_T=i\sigma_y$ on each site. It has the same band energies
as the reference and the opposite Hall conductivity.

```python
time_rev = np.kron(np.eye(2), 1j * pauli[1])
h_rev = time_rev @ wm.hamiltonian_k(-k_spin).conj() @ time_rev.conj().T
e_rev, u_rev = np.linalg.eigh(h_rev)
partner = sr.fit_eigenpairs(md, k_spin, e_rev, np.swapaxes(u_rev, 1, 2)).params
noise = np.random.default_rng(3).normal(0, 0.01, len(partner))
start = {name: value + dv for (name, value), dv in zip(partner.items(), noise)}
print({name: round(partner[name], 3) for name in md.param_names if abs(partner[name] - values[name]) > 1e-9})
```

- `{'e1': -0.2}`: only the magnetic-order parameter ($J$ in Roig et al.'s model) changes sign; we then
  add 10 meV Gaussian noise to every parameter to form `start`.

## 4. Fit with the spin targets

Pass the spin targets and operators to `fit_bands_traces`, then compare the resulting anomalous Hall
conductivity against the starting guess and the reference:

```python
locked = sr.fit_bands_traces(md, k_spin, e_ref, start, spin_targets, site_spin)
mesh = dict(efermi=0.0, nk=(24, 24, 24), kshift=(0.5, 0.5, 0.5), temp_k=116.0)
for label, p in (("start", start), ("fit", locked.params), ("reference", values)):
    s = sr.compute_responses(md, p, ("ahc",), **mesh).values["ahc"][0, 0, 2]
    print(f"{label:9s} sigma_xz = {s:+.1f} S/cm")
print(f"band rms {locked.rms_error:.0e} eV, trace rms {locked.weight_rms_error:.0e}")
```

- The fit returns to the domain of the reference: $\sigma_{xz}$ has the sign and size of the reference
  on the same coarse mesh.
- `trace rms`: the root-mean-square error of the cluster-trace residuals
  $\mathrm{Re\,Tr}(P_{\mathcal C}O_a)-\sum_{b\in \mathcal C}t_{\mathbf k b a}$. Each cluster
  $\mathcal C$ groups bands that are degenerate or nearly degenerate at $\mathbf k$, and
  $P_{\mathcal C}=\sum_{b\in\mathcal C}|u_b\rangle\langle u_b|$ is the projector onto that subspace;
  taking the trace over $\mathcal C$ makes the residual invariant under unitary mixing inside a
  degenerate subspace (see `fit_bands_traces`, Physics). By contrast, an energy-only `fit_bands` run
  from this starting point stays in the wrong domain (see `fit_bands_traces`, Check).

## 5. Build orbital-and-spin projectors

Next we fit a six-state model of monolayer MoSe₂ ($d_{z^2}$, $d_{xy}$, and $d_{x^2-y^2}$ on Mo, with
spin) to four bands near the gap from a first-principles Wannier model. We load
`mose2/mose2_target.json`, which contains the band energies at 73 $\mathbf k$ points, the band
amplitudes $a_{\mathbf k b i}$ on those six states, and the Wannier model's Berry curvature $\Omega_z$
at K (held out from the fit). Using the six single-state projectors as `weight_ops` turns the targets
into orbital-and-spin weights $|a_{\mathbf k b i}|^2$.

```python
import json

mose2 = json.load(open("mose2/mose2_target.json"))
rows = mose2["poscar"].splitlines()
mo_crystal = sr.prepare_crystal_from_arrays([[float(x) for x in r.split()] for r in rows[2:5]],
                                            [[float(x) for x in r.split()[:3]] for r in rows[8:11]],
                                            ["Mo", "Se", "Se"])
mo_model = sr.build_model(mo_crystal, {"Mo": ["dz2", "dxy", "dx2-y2"]}, max_shell=3)
k_mo, e_mo = np.array(mose2["k"]), np.array(mose2["E"])
a_mo = np.array(mose2["amp_re"]) + 1j * np.array(mose2["amp_im"])          # (nk, band, state)
projectors = np.array([np.diag(row) for row in np.eye(mo_model.num_wann)])
weights_mo = np.einsum("kbi,aij,kbj->kba", a_mo.conj(), projectors, a_mo).real
print(mo_model.orbital_labels, weights_mo.shape)
```

- On average 0.67 of each reference band sits on the three Mo orbitals; the rest is on Se, which the
  model lacks, so the targets do not sum to 1.

## 6. Start from the eigenpairs, then fit with the weights

Call `fit_eigenpairs` first to obtain an initial parameter set without guessing by hand, then refine it
with `fit_bands_traces` and the orbital-and-spin weights. Setting `weights` to `1 / 0.3` balances the two
residuals so that an energy error of 0.3 eV carries the same penalty as a weight error of 1.

```python
bands4 = [0, 1, 2, 3]
mo_start = sr.fit_eigenpairs(mo_model, k_mo, e_mo, a_mo, model_band_indices=bands4)
mo_fit = sr.fit_bands_traces(mo_model, k_mo, e_mo, mo_start.params, weights_mo, projectors,
                             model_band_indices=bands4,
                             weights=np.full(e_mo.shape, 1 / 0.3), max_iter=300)
print(f"band rms: start {mo_start.rms_error * 1e3:.0f} meV, fit {mo_fit.rms_error * 1e3:.0f} meV")
```

## 7. Check the valley Berry curvature

Compute $\Omega_z$ at K, $\Omega_n=-2\,\mathrm{Im}\sum_{m\neq n}v_{x,nm}v_{y,mn}/(E_n-E_m)^2$ in Å², from
`TBModel.hamiltonian_k`, and compare its signs with those of the Wannier model.

```python
def omega_z_at_k(model, params, k=np.array([1 / 3, 1 / 3, 0]), h=1e-6):
    e, v = np.linalg.eigh(model.hamiltonian_k(k, params))
    dk = [(model.hamiltonian_k(k + h * d, params) - model.hamiltonian_k(k - h * d, params)) / (2 * h)
          for d in np.eye(3)]
    to_cart = model.crystal.lattice / (2 * np.pi)                 # d k_frac / d k_cart
    vx, vy = (v.conj().T @ sum(dk[i] * to_cart[i, a] for i in range(3)) @ v for a in range(2))
    gap2 = (e[:, None] - e[None, :]) ** 2
    np.fill_diagonal(gap2, np.inf)
    return -2 * np.imag(np.einsum("nm,mn,nm->n", vx, vy, 1 / gap2))[:4]

print("Wannier model", np.round(mose2["omega_K"], 1))
print("fit          ", omega_z_at_k(mo_model, mo_fit.params).round(1))
```

- The four curvatures of the fit, two valence and two conduction bands, match the signs of the Wannier
  model and stay within 20% of its magnitudes. By comparison, energy-only fits from 40 random starting
  points recovered all four signs only once (ours; `resources/symresp-runs/mose2/mose2_fit.txt`).
