# The input file

`symresp.run` reads one JSON file with the keys below, runs the five stages on it, and writes its results into one folder.

| key | type | default | meaning | status |
|---|---|---|---|---|
| `name` | text | required | The label of the run. It names the output folder and the three files of the tight-binding model. | supported |
| `structure` | text | required | The path of the structure file. A path that ends in `.mcif` goes to `crystal.read_mcif`; every other path goes to `crystal.read_poscar`. | a POSCAR file: supported; a `.mcif` file: experimental |
| `moments` | object `{"atom number": [mx, my, mz]}` | every moment zero | One magnetic moment per named atom, in Cartesian axes. The atoms count from 0 in the order of the structure file. `run` passes the key to `crystal.read_poscar` only; with a `.mcif` file the moments of that file stay. | supported |
| `tags` | list of integers, one per atom | every tag 0 | Atoms with different tags count as different kinds of atom when `crystal.symmetry` searches for the symmetry operations. | experimental |
| `symprec` | number, in Å | 0.001 | The tolerance of `crystal.symmetry`: two positions closer than this count as the same position. | experimental |
| `orbitals` | object `{"element": [labels]}` | required | The orbitals on each element, with the labels of MagneticTB: `s`, `px`, `py`, `pz`, `dxy`, `dyz`, `dxz`, `dx2-y2`, `dz2`. An element left out carries no orbital. | supported |
| `spin` | `true` or `false` | `true` | `true` gives each orbital a spin-up and a spin-down state. | `true`: supported; `false`: experimental |
| `shells` | integer | 3 | How many shells `model.build` keeps, counting the on-site shell. | supported |
| `cutoff` | number, in Å | none | When the key is present, `model.build` keeps every shell up to this bond length and ignores `shells`. | experimental |
| `parameters` | object | required | The source of the parameter values. `run` uses the first of the keys `values`, `from_model`, `from_bands` that it finds, in this order, and stops with an error when it finds none. | see the three keys |
| `parameters.from_model` | text | none | A published model as the three files `SEED_hr.dat`, `SEED.win`, `SEED_centres.xyz`; the key holds the path of the files without the endings. `params.fit_hr` finds the parameter values at which the symmetric model equals this model. | supported |
| `parameters.state_map` | list of pairs `[state of the published model, sign]`, or `"by_site"` | the states in the same order | Used with `from_model`, for a published model whose states come in another order. `"by_site"` pairs the states by their positions. | experimental |
| `parameters.values` | object `{"parameter name": value in eV}` | none | Values typed by hand. A parameter left out gets 0. | experimental |
| `parameters.from_bands` | text | none | The path of a JSON file `{"k": [[k1, k2, k3], ...], "E": [[...], ...]}` with $\mathbf k$ points in units of the reciprocal lattice vectors and one row of band energies in eV per $\mathbf k$ point. `run` calls `params.fit_bands` from several random starting values and keeps the fit with the smallest root-mean-square misfit of the band energies. Band energies alone do not fix the response ([About where the parameter values come from](#explanation-parameter-values)). | experimental |
| `parameters.bands` | list of integers | the lowest bands of the model, as many as `E` has columns | Used with `from_bands`: the band of the model, counted from 0 at the lowest, that each column of `E` holds. | experimental |
| `parameters.starts` | integer | 8 | Used with `from_bands`: the number of random starting values. | experimental |
| `response` | object | none | The settings of the calculation of the response, which is part of stage 5 and stands under the heading `6. response` of `report.txt`. Without the key, `run` stops after it has written the model and writes no `response.txt`. | supported |
| `response.engine` | `"numpy"`, `"berrytools"` or `"both"` | `"numpy"` | `"numpy"` calls `kubo.responses`, `"berrytools"` calls `berrytools.run`, `"both"` calls the two. | supported |
| `response.mesh` | list of three integers | `[21, 21, 21]` | The numbers of $\mathbf k$ points along the three reciprocal lattice vectors. | supported |
| `response.energies` | list of numbers, in eV | `[0.0]` | The Fermi energies, on the energy scale of the model ([Conventions](#reference-conventions)). BerryTools receives the smallest energy, the largest energy and their number, and takes equally spaced values between the two. | supported |
| `response.T` | number, in kelvin | 116 | The temperature in the Fermi function. | supported |
| `response.two_d` | `true` or `false` | `false` | For a single layer, with a mesh `[N1, N2, 1]`: `kubo.responses` then divides the Berry curvature dipole by the area of the cell. `berrytools.run` does not receive the key. | experimental |

Every path in the input file is relative to the folder of the input file.

A key is supported when the stored input file `resources/symresp-runs/ruo2/RuO2_Jx.json` holds it, and experimental otherwise. The stored value `"both"` of `response.engine` runs the two calls that the other two values select. The script `resources/symresp-runs/black-phosphorus/black_phosphorus.py` passes the arguments behind `tags`, `symprec`, `cutoff`, `spin` set to `false`, `"by_site"` and `two_d` to the same functions, without an input file. No key takes the parameter values from DFT output: that source is not implemented.

## The files that a run writes

`run` writes into the folder `NAME` next to the input file, where `NAME` is the value of the key `name`. A second argument on the command line names another folder. `run` replaces files of the same name.

| file | written | holds |
|---|---|---|
| `parameters.txt` | when the parameter values exist, at the end of stage 4 | One line per parameter: its name, its value in eV, and the number of its shell. |
| `NAME_hr.dat`, `NAME.win`, `NAME_centres.xyz` | directly after `parameters.txt` | The tight-binding model with these values, as `tb.write` writes it. After the Wannier centres, the centres file holds the atoms of the structure file. |
| `NAME_berrytools.log` | with the engine `"berrytools"` or `"both"`, when Octave has returned | The last 60 lines that BerryTools printed, and the end of its error output. |
| `NAME_sea_charge_conductivity_vs_energy.dat` | with the engine `"berrytools"` or `"both"`, when BerryTools has printed `All done` | The table of the conductivity as BerryTools writes it. |
| `response.txt` | with the key `response`, when every engine has returned | One line per engine and Fermi energy: the engine, the energy in eV, and the nine components $\sigma_{xx}$, $\sigma_{xy}$, ..., $\sigma_{zz}$ in S/cm. |
| `report.txt` | last, when the run has reached its end | Every line that the run prints: the magnetic space group and the orbits, the allowed components of the four responses that `tensor.preset` knows, the shells and the number of parameters of the model, the nonzero parameter values, the names of the model files, and the response of each engine. |

The rows stand in the order in which `run` writes the files, and `run` writes no file before `parameters.txt`. An error in a call stops the run, and `run` then writes none of the later files. With the engine `"both"`, `kubo.responses` returns before `berrytools.run` starts. When `berrytools.run` then stops with an error, which it does when the command `octave` is absent and when BerryTools does not print `All done`, `run` writes neither `response.txt` nor `report.txt`, and the result of `kubo.responses` stands only in the lines that the run has printed.

`run` numbers the headings of `report.txt` from 1 to 6: `1. symmetry (spglib)`, `2. what the group allows`, `3. symmetric model (MagneticTB)`, `4. parameters`, `5. files for BerryTools` and `6. response`. This page counts the five stages of the map on the entry page. The headings 1 to 4 are the stages 1 to 4, and the headings 5 and 6 together are stage 5.

Called from Python, `run(path)` also returns a dictionary with the `Crystal`, the `Symmetry`, the `Model`, the parameter values, the `TB` and the path of the model files, under the keys `crystal`, `symmetry`, `model`, `values`, `tb` and `seed`.

## The stored example

The file `resources/symresp-runs/ruo2/RuO2_Jx.json` is the input of the run in `resources/symresp-runs/ruo2/RuO2_Jx/`; [How to run a material from one input file](#how-to-run-a-material) gives the command.

```json
{
  "name": "RuO2_Jx",
  "structure": "../structures/RuO2_MAGNDATA-0.607.vasp",
  "moments": {"0": [1, 0, 0], "1": [-1, 0, 0]},
  "orbitals": {"Ru": ["dxy"]},
  "spin": true,
  "shells": 9,
  "parameters": {"from_model": "roig/RuO2_roig_Jx"},
  "response": {"engine": "both", "mesh": [41, 41, 41], "energies": [0.0], "T": 116}
}
```
