# How to run a material from one input file

One command takes a structure file and a published model through the five stages and writes the response, with every intermediate result, into one folder. The example is the stored run of RuO₂ in `resources/symresp-runs/ruo2/`.

## Before you begin

- The environment of [How to install symresp on a new computer](#how-to-install).
- A structure file: a POSCAR file in the VASP 5 format, or a `.mcif` file from MAGNDATA ([How to get a structure file from MAGNDATA](#how-to-magndata)).
- The published model as the three files `SEED_hr.dat`, `SEED.win` and `SEED_centres.xyz`, on the orbitals that you will name in the input file and in the cell of the structure file. For RuO₂ these are the files in `resources/symresp-runs/ruo2/roig/`.

## 1. Write the input file

Copy `resources/symresp-runs/ruo2/RuO2_Jx.json` and change its values to those of your material: the structure file, the magnetic moments, the orbitals, the number of shells, the path of the published model, and the settings of the response. [The input file](#reference-input-file) has every key and the stored example.

## 2. Run the command

Go to the folder `code/` and run the module `symresp.run` with the Python of the environment, the path of the input file, and a folder for the files of the run.

```sh
cd code
~/.cache/symresp/venv/bin/python -m symresp.run ../resources/symresp-runs/ruo2/RuO2_Jx.json ../../my-run
```

- The run prints its report while it works and writes its files into the folder that the second argument names. Without a second argument the files go into a folder next to the input file with the name of the run; for this input file that folder is the stored run `RuO2_Jx`, and the command would replace its files.
- The stored run took 237 s, of which BerryTools took 231 s (ours; `resources/symresp-runs/ruo2/RuO2_Jx/report.txt`). With `"engine": "numpy"` in the input file the run does not start BerryTools.

## 3. Read the report

Open `report.txt` in the output folder and read these seven lines first.

```text
magnetic space group: BNS 58.398, 8 operations, time reversal combined with point operations
anomalous_hall  1 free: along (0, 1, 0)                       [Hall vector h, sigma_ij = eps_ijk h_k (antisymmetric conductivity)]
4 states, 53 free parameters, covariance check by MagneticTB: True
bands at k against bands at the images of k under every operation: largest difference 1.1e-14 eV
projected onto the model: largest misfit 5.55e-17 eV (rms 1.01e-17); largest target hopping beyond the kept shells 0.00e+00 eV; largest target hopping 0.350 eV
numpy      E = +0.000 eV: Hall vector (S/cm) [-5.591e-15 -2.701e+01  4.142e-15]; outside the allowed form: 2.6e-16
BerryTools E = +0.000 eV: Hall vector (S/cm) [ 1.119e-02 -2.700e+01  3.650e-03]; outside the allowed form: 4.4e-04 (231 s)
```

- `BNS 58.398, 8 operations`: the magnetic space group that `crystal.symmetry` found for the structure with the moments of the input file.
- `1 free: along (0, 1, 0)`: the one direction of the Hall vector that this group allows. The direction $y$ of the Hall vector is the component $\sigma_{xz}$ ([Conventions](#reference-conventions)).
- `covariance check by MagneticTB: True` and `largest difference 1.1e-14 eV`: two tests that the model of `model.build` has the symmetry. The second number is at the level of rounding.
- `largest misfit 5.55e-17 eV`: the largest difference in one hopping amplitude between the published model and the symmetric model with the fitted values. `beyond the kept shells 0.00e+00 eV`: the largest hopping amplitude of the published model that the nine shells leave out. Both are small against `largest target hopping 0.350 eV`, so the symmetric model holds the published model. When one of them is not small, follow [How to take parameter values from a published model](#how-to-values-from-a-published-model).
- `Hall vector (S/cm)`: the result of each engine, $h_y=-27.01$ S/cm from `kubo.responses` and $-27.00$ S/cm from BerryTools, which is $\sigma_{xz}=27.01$ and $27.00$ S/cm.
- `outside the allowed form`: the fraction of the computed Hall vector that lies outside the allowed direction.

## 4. Take the numbers from the other files

Read the full conductivity tensor of each engine from `response.txt`.

```text
# engine E(eV) sigma_xx xy xz yx yy yz zx zy zz (S/cm)
numpy 0.0000 -0.000000 0.000000 27.012013 0.000000 -0.000000 -0.000000 -27.012013 -0.000000 -0.000000
BerryTools 0.0000 -0.000000 0.003650 27.002853 -0.003650 -0.000000 0.011191 -27.002853 -0.011191 -0.000000
```

- The first line names the columns: the engine, the Fermi energy, and the nine components of $\sigma$ in S/cm.

`parameters.txt` holds the 53 parameter values, and `RuO2_Jx_hr.dat`, `RuO2_Jx.win` and `RuO2_Jx_centres.xyz` hold the tight-binding model with these values; for the content of every file, go to [The input file](#reference-input-file). The number 27.01 S/cm belongs to the mesh of $41^3$ points of this input file: before you use it, follow [How to check a result](#how-to-check-a-result).
