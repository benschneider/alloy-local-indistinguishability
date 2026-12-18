# Electronic evidence for Table S8

The twelve archived GPAW runs compare the two Ag–Cu orders in Eq. (8) of the article at six numerical settings.

## Check the twelve completed runs

Extract the ZIP and run the following from the directory containing this file. Python 3.11 or later with the standard library suffices. This command does not start a calculation.

```sh
python3 -B reproduce.py
```

The verifier checks the manifest, the HNF masks against Eq. (8) up to a translation and rotation, the direct cells, the proposed common 128-site cell, the full reciprocal meshes, and the correspondence of these inputs with the logged coordinates, species and grids. It also checks the GPAW settings, 170 iteration records, final convergence markers, and both reported energies. The last two residual columns are base-10 logarithms printed to two decimals. A trailing c is GPAW’s indication that the criterion is satisfied. The three-step energy range allows 0.000001 eV for printed rounding in addition to 436 times the energy tolerance. Each reported cell energy must agree with the corresponding log to within half a unit in the last printed decimal. Use the full-precision records to calculate the gaps.

The logs preserve the scientific output of the twelve completed calculations. User and machine names, launch dates, process IDs, directories, build identifiers and setup paths were removed. Setup filenames remain. Each cleaned log has a digest in data/logs.json alongside the digest of its original. Original files are retained privately. Six interrupted attempts are excluded. No result was taken from an interrupted run.

## Prepare the inputs or repeat a calculation

Use a serial installation with ASE 3.30.0, GPAW 26.11.0, gpaw-data 1.2.1 and NumPy. The original environment used Python 3.13.2, NumPy 2.3.5 and SciPy 1.15.2. The program checks package versions for ASE, GPAW and gpaw-data, plus both compressed PAW file digests. The PAW files must be supplied by the installation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B reproduce.py --prepare
```

This constructs the calculators, compares all FFT grids and checks the irreducible reciprocal points and weights without starting self-consistency. The equivalent driver uses the original physical inputs and omits the host scheduling and resource-monitoring code. Direct cells and Cartesian sites are in ångströms. Reciprocal rows in data/inputs.json are signed integer numerators over 48. The original input arrays were checked against the frozen geometry and quadrature digests when assembling this package.

Only the next commands initiate expensive calculations. They create new directories in the working directory and stop if the directory already exists. One run computes one cell. The six settings are h8, g8, h12, g12, wh12, ch12. Use A or B for the final argument.

```sh
python3 -B reproduce.py --run h12 A
python3 -B reproduce.py --run h12 B
```

Use 1000 times the difference between B and A in eV per cell divided by 32 for meV per atom. Compare energy_ev and free_ev separately. The logs use Extrapolated and Free energy respectively. Matching the reported stopping rules does not bound remaining numerical errors or establish a converged physical ordering. The equivalent driver has passed preparation for every input. New self-consistent energies have not been calculated with it.
