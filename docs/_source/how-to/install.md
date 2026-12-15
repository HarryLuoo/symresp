# How to install symresp

After these steps you have a Python environment with symresp, MagneticTB at the pinned revision we test
against, and WannierBerri. The commands are for Linux and macOS; on Windows, use
`venv\Scripts\python.exe` in place of `venv/bin/python`.

## Before you begin

You need Python 3.12 or later, Git, and a local copy of this repository. On macOS (arm64), Linux (x86_64),
and Windows (x64), MagneticTB provides prebuilt wheels that need no Rust toolchain; other platforms need
`rustup` to build the Rust core from source.

## 1. Create a Python environment

Create a dedicated virtual environment for symresp:

```sh
python3 -m venv ~/.cache/symresp/venv
```

## 2. Install MagneticTB 2.0.10

MagneticTB is distributed on GitHub (not PyPI) and reports package version `0.1.0` even at tag `2.0.10`
(revision `3575e8356af282c9d9447bfbf03e282ef3bac77d`).

- **Prebuilt wheel (recommended — macOS arm64, Linux x86_64, Windows x64, no Rust toolchain):** download
  the `2.0.10` wheel matching your platform and Python version from the MagneticTB GitHub releases page
  (`https://github.com/zhangzeyingvv/MagneticTB/releases/tag/2.0.10`; see `Python-Rust-Web/README.md` in
  that repository) and install it with `pip install <wheel>.whl`.
- **Source build fallback (requires `rustup`):**

```sh
~/.cache/symresp/venv/bin/pip install "git+https://github.com/zhangzeyingvv/MagneticTB.git@3575e8356af282c9d9447bfbf03e282ef3bac77d#subdirectory=Python-Rust-Web/python"
```

## 3. Install symresp

Run `pip` from the root of this repository to install symresp from `code/symresp/` together with the
dependencies declared in `pyproject.toml`, including spglib, pymatgen, and pinned `wannierberri==26.11`.

```sh
~/.cache/symresp/venv/bin/pip install .
```

## 4. Test the installation

```sh
~/.cache/symresp/venv/bin/python -c "import symresp, magnetictb, spglib, wannierberri; print(symresp.__version__, len(symresp.__all__), magnetictb.__version__, spglib.__version__, wannierberri.__version__)"
```

- The command prints the symresp version and number of public names followed by the versions of MagneticTB,
  spglib, and WannierBerri. On the machine that built this page it prints `1.0.0 29 0.1.0 2.7.0 26.11`,
  alongside Python 3.12, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, and pymatgen 2026.10.24 (ours).

To run the whole chain once, follow [RuO₂: from a MAGNDATA file to an anomalous Hall conductivity](#tutorial-ruo2).
