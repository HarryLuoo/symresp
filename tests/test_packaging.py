"""Section 1: Public API Freeze (`C1-C6 + C8`) & Packaging (`ISSUE-15`)."""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import zipfile

import pytest
import symresp as sr

from conftest import RUO2_3SHELL_JX_PARAMS, SYMRESP_REPO, make_ruo2_crystal_and_roig_params

EXPECTED_EXPORTS = [
    "PreparedCrystal",
    "prepare_crystal",
    "prepare_crystal_from_arrays",
    "TBModel",
    "FitResult",
    "build_model",
    "fit_bands",
    "fit_bands_traces",
    "fit_eigenpairs",
    "export_wannier90",
    "WannierModel",
    "load_wannier90",
    "TensorSpec",
    "TENSOR_REGISTRY",
    "TensorConstraint",
    "resolve_tensor_spec",
    "tensor_constraint",
    "allowed_tensors",
    "project_tensor",
    "symmetry_violation",
    "FERMI_SEA_OBSERVABLES",
    "FERMI_SURFACE_OBSERVABLES",
    "DEFAULT_OBSERVABLES",
    "ALL_OBSERVABLES",
    "KUBO_STREDA_OBSERVABLES",
    "to_wannierberri",
    "ResponseResult",
    "ConvergenceResult",
    "compute_responses",
    "kubo_streda",
    "converge_kmesh",
]


def test_public_exports_exact_and_dataclass_fields():
    assert sr.__version__ == "1.1.0"
    assert "__version__" not in sr.__all__
    assert len(sr.__all__) == 31
    assert list(sr.__all__) == EXPECTED_EXPORTS
    for sym in EXPECTED_EXPORTS:
        assert hasattr(sr, sym), f"missing export {sym}"
    for cut_sym in ("parameter_sensitivity", "SensitivityResult", "align_wannier_eigenpairs"):
        assert not hasattr(sr, cut_sym), f"unexpected public symbol {cut_sym}"

    assert len(sr.TENSOR_REGISTRY) == 19
    assert len(sr.ALL_OBSERVABLES) == 18
    assert "polarization" in sr.TENSOR_REGISTRY and "polarization" not in sr.ALL_OBSERVABLES
    assert len(sr.KUBO_STREDA_OBSERVABLES) == 6

    assert [f.name for f in dataclasses.fields(sr.PreparedCrystal)] == [
        "bns",
        "msg_type",
        "lattice",
        "species",
        "cart_positions",
        "cart_moments",
        "max_pos_shift",
        "max_moment_shift",
        "max_metric_strain",
        "mtb_lattice",
        "orbit_species",
        "wyckoff_seeds",
        "mtb_ops",
    ]
    assert [f.name for f in dataclasses.fields(sr.FitResult)] == [
        "params",
        "fitted_bands",
        "rms_error",
        "max_abs_error",
        "converged",
        "weight_rms_error",
    ]
    assert [f.name for f in dataclasses.fields(sr.ResponseResult)] == [
        "values",
        "efermi",
        "units",
        "specs",
        "symmetry_violations",
        "engine",
        "nk",
        "kshift",
        "temp_k",
        "eta_ev",
        "broadening",
        "tau_fs",
        "degen_thresh",
        "two_d",
        "symmetrize",
        "include_fermi_sea",
        "used_irred_kpt",
    ]
    assert [f.name for f in dataclasses.fields(sr.ConvergenceResult)] == [
        "result",
        "converged",
        "history",
        "rel_change",
        "reason",
    ]


def _check_sig(fn, pos_or_kw: list[tuple[str, object]], kw_only: list[tuple[str, object]]) -> None:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    expected_total = len(pos_or_kw) + len(kw_only)
    assert len(params) == expected_total, f"{fn}: expected {expected_total} params, got {len(params)} ({sig})"
    for p, (name, default) in zip(params[: len(pos_or_kw)], pos_or_kw):
        assert p.name == name
        assert p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        if default is inspect._empty:
            assert p.default is inspect.Parameter.empty
        else:
            assert p.default == default
    for p, (name, default) in zip(params[len(pos_or_kw) :], kw_only):
        assert p.name == name
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        if default is inspect._empty:
            assert p.default is inspect.Parameter.empty
        else:
            assert p.default == default


def test_frozen_1_1_signatures_and_removed_kwargs_raise_typeerror():
    E = inspect._empty

    _check_sig(
        sr.prepare_crystal,
        [("path", E)],
        [("symprec", 1e-3), ("mag_symprec", 1e-2), ("metric_tol", 1e-3)],
    )
    _check_sig(
        sr.prepare_crystal_from_arrays,
        [("lattice", E), ("frac_coords", E), ("species", E), ("cart_moments", None)],
        [("symprec", 1e-3), ("mag_symprec", 1e-2), ("metric_tol", 1e-3), ("check_elements", True)],
    )
    _check_sig(
        sr.build_model,
        [("crystal", E), ("orbitals", E)],
        [("max_shell", None), ("max_dist", None), ("spinful", True)],
    )
    # fit_bands: exact 10 args
    _check_sig(
        sr.fit_bands,
        [("model", E), ("kpoints_frac", E), ("ref_bands", E), ("init_params", E)],
        [
            ("band_indices", None),
            ("energy_window", None),
            ("weights", None),
            ("max_iter", 100),
            ("tol", 1e-8),
            ("model_band_indices", None),
        ],
    )
    # fit_bands_traces: exact 13 args
    _check_sig(
        sr.fit_bands_traces,
        [
            ("model", E),
            ("kpoints_frac", E),
            ("ref_bands", E),
            ("init_params", E),
            ("ref_weights", E),
            ("weight_ops", E),
        ],
        [
            ("band_indices", None),
            ("energy_window", None),
            ("weights", None),
            ("max_iter", 100),
            ("tol", 1e-8),
            ("model_band_indices", None),
            ("degen_thresh", 0.03),
        ],
    )
    # fit_eigenpairs: exact 8 args
    _check_sig(
        sr.fit_eigenpairs,
        [("model", E), ("kpoints_frac", E), ("ref_bands", E), ("ref_vectors", E)],
        [
            ("band_indices", None),
            ("energy_window", None),
            ("weights", None),
            ("model_band_indices", None),
        ],
    )
    _check_sig(
        sr.export_wannier90,
        [("model", E), ("params", E), ("seed_path", E)],
        [("digits", 16)],
    )
    _check_sig(
        sr.WannierModel.__init__,
        [("self", E), ("system_R", E), ("crystal", E)],
        [
            ("spin_order", E),
            ("max_band_defect_ev", None),
            ("lattice_atol", 1e-3),
            ("hermitize_tol", 1e-5),
        ],
    )
    _check_sig(
        sr.WannierModel.from_arrays,
        [("crystal", E), ("iRvec", E), ("H_R", E), ("frac_centres", E)],
        [
            ("spin_order", E),
            ("AA_R", None),
            ("SS_R", None),
            ("max_band_defect_ev", None),
            ("hermitize_tol", 1e-5),
        ],
    )
    _check_sig(
        sr.WannierModel.project_eigenpairs,
        [("self", E), ("model", E), ("kpoints_frac", E)],
        [("win_path", None), ("max_centre_drift", 0.45)],
    )
    _check_sig(
        sr.load_wannier90,
        [("seed_or_path", E), ("crystal", E)],
        [
            ("spin_order", E),
            ("format", "auto"),
            ("skip", ()),
            ("max_band_defect_ev", None),
            ("lattice_atol", 1e-3),
            ("hermitize_tol", 1e-5),
        ],
    )
    _check_sig(
        sr.compute_responses,
        [("model", E), ("params", None), ("observables", sr.DEFAULT_OBSERVABLES)],
        [
            ("efermi", 0.0),
            ("nk", (8, 8, 8)),
            ("kshift", (0.0, 0.0, 0.0)),
            ("temp_k", 0.0),
            ("eta_ev", 0.0),
            ("tau_fs", 1.0),
            ("degen_thresh", 1e-6),
            ("symmetry", "auto"),
            ("use_irred_kpt", False),
            ("two_d", False),
            ("external_terms", False),
            ("spin_current_type", "simple"),
            ("symmetry_atol", 1e-6),
            ("symmetry_abs_tol", 1e-9),
        ],
    )
    _check_sig(
        sr.converge_kmesh,
        [("evaluate", E), ("crystal", E)],
        [
            ("dk_inv_a", 0.15),
            ("nk0", None),
            ("two_d", False),
            ("kshift", (0.0, 0.0, 0.0)),
            ("rtol", 1e-2),
            ("atol", 0.0),
            ("max_kpoints", 200_000),
        ],
    )
    _check_sig(
        sr.kubo_streda,
        [
            ("model", E),
            ("params", None),
            ("observables", ("dos", "drude", "ahc", "hall_vector", "shc", "spin_drude")),
        ],
        [
            ("efermi", 0.0),
            ("nk", (8, 8, 8)),
            ("kshift", (0.0, 0.0, 0.0)),
            ("eta_ev", 0.01),
            ("temp_k", 0.0),
            ("two_d", False),
            ("include_fermi_sea", False),
            ("symmetry", "auto"),
            ("symmetry_atol", 1e-6),
            ("symmetry_abs_tol", 1e-9),
        ],
    )
    _check_sig(
        sr.converge_kmesh,
        [("evaluate", E), ("crystal", E)],
        [
            ("dk_inv_a", 0.15),
            ("nk0", None),
            ("two_d", False),
            ("kshift", (0.0, 0.0, 0.0)),
            ("rtol", 1e-2),
            ("atol", 0.0),
            ("max_kpoints", 200_000),
        ],
    )

    # Verify removed keyword arguments raise TypeError at call time
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    model = sr.build_model(crystal, {"Ru": ["dxy"]}, max_shell=3)
    kpts = [[0.1, 0.2, 0.3], [0.25, 0.15, 0.35]]
    eb = model.bands(kpts, RUO2_3SHELL_JX_PARAMS)

    for removed_kw in (
        {"ref_weights": [[[0.0]]]},
        {"weight_ops": [[[1.0]]]},
        {"degen_thresh": 0.03},
    ):
        with pytest.raises(TypeError):
            sr.fit_bands(model, kpts, eb, RUO2_3SHELL_JX_PARAMS, **removed_kw)

    for removed_kw in (
        {"broadening": "fermi"},
        {"symmetrize": True},
        {"check_symmetry": True},
        {"engine": "wannierberri"},
        {"num_proc": 1},
    ):
        with pytest.raises(TypeError):
            sr.compute_responses(model, RUO2_3SHELL_JX_PARAMS, ("ahc",), nk=(2, 2, 2), **removed_kw)

    for removed_kw in (
        {"symmetrize": True},
        {"check_symmetry": True},
        {"use_irred_kpt": False},
        {"broadening": "lorentzian"},
        {"num_proc": 1},
    ):
        with pytest.raises(TypeError):
            sr.kubo_streda(model, RUO2_3SHELL_JX_PARAMS, ("ahc",), nk=(2, 2, 2), **removed_kw)


def test_wheel_build_spdx_license_version_1_1_0_and_pip_check(tmp_path):
    """Build wheel into tmp_path via `pip wheel --no-deps --no-build-isolation` without touching repo."""
    src_copy = tmp_path / "src_pkg"
    whl_dir = tmp_path / "wheelhouse"
    src_copy.mkdir()
    whl_dir.mkdir()

    # Copy package metadata and src into tmp_path so setuptools never writes egg-info/build into SYMRESP_REPO
    shutil.copy2(SYMRESP_REPO / "pyproject.toml", src_copy / "pyproject.toml")
    shutil.copy2(SYMRESP_REPO / "LICENSE", src_copy / "LICENSE")
    shutil.copy2(SYMRESP_REPO / "README.md", src_copy / "README.md")
    shutil.copytree(SYMRESP_REPO / "src", src_copy / "src")

    py_exe = Path(sys.executable)
    cur_sp = Path(sysconfig.get_paths()["purelib"])
    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }

    pip_extra_dir: Path | None = None
    if importlib.util.find_spec("pip") is None:
        # Fallback for local venvs created without pip (e.g. ~/.cache/symresp/venv)
        cand = sorted(Path("/opt/homebrew/lib").glob("python*/site-packages/pip"), reverse=True)
        if not cand:
            pytest.skip("pip not installed in active Python environment")
        pip_pkg = cand[0]
        pip_extra_dir = tmp_path / "pip_only"
        pip_extra_dir.mkdir()
        (pip_extra_dir / "pip").symlink_to(pip_pkg)

    build_env = dict(base_env)
    if pip_extra_dir is not None:
        build_env["PYTHONPATH"] = str(pip_extra_dir)

    res = subprocess.run(
        [
            str(py_exe),
            "-W",
            "default",
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(whl_dir),
            str(src_copy),
        ],
        cwd=str(tmp_path),
        env=build_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    assert res.returncode == 0, combined
    assert "SetuptoolsDeprecationWarning" not in combined, combined
    assert "project.license as a TOML table is deprecated" not in combined, combined

    wheels = list(whl_dir.glob("*.whl"))
    assert len(wheels) == 1
    whl_path = wheels[0]
    assert whl_path.name == "symresp-1.1.0-py3-none-any.whl"

    with zipfile.ZipFile(whl_path) as zf:
        names = set(zf.namelist())
        assert "symresp-1.1.0.dist-info/METADATA" in names
        assert any(n.endswith("LICENSE") and "symresp-1.1.0.dist-info" in n for n in names), names
        meta = zf.read("symresp-1.1.0.dist-info/METADATA").decode("utf-8")
    assert "Version: 1.1.0" in meta
    assert "Requires-Python: >=3.12" in meta
    assert "Requires-Dist: wannierberri==26.11" in meta
    assert "Requires-Dist: magnetictb>=0.1.0" in meta
    assert "License-Expression: MIT" in meta

    # Install built 1.1.0 wheel into an ephemeral venv layered over runtime deps and verify `pip check`
    ref_py, ref_sp = py_exe, cur_sp
    env_venv = os.environ.get("SYMRESP_PIP_CHECK_VENV")
    if env_venv:
        cand_py = Path(env_venv) / "bin/python"
        cand_sps = list((Path(env_venv) / "lib").glob("python*/site-packages"))
        if cand_py.is_file() and cand_sps:
            ref_py, ref_sp = cand_py, cand_sps[0]

    chk_venv = tmp_path / "pip_check_venv"
    subprocess.run([str(ref_py), "-m", "venv", "--without-pip", str(chk_venv)], check=True)
    chk_sp = next((chk_venv / "lib").glob("python*/site-packages"))
    for item in ref_sp.iterdir():
        if not item.name.startswith("symresp"):
            (chk_sp / item.name).symlink_to(item)

    chk_env = dict(base_env)
    if pip_extra_dir is not None:
        chk_env["PYTHONPATH"] = str(pip_extra_dir)

    inst = subprocess.run(
        [str(chk_venv / "bin/python"), "-m", "pip", "install", "--no-deps", str(whl_path)],
        cwd=str(tmp_path),
        env=chk_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert inst.returncode == 0, inst.stderr

    chk = subprocess.run(
        [str(chk_venv / "bin/python"), "-m", "pip", "check"],
        cwd=str(tmp_path),
        env=chk_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if importlib.util.find_spec("fastapi") is not None or env_venv:
        assert chk.returncode == 0, f"pip check failed: {chk.stdout} {chk.stderr}"
        assert "No broken requirements found" in chk.stdout
    else:
        bad = [line for line in chk.stdout.splitlines() if line.strip().lower().startswith("symresp ")]
        assert not bad, f"symresp has broken requirements: {bad}"
