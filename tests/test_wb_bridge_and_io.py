"""Section 4: `wb_bridge`, Serial `.mmn`, FD Hygiene, `.spn` Provenance, & `project_eigenpairs`."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from scipy.constants import physical_constants
from scipy.io import FortranFile
import symresp as sr
import symresp.wb_bridge as sr_wb

from conftest import (
    FE_SEED,
    MN3SN_DIR,
    PAULI,
    PT_SEED,
    SYMRESP_RUNS,
    TAAS_DIR,
    TE_NPZ_DIR,
    TE_WIN,
    make_ruo2_crystal_and_roig_params,
    make_wb_system,
    require_external,
)

BOHR_TO_ANG = float(physical_constants["Bohr radius"][0] * 1e10)


def _pt_crystal() -> sr.PreparedCrystal:
    from symresp.wb_bridge import wb_context

    with wb_context():
        from wannierberri.w90files.win import WIN

        win = WIN.from_w90_file(str(PT_SEED))
    cr = sr.prepare_crystal_from_arrays(win["unit_cell_cart"], win["atoms_frac"], win["atoms_names"])
    assert cr.bns == "225.117"
    return cr


def test_unguarded_toplevel_spawn_mmn_child_subprocess(tmp_path):
    """ISSUE-02: standalone top-level script with spawn start method (NO __main__ guard) exits 0 in < 15 s."""
    require_external(
        Path(f"{PT_SEED}.chk"),
        Path(f"{PT_SEED}.eig"),
        Path(f"{PT_SEED}.mmn"),
        Path(f"{PT_SEED}.win"),
        label="Pt Wannier90 DFT bundle",
    )
    child_script = tmp_path / "unguarded_spawn_load.py"
    child_script.write_text(
        textwrap.dedent(
            f"""\
            import multiprocessing as mp
            mp.set_start_method("spawn", force=True)

            import warnings
            import symresp as sr
            from symresp.wb_bridge import wb_context

            pt_seed = {str(PT_SEED)!r}
            with wb_context():
                from wannierberri.w90files.win import WIN
                win = WIN.from_w90_file(pt_seed)

            crystal = sr.prepare_crystal_from_arrays(win["unit_cell_cart"], win["atoms_frac"], win["atoms_names"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wm = sr.load_wannier90(pt_seed, crystal, spin_order="interlaced", format="w90")

            assert wm.num_wann == 18
            assert {{"Ham", "AA", "SS", "SH", "SR", "SHR", "SA", "SHA"}} <= wm.available_matrices
            print("SPAWN_LOAD_OK", sorted(wm.available_matrices))
            """
        ),
        encoding="utf-8",
    )

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(Path(sr.__file__).resolve().parents[1]),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    res = subprocess.run(
        [sys.executable, str(child_script)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "SPAWN_LOAD_OK" in res.stdout
    assert "RuntimeError" not in res.stderr and "bootstrapping" not in res.stderr


def _write_unformatted_uxu(path: Path, arr: np.ndarray) -> None:
    """Write unformatted Fortran .uHu file matching wannierberri.w90files.xxu.UXU layout."""
    NK, NNB, _, NB, _ = arr.shape
    with FortranFile(str(path), mode="w", header_dtype=np.uint32) as ff:
        hdr = b"Synthetic UXU file".ljust(60, b" ")
        ff.write_record(np.frombuffer(hdr, dtype=np.uint8))
        ff.write_record(np.array([NB, NK, NNB], dtype=np.int32))
        for ik in range(NK):
            for ib2 in range(NNB):
                for ib1 in range(NNB):
                    blk = arr[ik, ib1, ib2]
                    rec = np.stack((blk.real, blk.imag), axis=-1).transpose(2, 1, 0).ravel(order="F")
                    ff.write_record(rec.astype(np.float64))


def _write_unformatted_sxu(path: Path, arr: np.ndarray) -> None:
    """Write unformatted Fortran .sHu file matching wannierberri.w90files.xxu.SXU layout."""
    NK, NNB, NB, _, _ = arr.shape
    with FortranFile(str(path), mode="w", header_dtype=np.uint32) as ff:
        hdr = b"Synthetic SXU file".ljust(60, b" ")
        ff.write_record(np.frombuffer(hdr, dtype=np.uint8))
        ff.write_record(np.array([NB, NK, NNB], dtype=np.int32))
        for ik in range(NK):
            for ib in range(NNB):
                for ipol in range(3):
                    blk = arr[ik, ib, :, :, ipol]
                    rec = np.stack((blk.real, blk.imag), axis=-1).transpose(2, 1, 0).ravel(order="F")
                    ff.write_record(rec.astype(np.float64))


def test_serial_mmn_complex_nonsymmetric_and_asymmetric_bk_reorder_parity(tmp_path):
    """TRAP ISSUE-02: complex non-symmetric M_{mn} + asymmetric neighbor permutation + uHu/sHu bk_reorder parity."""
    rng = np.random.default_rng(202602)
    mp_grid = np.array([2, 2, 2], dtype=int)
    kpts_red = np.array(
        [[ix / 2.0, iy / 2.0, iz / 2.0] for ix in range(2) for iy in range(2) for iz in range(2)],
        dtype=np.float64,
    )
    recip_lat = 2.0 * np.pi * np.diag([1.0 / 3.1, 1.0 / 3.4, 1.0 / 3.9])
    NB = 3

    with sr_wb.wb_context() as wb:
        from wannierberri.w90files.bkvectors import BKVectors
        from wannierberri.w90files.mmn import MMN
        from wannierberri.w90files.xxu import SHU, UHU

        bkv_serial = BKVectors.from_kpoints(recip_lattice=recip_lat, mp_grid=mp_grid, kpoints_red=kpts_red)
        bkv_stock = BKVectors.from_kpoints(recip_lattice=recip_lat, mp_grid=mp_grid, kpoints_red=kpts_red)
        NK = bkv_serial.NK
        NNB = bkv_serial.NNB
        assert NK == 8 and NNB == 6

        # Build distinct asymmetric permutations per ik (3-cycles where pi != pi^{-1})
        perms = []
        base_cycle = [2, 0, 1, 5, 3, 4]  # order-3 permutation: inverse is [1, 2, 0, 4, 5, 3] != base_cycle!
        for ik in range(NK):
            p = list(base_cycle)
            if ik % 2 == 1:
                p = [1, 2, 0, 5, 3, 4]
            assert [p[p[i]] for i in range(NNB)] != list(range(NNB))  # confirms asymmetric permutation!
            perms.append(np.array(p, dtype=int))

        # True canonical complex non-symmetric matrices (M_{mn} != M_{nm} and M_{mn} != M_{nm}^*)
        M_canon = rng.standard_normal((NK, NNB, NB, NB)) + 1j * rng.standard_normal((NK, NNB, NB, NB))
        for ik in range(NK):
            for ib in range(NNB):
                blk = M_canon[ik, ib]
                assert not np.allclose(blk, blk.T) and not np.allclose(blk, blk.conj().T)

        UHU_canon = rng.standard_normal((NK, NNB, NNB, NB, NB)) + 1j * rng.standard_normal((NK, NNB, NNB, NB, NB))
        SHU_canon = rng.standard_normal((NK, NNB, NB, NB, 3)) + 1j * rng.standard_normal((NK, NNB, NB, NB, 3))

        # Write shuffled .mmn (remember Wannier90 writes column-major (m, n): n outer, m inner!)
        seed = tmp_path / "synth"
        mmn_lines = ["Synthetic complex non-symmetric MMN", f"  {NB}  {NK}  {NNB}"]
        UHU_file = np.empty_like(UHU_canon)
        SHU_file = np.empty_like(SHU_canon)
        for ik in range(NK):
            perm = perms[ik]
            # File position j holds canonical neighbor perm[j]
            UHU_file[ik] = UHU_canon[ik][np.ix_(perm, perm)]
            SHU_file[ik] = SHU_canon[ik, perm]
            for j in range(NNB):
                orig_ib = int(perm[j])
                nb_k = int(bkv_serial.neighbours[ik][orig_ib]) + 1
                g_vec = bkv_serial.G[ik][orig_ib]
                mmn_lines.append(f"  {ik + 1}  {nb_k}  {int(g_vec[0])}  {int(g_vec[1])}  {int(g_vec[2])}")
                blk = M_canon[ik, orig_ib]
                for n_col in range(NB):
                    for m_row in range(NB):
                        val = blk[m_row, n_col]
                        re_s = f"{val.real:.16e}"
                        im_s = f"{val.imag:.16e}".replace("e", "E" if m_row % 2 == 0 else "e")
                        mmn_lines.append(f"  {re_s}  {im_s}")

        Path(f"{seed}.mmn").write_text("\n".join(mmn_lines) + "\n", encoding="utf-8")
        _write_unformatted_uxu(Path(f"{seed}.uHu"), UHU_file)
        _write_unformatted_sxu(Path(f"{seed}.sHu"), SHU_file)

        mmn_ser = sr_wb._read_mmn_serial(wb, str(seed), bkv_serial)
        mmn_ref = MMN.from_w90_file(str(seed), bkvec=bkv_stock, npar=1)

        assert mmn_ser.bk_reorder == mmn_ref.bk_reorder
        for ik in range(NK):
            assert mmn_ser.bk_reorder[ik] != list(perms[ik])  # inverse gather != forward shuffle
            assert np.array_equal(mmn_ser.data[ik], mmn_ref.data[ik])
            assert np.allclose(mmn_ser.data[ik], M_canon[ik], atol=1e-15, rtol=0.0)
            assert np.array_equal(bkv_serial.neighbours[ik], bkv_stock.neighbours[ik])
            assert np.array_equal(bkv_serial.G[ik], bkv_stock.G[ik])

        # Also verify _read_mmn_serial accepts Fortran D/d exponents cleanly
        bkv_fort = BKVectors.from_kpoints(recip_lattice=recip_lat, mp_grid=mp_grid, kpoints_red=kpts_red)
        seed_d = tmp_path / "synth_d"
        Path(f"{seed_d}.mmn").write_text(
            "\n".join(mmn_lines).replace("e+", "D+").replace("e-", "d-") + "\n",
            encoding="utf-8",
        )
        mmn_fort = sr_wb._read_mmn_serial(wb, str(seed_d), bkv_fort)
        for ik in range(NK):
            assert np.array_equal(mmn_fort.data[ik], mmn_ref.data[ik])

        uhu_ser = UHU.from_w90_file(str(seed), formatted=False, bk_reorder=mmn_ser.bk_reorder)
        uhu_ref = UHU.from_w90_file(str(seed), formatted=False, bk_reorder=mmn_ref.bk_reorder)
        shu_ser = SHU.from_w90_file(str(seed), formatted=False, bk_reorder=mmn_ser.bk_reorder)
        shu_ref = SHU.from_w90_file(str(seed), formatted=False, bk_reorder=mmn_ref.bk_reorder)
        for ik in range(NK):
            assert np.array_equal(uhu_ser.data[ik], uhu_ref.data[ik])
            assert np.allclose(uhu_ser.data[ik], UHU_canon[ik], atol=1e-15, rtol=0.0)
            assert np.array_equal(shu_ser.data[ik], shu_ref.data[ik])
            assert np.allclose(shu_ser.data[ik], SHU_canon[ik], atol=1e-15, rtol=0.0)


def test_strict_fd_and_unraisable_resource_warning_subprocess(tmp_path):
    """BLOCKER 02/10: -W error::ResourceWarning + sys.unraisablehook + caller logger + FD path check."""
    require_external(
        Path(f"{PT_SEED}.chk"),
        Path(f"{PT_SEED}.eig"),
        Path(f"{PT_SEED}.mmn"),
        Path(f"{PT_SEED}.spn"),
        Path(f"{PT_SEED}.sHu"),
        MN3SN_DIR / "Mn3Sn_tb.dat",
        MN3SN_DIR / "POSCAR",
        label="Pt/Mn3Sn DFT bundles",
    )
    fd_script = tmp_path / "fd_hygiene_check.py"
    fd_script.write_text(
        textwrap.dedent(
            f"""\
            import fcntl
            import gc
            import io
            import logging
            import os
            from pathlib import Path
            import shutil
            import sys
            import warnings

            unraisable_events = []

            def _hook(args):
                unraisable_events.append((args.exc_type.__name__, str(args.exc_value)))

            sys.unraisablehook = _hook

            # Configure caller wannierberri logger BEFORE importing symresp
            wb_logger = logging.getLogger("wannierberri")
            caller_stream = io.StringIO()
            caller_handler = logging.StreamHandler(caller_stream)
            wb_logger.handlers[:] = [caller_handler]
            wb_logger.setLevel(logging.INFO)
            wb_logger.propagate = True

            import numpy as np
            from pymatgen.io.vasp import Poscar
            import symresp as sr
            from symresp.wb_bridge import wb_context

            def _open_fd_paths():
                out = {{}}
                for fd in range(3, 512):
                    try:
                        os.fstat(fd)
                    except OSError:
                        continue
                    try:
                        if hasattr(fcntl, "F_GETPATH"):
                            raw = fcntl.fcntl(fd, fcntl.F_GETPATH, b"\\x00" * 1024)
                            p = raw.split(b"\\x00", 1)[0].decode("utf-8", errors="replace")
                        else:
                            p = os.readlink(f"/proc/self/fd/{{fd}}")
                    except OSError:
                        p = "<non-path>"
                    out[fd] = p
                return out

            def _assert_clean_state(tag):
                gc.collect()
                gc.collect()
                assert wb_logger.handlers == [caller_handler], f"{{tag}}: handlers mutated: {{wb_logger.handlers}}"
                assert wb_logger.level == logging.INFO, f"{{tag}}: level mutated: {{wb_logger.level}}"
                assert wb_logger.propagate is True, f"{{tag}}: propagate mutated: {{wb_logger.propagate}}"
                assert not unraisable_events, f"{{tag}}: unraisable events: {{unraisable_events}}"
                paths = _open_fd_paths()
                leaked = {{
                    fd: p for fd, p in paths.items()
                    if "symresp-wb-" in p or any(p.endswith(ext) for ext in (".chk", ".eig", ".mmn", ".spn", ".sHu", ".sIu", ".uHu", "_hr.dat", "_tb.dat"))
                }}
                assert not leaked, f"{{tag}}: leaked open FDs: {{leaked}}"
                return len(paths)

            pt_seed = Path({str(PT_SEED)!r})
            mn3sn_dir = Path({str(MN3SN_DIR)!r})
            ru_hr = Path({str(SYMRESP_RUNS / "ruo2/roig/RuO2_roig_Jx_hr.dat")!r})
            taas_xz = Path({str(TAAS_DIR / "TaAs_hr.dat.xz")!r})
            work = Path({str(tmp_path / "fd_work")!r})
            work.mkdir(exist_ok=True)

            with wb_context():
                from wannierberri.w90files.win import WIN
                pt_win = WIN.from_w90_file(str(pt_seed))
            cr_pt = sr.prepare_crystal_from_arrays(pt_win["unit_cell_cart"], pt_win["atoms_frac"], pt_win["atoms_names"])
            _assert_clean_state("after_wb_init")

            # 1) Normal loads across w90 (.chk+.eig+.mmn+.spn+.sHu+.sIu), w90 without .nnkp (.chk+.eig only), tb, hr, hr.xz
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                wm_pt = sr.load_wannier90(pt_seed, cr_pt, spin_order="interlaced", format="w90")
                assert {{"Ham", "AA", "SS", "SH", "SA", "SHA"}} <= wm_pt.available_matrices
            fd_baseline = _assert_clean_state("normal_pt_w90")

            # .chk + .eig alone without .nnkp (use spin_order="spinless" because Pt.chk has 1.587 A spread-shifted MLWF centres without .spn)
            no_nnkp = work / "no_nnkp"
            no_nnkp.mkdir()
            os.symlink(f"{{pt_seed}}.chk", no_nnkp / "Pt.chk")
            os.symlink(f"{{pt_seed}}.eig", no_nnkp / "Pt.eig")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                wm_ce = sr.load_wannier90(no_nnkp / "Pt", cr_pt, spin_order="spinless", format="w90")
                assert wm_ce.num_wann == 18
            _assert_clean_state("normal_chk_eig_no_nnkp")

            # _tb.dat load
            tb_file = mn3sn_dir / "Mn3Sn_tb.dat"
            L_tb = np.array([ln.split()[:3] for ln in tb_file.read_text().splitlines()[1:4]], dtype=float)
            s_mn = Poscar.from_file(str(mn3sn_dir / "POSCAR"), check_for_POTCAR=False).structure
            cr_mn = sr.prepare_crystal_from_arrays(L_tb, s_mn.frac_coords, [x.symbol for x in s_mn.species])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                wm_tb = sr.load_wannier90(tb_file, cr_mn, spin_order="spinless", format="tb")
                assert wm_tb.num_wann == 84
            _assert_clean_state("normal_tb")

            # _hr.dat and _hr.dat.xz loads
            L_ru = np.diag([4.4968, 4.4968, 3.1049])
            frac_ru = [[0, 0, 0], [0.5, 0.5, 0.5], [0.30558, 0.30558, 0], [0.69442, 0.69442, 0],
                       [0.80558, 0.19442, 0.5], [0.19442, 0.80558, 0.5]]
            mom_ru = [[1, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 4
            cr_ru = sr.prepare_crystal_from_arrays(L_ru, frac_ru, ["Ru", "Ru", "O", "O", "O", "O"], mom_ru)
            wm_hr = sr.load_wannier90(ru_hr, cr_ru, spin_order="interlaced", format="hr")
            assert wm_hr.num_wann == 4
            _assert_clean_state("normal_hr")

            # 2) Failing / truncated loads across .spn, .mmn, .sHu, _hr.dat, _tb.dat
            for round_idx in range(2):
                # Truncated .spn
                d_spn = work / f"bad_spn_{{round_idx}}"
                d_spn.mkdir()
                for ext in ("chk", "eig", "mmn"):
                    os.symlink(f"{{pt_seed}}.{{ext}}", d_spn / f"Pt.{{ext}}")
                (d_spn / "Pt.spn").write_bytes(Path(f"{{pt_seed}}.spn").read_bytes()[:96])
                try:
                    sr.load_wannier90(d_spn / "Pt", cr_pt, spin_order="spn", format="w90")
                except Exception:
                    pass
                else:
                    raise AssertionError("truncated .spn did not fail")
                _assert_clean_state(f"bad_spn_{{round_idx}}")

                # Truncated .mmn
                d_mmn = work / f"bad_mmn_{{round_idx}}"
                d_mmn.mkdir()
                for ext in ("chk", "eig"):
                    os.symlink(f"{{pt_seed}}.{{ext}}", d_mmn / f"Pt.{{ext}}")
                (d_mmn / "Pt.mmn").write_text("bad mmn\\n18 64 12\\n1 2 0 0 0\\n1.0 2.0\\n", encoding="utf-8")
                try:
                    sr.load_wannier90(d_mmn / "Pt", cr_pt, spin_order="interlaced", format="w90")
                except Exception:
                    pass
                else:
                    raise AssertionError("truncated .mmn did not fail")
                _assert_clean_state(f"bad_mmn_{{round_idx}}")

                # Truncated .sHu
                d_shu = work / f"bad_shu_{{round_idx}}"
                d_shu.mkdir()
                for ext in ("chk", "eig", "mmn", "spn"):
                    os.symlink(f"{{pt_seed}}.{{ext}}", d_shu / f"Pt.{{ext}}")
                (d_shu / "Pt.sHu").write_bytes(Path(f"{{pt_seed}}.sHu").read_bytes()[:120])
                try:
                    sr.load_wannier90(d_shu / "Pt", cr_pt, spin_order="spn", format="w90")
                except Exception:
                    pass
                else:
                    raise AssertionError("truncated .sHu did not fail")
                _assert_clean_state(f"bad_shu_{{round_idx}}")

                # Malformed _hr.dat
                d_hr = work / f"bad_hr_{{round_idx}}"
                d_hr.mkdir()
                (d_hr / "ru_hr.dat").write_text("bad hr\\n4\\n3\\n1 1 1\\n0 0 0 1 1 not_a_float 0.0\\n", encoding="utf-8")
                shutil.copy2(ru_hr.parent / "RuO2_roig_Jx_centres.xyz", d_hr / "ru_centres.xyz")
                try:
                    sr.load_wannier90(d_hr / "ru_hr.dat", cr_ru, spin_order="interlaced", format="hr")
                except Exception:
                    pass
                else:
                    raise AssertionError("malformed _hr.dat did not fail")
                _assert_clean_state(f"bad_hr_{{round_idx}}")

                # Malformed _tb.dat
                d_tb = work / f"bad_tb_{{round_idx}}"
                d_tb.mkdir()
                (d_tb / "bad_tb.dat").write_text("truncated tb\\n1.0 0.0 0.0\\n0.0 1.0 0.0\\n", encoding="utf-8")
                try:
                    sr.load_wannier90(d_tb / "bad_tb.dat", cr_mn, spin_order="spinless", format="tb")
                except Exception:
                    pass
                else:
                    raise AssertionError("malformed _tb.dat did not fail")
                fd_now = _assert_clean_state(f"bad_tb_{{round_idx}}")

            assert fd_now <= fd_baseline + 2, f"FD count grew from {{fd_baseline}} to {{fd_now}}"
            print("FD_HYGIENE_OK", fd_baseline, fd_now)
            """
        ),
        encoding="utf-8",
    )

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(Path(sr.__file__).resolve().parents[1]),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    res = subprocess.run(
        [sys.executable, "-W", "error::ResourceWarning", str(fd_script)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "FD_HYGIENE_OK" in res.stdout


def test_explicit_spn_provenance_and_shift_invariance(tmp_path):
    """BLOCKER C6 & ISSUE-08 (external DFT): .spn provenance, E -> E+C shift invariance, skip=('spn',), Te 0-D num_wann."""
    require_external(
        Path(f"{PT_SEED}.chk"),
        Path(f"{PT_SEED}.eig"),
        Path(f"{PT_SEED}.mmn"),
        Path(f"{PT_SEED}.spn"),
        Path(f"{FE_SEED}.chk"),
        Path(f"{FE_SEED}.eig"),
        Path(f"{FE_SEED}.mmn"),
        TE_NPZ_DIR,
        TE_WIN,
        label="Pt/Fe/Te DFT bundles",
    )
    cr_pt = _pt_crystal()
    pt_mu = np.array([13.7899, 18.1299], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wm_inter = sr.load_wannier90(PT_SEED, cr_pt, spin_order="interlaced", format="w90")
        wm_spn = sr.load_wannier90(PT_SEED, cr_pt, spin_order="spn", format="w90")

    assert wm_inter._ab_initio_spn is True
    assert wm_spn._ab_initio_spn is True
    assert wm_inter.available_matrices == wm_spn.available_matrices
    for mat_key in ("Ham", "AA", "SS", "SH", "SR", "SHR", "SA", "SHA"):
        assert np.array_equal(wm_inter._system.get_R_mat(mat_key), wm_spn._system.get_R_mat(mat_key)), mat_key

    # Verify SS is genuine ab-initio .spn (has nonzero off-R blocks), not ideal onsite Pauli
    iR_pt = np.asarray(wm_inter._system.rvec.iRvec)
    off_r = np.any(iR_pt != 0, axis=1)
    assert float(np.max(np.abs(wm_inter._system.get_R_mat("SS")[off_r]))) > 1e-3

    for sct in ("simple", "qiao", "ryoo"):
        r_i = sr.compute_responses(
            wm_inter, observables=("shc",), efermi=pt_mu, nk=(4, 4, 4), temp_k=300.0,
            external_terms=True, spin_current_type=sct, symmetry="raw",
        )
        r_s = sr.compute_responses(
            wm_spn, observables=("shc",), efermi=pt_mu, nk=(4, 4, 4), temp_k=300.0,
            external_terms=True, spin_current_type=sct, symmetry="raw",
        )
        assert np.array_equal(r_i.values["shc"], r_s.values["shc"]), sct

    # True energy-origin shift invariance (E -> E + C, mu -> mu + C via shifted .eig file before operator build)
    shift_c = 13.7
    sh_dir = tmp_path / "pt_shifted"
    sh_dir.mkdir()
    for ext in ("chk", "mmn", "spn", "win"):
        os.symlink(f"{PT_SEED}.{ext}", sh_dir / f"Pt.{ext}")
    eig_lines = []
    for ln in Path(f"{PT_SEED}.eig").read_text(encoding="utf-8").splitlines():
        pts = ln.split()
        if len(pts) == 3:
            eig_lines.append(f"  {pts[0]}  {pts[1]}  {float(pts[2]) + shift_c:.14f}")
    (sh_dir / "Pt.eig").write_text("\n".join(eig_lines) + "\n", encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wm_unshifted = sr.load_wannier90(
            PT_SEED, cr_pt, spin_order="interlaced", format="w90", skip=("sHu", "sIu")
        )
        wm_shifted = sr.load_wannier90(
            sh_dir / "Pt", cr_pt, spin_order="interlaced", format="w90", skip=("sHu", "sIu")
        )

    # Verify real-space operator gauge-covariant shift identities directly:
    # Ham_C == Ham_0 + C * I_{R=0}, SH_C == SH_0 + C * SS, SHR_C == SHR_0 + C * SR
    r0_idx = int(np.where((iR_pt[:, 0] == 0) & (iR_pt[:, 1] == 0) & (iR_pt[:, 2] == 0))[0][0])
    ham_exp = wm_unshifted._system.get_R_mat("Ham").copy()
    ham_exp[r0_idx] += shift_c * np.eye(wm_unshifted.num_wann)
    assert float(np.max(np.abs(wm_shifted._system.get_R_mat("Ham") - ham_exp))) < 1e-12
    assert float(
        np.max(
            np.abs(
                wm_shifted._system.get_R_mat("SH")
                - (wm_unshifted._system.get_R_mat("SH") + shift_c * wm_unshifted._system.get_R_mat("SS"))
            )
        )
    ) < 1e-13
    assert float(
        np.max(
            np.abs(
                wm_shifted._system.get_R_mat("SHR")
                - (wm_unshifted._system.get_R_mat("SHR") + shift_c * wm_unshifted._system.get_R_mat("SR"))
            )
        )
    ) < 1e-13

    # Evaluate Qiao SHC on an off-hotspot shifted mesh kshift=(0.11, 0.23, 0.37) (kshift=(0,0,0) on 4^3 hits a
    # high-symmetry band-crossing hotspot that symresp explicitly flags)
    r_qiao_0 = sr.compute_responses(
        wm_unshifted, observables=("shc",), efermi=pt_mu, nk=(4, 4, 4), kshift=(0.11, 0.23, 0.37),
        temp_k=300.0, external_terms=True, spin_current_type="qiao", symmetry="raw",
    )
    r_qiao_c = sr.compute_responses(
        wm_shifted, observables=("shc",), efermi=pt_mu + shift_c, nk=(4, 4, 4), kshift=(0.11, 0.23, 0.37),
        temp_k=300.0, external_terms=True, spin_current_type="qiao", symmetry="raw",
    )
    rel_shift_err = float(
        np.linalg.norm(r_qiao_c.values["shc"] - r_qiao_0.values["shc"]) / np.linalg.norm(r_qiao_0.values["shc"])
    )
    assert rel_shift_err < 1e-10, f"Qiao SHC energy-origin shift error {rel_shift_err:.3e} >= 1e-10"

    # skip=('spn',) on Pt catches Pt.chk's 1.587 A spread-shifted spin-pair separation (> 0.05 A), while on Fe
    # (0.031 A <= 0.05 A) with a companion .spn, skip=('spn',) falls back to synthetic Pauli SS (_ab_initio_spn=False),
    # refuses qiao/ryoo, and warns on external_terms=True!
    with pytest.raises(ValueError, match="unwrapped Wannier spin-pair separation"):
        sr.load_wannier90(PT_SEED, cr_pt, spin_order="interlaced", format="w90", skip=("spn",))

    fe_spn_dir = tmp_path / "fe_spn_bundle"
    fe_spn_dir.mkdir()
    for ext in ("chk", "eig", "mmn"):
        os.symlink(f"{FE_SEED}.{ext}", fe_spn_dir / f"Fe.{ext}")
    # Write a valid binary Fe.spn (nbnd=18, NK=512 from Fe.eig) so Fe has .chk+.eig+.mmn+.spn!
    with sr_wb.wb_context() as wb:
        wd_fe = wb.WannierData.from_w90_files(seedname=str(FE_SEED), files=["chk", "eig"], npar=1, readnnkp=False)
        sys_fe0 = wb.system.System_R.from_wannierdata(wd_fe, berry=False, silent=True)
        L_fe = np.asarray(sys_fe0.real_lattice, dtype=np.float64)
        nb_fe = int(wd_fe.get_file("eig").NB)
        nk_fe = int(wd_fe.get_file("eig").NK)
    cr_fe = sr.prepare_crystal_from_arrays(L_fe, [[0.0, 0.0, 0.0]], ["Fe"], [[0.0, 0.0, -2.31]])
    indm, indn = np.tril_indices(nb_fe)
    spn_blk = np.zeros((3, nb_fe, nb_fe), dtype=np.complex128)
    for s_i in range(3):
        spn_blk[s_i] = np.kron(np.eye(nb_fe // 2), PAULI[s_i])
    spn_rec = spn_blk[:, indn, indm].ravel(order="F")
    with FortranFile(str(fe_spn_dir / "Fe.spn"), mode="w", header_dtype=np.uint32) as ff:
        ff.write_record(np.frombuffer(b"Synthetic Fe SPN".ljust(60, b" "), dtype=np.uint8))
        ff.write_record(np.array([nb_fe, nk_fe], dtype=np.int32))
        for _ in range(nk_fe):
            ff.write_record(spn_rec)

    wm_fe_spn = sr.load_wannier90(fe_spn_dir / "Fe", cr_fe, spin_order="interlaced", format="w90")
    assert wm_fe_spn._ab_initio_spn is True
    assert {"Ham", "AA", "SS", "SH", "SR", "SHR"} <= wm_fe_spn.available_matrices

    wm_nospn = sr.load_wannier90(fe_spn_dir / "Fe", cr_fe, spin_order="interlaced", format="w90", skip=("spn",))
    assert wm_nospn._ab_initio_spn is False
    assert "SS" in wm_nospn.available_matrices
    assert not ({"SH", "SR", "SHR", "SA", "SHA"} & wm_nospn.available_matrices)
    for sct in ("qiao", "ryoo"):
        with pytest.raises(ValueError, match="ab-initio spin matrices"):
            sr.compute_responses(
                wm_nospn, observables=("shc",), efermi=17.6, nk=(2, 2, 2), temp_k=300.0,
                external_terms=True, spin_current_type=sct,
            )
    with warnings.catch_warnings(record=True) as w_ext_pauli:
        warnings.simplefilter("always")
        sr.compute_responses(
            wm_nospn, observables=("shc",), efermi=17.6, nk=(2, 2, 2), temp_k=300.0,
            external_terms=True, spin_current_type="simple",
        )
    assert any("synthetic Pauli spin matrices" in str(w.message) for w in w_ext_pauli)

    # Legacy 0-D integer array num_wann on Te System_R.from_npz succeeds
    with sr_wb.wb_context():
        from wannierberri.system import System_R
        from wannierberri.w90files.win import WIN

        s_te = System_R.from_npz(str(TE_NPZ_DIR), legacy=True)
        w_te = WIN.from_w90_file(str(TE_WIN.with_suffix("")))
    assert isinstance(s_te.num_wann, np.ndarray) and s_te.num_wann.ndim == 0
    cr_te = sr.prepare_crystal_from_arrays(w_te["unit_cell_cart"], w_te["atoms_frac"], w_te["atoms_names"])
    wm_te = sr.WannierModel(copy.deepcopy(s_te), cr_te, spin_order="spn")
    assert wm_te.num_wann == 24 and isinstance(wm_te.num_wann, int)


def test_synthetic_spin_guards_and_spn_invariants(tmp_path):
    """BLOCKER C6 & ISSUE-08 (synthetic): direct WannierModel .spn provenance, spinless, missing R=0, unwrapped drift, Kramers TR, 0-D num_wann."""
    # Direct WannierModel(sys_with_pauli_SS_and_fake_SH, ..., spin_order="interlaced") does NOT certify _ab_initio_spn
    L_box = np.diag([3.2, 3.3, 3.4])
    cr_box = sr.prepare_crystal_from_arrays(L_box, [[0.0, 0.0, 0.0]], ["Pt"])
    tau_2 = np.zeros((2, 3), dtype=np.float64)
    fake_extra = {
        "AA": np.zeros((1, 2, 2, 3), dtype=np.complex128),
        "SH": np.ones((1, 2, 2, 3), dtype=np.complex128),
        "SR": np.ones((1, 2, 2, 3, 3), dtype=np.complex128),
        "SHR": np.ones((1, 2, 2, 3, 3), dtype=np.complex128),
        "SA": np.ones((1, 2, 2, 3, 3), dtype=np.complex128),
        "SHA": np.ones((1, 2, 2, 3, 3), dtype=np.complex128),
    }
    sys_fake = make_wb_system(
        L_box, tau_2, {(0, 0, 0): np.diag([-0.5, 0.5])}, extra=fake_extra, spin="interlaced", internal_only=False
    )
    wm_direct = sr.WannierModel(sys_fake, cr_box, spin_order="interlaced")
    assert wm_direct._ab_initio_spn is False
    assert not ({"SH", "SR", "SHR", "SA", "SHA"} & wm_direct.available_matrices)
    assert {"SH", "SR", "SHR", "SA", "SHA"} <= set(sys_fake._XX_R.keys())  # caller system untouched!
    for sct in ("qiao", "ryoo"):
        with pytest.raises(ValueError, match="ab-initio spin matrices"):
            sr.compute_responses(
                wm_direct, observables=("shc",), efermi=0.0, nk=(2, 2, 2), temp_k=300.0,
                external_terms=True, spin_current_type=sct,
            )

    # spin_order="spinless" pops SS AND SH/SR/SHR/SA/SHA
    wm_spinless = sr.WannierModel(sys_fake, cr_box, spin_order="spinless")
    assert wm_spinless._ab_initio_spn is False
    assert not ({"SS", "SH", "SR", "SHR", "SA", "SHA"} & wm_spinless.available_matrices)
    with pytest.raises(ValueError, match="spinless"):
        sr.compute_responses(wm_spinless, observables=("shc",), efermi=0.0, nk=(2, 2, 2), temp_k=300.0)

    # Missing R=(0, 0, 0) raises targeted ValueError
    sys_no_r0 = make_wb_system(
        L_box,
        tau_2,
        {(1, 0, 0): 0.2 * np.eye(2), (-1, 0, 0): 0.2 * np.eye(2)},
        spin=None,
    )
    with pytest.raises(ValueError, match=r"R = \(0, 0, 0\)"):
        sr.WannierModel(sys_no_r0, cr_box, spin_order="interlaced")

    # Unwrapped periodic wrap tau = [[0,0,0], [1,0,0]] (0 minimum-image drift, 3.2 A unwrapped separation!) -> ValueError
    tau_wrapped_pair = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    sys_wrap = make_wb_system(L_box, tau_wrapped_pair, {(0, 0, 0): np.diag([-0.3, 0.3])}, spin=None)
    with pytest.raises(ValueError, match="unwrapped Wannier spin-pair separation"):
        sr.WannierModel(sys_wrap, cr_box, spin_order="interlaced")

    # Wrong spin_order="blocked" vs actual interlaced H(R) on single multi-orbital atom at (0,0,0) -> ValueError via Kramers TR!
    # Distinct onsite energies + hoppings distinguish interlaced from blocked even with 0.000 A distance drift.
    m_1at = sr.build_model(cr_box, {"Pt": ["s", "pz"]}, max_shell=2)
    p_1at = {nm: float(v) for nm, v in zip(m_1at.param_names, np.linspace(-0.4, 0.7, len(m_1at.param_names)))}
    hr_1at, win_1at, _ = sr.export_wannier90(m_1at, p_1at, tmp_path / "one_atom")
    win_1at.write_text(
        win_1at.read_text(encoding="utf-8")
        + "spinors = .true.\nbegin atoms_frac\nPt 0.0 0.0 0.0\nend atoms_frac\nbegin projections\nPt: s;pz\nend projections\n",
        encoding="utf-8",
    )
    assert sr.load_wannier90(hr_1at, cr_box, spin_order="interlaced", format="hr").num_wann == 4
    with pytest.raises(ValueError, match="Kramers time-reversal"):
        sr.load_wannier90(hr_1at, cr_box, spin_order="blocked", format="hr")

    # 0-D integer array num_wann (as produced by legacy System_R.from_npz) coerces cleanly to Python int
    sys_0d = make_wb_system(L_box, tau_2, {(0, 0, 0): np.diag([-0.5, 0.5])}, spin="interlaced")
    sys_0d.num_wann = np.array(2, dtype=np.int64)
    wm_0d = sr.WannierModel(sys_0d, cr_box, spin_order="interlaced")
    assert wm_0d.num_wann == 2 and isinstance(wm_0d.num_wann, int)


def _export_shuffled_hr(
    tmp_dir: Path,
    seed_name: str,
    L: np.ndarray,
    H_tb_blocks: dict[tuple[int, int, int], np.ndarray],
    tau_tb: np.ndarray,
    perm_tb_to_w: list[int],
    d_shift_tb: np.ndarray,
) -> Path:
    """Create `<seed>_hr.dat` and `<seed>_centres.xyz` whose Wannier state `w = perm_tb_to_w[m]` has
    fractional centre `tau_W[w] = tau_tb[m] + d_shift_tb[m]` and exact Convention-I Hamiltonian blocks."""
    n = len(perm_tb_to_w)
    tau_w = np.empty((n, 3), dtype=np.float64)
    for m, w in enumerate(perm_tb_to_w):
        tau_w[w] = tau_tb[m] + d_shift_tb[m]

    blocks_w: dict[tuple[int, int, int], np.ndarray] = {}
    for r_tb, blk in H_tb_blocks.items():
        r_arr = np.array(r_tb, dtype=int)
        for m in range(n):
            w_m = perm_tb_to_w[m]
            for q in range(n):
                val = blk[m, q]
                if abs(val) == 0.0 and r_tb != (0, 0, 0):
                    continue
                w_q = perm_tb_to_w[q]
                r_w = tuple(int(x) for x in (r_arr + d_shift_tb[m] - d_shift_tb[q]))
                blocks_w.setdefault(r_w, np.zeros((n, n), dtype=np.complex128))[w_m, w_q] += val

    blocks_w.setdefault((0, 0, 0), np.zeros((n, n), dtype=np.complex128))
    for r_k in list(blocks_w.keys()):
        blocks_w.setdefault((-r_k[0], -r_k[1], -r_k[2]), np.zeros((n, n), dtype=np.complex128))

    r_sorted = sorted(blocks_w.keys())
    lines = ["Synthetic shuffled/translated HR", str(n), str(len(r_sorted))]
    lines += [" ".join("1" for _ in r_sorted[i : i + 15]) for i in range(0, len(r_sorted), 15)]
    for r_k in r_sorted:
        mat = blocks_w[r_k]
        for q in range(n):
            for m in range(n):
                v = mat[m, q]
                lines.append(f"{r_k[0]} {r_k[1]} {r_k[2]} {m + 1} {q + 1} {v.real:.16e} {v.imag:.16e}")
    hr_path = tmp_dir / f"{seed_name}_hr.dat"
    hr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    xyz_lines = [str(n), "Synthetic Wannier centres (Angstrom)"]
    for c_cart in tau_w @ L:
        xyz_lines.append("X " + " ".join(f"{x:.16e}" for x in c_cart))
    (tmp_dir / f"{seed_name}_centres.xyz").write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")
    return hr_path


def test_project_eigenpairs_nnkp_and_win_metadata_whitelists(tmp_path):
    """BLOCKER C4 & TRAP C4: .nnkp spinor_projections and .win (Ru1/Ru2, bohr vs ang c=/f=, (l,mr) sort, num_iter)."""
    crystal, _ = make_ruo2_crystal_and_roig_params("x")
    # 3 d-orbitals per Ru site -> 2 Ru sites * 3 orbitals * 2 spins = 12 states
    model = sr.build_model(crystal, {"Ru": ["dz2", "dx2-y2", "dxy"]}, max_shell=2)
    assert model.num_wann == 12
    rng = np.random.default_rng(202604)
    p_true = {nm: float(rng.uniform(-0.35, 0.35)) for nm in model.param_names}
    R_tb, H_tb, tau_tb = sr_wb.hopping_blocks(model, sr_wb.param_vector(model, p_true))
    H_dict = {tuple(int(x) for x in r): blk for r, blk in zip(R_tb, H_tb)}
    L = crystal.lattice

    # --- 1) .win test: Ru1/Ru2 labels, atoms_cart in bohr, projections in ang with c= & Ru2,
    # and Wannier90 per-line (l, mr) reordering: `dz2;dxy;dx2-y2` -> dz2 (mr=1), dx2-y2 (mr=4), dxy (mr=5)!
    # Note: TBModel SHELLS order is ('dz2', 'dx2-y2', 'dxy'), while if we write two lines in .win with reversed site order
    # (Ru2 first via c= in ang, then Ru1 via label from atoms_cart in bohr, and `dxy;dz2;dx2-y2`), Wannier90 expands:
    # Line 1 (Ru2 at [0.5,0.5,0.5]): dz2_up, dz2_dn, dx2-y2_up, dx2-y2_dn, dxy_up, dxy_dn -> w = 0..5
    # Line 2 (Ru1 at [0.0,0.0,0.0]): dz2_up, dz2_dn, dx2-y2_up, dx2-y2_dn, dxy_up, dxy_dn -> w = 6..11
    w_records_expected = [
        (np.array([0.5, 0.5, 0.5]), "dz2", "up"),
        (np.array([0.5, 0.5, 0.5]), "dz2", "dn"),
        (np.array([0.5, 0.5, 0.5]), "dx2-y2", "up"),
        (np.array([0.5, 0.5, 0.5]), "dx2-y2", "dn"),
        (np.array([0.5, 0.5, 0.5]), "dxy", "up"),
        (np.array([0.5, 0.5, 0.5]), "dxy", "dn"),
        (np.array([0.0, 0.0, 0.0]), "dz2", "up"),
        (np.array([0.0, 0.0, 0.0]), "dz2", "dn"),
        (np.array([0.0, 0.0, 0.0]), "dx2-y2", "up"),
        (np.array([0.0, 0.0, 0.0]), "dx2-y2", "dn"),
        (np.array([0.0, 0.0, 0.0]), "dxy", "up"),
        (np.array([0.0, 0.0, 0.0]), "dxy", "dn"),
    ]
    perm_tb_to_w = []
    for m in range(12):
        lbl = model.orbital_labels[m]
        orb, sp = lbl[:-2], lbl[-2:]
        fc = model.frac_centres[m]
        w_idx = next(
            i
            for i, (wfc, worb, wsp) in enumerate(w_records_expected)
            if worb == orb and wsp == sp and np.allclose(wfc, fc, atol=1e-6)
        )
        perm_tb_to_w.append(w_idx)
    assert perm_tb_to_w != list(range(12))

    d_shift = np.zeros((12, 3), dtype=int)
    d_shift[6:] = [1, -1, 0]  # integer cell translation on one Ru sublattice
    win_dir = tmp_path / "win_proj"
    win_dir.mkdir()
    hr_win = _export_shuffled_hr(win_dir, "ru_proj", L, H_dict, tau_tb, perm_tb_to_w, d_shift)

    ru1_bohr = (np.array([0.0, 0.0, 0.0]) @ L) / BOHR_TO_ANG
    ru2_bohr = (np.array([0.5, 0.5, 0.5]) @ L) / BOHR_TO_ANG
    ru2_ang_shifted = (np.array([0.5, 0.5, 0.5]) + np.array([1.0, -1.0, 0.0])) @ L
    win_text_0 = textwrap.dedent(
        f"""\
        num_wann = 12
        num_iter = 0
        spinors = .true.
        begin unit_cell_cart
        ang
        {L[0,0]:.10f} {L[0,1]:.10f} {L[0,2]:.10f}
        {L[1,0]:.10f} {L[1,1]:.10f} {L[1,2]:.10f}
        {L[2,0]:.10f} {L[2,1]:.10f} {L[2,2]:.10f}
        end unit_cell_cart
        begin atoms_cart
        bohr
        Ru1 {ru1_bohr[0]:.10f} {ru1_bohr[1]:.10f} {ru1_bohr[2]:.10f}
        Ru2 {ru2_bohr[0]:.10f} {ru2_bohr[1]:.10f} {ru2_bohr[2]:.10f}
        end atoms_cart
        begin projections
        ang
        c={ru2_ang_shifted[0]:.10f},{ru2_ang_shifted[1]:.10f},{ru2_ang_shifted[2]:.10f}: dz2;dxy;dx2-y2
        Ru1: dxy;dz2;dx2-y2
        end projections
        """
    )
    (win_dir / "ru_proj.win").write_text(win_text_0, encoding="utf-8")

    wm_win = sr.load_wannier90(hr_win, crystal, spin_order="interlaced", format="hr")
    k_fit = rng.uniform(-0.45, 0.45, (28, 3))
    with warnings.catch_warnings(record=True) as w_zero:
        warnings.simplefilter("always")
        e_proj, v_proj = wm_win.project_eigenpairs(model, k_fit)
    assert [w for w in w_zero if issubclass(w.category, UserWarning)] == []
    fit_win = sr.fit_eigenpairs(model, k_fit, e_proj, v_proj)
    assert fit_win.converged
    max_param_err_win = max(abs(fit_win.params[nm] - p_true[nm]) for nm in model.param_names)
    assert max_param_err_win < 1e-13, max_param_err_win

    # num_iter=100 emits UserWarning
    win_100 = win_dir / "ru_iter100.win"
    win_100.write_text(win_text_0.replace("num_iter = 0", "num_iter = 100"), encoding="utf-8")
    with warnings.catch_warnings(record=True) as w_100:
        warnings.simplefilter("always")
        wm_win.project_eigenpairs(model, k_fit[:4], win_path=win_100)
    assert any(issubclass(w.category, UserWarning) and "num_iter=100" in str(w.message) for w in w_100)

    # --- 2) .nnkp test: reversed spin (+1/-1) and scrambled rows, with wm.spin_order="spn" (proves spin_order does NOT override .nnkp!)
    orb_to_lmr = {"dz2": (2, 1), "dxz": (2, 2), "dyz": (2, 3), "dx2-y2": (2, 4), "dxy": (2, 5)}
    perm_nnkp = [11, 3, 7, 0, 9, 2, 5, 8, 1, 10, 4, 6]
    nnkp_dir = tmp_path / "nnkp_proj"
    nnkp_dir.mkdir()
    hr_nnkp = _export_shuffled_hr(nnkp_dir, "ru_nnkp", L, H_dict, tau_tb, perm_nnkp, np.zeros((12, 3), dtype=int))
    # Build WannierModel directly with spin_order="spn" so synthetic spin metadata check doesn't reject scrambled spin pairs,
    # and attach seed_path via load_wannier90? Better: load_wannier90 with spin_order="interlaced" checks synthetic spin metadata,
    # so construct blocked-spin order in .nnkp (`spin=+1` for first 6, `spin=-1` for last 6) with `spin_order="blocked"`!
    perm_blocked = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]  # TB interlaced m -> Wannier blocked w (up=0..5, dn=6..11)
    hr_blk = _export_shuffled_hr(nnkp_dir, "ru_blk", L, H_dict, tau_tb, perm_blocked, np.zeros((12, 3), dtype=int))
    proj_rows = [None] * 12
    for m, w in enumerate(perm_blocked):
        lbl = model.orbital_labels[m]
        lv, mr = orb_to_lmr[lbl[:-2]]
        sp_int = 1 if lbl.endswith("up") else -1
        fc = model.frac_centres[m]
        proj_rows[w] = (
            f"  {fc[0]:.8f} {fc[1]:.8f} {fc[2]:.8f}  {lv} {mr} 1  "
            f"0.0 0.0 1.0  1.0 0.0 0.0  1.0  {sp_int}  0.0 0.0 1.0"
        )
    nnkp_text = textwrap.dedent(
        f"""\
        begin real_lattice
        {L[0,0]:.10f} {L[0,1]:.10f} {L[0,2]:.10f}
        {L[1,0]:.10f} {L[1,1]:.10f} {L[1,2]:.10f}
        {L[2,0]:.10f} {L[2,1]:.10f} {L[2,2]:.10f}
        end real_lattice
        begin kpoints
        1
        0.0 0.0 0.0
        end kpoints
        begin nnkpts
        1
        1 1 0 0 0
        end nnkpts
        begin spinor_projections
        12
        """
    ) + "\n".join(proj_rows) + "\nend spinor_projections\n"
    (nnkp_dir / "ru_blk.nnkp").write_text(nnkp_text, encoding="utf-8")
    (nnkp_dir / "ru_blk.win").write_text(
        f"num_wann = 12\nnum_iter = 0\nbegin unit_cell_cart\n"
        + "\n".join(" ".join(f"{v:.10f}" for v in row) for row in L)
        + "\nend unit_cell_cart\n",
        encoding="utf-8",
    )
    wm_nnkp = sr.load_wannier90(hr_blk, crystal, spin_order="blocked", format="hr")
    e_nnkp, v_nnkp = wm_nnkp.project_eigenpairs(model, k_fit)
    fit_nnkp = sr.fit_eigenpairs(model, k_fit, e_nnkp, v_nnkp)
    assert fit_nnkp.converged
    assert max(abs(fit_nnkp.params[nm] - p_true[nm]) for nm in model.param_names) < 1e-13

    # --- 3) Invalid metadata guards: sp3d2, random, select_projections, rotated z=, rotated spin-axis
    for bad_win_body in (
        "Ru1: sp3d2\nRu2: sp3d2",
        "random",
        "Ru1: dz2;dx2-y2;dxy:z=1,1,0\nRu2: dz2;dx2-y2;dxy",
    ):
        bp = tmp_path / "bad_meta.win"
        bp.write_text(
            win_text_0.split("begin projections")[0] + f"begin projections\n{bad_win_body}\nend projections\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            wm_win.project_eigenpairs(model, k_fit[:2], win_path=bp)

    sp_win = tmp_path / "sel_proj.win"
    sp_win.write_text(win_text_0 + "\nbegin select_projections\n1-12\nend select_projections\n", encoding="utf-8")
    with pytest.raises(ValueError, match="select_projections"):
        wm_win.project_eigenpairs(model, k_fit[:2], win_path=sp_win)

    bad_nnkp_dir = tmp_path / "bad_nnkp"
    bad_nnkp_dir.mkdir()
    shutil.copy2(hr_blk, bad_nnkp_dir / "ru_blk_hr.dat")
    shutil.copy2(nnkp_dir / "ru_blk_centres.xyz", bad_nnkp_dir / "ru_blk_centres.xyz")
    wm_spinless = sr.load_wannier90(bad_nnkp_dir / "ru_blk_hr.dat", crystal, spin_order="spinless", format="hr")
    with pytest.raises(ValueError, match="spinful WannierModel"):
        wm_spinless.project_eigenpairs(model, k_fit[:2])

    # Write valid .nnkp during load_wannier90(spin_order='blocked'), then rotate spin axis in .nnkp before project_eigenpairs
    (bad_nnkp_dir / "ru_blk.nnkp").write_text(nnkp_text, encoding="utf-8")
    wm_bad_nnkp = sr.load_wannier90(bad_nnkp_dir / "ru_blk_hr.dat", crystal, spin_order="blocked", format="hr")
    (bad_nnkp_dir / "ru_blk.nnkp").write_text(
        nnkp_text.replace("  1  0.0 0.0 1.0", "  1  1.0 0.0 0.0"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="spin axis"):
        wm_bad_nnkp.project_eigenpairs(model, k_fit[:2])


def test_project_eigenpairs_sol62_skew_cell_R_3_0_0_and_subspace_downfolding(tmp_path):
    """TRAP C4 & BLOCKER C4: skew cell L=[[1,0,0],[6,0.2,0],[0,0,4]] needing R=(3,0,0) + Nw > n rank-1 counterexample."""
    from pymatgen.core import Lattice

    # 1) Direct probe of SOL_62's exact skew lattice L = [[1,0,0],[6,0.2,0],[0,0,4]]
    L_skew = np.array([[1.0, 0.0, 0.0], [6.0, 0.2, 0.0], [0.0, 0.0, 4.0]], dtype=np.float64)
    lat_skew = Lattice(L_skew)
    d_exact, r_img, tied = sr_wb._shortest_periodic_image(np.array([0.0, 0.49, 0.0]), lat_skew, L_skew, 0.45)
    assert np.array_equal(r_img, np.array([3.0, 0.0, 0.0]))
    assert abs(d_exact - np.linalg.norm(np.array([-0.06, 0.098, 0.0]))) < 1e-12
    assert not tied

    # End-to-end 2-site TBModel on L_skew with complex intersite hoppings, non-Gamma k, and translated centre
    # requiring R = (3, 0, 0) (which lies outside any 27-cell {-1,0,1}^3 search!)
    # Note: in L_skew, (-6, 1, 0) @ L_skew = (0, 0.2, 0); place Co at (0, 0, 0.04) -> 0.16 A along z so max_shell=3
    # includes complex intersite Fe-Co hoppings with compact parameter count (P=28, well overdetermined on 25 k-points)!
    frac_skew = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.04]]
    mom_skew = [[0.4, 0.2, 0.7], [-0.3, 0.5, 0.1]]
    cr_skew = sr.prepare_crystal_from_arrays(L_skew, frac_skew, ["Fe", "Co"], mom_skew)
    assert cr_skew.bns == "1.1" and cr_skew.mtb_lattice is not None
    m_skew = sr.build_model(cr_skew, {"Fe": ["s"], "Co": ["s"]}, max_shell=3)
    assert m_skew.num_wann == 4
    rng = np.random.default_rng(6204)
    p_skew = {nm: float(rng.uniform(-0.4, 0.4)) for nm in m_skew.param_names}

    # Verify complex intersite off-diagonal elements exist at non-Gamma k
    k_nongamma = rng.uniform(0.07, 0.43, (30, 3))
    H_skew_k = m_skew.hamiltonian_k(k_nongamma, p_skew)
    assert float(np.max(np.abs(H_skew_k[:, :2, 2:].imag))) > 1e-2

    R_tb, H_tb, tau_tb = sr_wb.hopping_blocks(m_skew, sr_wb.param_vector(m_skew, p_skew))
    H_dict = {tuple(int(x) for x in r): blk for r, blk in zip(R_tb, H_tb)}
    d_shift_skew = np.array([[0, 0, 0], [0, 0, 0], [3, 0, 0], [3, 0, 0]], dtype=int)
    skew_dir = tmp_path / "skew"
    skew_dir.mkdir()
    hr_skew = _export_shuffled_hr(skew_dir, "skew", L_skew, H_dict, tau_tb, [2, 3, 0, 1], d_shift_skew)
    win_skew = textwrap.dedent(
        """\
        num_wann = 4
        num_iter = 0
        spinors = .true.
        begin unit_cell_cart
        ang
        1.0000000000 0.0000000000 0.0000000000
        6.0000000000 0.2000000000 0.0000000000
        0.0000000000 0.0000000000 4.0000000000
        end unit_cell_cart
        begin atoms_frac
        Fe 0.0000000000 0.0000000000 0.0000000000
        Co 0.0000000000 0.0000000000 0.0400000000
        end atoms_frac
        begin projections
        Co: s
        Fe: s
        end projections
        """
    )
    (skew_dir / "skew.win").write_text(win_skew, encoding="utf-8")
    wm_skew = sr.load_wannier90(hr_skew, cr_skew, spin_order="interlaced", format="hr")
    e_sk, v_sk = wm_skew.project_eigenpairs(m_skew, k_nongamma)
    fit_sk = sr.fit_eigenpairs(m_skew, k_nongamma, e_sk, v_sk)
    assert fit_sk.converged
    max_skew_err = max(abs(fit_sk.params[nm] - p_skew[nm]) for nm in m_skew.param_names)
    assert max_skew_err < 1e-13, f"Skew cell R=(3,0,0) parameter error {max_skew_err:.3e} eV >= 1e-13 eV"

    # Also test wrapped fractional centre (0.12, 0.48, 0.04) whose shortest image to (0, 0, 0.04) is R = (3, 0, 0)
    # at Cartesian distance 0.096 A? Note d_nn here is 0.16 A (limit 0.08 A), so use (0.18, 0.47, 0.04):
    # (0.18 - 3 + 6*0.47, 0.2*0.47, 0) = (0.0, 0.094) -> use (0.54, 0.41, 0.04)? Even better: (-3 + 6*0.495 + 0.03, 0.2*0.495) ->
    # for f_y = 0.25, 6 * 0.25 = 1.5 -> for f_y = 0.35, 6 * 0.35 = 2.10 -> f_x = 0.90 gives (0.90 - 3 + 2.10, 0.2*0.35, 0) = (0.0, 0.070, 0.0)
    # with R = (3, 0, 0) at Cartesian distance 0.070 A < 0.079999 A (whereas 27-cell cube R=(1,0,0) is 2.001 A!!)!
    xyz_wrap = skew_dir / "skew_centres.xyz"
    tau_wrapped = np.array([[0.90, 0.35, 0.04], [0.90, 0.35, 0.04], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    xyz_wrap.write_text(
        "4\nWrapped skew centres\n"
        + "\n".join("X " + " ".join(f"{x:.16e}" for x in c) for c in tau_wrapped @ L_skew)
        + "\n",
        encoding="utf-8",
    )
    wm_skew_wrap = sr.load_wannier90(hr_skew, cr_skew, spin_order="interlaced", format="hr")
    e_w, v_w = wm_skew_wrap.project_eigenpairs(m_skew, k_nongamma[:4])
    assert e_w.shape == (4, 4) and v_w.shape == (4, 4, 4)

    # 2) Nw > n subspace downfolding: valid separated subspace, degenerate split rejection, and SOL_62 rank-1 counterexample
    L_cub = np.eye(3) * 4.0
    cr_cub = sr.prepare_crystal_from_arrays(L_cub, [[0.0, 0.0, 0.0]], ["Pt"])
    tb_2 = sr.build_model(cr_cub, {"Pt": ["s"]}, max_shell=1)
    assert tb_2.num_wann == 2

    win_6 = tmp_path / "sub6.win"
    win_6.write_text(
        textwrap.dedent(
            """\
            num_wann = 6
            num_iter = 0
            spinors = .true.
            begin unit_cell_cart
            4.0 0.0 0.0
            0.0 4.0 0.0
            0.0 0.0 4.0
            end unit_cell_cart
            begin atoms_frac
            Pt 0.0 0.0 0.0
            end atoms_frac
            begin projections
            Pt: s;px;py
            end projections
            """
        ),
        encoding="utf-8",
    )

    # (a) F1: Nw != n is strictly refused, naming all 3 working routes
    H6_good = np.diag([-1.5, -1.5, 2.0, 2.0, 3.0, 3.0]).astype(np.complex128)
    wm6_good = sr.WannierModel(make_wb_system(L_cub, np.zeros((6, 3)), {(0, 0, 0): H6_good}), cr_cub, spin_order="interlaced")
    with pytest.raises(ValueError, match="full orbital set.*disentangle.*fit_bands") as exc_info:
        wm6_good.project_eigenpairs(tb_2, k_nongamma[:5], win_path=win_6)
    assert "band_indices" in str(exc_info.value)
    with pytest.raises(TypeError):
        wm6_good.project_eigenpairs(tb_2, k_nongamma[:2], win_path=win_6, min_singular_value=0.1)
