"""Law A — Blinded sum-over-states oracle verification for all 18 static observables.

Compares `symresp.compute_responses` (raw, unprojected) against independent pure-NumPy/SciPy
sum-over-states formulas in `oracles.py` on `models.generic_four_band()` (triclinic, off-centre,
no P or T symmetry, [H, sigma] != 0, 4 non-degenerate bands).
"""
from __future__ import annotations

import numpy as np
import pytest

try:
    from . import _wannier, models, oracles
except ImportError:
    import _wannier
    import models
    import oracles

EFERMI = np.array([-0.5, 0.25, 1.0])
NK = (6, 6, 6)
TEMP_K = 600.0
TAU_FS = 10.0


@pytest.fixture(scope="module")
def four_band_model():
    return models.generic_four_band()


@pytest.fixture(scope="module")
def sos_and_symresp_fermi(four_band_model):
    """Evaluate all 18 static observables with Fermi-Dirac smearing (temp_k=600 K, tau_fs=10 fs)."""
    ref = oracles.compute_all(
        four_band_model,
        _wannier.ALL18,
        efermi=EFERMI,
        nk=NK,
        temp_k=TEMP_K,
        tau_fs=TAU_FS,
    )
    got = _wannier.static(
        four_band_model,
        _wannier.ALL18,
        efermi=EFERMI,
        nk=NK,
        temp_k=TEMP_K,
        tau_fs=TAU_FS,
    )
    return ref, got


@pytest.mark.parametrize("obs", _wannier.ALL18)
def test_sos_fermi_dirac_all18(obs, sos_and_symresp_fermi):
    """Every static observable matches the blinded SOS oracle to 1e-11 relative tolerance."""
    ref_all, got_all = sos_and_symresp_fermi
    ref = ref_all[obs]
    got = got_all[obs]

    assert got.shape == ref.shape, f"{obs}: shape mismatch {got.shape} != {ref.shape}"
    # Guard against vacuous agreement on a trivially zero tensor
    ref_norm = float(np.max(np.abs(ref)))
    assert ref_norm > 1e-8, f"{obs}: reference tensor is trivially small ({ref_norm:.3e})"

    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("obs", ("drude", "spin_drude"))
def test_sos_tau_scaling(obs, four_band_model):
    """Drude and spin-Drude conductivities scale linearly with tau_fs and match SOS."""
    tau_a, tau_b = 2.5, 10.0
    got_a = _wannier.static(four_band_model, (obs,), efermi=EFERMI, nk=NK, temp_k=TEMP_K, tau_fs=tau_a)[obs]
    got_b = _wannier.static(four_band_model, (obs,), efermi=EFERMI, nk=NK, temp_k=TEMP_K, tau_fs=tau_b)[obs]
    ref_a = oracles.compute_all(four_band_model, (obs,), efermi=EFERMI, nk=NK, temp_k=TEMP_K, tau_fs=tau_a)[obs]
    ref_b = oracles.compute_all(four_band_model, (obs,), efermi=EFERMI, nk=NK, temp_k=TEMP_K, tau_fs=tau_b)[obs]

    assert float(np.max(np.abs(ref_a))) > 1e-8
    np.testing.assert_allclose(got_a, ref_a, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_b, ref_b, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_b, (tau_b / tau_a) * got_a, rtol=1e-13, atol=1e-12)


@pytest.fixture(scope="module")
def sos_and_symresp_gaussian(four_band_model):
    """Evaluate all 18 static observables with Gaussian smearing on a shifted mesh."""
    kw = dict(efermi=EFERMI, nk=NK, kshift=(0.5, 0.5, 0.5), temp_k=0.0, eta_ev=0.08, tau_fs=TAU_FS)
    ref = oracles.compute_all(four_band_model, _wannier.ALL18, **kw)
    got = _wannier.static(four_band_model, _wannier.ALL18, **kw)
    return ref, got


@pytest.mark.parametrize("obs", _wannier.ALL18)
def test_sos_gaussian_broadening(obs, sos_and_symresp_gaussian):
    """Gaussian broadening (eta_ev > 0, temp_k = 0) on a shifted mesh matches the SOS oracle."""
    ref_all, got_all = sos_and_symresp_gaussian
    ref = ref_all[obs]
    got = got_all[obs]

    assert got.shape == ref.shape
    assert float(np.max(np.abs(ref))) > 1e-8
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)
