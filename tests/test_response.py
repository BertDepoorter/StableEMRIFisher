"""The Fisher matrix with the LISA response.

Each test runs once per response backend that is installed (see
`stableemrifisher.utils.response`): the released fastlisaresponse, and
lisatools.response of the l2d-dev branch of lisa-analysis-tools.
"""

import numpy as np
import pytest

from cases import DT, T_OBS, TEST_PARAMS
from stableemrifisher.utils.analysis import inner_product

pytestmark = pytest.mark.slow

# qS: with a response, the stable derivative differentiates the sky angles by
# finite differences of the response-wrapped waveform
PARAM_NAMES = TEST_PARAMS + ["dist", "qS"]

# the same start of the waveform in both backends: 10000 s cut from the start,
# with the waveform starting at time 0 of the orbits
RESPONSE_START = {
    "fastlisaresponse": dict(t0=10000.0),
    "lisatools": dict(t0=0.0, t_buffer=10000.0),
}


def response_kwargs(backend, response_backend, **extra):
    """Response kwargs of the tests; the orbits are left to the default."""
    kwargs = dict(
        Tobs=T_OBS,
        dt=DT,
        index_lambda=8,
        index_beta=7,
        remove_garbage="zero",
        flip_hx=True,
        is_ecliptic_latitude=False,
        order=20,
        tdi="1st generation",
        # the response and its default orbits on the backend of the test
        force_backend=backend.few_backend,
        **RESPONSE_START[response_backend],
    )
    kwargs.update(extra)
    return kwargs


@pytest.fixture(scope="module")
def make_response_sef(model, backend, response_backend):
    from lisatools.sensitivity import A1TDISens, E1TDISens, get_sensitivity

    from stableemrifisher.fisher import StableEMRIFisher

    def make(deriv_type):
        return StableEMRIFisher(
            waveform_class=model.waveform_class,
            waveform_class_kwargs=model.generator_kwargs(backend),
            ResponseWrapper=response_backend,
            ResponseWrapper_kwargs=response_kwargs(backend, response_backend, tdi_chan="AE"),
            noise_model=get_sensitivity,
            noise_kwargs=[{"sens_fn": A1TDISens}, {"sens_fn": E1TDISens}],
            deriv_type=deriv_type,
            der_order=4,
            use_gpu=backend.use_gpu,
        )

    return make


@pytest.fixture(scope="module")
def response_run(make_response_sef, model):
    sef = make_response_sef("stable")
    deltas = model.case.deltas(PARAM_NAMES)
    F = sef(model.wave_params, param_names=PARAM_NAMES, deltas=deltas, keep_derivatives=True)
    return dict(F=F, sef=sef, deltas=deltas)


def test_response_fisher(response_run, model):
    sef, F = response_run["sef"], response_run["F"]
    assert sef.waveform.shape[0] == 2  # A and E
    assert sef.fisher_check["positive_definite"]
    i = PARAM_NAMES.index("dist")
    np.testing.assert_allclose(
        F[i, i] * model.wave_params["dist"] ** 2 / sef.SNR2, 1.0, rtol=1e-12
    )


def test_response_stable_matches_direct(make_response_sef, response_run, model, backend):
    stable_sef = response_run["sef"]
    direct_sef = make_response_sef("direct")
    direct_sef(
        model.wave_params,
        param_names=PARAM_NAMES,
        deltas=response_run["deltas"],
        keep_derivatives=True,
    )

    def ip(a, b):
        return float(inner_product(a, b, stable_sef.PSD_funcs, DT, use_gpu=backend.use_gpu))

    for p, d_stable, d_direct in zip(PARAM_NAMES, stable_sef.derivatives, direct_sef.derivatives):
        difference = d_stable - d_direct
        mismatch = ip(difference, difference) / ip(d_direct, d_direct)
        assert mismatch < 1e-8, f"{p}: mismatch {mismatch:.1e}"


def test_response_xyz_correlated_matches_aet(model, backend, response_backend):
    """Correlated LISA XYZ (3x3 CSD) matches orthogonal uncorrelated AET."""
    from stableemrifisher.utils.response import get_response_wrapper
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.sensitivity import (
        A1TDISens,
        E1TDISens,
        T1TDISens,
        X1TDISens,
        XY1TDISens,
        Y1TDISens,
        YZ1TDISens,
        Z1TDISens,
        ZX1TDISens,
        get_sensitivity,
    )

    from stableemrifisher.fisher import StableEMRIFisher

    # the wrapper class and an orbits instance given explicitly, shared by both
    ResponseWrapper = get_response_wrapper(response_backend)
    common_resp = response_kwargs(
        backend,
        response_backend,
        orbits=EqualArmlengthOrbits(force_backend=backend.few_backend),
    )
    sef_aet = StableEMRIFisher(
        waveform_class=model.waveform_class,
        waveform_class_kwargs=model.generator_kwargs(backend),
        ResponseWrapper=ResponseWrapper,
        ResponseWrapper_kwargs=dict(common_resp, tdi_chan="AET"),
        noise_model=get_sensitivity,
        noise_kwargs=[
            {"sens_fn": A1TDISens, "return_type": "PSD"},
            {"sens_fn": E1TDISens, "return_type": "PSD"},
            {"sens_fn": T1TDISens, "return_type": "PSD"},
        ],
        der_order=2,
        use_gpu=backend.use_gpu,
    )
    sef_xyz = StableEMRIFisher(
        waveform_class=model.waveform_class,
        waveform_class_kwargs=model.generator_kwargs(backend),
        ResponseWrapper=ResponseWrapper,
        ResponseWrapper_kwargs=dict(common_resp, tdi_chan="XYZ"),
        # the elements of XYZ1SensitivityMatrix, which on the l2d-dev branch
        # takes domain settings instead of a frequency array
        noise_model=lambda f: np.asarray(
            [
                [get_sensitivity(f, sens_fn=s, return_type="PSD") for s in row]
                for row in (
                    (X1TDISens, XY1TDISens, ZX1TDISens),
                    (XY1TDISens, Y1TDISens, YZ1TDISens),
                    (ZX1TDISens, YZ1TDISens, Z1TDISens),
                )
            ]
        ),
        noise_kwargs={},
        der_order=2,
        use_gpu=backend.use_gpu,
    )
    subset = ["m1", "dist", "qS"]
    deltas = model.case.deltas(subset)
    F_aet = sef_aet(model.wave_params, param_names=subset, deltas=deltas, fmin=1e-4, fmax=0.04)
    F_xyz = sef_xyz(model.wave_params, param_names=subset, deltas=deltas, fmin=1e-4, fmax=0.04)
    np.testing.assert_allclose(sef_xyz.SNR2, sef_aet.SNR2, rtol=1e-10)
    np.testing.assert_allclose(F_xyz, F_aet, rtol=1e-10)
