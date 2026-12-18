"""Choice of the response backend (`stableemrifisher.utils.response`).

These tests need neither response package: the wrapper classes are stand-ins
whose module names the backends.
"""

import logging

import pytest

from stableemrifisher.utils.response import (
    DEFAULT_RESPONSE_BACKEND,
    RESPONSE_BACKENDS,
    get_response_wrapper,
    resolve_response,
    response_backend_of,
)

pytestmark = pytest.mark.fast


def wrapper_in(module):
    """A stand-in wrapper class defined in `module`."""
    return type("ResponseWrapper", (), {"__module__": module})


class Orbits:
    """A stand-in orbits instance, so no lisatools orbits are built."""

    frame = "ecliptic"


def test_default_backend_is_fastlisaresponse():
    assert DEFAULT_RESPONSE_BACKEND == "fastlisaresponse"
    assert RESPONSE_BACKENDS == ("fastlisaresponse", "lisatools")


def test_unknown_backend():
    with pytest.raises(ValueError, match="Unknown response backend"):
        get_response_wrapper("lisa-on-gpu")
    with pytest.raises(ValueError, match="Unknown response backend"):
        resolve_response("lisa-on-gpu", {})


@pytest.mark.parametrize(
    "module, backend",
    [
        ("fastlisaresponse.response", "fastlisaresponse"),
        ("lisatools.response.directresponse", "lisatools"),
        ("my_package.response", None),
    ],
)
def test_backend_of_wrapper_class(module, backend):
    assert response_backend_of(wrapper_in(module)) == backend


def test_no_response():
    kwargs = {"Tobs": 1.0}
    wrapper, resolved = resolve_response(None, kwargs)
    assert wrapper is None
    assert resolved == kwargs and resolved is not kwargs


def test_custom_wrapper_is_passed_through():
    wrapper = wrapper_in("my_package.response")
    resolved_wrapper, resolved = resolve_response(wrapper, {"t0": 5.0})
    assert resolved_wrapper is wrapper
    # no default orbits for a wrapper of an unknown backend
    assert resolved == {"t0": 5.0}


def test_orbits_instance_is_kept():
    orbits = Orbits()
    _, resolved = resolve_response(wrapper_in("fastlisaresponse.response"), {"orbits": orbits})
    assert resolved["orbits"] is orbits


def test_lisatools_t0_without_t_buffer_warns(caplog):
    wrapper = wrapper_in("lisatools.response.directresponse")
    with caplog.at_level(logging.WARNING, logger="stableemrifisher"):
        resolve_response(wrapper, {"t0": 10000.0, "orbits": Orbits()})
    assert "t_buffer" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="stableemrifisher"):
        resolve_response(wrapper, {"t0": 0.0, "t_buffer": 10000.0, "orbits": Orbits()})
    assert caplog.text == ""


def test_fastlisaresponse_t0_does_not_warn(caplog):
    wrapper = wrapper_in("fastlisaresponse.response")
    with caplog.at_level(logging.WARNING, logger="stableemrifisher"):
        resolve_response(wrapper, {"t0": 10000.0, "orbits": Orbits()})
    assert caplog.text == ""


@pytest.mark.parametrize("n_out", [5, 8, 10])
def test_lisatools_waveform_fitted_to_response_length(n_out):
    """The lisatools wrapper gets exactly num_pts samples: padded or cut at the end."""
    import numpy as np

    from stableemrifisher.utils.response import build_response

    class ResponseModel:
        num_pts = 8

    class Wrapper:
        __module__ = "lisatools.response.directresponse"

        def __init__(self, waveform_gen, **kwargs):
            self.waveform_gen = waveform_gen
            self.response_model = ResponseModel()

        def __call__(self, *args, **kwargs):
            return self.waveform_gen(*args, **kwargs)

    def generator(*args, **kwargs):
        return np.arange(1, n_out + 1) * (1 + 1j)

    h = build_response(Wrapper, generator, {})()
    assert h.shape == (8,)
    n = min(n_out, 8)
    np.testing.assert_array_equal(h[:n], np.arange(1, n + 1) * (1 + 1j))
    np.testing.assert_array_equal(h[n:], 0.0)


def test_other_wrappers_get_the_generator_unchanged():
    from stableemrifisher.utils.response import build_response

    Wrapper = type(
        "ResponseWrapper",
        (),
        {"__module__": "fastlisaresponse.response", "__init__": lambda self, g, **kw: setattr(self, "g", g)},
    )

    def generator():
        pass

    assert build_response(Wrapper, generator, {}).g is generator
