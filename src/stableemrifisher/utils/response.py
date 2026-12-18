"""Choice of the LISA response implementation.

StableEMRIFisher applies the LISA response through a response wrapper class,
given as `ResponseWrapper` to `StableEMRIFisher` (or to a derivative class).
Two implementations are supported:

- "fastlisaresponse" (the default): `fastlisaresponse.ResponseWrapper` from
  the released `fastlisaresponse` package (1.1.17), used together with the
  released `lisaanalysistools` (1.2.0).
- "lisatools": `lisatools.response.ResponseWrapper` from the `l2d-dev` branch
  of lisa-analysis-tools, which absorbed the response (for the Mojito data).

`ResponseWrapper` can be the name of one of these, or a wrapper class. The
two take the same arguments, except for the start of the waveform:

- fastlisaresponse: `t0` is the time cut from the start (and end) of the
  waveform, where the response is garbage (default 10000 s). The waveform
  starts at time 0 of the orbits.
- lisatools: `t0` is the start time of the waveform on the orbits' time
  axis (default 0), and the cut is `t_buffer` (default 10000 s).

fastlisaresponse with `t0=X` is the same as lisatools with `t0=0` and
`t_buffer=X`. The kwargs are passed on as given; they are not translated.

The lisatools response also needs a waveform of exactly its number of
samples (`response_model.num_pts`), while fastlisaresponse accepts other
lengths and uses the first samples. For the lisatools backend, a shorter
waveform (e.g. a perturbed waveform that plunges sooner) is zero-padded, and
samples beyond the observation time (FEW sometimes returns one extra) are
dropped; see `build_response`.
"""

import logging

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

logger = logging.getLogger("stableemrifisher")

RESPONSE_BACKENDS = ("fastlisaresponse", "lisatools")
DEFAULT_RESPONSE_BACKEND = "fastlisaresponse"


def get_response_wrapper(backend=DEFAULT_RESPONSE_BACKEND):
    """Uninitialized response wrapper class of a response backend.

    Args:
        backend (str): "fastlisaresponse" (default) or "lisatools".

    Returns:
        type: the `ResponseWrapper` class of the backend.

    Raises:
        ValueError: if `backend` is not one of `RESPONSE_BACKENDS`.
        ImportError: if the backend's package is not installed.
    """
    if backend == "fastlisaresponse":
        try:
            from fastlisaresponse import ResponseWrapper
        except ImportError as e:
            raise ImportError(
                "The fastlisaresponse response backend needs fastlisaresponse "
                '(pip install -e ".[response]"). For the response of the '
                'lisa-analysis-tools l2d-dev branch, use ResponseWrapper="lisatools".'
            ) from e
        return ResponseWrapper
    if backend == "lisatools":
        try:
            from lisatools.response import ResponseWrapper
        except ImportError as e:
            raise ImportError(
                "The lisatools response backend needs lisatools.response, from the "
                "l2d-dev branch of lisa-analysis-tools; the released lisaanalysistools "
                'has no response. For the released packages, use ResponseWrapper="fastlisaresponse".'
            ) from e
        return ResponseWrapper
    raise ValueError(
        f"Unknown response backend {backend!r}; choose one of {RESPONSE_BACKENDS}."
    )


def response_backend_of(wrapper_class):
    """Name of the response backend a wrapper class belongs to, or None.

    The backend is read from the class's top-level package, so a subclass
    defined elsewhere is not recognized (None).
    """
    package = getattr(wrapper_class, "__module__", "").split(".")[0]
    return package if package in RESPONSE_BACKENDS else None


def resolve_response(ResponseWrapper, ResponseWrapper_kwargs):
    """Response wrapper class and kwargs to build it with.

    Args:
        ResponseWrapper: None (no response), a backend name from
            `RESPONSE_BACKENDS`, or an uninitialized wrapper class.
        ResponseWrapper_kwargs (dict or None): kwargs of the wrapper.

    Returns:
        tuple: (wrapper class or None, kwargs dict). The kwargs are a copy.
        If they have no `orbits`, or a class instead of an instance (the
        wrappers' own default, which fails their check), equal-armlength
        orbits on the response's `force_backend` are added.
    """
    kwargs = dict(ResponseWrapper_kwargs or {})
    if ResponseWrapper is None:
        return None, kwargs

    if isinstance(ResponseWrapper, str):
        wrapper_class = get_response_wrapper(ResponseWrapper)
    else:
        wrapper_class = ResponseWrapper
    backend = response_backend_of(wrapper_class)

    if backend is not None and (
        "orbits" not in kwargs or isinstance(kwargs["orbits"], type)
    ):
        # the orbits of the lisatools installed next to the wrapper: the
        # wrappers check isinstance against their own lisatools Orbits
        from lisatools.detector import EqualArmlengthOrbits

        orbits_class = kwargs.get("orbits") or EqualArmlengthOrbits
        logger.info(
            "No orbits instance given for the response; using %s.",
            orbits_class.__name__,
        )
        kwargs["orbits"] = orbits_class(force_backend=kwargs.get("force_backend"))

    if backend == "lisatools":
        if "t0" in kwargs and "t_buffer" not in kwargs:
            logger.warning(
                "lisatools response: t0=%s is the start time of the waveform on the "
                "orbits' time axis, not the garbage cut as in fastlisaresponse; the cut "
                "is t_buffer (default 10000 s). For the fastlisaresponse behaviour, "
                "pass t0=0 and t_buffer=%s. Pass t_buffer explicitly to silence this.",
                kwargs["t0"],
                kwargs["t0"],
            )
        frame = getattr(kwargs["orbits"], "frame", None)
        if frame is not None:
            logger.info(
                "lisatools response: the sky angles are taken in the %s frame of the "
                "orbits, without conversion.",
                frame,
            )

    return wrapper_class, kwargs


class _FitToLength:
    """Waveform generator whose output has exactly `length` samples.

    Shorter output is zero-padded at the end, longer output is cut.
    """

    def __init__(self, generator):
        self.generator = generator
        self.length = None

    def __call__(self, *args, **kwargs):
        h = self.generator(*args, **kwargs)
        if self.length is None:
            return h
        missing = self.length - h.shape[-1]
        if missing > 0:
            xp = cp.get_array_module(h) if cp is not None else np
            h = xp.pad(h, [(0, 0)] * (h.ndim - 1) + [(0, missing)])
        elif missing < 0:
            h = h[..., : self.length]
        return h


def build_response(wrapper_class, generator, kwargs):
    """Response wrapper around `generator`, built with the resolved `kwargs`.

    For the lisatools backend, the output of `generator` is brought to the
    number of samples the response needs (zero-padded or cut at the end);
    other wrappers get `generator` as it is.

    Args:
        wrapper_class: uninitialized wrapper class (see `resolve_response`).
        generator: the waveform generator to wrap.
        kwargs (dict): the wrapper's kwargs.

    Returns:
        the wrapper instance.
    """
    if response_backend_of(wrapper_class) != "lisatools":
        return wrapper_class(generator, **kwargs)
    fitted = _FitToLength(generator)
    response = wrapper_class(fitted, **kwargs)
    fitted.length = response.response_model.num_pts
    return response
