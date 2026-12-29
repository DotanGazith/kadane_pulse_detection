"""The CUDA kernels (``kadane_cuda/``, NVIDIA L40S), called through ctypes.

Each function takes what its :mod:`kadane_core.rust` counterpart takes and returns the same per-stream
arrays: the block is copied to the GPU, searched with one thread per stream, and the results copied
back (``tests/test_cuda.py`` asserts they equal the CPU kernels'). Built by ``make`` in ``kadane_cuda/``
on a machine with the CUDA toolkit; ``KADANE_CUDA_LIB`` points at another build. Nothing is loaded
until the first call.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import numpy.typing as npt

_ROOT = Path(__file__).resolve().parents[1]
_lib: ctypes.CDLL | None = None

_F32P = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_I64P = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
_I64 = ctypes.c_int64
_SIGNATURES = {
    "kc_kadane_bank": [_F32P, _I64, _I64, _F32P, _I64, _F32P, _I64P, _I64P],
    "kc_kadane_decimate": [_F32P, _I64, _I64, ctypes.c_double, ctypes.c_double, _I64, _F32P, _I64P, _I64P],
    "kc_prefix_bank": [_F32P, _I64, _I64, _I64P, _I64, _F32P, _I64P, _I64P],
    "kc_decimate_scan": [_F32P, _I64, _I64, _I64, _F32P, _I64P, _I64P],
    "kc_kadane_gate": [_F32P, _I64, _I64, ctypes.c_float, ctypes.c_double, _I64, _F32P, _I64P, _I64P, _I64P],
    "kc_gate_cut": [ctypes.c_float, ctypes.c_double, _I64],
}
_ERRORS = {
    1: "empty streams: there is no window to score",
    2: "streams too long (2**24 samples or more)",
    3: "bank or maximum width out of range for the CUDA kernel",
}


def library_path() -> Path:
    env = os.environ.get("KADANE_CUDA_LIB")
    return Path(env) if env else _ROOT / "kadane_cuda" / "build" / "libkadane_cuda.so"


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        path = library_path()
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: build it with `make` in kadane_cuda/ (CUDA toolkit)")
        lib = ctypes.CDLL(str(path))
        for name, argtypes in _SIGNATURES.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_float if name == "kc_gate_cut" else ctypes.c_int
        _lib = lib
    return _lib


def available() -> bool:
    """Whether the library is built and a GPU answers."""
    if not library_path().exists():
        return False
    try:
        _load()
        return True
    except OSError:
        return False


def _outputs(s: int):
    return np.empty(s, np.float32), np.empty(s, np.int64), np.empty(s, np.int64)


def _check(code: int) -> None:
    if code:
        raise ValueError(_ERRORS.get(code, f"CUDA error {code - 10}" if code >= 10 else f"kadane_cuda error {code}"))


def _block(block: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    if block.dtype != np.float32 or block.ndim != 2 or not block.flags.c_contiguous:
        raise TypeError("expected a C-contiguous float32 block of shape (N, S)")
    return block


def kadane_bias_snr_interleaved_f32(block, biases):
    n, s = _block(block).shape
    b = np.ascontiguousarray(biases, dtype=np.float32)
    out = _outputs(s)
    _check(_load().kc_kadane_bank(block, n, s, b, len(b), *out))
    return out


def kadane_bias_snr_decimate_interleaved_f32(block, bias, decimated_bias, factor):
    n, s = _block(block).shape
    out = _outputs(s)
    _check(_load().kc_kadane_decimate(block, n, s, float(bias), float(decimated_bias), int(factor), *out))
    return out


def single_pulse_snr_prefix_interleaved(block, widths):
    n, s = _block(block).shape
    w = np.ascontiguousarray(widths, dtype=np.int64)
    out = _outputs(s)
    _check(_load().kc_prefix_bank(block, n, s, w, len(w), *out))
    return out


def single_pulse_snr_decimate_interleaved(block, max_width):
    n, s = _block(block).shape
    out = _outputs(s)
    _check(_load().kc_decimate_scan(block, n, s, int(max_width), *out))
    return out


def kadane_gate_interleaved_f32(block, bias, threshold, max_width):
    """Returns per-stream arrays (snr, width, start, n_flagged)."""
    n, s = _block(block).shape
    out = (*_outputs(s), np.empty(s, np.int64))
    _check(_load().kc_kadane_gate(block, n, s, np.float32(bias), float(threshold), int(max_width), *out))
    return out


def gate_cut(bias, threshold, max_width) -> np.float32:
    return np.float32(_load().kc_gate_cut(np.float32(bias), float(threshold), int(max_width)))


