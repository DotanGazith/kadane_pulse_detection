"""The Rust ports of the stream-interleaved search kernels (``kadane_rs/``), called through ctypes.

Each function takes what its :mod:`kadane_core.simd` (or :mod:`kadane_core.core`) counterpart takes
and returns the same per-stream arrays (snr, width, start); ``tests/test_rust.py`` asserts they
agree. The library is built by ``make rust`` (``cargo build --release`` in ``kadane_rs/``, for the
machine it runs on); ``KADANE_RS_LIB`` points at another build. Nothing is loaded until the first
call, so ``kadane_core`` imports without a Rust toolchain.
"""

from __future__ import annotations

import ctypes
import functools
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

_ROOT = Path(__file__).resolve().parents[1]
_LIB_NAME = {"darwin": "libkadane_rs.dylib", "win32": "kadane_rs.dll"}.get(sys.platform, "libkadane_rs.so")
_lib: ctypes.CDLL | None = None

_F32P = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_I64P = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
_SIZE = ctypes.c_size_t
_SIGNATURES = {
    "kr_kadane_bank": [_F32P, _SIZE, _SIZE, _F32P, _SIZE, _F32P, _I64P, _I64P],
    "kr_kadane_decimate": [_F32P, _SIZE, _SIZE, ctypes.c_double, ctypes.c_double, ctypes.c_int64, _F32P, _I64P, _I64P],
    "kr_prefix_bank": [_F32P, _SIZE, _SIZE, _I64P, _SIZE, _F32P, _I64P, _I64P],
    "kr_decimate_scan": [_F32P, _SIZE, _SIZE, ctypes.c_int64, _F32P, _I64P, _I64P],
    "kr_kadane_gate": [
        _F32P, _SIZE, _SIZE, ctypes.c_float, ctypes.c_double, ctypes.c_int64, _F32P, _I64P, _I64P, _I64P,
    ],
    "kr_gate_cut": [ctypes.c_float, ctypes.c_double, ctypes.c_int64],
    "kr_threshold_scan": [_F32P, _SIZE, _SIZE, ctypes.c_double, ctypes.c_int64, _F32P, _I64P, _I64P],
    "kr_threshold_scan_f32": [_F32P, _SIZE, _SIZE, ctypes.c_double, ctypes.c_int64, _F32P, _I64P, _I64P],
    "kr_decimate_halfshift_scan": [_F32P, _SIZE, _SIZE, ctypes.c_int64, _F32P, _I64P, _I64P],
    "kr_decimated_multitap_scan": [
        _F32P, _SIZE, _SIZE, _SIZE, _I64P, _I64P, _I64P, _I64P, _F32P, _I64P, _I64P,
    ],
}
_ERRORS = {
    1: "empty streams: there is no window to score",
    2: "float32 accumulation needs fewer than 2**24 samples per stream",
    3: "invalid stage or stride specification",
}


def library_path() -> Path:
    """The shared library that is (or would be) loaded."""
    env = os.environ.get("KADANE_RS_LIB")
    return Path(env) if env else _ROOT / "kadane_rs" / "target" / "release" / _LIB_NAME


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        path = library_path()
        if not path.exists():
            msg = f"{path} not found: build it with `make rust` (cargo build --release in kadane_rs/)"
            raise FileNotFoundError(msg)
        lib = ctypes.CDLL(str(path))
        for name, argtypes in _SIGNATURES.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_float if name == "kr_gate_cut" else ctypes.c_int32
        _lib = lib
    return _lib


def available() -> bool:
    """Whether the Rust library is built (or ``KADANE_RS_LIB`` points at one)."""
    return library_path().exists()


def _outputs(n_lanes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.empty(n_lanes, np.float32), np.empty(n_lanes, np.int64), np.empty(n_lanes, np.int64)


def _check(code: int) -> None:
    if code:
        raise ValueError(_ERRORS.get(code, f"kadane_rs error {code}"))


def _block(block: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    if block.dtype != np.float32 or block.ndim != 2 or not block.flags.c_contiguous:
        raise TypeError("expected a C-contiguous float32 block of shape (N, S)")
    return block


def kadane_bias_snr_interleaved_f32(
    block: npt.NDArray[np.float32], biases: npt.NDArray[np.float32]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.simd.kadane_bias_snr_interleaved_f32` in Rust."""
    n, s = _block(block).shape
    b = np.ascontiguousarray(biases, dtype=np.float32)
    out = _outputs(s)
    _check(_load().kr_kadane_bank(block, n, s, b, len(b), *out))
    return out


def kadane_bias_snr_decimate_interleaved_f32(
    block: npt.NDArray[np.float32], bias: float, decimated_bias: float, factor: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.simd.kadane_bias_snr_decimate_interleaved_f32` in Rust."""
    n, s = _block(block).shape
    out = _outputs(s)
    _check(_load().kr_kadane_decimate(block, n, s, float(bias), float(decimated_bias), int(factor), *out))
    return out


def single_pulse_snr_prefix_interleaved(
    block: npt.NDArray[np.float32], widths: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.simd.single_pulse_snr_prefix_interleaved` in Rust."""
    n, s = _block(block).shape
    w = np.ascontiguousarray(widths, dtype=np.int64)
    out = _outputs(s)
    _check(_load().kr_prefix_bank(block, n, s, w, len(w), *out))
    return out


def single_pulse_snr_decimate_interleaved(
    block: npt.NDArray[np.float32], max_width: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.simd.single_pulse_snr_decimate_interleaved` in Rust."""
    n, s = _block(block).shape
    out = _outputs(s)
    _check(_load().kr_decimate_scan(block, n, s, int(max_width), *out))
    return out


def kadane_gate_interleaved_f32(
    block: npt.NDArray[np.float32], bias: float, threshold: float, max_width: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.kadane_gate_snr` on every stream of a block, in Rust.

    Returns per-stream arrays (snr, width, start, n_flagged).
    """
    n, s = _block(block).shape
    out = (*_outputs(s), np.empty(s, np.int64))
    _check(_load().kr_kadane_gate(block, n, s, np.float32(bias), float(threshold), int(max_width), *out))
    return out


def threshold_scan_capped_interleaved(
    block: npt.NDArray[np.float32], eta: float, max_width: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.capped.threshold_scan_capped_interleaved` in Rust, streams in lockstep."""
    n, s = _block(block).shape
    if max_width < 1 or not eta > 0.0:
        raise ValueError("need max_width >= 1 and eta > 0")
    out = _outputs(s)
    _check(_load().kr_threshold_scan(block, n, s, float(eta), int(max_width), *out))
    return out


def threshold_scan_capped_interleaved_f32(
    block: npt.NDArray[np.float32], eta: float, max_width: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`threshold_scan_capped_interleaved` in single precision (``kadane_rs/src/exact_f32.rs``).

    A decision may differ from the float64 scan's where a window and ``eta`` are within float32 rounding.
    """
    n, s = _block(block).shape
    if max_width < 1 or not eta > 0.0:
        raise ValueError("need max_width >= 1 and eta > 0")
    out = _outputs(s)
    _check(_load().kr_threshold_scan_f32(block, n, s, float(eta), int(max_width), *out))
    return out


def gate_cut(bias: float, threshold: float, max_width: int) -> np.float32:
    """:func:`kadane_core.core.gate_cut` in Rust."""
    return np.float32(_load().kr_gate_cut(np.float32(bias), float(threshold), int(max_width)))


def single_pulse_snr_decimate_halfshift_interleaved(
    block: npt.NDArray[np.float32], max_width: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.single_pulse_snr_decimate_halfshift` on every stream, in Rust."""
    n, s = _block(block).shape
    out = _outputs(s)
    _check(_load().kr_decimate_halfshift_scan(block, n, s, int(max_width), *out))
    return out


@functools.lru_cache(maxsize=64)
def _pack_stages_cached(
    stages_key: tuple[tuple[int, tuple[int, ...], int], ...],
) -> tuple[int, npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    n_stages = len(stages_key)
    stage_decim = np.empty(n_stages, dtype=np.int64)
    tap_offsets = np.empty(n_stages + 1, dtype=np.int64)
    stage_strides = np.empty(n_stages, dtype=np.int64)
    taps_list: list[int] = []
    tap_offsets[0] = 0
    for idx, (decim, stage_taps, stride) in enumerate(stages_key):
        stage_decim[idx] = int(decim)
        stage_strides[idx] = int(stride)
        taps_list.extend(int(t) for t in stage_taps)
        tap_offsets[idx + 1] = len(taps_list)
    taps = np.asarray(taps_list, dtype=np.int64)
    return n_stages, stage_decim, tap_offsets, taps, stage_strides


def single_pulse_snr_decimated_multitap_interleaved(
    block: npt.NDArray[np.float32],
    stages: Sequence[tuple[int, Sequence[int], int]],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.single_pulse_snr_decimated_multitap` on every stream, in Rust."""
    n, s = _block(block).shape
    try:
        n_stages, stage_decim, tap_offsets, taps, stage_strides = _pack_stages_cached(stages)  # type: ignore[arg-type]
    except TypeError:
        key = tuple((int(d), tuple(int(t) for t in ts), int(st)) for d, ts, st in stages)
        n_stages, stage_decim, tap_offsets, taps, stage_strides = _pack_stages_cached(key)
    out = _outputs(s)
    _check(
        _load().kr_decimated_multitap_scan(
            block, n, s, n_stages, stage_decim, tap_offsets, taps, stage_strides, *out
        )
    )
    return out
