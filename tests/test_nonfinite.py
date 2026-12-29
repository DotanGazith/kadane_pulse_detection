"""The kernels on streams with a NaN or infinite sample.

A NaN sample ends a Kadane run, as a sample of -inf does: the reset tests ``not c >= 0``, which holds for
a NaN, so no returned window contains a NaN and the search goes on after it. Every Numba Kadane kernel
must return on a stream with NaNs (of either sign bit) exactly what it returns with -inf in their place,
and every Rust and CUDA kernel what its Numba reference returns, on NaNs of either sign bit, +inf and
-inf. Each Rust or CUDA kernel runs in a child process: a panic in the Rust library aborts the
interpreter (the release profile sets ``panic = "abort"``) and a bad CUDA launch leaves the context
unusable, so a failure fails one test instead of the whole run. Skipped per library when it is not
built (``make rust``, ``make`` in ``kadane_cuda/``).

The threshold scan, a cumulative-sum search, keeps IEEE semantics instead: a cumulative sum through a
NaN is NaN. It is checked only to match across implementations. The boxcar searches are compiled with
fast-math, under which a NaN's result is not defined, and are not tested here.
"""

from __future__ import annotations

import functools
import importlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

from kadane_core import capped, core, cuda, rust, simd

PNAN = np.array([0x7FC00000], dtype=np.uint32).view(np.float32)[0]  # np.nan: the sign bit clear
NNAN = np.array([0xFFC00000], dtype=np.uint32).view(np.float32)[0]  # the x86 default NaN (inf - inf): set
B2 = np.array([0.3, 1.0], dtype=np.float32)
ETAS = (1.0, 3.0, 5.0, 8.0)


def _noise_with_box(n: int, s: int, seed: int) -> np.ndarray:
    """(N, S) float32 noise with a box of SNR 12 at three quarters of every stream."""
    x = np.random.default_rng(seed).standard_normal((n, s)).astype(np.float32)
    width = max(2, min(40, n // 8))
    x[(3 * n) // 4 : (3 * n) // 4 + width] += np.float32(12.0 / np.sqrt(width))
    return x


def _stack(out: list) -> tuple:
    """Per-stream result tuples as per-stream arrays."""
    return tuple(np.asarray([o[i] for o in out]) for i in range(len(out[0])))


def _per_stream(f):
    """A one-stream kernel ``f(stream, cap)`` run on each stream of the block."""
    return lambda x, cap: _stack([f(np.ascontiguousarray(x[:, j]), cap) for j in range(x.shape[1])])


# ------------------------------------------------------------------------------- Numba: a NaN ends the run
# Every Numba kernel that runs a Kadane recurrence c = max(c + x - b, 0), by name.
KADANE = {
    "core.kadane_one": _per_stream(lambda c, cap: core.kadane_one(c, 0.3)),
    "core.kadane_one_circular": _per_stream(lambda c, cap: core.kadane_one_circular(c, 0.3)),
    "core.kadane_bias_snr": _per_stream(lambda c, cap: core.kadane_bias_snr(c, B2)),
    "core.kadane_bias_snr_circular": _per_stream(lambda c, cap: core.kadane_bias_snr_circular(c, B2)),
    "core.kadane_gate_snr": _per_stream(
        lambda c, cap: core.kadane_gate_snr(c, np.float32(core.gate_bias(8.0, cap)), 8.0, cap)),
    "simd.kadane_bias_snr_interleaved": lambda x, cap: simd.kadane_bias_snr_interleaved(x, B2),
    "simd.kadane_bias_snr_circular_interleaved": lambda x, cap: simd.kadane_bias_snr_circular_interleaved(x, B2),
    "simd.kadane_bias_snr_interleaved_f32": lambda x, cap: simd.kadane_bias_snr_interleaved_f32(x, B2),
    "simd.kadane_bias_snr_circular_interleaved_f32": (
        lambda x, cap: simd.kadane_bias_snr_circular_interleaved_f32(x, B2)),
}
for _f in (2, 4):
    KADANE |= {
        f"core.kadane_bias_snr_decimate f{_f}": _per_stream(
            lambda c, cap, f=_f: core.kadane_bias_snr_decimate(c, 0.3, 0.2, f)),
        f"core.kadane_bias_snr_decimate_circular f{_f}": _per_stream(
            lambda c, cap, f=_f: core.kadane_bias_snr_decimate_circular(c, 0.3, 0.2, f)),
        f"simd.kadane_bias_snr_decimate_interleaved f{_f}": (
            lambda x, cap, f=_f: simd.kadane_bias_snr_decimate_interleaved(x, 0.3, 0.2, f)),
        f"simd.kadane_bias_snr_decimate_circular_interleaved f{_f}": (
            lambda x, cap, f=_f: simd.kadane_bias_snr_decimate_circular_interleaved(x, 0.3, 0.2, f)),
        f"simd.kadane_bias_snr_decimate_interleaved_f32 f{_f}": (
            lambda x, cap, f=_f: simd.kadane_bias_snr_decimate_interleaved_f32(x, 0.3, 0.2, f)),
        f"simd.kadane_bias_snr_decimate_circular_interleaved_f32 f{_f}": (
            lambda x, cap, f=_f: simd.kadane_bias_snr_decimate_circular_interleaved_f32(x, 0.3, 0.2, f)),
    }


def _nan_twins() -> list[tuple[np.ndarray, np.ndarray, int, int]]:
    """(block, the block with -inf in place of its NaNs, cap, row). At ``row``: a NaN with the sign bit
    clear in stream 1, one with it set in stream 2, and two NaNs in stream 3; stream 4 all NaN, stream 5
    a NaN every 10 samples from ``row``. N is a multiple of 4, for the circular decimating kernels."""
    cases = []
    for n, s in ((52, 8), (300, 17), (1100, 70)):
        base = _noise_with_box(n, s, 7 + n)
        for row in sorted({0, 1, n // 2, n - 2, n - 1}):
            x = base.copy()
            x[row, 1] = PNAN
            x[row, 2] = NNAN
            x[row, 3] = PNAN
            x[(7 * row + 3) % n, 3] = NNAN
            x[:, 4] = PNAN
            x[row::10, 5] = NNAN
            twin = np.where(np.isnan(x), np.float32(-np.inf), x)
            cases += [(x, twin, cap, row) for cap in (7, 128)]
    return cases


NAN_TWINS = _nan_twins()


@pytest.mark.parametrize("name", sorted(KADANE))
def test_a_nan_ends_the_run(name):
    """The kernel returns with NaNs what it returns with -inf in their place, and no window holds a NaN."""
    kernel = KADANE[name]
    for x, twin, cap, row in NAN_TWINS:
        n = x.shape[0]
        msg = f"{name} N={n} row={row} cap={cap}"
        got = kernel(x, cap)
        for i, (a, b) in enumerate(zip(got, kernel(twin, cap), strict=True)):
            np.testing.assert_array_equal(a, b, err_msg=f"output {i}: {msg}")
        width, start = got[1], got[2]
        for lane in (1, 2):
            offset = (row - start[lane]) % n if "circular" in name else row - start[lane]
            assert not 0 <= offset < width[lane], f"stream {lane}: {msg}"


@pytest.mark.parametrize("name", sorted(KADANE))
def test_the_search_goes_on_after_a_nan(name):
    """Streams that start with a NaN still find the box at three quarters of them."""
    n, s, cap = 300, 17, 128
    x = _noise_with_box(n, s, 5)
    x[0, ::2] = PNAN
    x[0, 1::2] = NNAN
    width, start = KADANE[name](x, cap)[1:3]
    box_start, box_end = (3 * n) // 4, (3 * n) // 4 + max(2, min(40, n // 8))
    assert np.all((width > 0) & (start >= 1) & (start + width <= n)), name
    assert np.all((start < box_end) & (start + width > box_start)), name


# -------------------------------------------------------------------- Rust and CUDA: what Numba returns
def port_kernels(backend: str) -> dict:
    """The kernels of ``kadane_core.rust`` or ``kadane_core.cuda`` under test, by name (run in the child)."""
    lib = importlib.import_module(f"kadane_core.{backend}")
    kernels = {
        "kadane_bias_snr_interleaved_f32": lambda x, cap: lib.kadane_bias_snr_interleaved_f32(x, B2),
        "kadane_gate_interleaved_f32": (
            lambda x, cap: lib.kadane_gate_interleaved_f32(x, np.float32(core.gate_bias(8.0, cap)), 8.0, cap)),
    }
    if backend == "rust":
        kernels["threshold_scan_capped_interleaved"] = (
            lambda x, cap: tuple(a for eta in ETAS for a in lib.threshold_scan_capped_interleaved(x, eta, cap)))
    for f in (2, 4):
        kernels[f"kadane_bias_snr_decimate_interleaved_f32 f{f}"] = (
            lambda x, cap, f=f: lib.kadane_bias_snr_decimate_interleaved_f32(x, 0.3, 0.2, f))
    return kernels


NUMBA_REFERENCE = {
    "kadane_bias_snr_interleaved_f32": KADANE["simd.kadane_bias_snr_interleaved_f32"],
    "kadane_gate_interleaved_f32": KADANE["core.kadane_gate_snr"],
    "threshold_scan_capped_interleaved": (
        lambda x, cap: tuple(a for eta in ETAS for a in capped.threshold_scan_capped_interleaved(x, eta, cap))),
    **{f"kadane_bias_snr_decimate_interleaved_f32 f{f}": KADANE[f"simd.kadane_bias_snr_decimate_interleaved_f32 f{f}"]
       for f in (2, 4)},
}
RUST_ONLY = ("threshold_scan_capped_interleaved",)  # the threshold test has no CUDA port


def _port_cases() -> list[tuple[np.ndarray, int]]:
    """(block, cap). At ``row``: a NaN with the sign bit clear in stream 1, one with it set in stream 2,
    +inf in 3, -inf in 4, +inf in 5 with -inf three rows later; stream 6 all NaN, stream 7 a NaN every
    10 samples from ``row``. Caps below, at and above N."""
    cases = []
    for n, s, caps in ((50, 9, (8, 64)), (300, 17, (7, 128, 300)), (4096, 64, (128, 1024))):
        base = _noise_with_box(n, s, n)
        for row in sorted({0, 20, n // 2, n - 2, n - 1}):
            x = base.copy()
            x[row, 1:6] = (PNAN, NNAN, np.inf, -np.inf, np.inf)
            if row + 3 < n:
                x[row + 3, 5] = -np.inf
            x[:, 6] = PNAN
            x[row::10, 7] = NNAN
            cases += [(x, cap) for cap in caps]
    return cases


PORT_CASES = _port_cases()

CHILD = """
import importlib.util, pickle, sys
path, backend, name, cases = pickle.load(sys.stdin.buffer)
spec = importlib.util.spec_from_file_location("nonfinite", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
kernel = module.port_kernels(backend)[name]
pickle.dump([kernel(x, cap) for x, cap in cases], sys.stdout.buffer)
"""


def _in_child(backend: str, name: str) -> list:
    """The results of the ``backend`` kernel ``name`` on every case, from a child process that must exit normally."""
    payload = pickle.dumps((__file__, backend, name, PORT_CASES))
    proc = subprocess.run([sys.executable, "-c", CHILD], input=payload, capture_output=True, timeout=600)
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr.decode(errors='replace')[-2000:]}"
    return pickle.loads(proc.stdout)


@functools.cache
def _numba_results(name: str) -> list:
    return [NUMBA_REFERENCE[name](x, cap) for x, cap in PORT_CASES]


def _assert_matches_numba(backend: str, name: str) -> None:
    for (x, cap), got, want in zip(PORT_CASES, _in_child(backend, name), _numba_results(name), strict=True):
        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            a = np.asarray(a)  # the reference's float64 SNRs at the port's float32, as tests/test_rust.py
            np.testing.assert_array_equal(a, np.asarray(b).astype(a.dtype), err_msg=f"output {i}: {name} N={x.shape[0]} cap={cap}")


@pytest.mark.skipif(not rust.available(), reason="kadane_rs is not built (make rust)")
@pytest.mark.parametrize("name", sorted(NUMBA_REFERENCE))
def test_rust_matches_numba(name):
    _assert_matches_numba("rust", name)


@pytest.mark.skipif(not cuda.available(), reason="kadane_cuda is not built or no GPU (make in kadane_cuda/)")
@pytest.mark.parametrize("name", sorted(k for k in NUMBA_REFERENCE if not k.startswith(RUST_ONLY)))
def test_cuda_matches_numba(name):
    _assert_matches_numba("cuda", name)
