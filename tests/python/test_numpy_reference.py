"""Cross-checks the simulator against NumPy on random data."""

import numpy as np
import pytest

from harness import SPM, requantize, run

RNG = np.random.default_rng(2026)


def test_int8_matmul_8x8_matches_numpy():
    """Phase 1 check: one 8x8 int8 tile through LOAD, MATMUL and STORE."""
    a = RNG.integers(-128, 128, size=(8, 8), dtype=np.int8)
    w = RNG.integers(-128, 128, size=(8, 8), dtype=np.int8)
    program = f"""
        load   dst={SPM:#x} src0=0x0 rows=8 cols=8
        load   dst={SPM + 0x40:#x} src0=0x40 rows=8 cols=8
        matmul dst={SPM + 0x100:#x} src0={SPM:#x} src1={SPM + 0x40:#x} m=8 k=8 n=8 type=i8
        store  dst=0x1000 src0={SPM + 0x100:#x} rows=8 cols=32
        halt
    """
    out, _ = run(program, {0x0: a, 0x40: w}, {"c": (0x1000, 8 * 8 * 4)})
    got = np.frombuffer(out["c"], dtype=np.int32).reshape(8, 8)
    np.testing.assert_array_equal(got, a.astype(np.int32) @ w.astype(np.int32))


def test_extreme_values_do_not_overflow():
    a = np.full((8, 8), -128, dtype=np.int8)
    w = np.full((8, 8), -128, dtype=np.int8)
    program = f"""
        load   dst={SPM:#x} src0=0x0 rows=8 cols=8
        load   dst={SPM + 0x40:#x} src0=0x40 rows=8 cols=8
        matmul dst={SPM + 0x100:#x} src0={SPM:#x} src1={SPM + 0x40:#x} m=8 k=8 n=8
        store  dst=0x1000 src0={SPM + 0x100:#x} rows=8 cols=32
        halt
    """
    out, _ = run(program, {0x0: a, 0x40: w}, {"c": (0x1000, 256)})
    assert (np.frombuffer(out["c"], dtype=np.int32) == 8 * 128 * 128).all()


@pytest.mark.parametrize("dtype", [np.int8, np.int16])
@pytest.mark.parametrize("trial", range(6))
def test_random_tile_shapes(dtype, trial):
    m = int(RNG.integers(1, 70))
    k = int(RNG.integers(1, 9))
    n = int(RNG.integers(1, 9))
    info = np.iinfo(dtype)
    size = np.dtype(dtype).itemsize
    a_pitch = k * size + int(RNG.integers(0, 3)) * size  # padded rows on purpose
    a = RNG.integers(info.min, info.max + 1, size=(m, a_pitch // size), dtype=dtype)
    w = np.zeros((8, 8), dtype=dtype)
    w[:k, :n] = RNG.integers(info.min, info.max + 1, size=(k, n), dtype=dtype)
    c0 = RNG.integers(-(2**20), 2**20, size=(m, n), dtype=np.int32)
    type_name = "i8" if dtype == np.int8 else "i16"
    a_bytes, c_bytes = m * a_pitch, m * n * 4
    program = f"""
        .equ A {SPM:#x}
        .equ W {SPM + 0x8000:#x}
        .equ C {SPM + 0x9000:#x}
        load   dst=A src0=0x0 rows=1 cols={a_bytes}
        load   dst=W src0=0x10000 rows=1 cols={64 * size}
        load   dst=C src0=0x20000 rows=1 cols={c_bytes}
        matmul dst=C src0=A src1=W m={m} k={k} n={n} type={type_name} src0_stride={a_pitch} acc
        store  dst=0x30000 src0=C rows=1 cols={c_bytes}
        halt
    """
    out, _ = run(program, {0x0: a, 0x10000: w, 0x20000: c0}, {"c": (0x30000, c_bytes)})
    got = np.frombuffer(out["c"], dtype=np.int32).reshape(m, n)
    expected = c0.astype(np.int64) + a[:, :k].astype(np.int64) @ w[:k, :n].astype(np.int64)
    np.testing.assert_array_equal(got, expected.astype(np.int32))


def test_add_relu_requant_match_numpy():
    rows, cols = 5, 11
    x = RNG.integers(-(2**20), 2**20, size=(rows, cols), dtype=np.int32)
    bias = RNG.integers(-(2**18), 2**18, size=(1, cols), dtype=np.int32)
    program = f"""
        .equ X {SPM:#x}
        .equ B {SPM + 0x400:#x}
        .equ Y {SPM + 0x800:#x}
        .equ Q {SPM + 0xC00:#x}
        load    dst=X src0=0x0 rows=1 cols={x.nbytes}
        load    dst=B src0=0x1000 rows=1 cols={bias.nbytes}
        add     dst=Y src0=X src1=B rows={rows} cols={cols} bcast
        relu    dst=Y src0=Y rows={rows} cols={cols}
        requant dst=Q src0=Y rows={rows} cols={cols} out=i8 scale=300 shift=16
        store   dst=0x2000 src0=Y rows=1 cols={x.nbytes}
        store   dst=0x3000 src0=Q rows=1 cols={rows * cols}
        halt
    """
    out, _ = run(program, {0x0: x, 0x1000: bias},
                 {"y": (0x2000, x.nbytes), "q": (0x3000, rows * cols)})
    expected_y = np.maximum(x + bias, 0)
    np.testing.assert_array_equal(
        np.frombuffer(out["y"], dtype=np.int32).reshape(rows, cols), expected_y)
    np.testing.assert_array_equal(
        np.frombuffer(out["q"], dtype=np.int8).reshape(rows, cols),
        requantize(expected_y, 300, 16, False, np.int8))


def test_strided_dma_copy():
    image = RNG.integers(0, 256, size=(16, 32), dtype=np.uint8)
    program = f"""
        dma   dst={SPM:#x} src0=0x0 rows=6 cols=5 src0_stride=32
        sync
        store dst=0x1000 src0={SPM:#x} rows=6 cols=5
        halt
    """
    out, _ = run(program, {0x0: image}, {"tile": (0x1000, 30)})
    np.testing.assert_array_equal(
        np.frombuffer(out["tile"], dtype=np.uint8).reshape(6, 5), image[:6, :5])
