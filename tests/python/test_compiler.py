"""Python ISA encoder, runtime bindings and the torch.fx compiler."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from harness import SPM, accelsim_path

from accelc import isa
from accelc.isa import DType
from accelc.quantize import FloatLayer, fixed_point, quantize_model, requantize
from accelc.runtime import library_path

needs_runtime = pytest.mark.skipif(library_path() is None, reason="libaccelrt not built")


def sample_program() -> list[isa.Instr]:
    return [
        isa.load(SPM, 0x40, 3, 24, dst_stride=32, src_stride=1568),
        isa.dma(SPM + 0x100, SPM, 2, 16),
        isa.sync(),
        isa.matmul(SPM + 0x1000, SPM, SPM + 0x200, 256, 5, 7, DType.I16, a_stride=160,
                   dst_stride=512, acc=True),
        isa.matmul(SPM + 0x1000, SPM, SPM + 0x200, 12, 8, 8, DType.I8, bias=SPM + 0x2000,
                   relu=True, out_type=DType.I8, scale=20000, shift=20),
        isa.add(SPM + 0x1000, SPM + 0x1000, SPM + 0x2000, 4, 10, broadcast=True),
        isa.relu(SPM + 0x1000, SPM + 0x1000, 4, 10),
        isa.requant(SPM + 0x3000, SPM + 0x1000, 4, 10, DType.I16, 30000, 17, relu=True),
        isa.store(0x100, SPM + 0x3000, 4, 20),
        isa.halt(),
    ]


def test_python_encoder_matches_assembler():
    """Encode in Python, disassemble with accelsim, reassemble: bytes must match."""
    blob = isa.encode_program(sample_program())
    with tempfile.TemporaryDirectory() as tmp:
        binary, source, again = (Path(tmp) / n for n in ("a.bin", "a.s", "b.bin"))
        binary.write_bytes(blob)
        text = subprocess.run([accelsim_path(), "disasm", str(binary)], check=True,
                              capture_output=True, text=True).stdout
        source.write_text(text)
        subprocess.run([accelsim_path(), "asm", str(source), "-o", str(again)], check=True)
        assert again.read_bytes() == blob


def test_encoder_rejects_fields_that_do_not_fit():
    with pytest.raises(ValueError):
        isa.load(SPM, 0, 70000, 4).encode()
    with pytest.raises(ValueError):
        isa.matmul(SPM, SPM, SPM, 8, 8, 300, DType.I8).encode()


def test_fixed_point_multiplier():
    for multiplier in (0.9999, 0.5, 0.123456, 1e-6, 3.1e-9):
        scale, shift = fixed_point(multiplier)
        assert 16384 <= scale <= 32767
        assert abs(scale / 2**shift - multiplier) / multiplier < 1e-4
    with pytest.raises(ValueError):
        fixed_point(1.5)


def test_requantize_rounds_half_up_and_saturates():
    acc = np.array([3, 5, -3, -5, 10**9, -10**9])
    assert requantize(acc, 1, 1, DType.I8).tolist() == [2, 3, -1, -2, 127, -128]


def test_int16_ranges_cannot_overflow_the_accumulator():
    rng = np.random.default_rng(1)
    layers = [FloatLayer(rng.normal(size=(64, 784)), rng.normal(size=64) * 0.01, True),
              FloatLayer(rng.normal(size=(10, 64)), rng.normal(size=10) * 0.01, False)]
    model = quantize_model(layers, rng.random((32, 784)), DType.I16)
    for layer in model.layers:
        worst = layer.k * 2047 * int(np.abs(layer.weight).max())
        assert worst + int(np.abs(layer.bias).max()) < 2**31


@needs_runtime
def test_device_round_trip_and_launch():
    from accelc import Device

    with Device("functional") as dev:
        a = dev.alloc(64)
        data = np.arange(16, dtype=np.int32)
        dev.write(a, data)
        b = dev.alloc(64)
        stats = dev.run([isa.load(SPM, a, 1, 64), isa.store(b, SPM, 1, 64), isa.halt()])
        assert stats["instructions"] == 3
        assert np.array_equal(dev.read(b, 16, np.int32), data)
        with pytest.raises(RuntimeError, match="scratchpad"):
            dev.run([isa.load(0, 0, 1, 4), isa.halt()])


try:
    import torch
except ImportError:
    torch = None

needs_torch = pytest.mark.skipif(torch is None or library_path() is None,
                                 reason="needs PyTorch and libaccelrt")


def small_mlp(k=37, hidden=21, n=10, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(k, hidden),
                               torch.nn.ReLU(), torch.nn.Linear(hidden, n))


@needs_torch
def test_capture_reads_linear_relu_chain():
    from accelc.compiler import UnsupportedModel, capture

    layers = capture(small_mlp())
    assert [(l.weight.shape, l.relu) for l in layers] == [((21, 37), True), ((10, 21), False)]

    class Custom(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2 = torch.nn.Linear(16, 8), torch.nn.Linear(8, 4)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x.flatten(1))))

    assert [l.relu for l in capture(Custom())] == [True, False]

    class Unsupported(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 4)

        def forward(self, x):
            return torch.sigmoid(self.fc(x))

    with pytest.raises(UnsupportedModel, match="sigmoid"):
        capture(Unsupported())


@needs_torch
@pytest.mark.parametrize("mode", ["functional", "cycle"])
@pytest.mark.parametrize("dtype", [DType.I8, DType.I16])
@pytest.mark.parametrize("shape", [(37, 21, 10), (64, 40, 3), (8, 8, 8)])
def test_compiled_model_is_bit_exact(mode, dtype, shape):
    from accelc import Device
    from accelc.compiler import compile_model

    k, hidden, n = shape
    model = small_mlp(k, hidden, n)
    x = np.random.default_rng(2).random((19, k)).astype(np.float32)
    with Device(mode) as dev:
        compiled = compile_model(model, x, dev, dtype)
        logits, stats = compiled.run(x)
    assert np.array_equal(logits, compiled.quant.reference(compiled.quant.quantize_input(x)))
    expected = model(torch.from_numpy(x)).detach().numpy()
    error = np.abs(compiled.quant.dequantize_logits(logits) - expected).max()
    assert error < (0.05 if dtype == DType.I8 else 0.002)
    assert stats["instructions"] == stats["program_instructions"]


@needs_torch
def test_tiling_splits_blocks_and_chunks():
    """A layer too big for one pass still matches when rows and K are split."""
    from accelc import Device
    from accelc.compiler import compile_model, plan_layer

    plan = plan_layer(3000, 784, 128, 2, 2)
    assert plan.mb < 3000 and plan.kc < 784
    model = small_mlp(784, 128, 10)
    x = np.random.default_rng(3).random((600, 784)).astype(np.float32)
    with Device("functional") as dev:
        compiled = compile_model(model, x, dev, DType.I16)
        logits, _ = compiled.run(x)
    assert np.array_equal(logits, compiled.quant.reference(compiled.quant.quantize_input(x)))


@needs_torch
@pytest.mark.parametrize("fuse", [False, True])
@pytest.mark.parametrize("double_buffer", [False, True])
@pytest.mark.parametrize("bank_layout", [False, True])
@pytest.mark.parametrize("dtype", [DType.I8, DType.I16])
def test_optimizations_keep_results_bit_exact(fuse, double_buffer, bank_layout, dtype):
    from accelc import Device
    from accelc.compiler import Options, compile_model

    model = small_mlp(70, 36, 10)
    x = np.random.default_rng(4).random((45, 70)).astype(np.float32)
    options = Options(fuse=fuse, double_buffer=double_buffer, bank_layout=bank_layout)
    for mode in ("functional", "cycle"):
        with Device(mode) as dev:
            compiled = compile_model(model, x, dev, dtype, options)
            logits, _ = compiled.run(x)
        assert np.array_equal(logits,
                              compiled.quant.reference(compiled.quant.quantize_input(x)))


@needs_torch
def test_each_optimization_removes_the_stall_it_targets():
    from accelc import Device
    from accelc.compiler import Options, compile_model

    # Big enough that layer 1 needs several K-chunks, so there is a copy to overlap.
    model = small_mlp(784, 128, 10)
    x = np.random.default_rng(5).random((256, 784)).astype(np.float32)

    def stats(options):
        with Device("cycle") as dev:
            return compile_model(model, x, dev, DType.I8, options).run(x)[1]

    base = stats(Options())
    fused = stats(Options(fuse=True))
    buffered = stats(Options(fuse=True, double_buffer=True))
    banked = stats(Options(fuse=True, double_buffer=True, bank_layout=True))
    assert fused["vector_busy"] < base["vector_busy"]
    assert buffered["core_wait_dma"] < fused["core_wait_dma"]
    assert base["matrix_bank_stalls"] > 0 and banked["matrix_bank_stalls"] == 0
    assert banked["cycles"] < buffered["cycles"] < fused["cycles"] < base["cycles"]
