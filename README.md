# Systolic Accelerator Simulator

A C++20 simulator, runtime and tiny compiler for a small AI accelerator built around an
8x8 int8 weight-stationary systolic array, a banked scratchpad and a DMA engine. A
PyTorch MLP trained on MNIST compiles to its instruction set and gives the same
predictions on the simulator as in PyTorch.

## Run the demo

```bash
./demo.sh
```

This builds the simulator with CMake, makes a `.venv` with NumPy and PyTorch, downloads
MNIST into `data/mnist`, trains a 784-128-10 MLP, compiles it, and runs it:

```
functional sim: bit-exact vs integer reference: True
functional sim: same prediction as PyTorch on 9997/10000 images, accuracy 97.23%
cycle sim, 256 images: 1,802,311 cycles, array utilization 90.2%, same logits as functional: True
```

Flags pass through, for example `./demo.sh --dtype int8` or
`./demo.sh --trace out/mnist.trace.json` (open the trace at ui.perfetto.dev).
You need CMake 3.20+, a C++20 compiler and Python 3.10+.

## Architecture

```mermaid
flowchart LR
  subgraph host["Host"]
    torch["PyTorch model"] --> compiler["accelc compiler<br/>torch.fx capture, quantize,<br/>tile, emit instructions"]
    compiler --> runtime["C++ runtime<br/>alloc, copy, launch, wait"]
  end
  runtime --> dram["DRAM 64 MiB"]
  runtime --> core
  subgraph chip["Accelerator"]
    core["Core<br/>in-order issue"] --> dma
    core --> array
    core --> vector
    dma["DMA engine<br/>queue of 8, 16 B/cycle"] <--> spm["Scratchpad 256 KiB<br/>8 banks x 8 B"]
    spm <--> array["8x8 systolic array<br/>weight stationary, int8"]
    spm <--> vector["Vector unit<br/>add, relu, requant"]
  end
  dram <--> dma
```

The instruction set has nine instructions: `load`, `store`, `dma`, `sync`, `matmul`,
`add`, `relu`, `requant`, `halt`. The functional simulator runs a program for its
results; the cycle-level simulator moves every operand through the array register by
register and charges for weight loads, the input skew, bank conflicts and DMA latency.
Both must produce the same memory, and the tests check that on random programs.

## Performance

![Cycles after each optimization](docs/benchmark.svg)

`python scripts/benchmark.py` reproduces this. int8 removes three of four array passes;
the bank-aware layout removes the bank conflicts between input and partial-sum reads
that cost 30% of array cycles. Details in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Build and test

```bash
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

`ctest` runs the C++ unit tests and the Python tests. The Python tests need `numpy` and
`pytest`; the compiler tests also need `torch` and skip without it. CI runs both in a
Release build and in a Debug build with AddressSanitizer and UBSan, checks formatting,
and runs `./demo.sh` from a clean checkout.

## Run a program by hand

```bash
./build/accelsim run examples/matmul_8x8.s --init a.bin@0x0 --init w.bin@0x40 \
    --dump 0x1000:256:c.bin
./build/accelsim disasm examples/matmul_8x8.s
```

`run` prints cycles, MACs, array utilization and stall counts. Add `--trace out.json`
for a Chrome trace, or `--mode functional` to skip timing.

## Layout

| Path | What it is |
| --- | --- |
| `src/` | ISA, assembler, functional and cycle-level simulators, runtime, C API, `accelsim` CLI |
| `python/accelc/` | Python encoder, runtime bindings, quantizer and compiler |
| `scripts/` | MNIST demo and benchmark |
| `tests/` | C++ unit tests and Python tests against NumPy |
| `docs/` | design notes |

- [docs/ISA.md](docs/ISA.md): instruction set, memory map and assembly syntax
- [docs/TIMING.md](docs/TIMING.md): the cycle model, the hand count for one tile, and where
  stalls come from
- [docs/COMPILER.md](docs/COMPILER.md): runtime API, quantization, tile sizes and the
  scratchpad layout
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): what each optimization does and how much it
  helped
