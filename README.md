# Systolic Accelerator Simulator

A C++20 simulator, runtime and tiny compiler for a small AI accelerator built around an
8x8 int8 systolic array with an on-chip scratchpad and a DMA engine.

## Build and test

Use CMake 3.20+ and a C++20 compiler. The NumPy cross-checks need Python 3 with `numpy`
and `pytest`.

```bash
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Run a program

```bash
./build/accelsim run examples/matmul_8x8.s --init a.bin@0x0 --init w.bin@0x40 \
    --dump 0x1000:256:c.bin
./build/accelsim disasm examples/matmul_8x8.s
```

`run` prints cycles, MACs, array utilization and stall counts. Add `--trace out.json`
for a Chrome trace (open it at ui.perfetto.dev), or `--mode functional` to skip timing.

- [docs/ISA.md](docs/ISA.md): instruction set, memory map and assembly syntax
- [docs/TIMING.md](docs/TIMING.md): the cycle model, the hand count for one tile, and where
  stalls come from
