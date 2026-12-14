# Runtime and compiler

## Runtime

`src/runtime.hpp` is the host side of the device. A `Device` owns the simulated memory, a
DRAM allocator and a worker thread that runs launched programs in order.

| Call | What it does |
| --- | --- |
| `alloc(bytes, align)` / `free(addr)` | first-fit DRAM allocator, neighbours merge on free |
| `write(addr, bytes)` / `read(addr, bytes)` | host copies; both wait for running programs first |
| `launch(program)` | queues a program and returns a handle at once |
| `wait(handle)` | blocks until that program finishes and returns its stats or error |

`libaccelrt` exposes the same calls as a C ABI (`src/c_api.cpp`) so Python can load it with
`ctypes` (`python/accelc/runtime.py`).

## Compiler

`python/accelc/compiler.py` takes a PyTorch model through four steps:

1. **Capture.** `torch.fx.symbolic_trace` gives the graph. Flatten, `Linear` and `ReLU`
   (module, function or method form) are accepted; anything else is an error that names
   the node.
2. **Quantize** (`quantize.py`). Symmetric per-tensor scales, zero point 0. Weight scales
   come from the weights, activation scales from running calibration images through the
   float model. Biases become int32 in accumulator units. Between layers the int32
   accumulator is scaled back with a fixed-point multiplier `scale / 2^shift` (scale in
   [16384, 32767]), rounded half up and saturated, exactly like the `requant` instruction.
3. **Tile** (`plan_layer`). Picks the block height `Mb` and K-chunk `Kc`, below.
4. **Emit.** One instruction list for the whole network, then `halt`.

`QuantModel.reference` is a NumPy integer model of the same math, including int32
wraparound. Tests and the MNIST demo require the simulator's logits to match it bit for
bit, in both simulator modes.

### Data types

| Mode | Activations | Weights | Why |
| --- | --- | --- | --- |
| int16 (phase 3 baseline) | 11 bits | up to `2^30 / (K * 2047)` | the K-long dot product plus bias cannot overflow int32 |
| int8 (phase 4) | 8 bits | 8 bits | 4x fewer array passes, small accuracy cost |

An int16 matmul takes four passes through the int8 array (see [TIMING.md](TIMING.md)).

## Tile sizes and scratchpad layout

For a layer `Y[M, N] = X[M, K] @ W[K, N]` the scratchpad (256 KiB) holds, in order:

```
bias [N] i32 | C [Mb, N] i32 | Y [Mb, N] act | X [Mb, Kc] act | W [Kc/8 x N/8 tiles of 8x8]
```

Each region starts on a 64-byte boundary. The program does:

```
load bias
for each block of Mb rows:
    for each K-chunk of Kc inputs:
        load X[block, chunk]              (2D copy, source pitch K)
        load W tiles for the chunk         (one contiguous block, see below)
        for each 8-column tile of N, for each 8-row tile of the chunk:
            matmul C[:, tile] (+)= X[:, 8 inputs] @ W tile
    add bias (broadcast), relu, requant C -> Y, store Y   (last layer: store C)
```

Why this shape:

- **C stays in the scratchpad for the whole K loop.** Partial sums never go back to DRAM,
  which would cost 4 bytes per output per chunk. C is the biggest region, so it sets `Mb`.
- **Weights are packed as 8x8 tiles ordered [k tile][n tile]** when the model is
  compiled. The tiles for one K-chunk are then contiguous, so each chunk is one copy and
  each matmul reads a dense 8x8 tile.
- **`Mb` as large as fits.** Every block reloads all the weights, so taller blocks mean
  less weight traffic (`ceil(M / Mb) * K * N` bytes per element). Taller blocks also
  stream more rows per 8-cycle weight load, which raises array utilization.
- **`Kc` fills what is left.** A bigger chunk means fewer copy and matmul setup
  instructions; it does not change the arithmetic.

For the MNIST MLP (784 -> 128 -> 10), int16:

| Layer | Mb | Kc | C | Y | X | W |
| --- | --- | --- | --- | --- | --- | --- |
| 784 -> 128 | 256 | 80 | 128 KiB | 64 KiB | 40 KiB | 20 KiB |
| 128 -> 10 | 1024 | 104 | 40 KiB | none | 208 KiB | 3.25 KiB |

This is the phase 3 layout. Phase 3 runs everything in order: each copy finishes before
the next instruction issues. Phase 4 adds int8, the fused epilogue, double-buffered DMA
and a bank-aware layout (`Options` in `compiler.py`); see [PERFORMANCE.md](PERFORMANCE.md).
