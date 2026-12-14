# Instruction set

Every instruction is 32 bytes: eight little-endian 32-bit words. A fixed size keeps
fetch and decode trivial, and the runtime can patch addresses in place.

## Memory map

| Region | Base | Default size | Who touches it |
| --- | --- | --- | --- |
| DRAM | `0x0000_0000` | 64 MiB | LOAD, STORE and DMA only |
| Scratchpad (SPM) | `0x8000_0000` | 256 KiB | every compute instruction |

Compute instructions can only name scratchpad addresses. Software moves data in and
out explicitly, so the hardware never has to guess what to keep on chip.

## Instructions

| Op | Name | Operands | Meaning |
| --- | --- | --- | --- |
| 0 | `halt` | | Stop once every unit is idle. |
| 1 | `load` | dst, src0, rows, cols, strides | Blocking 2D copy, DRAM to SPM (`cols` bytes per row). |
| 2 | `store` | dst, src0, rows, cols, strides | Blocking 2D copy, SPM to DRAM. |
| 3 | `dma` | dst, src0, rows, cols, strides | Queues an asynchronous 2D copy between any two regions. |
| 4 | `sync` | | Waits until every queued `dma` has finished. |
| 5 | `matmul` | dst, src0 (A), src1 (W), m, k, n, type | `C[m][j] (=, or += with acc) sum_k A[m][k] * W[k][j]` for `j < n`. |
| 6 | `add` | dst, src0, src1, rows, cols | int32 add. With `bcast`, row 0 of src1 is added to every row. |
| 7 | `relu` | dst, src0, rows, cols | int32 `max(x, 0)`. |
| 8 | `requant` | dst, src0, rows, cols, out, scale, shift | int32 to i8/i16: `round(x * scale / 2^shift)`, half up, saturated. |

`matmul` details:

- `A` is `m` rows of `k` elements (`type=i8` or `i16`), row pitch `src0_stride`
  (default `k * size`).
- `W` is a packed 8x8 weight tile (row pitch `8 * size`). Only the top-left `k x n`
  corner is used; the compiler pads edge tiles with zeros.
- `C` is int32 with row pitch `dst_stride` (default `n * 4`). The accumulator is 32 bits
  and wraps on overflow, like the hardware adder.
- Optional epilogue (used by the fused kernels): `bias=ADDR` adds an int32 bias vector,
  `relu` clamps at zero, `out=i8 scale=S shift=R` requantizes before the write.

Strides of 0 mean packed rows. Fields that do not fit their encoding are rejected by the
assembler.

## Encoding

| Word | Bits | Field |
| --- | --- | --- |
| 0 | 7:0 / 15:8 / 23:16 / 31:24 | opcode / flags / in type / out type |
| 1 | 31:0 | dst |
| 2 | 31:0 | src0 |
| 3 | 31:0 | src1 |
| 4 | 15:0, 31:16 | rows, cols (`matmul`: m in 15:0, k in 23:16, n in 31:24) |
| 5 | 15:0, 31:16 | dst stride, src0 stride |
| 6 | 31:0 | src1 stride (`matmul`: bias address) |
| 7 | 15:0, 23:16 | scale (signed), shift |

Flags: bit 0 `acc`, bit 1 `bcast`, bit 2 bias, bit 3 `relu`, bit 4 requantize.
Types: 0 = i8, 1 = i16, 2 = i32.

## Assembly syntax

```asm
.equ SPM 0x80000000
load   dst=SPM src0=0x0 rows=8 cols=8          # A
load   dst=SPM+0x40 src0=0x40 rows=8 cols=8    # W
matmul dst=SPM+0x100 src0=SPM src1=SPM+0x40 m=8 k=8 n=8 type=i8
store  dst=0x1000 src0=SPM+0x100 rows=8 cols=32
halt
```

`accelsim disasm` prints programs in the same syntax, and the unit tests check that the
text and binary forms round-trip.
