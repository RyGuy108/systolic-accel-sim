# Timing model

`accelsim run` uses the cycle-level simulator by default (`--mode functional` skips
timing). Both simulators share one definition of every instruction (`src/ops.cpp`),
and a randomized test checks that they leave memory byte-for-byte identical.

## Units

| Unit | Model |
| --- | --- |
| Core | In-order, one instruction issued per cycle. LOAD, STORE, SYNC, MATMUL and the vector ops block until done. DMA does not block. |
| DMA engine | FIFO of up to 8 descriptors, one active at a time. 100 cycles of DRAM latency (4 for SPM to SPM), then 16 bytes per cycle. A beat never crosses a row of a 2D copy. |
| Scratchpad | 256 KiB in 8 banks, interleaved on 8-byte words. Each bank has one read port and one write port per cycle. |
| Systolic array | 8x8 weight-stationary PEs, simulated register by register. |
| Vector unit | 8 int32 lanes per cycle, plus 2 cycles of pipeline drain. |

When two units want the same bank port in a cycle, the array wins, then the vector
unit, then DMA. A unit that misses a port keeps its beat and retries next cycle; the
array freezes all of its registers while it waits.

## The systolic array

PE `(r, c)` holds weight `W[r][c]`. Inputs move right, partial sums move down:

```
cycle t, PE(r, c):  a_out = a_in            (to the right)
                    p_out = p_in + a_in * W[r][c]   (down)
```

Row `r` of the array receives `A[t - r][r]`, so each input row enters skewed by one cycle
per array row. That way `A[m][r]` reaches PE `(r, c)` at cycle `m + r + c`, exactly
when the partial sum for row `m` arrives from above. The dot product for `C[m][c]`
leaves the bottom of column `c` at cycle `m + 7 + c`; a de-skew buffer holds each row
until column 7 finishes, and the row is written one cycle later.

## Hand count for one 8x8x8 tile

| Phase | Cycles |
| --- | --- |
| Load weights (one array row per cycle) | 8 |
| Stream: m rows + 7 cycles of input skew + 7 cycles of fall-through + 1 write | 8 + 15 = 23 |
| **Total matrix-unit time** | **31** |

The array does 8 x 8 x 8 = 512 useful MACs in 31 x 64 = 1984 PE-cycles, so it is busy
25.8% of the time. A tile with `m` rows costs `8 + m + 15` cycles, so utilization
approaches 100% as `m` grows (96% at m = 512). An int16 matmul runs as four int8
passes (low and high bytes of each operand, shifted into place), so it costs
`4 * (8 + m + 15)`.

The full phase 1 program (two 8-row loads, the matmul, a 256-byte store) is
`1 + 108 + 108 + 31 + 116 = 364` cycles:

- each load is 100 cycles of latency plus 8 one-row beats;
- the store is 100 cycles plus 8 rows x 2 beats of 16 bytes;
- the leading 1 is the first issue cycle; every later instruction issues in the cycle its
  predecessor retires.

`tests/unit_tests.cpp` checks both numbers.

## Where stalls come from

1. **Fill and drain.** 15 of every `m + 23` cycles stream no new rows. Taller tiles
   amortize it.
2. **Weight loads.** 8 cycles per tile when the array cannot compute. A second weight
   register per PE would hide this; the model leaves it visible on purpose.
3. **Bank conflicts.** Two accesses to one bank's read port in one cycle take two cycles.
   `accelsim` reports them per unit.
4. **Waiting on DMA.** With blocking LOADs the array sits idle for every 100-cycle DRAM
   latency. Async `dma` + `sync` lets a load overlap compute (phase 4 uses this).

## Hazard checking

Software is responsible for ordering: a compute instruction must not touch memory that a
queued `dma` is still copying. The simulator checks every compute instruction against the
in-flight DMA queue and stops with the pc of the racing instruction ("missing sync?")
instead of silently producing a timing-dependent answer.

## Trace

`--trace out.json` writes a Chrome trace with one lane per unit (core, DMA, systolic
array, vector unit). Open it at `ui.perfetto.dev` or `chrome://tracing`; one microsecond
in the viewer is one cycle.
