# Performance

`python scripts/benchmark.py` runs the MNIST MLP (784 -> 128 -> 10) on 256 test images in
the cycle-level simulator, adding one optimization at a time. Every step's logits match
the NumPy integer model bit for bit.

![Cycles after each optimization](benchmark.svg)

| Step | Cycles | Speedup | MACs/cycle | Array bank stalls | Core waiting on DMA | Vector busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 3 baseline (int16) | 2,042,421 | | 12.7 | 190,177 | 49,457 | 17,160 |
| int8 | 678,591 | 3.01x | 38.3 | 189,275 | 25,741 | 17,160 |
| + fused bias and ReLU | 665,529 | 1.02x | 39.1 | 189,275 | 25,741 | 4,098 |
| + double-buffered DMA | 648,627 | 1.03x | 40.1 | 189,275 | 8,823 | 4,098 |
| + bank-aware layout | 460,098 | 1.41x | 56.5 | 0 | 9,516 | 4,128 |

The array peaks at 64 MACs a cycle, so 26.0M MACs need at least 406,528 cycles. The last
step runs at 88% of that.

Accuracy over all 10,000 test images: int16 agrees with PyTorch on 9,997 (97.23%
correct), int8 on 9,986 (97.20% correct).

## What each step does

**int8.** The array multiplies int8 by int8. An int16 matmul is four passes (low and high
bytes of each operand), so int16 costs four times the array time and twice the copy
bytes. Weights and activations become 8-bit with per-tensor scales; the accumulator
stays 32-bit.

**Fused bias and ReLU.** The last matmul of each output tile adds the bias and applies
ReLU on its way out of the array, so the separate `add` and `relu` passes over C are
gone. Only `requant` is left on the vector unit (the ISA cannot requantize while it
accumulates, because the int32 partial sums and the narrow output would share an
address).

**Double-buffered DMA.** X and W get two buffers each. While the array works on chunk
*i*, asynchronous `dma` copies chunk *i + 1* into the other buffer; a `sync` before each
chunk waits only for copies issued one chunk earlier. The store of Y is pushed one step
later so it overlaps the next block's matmuls too.

**Bank-aware layout.** The scratchpad has 8 banks of 8-byte words, one read port each.
Every streaming cycle of an accumulating matmul reads one row of A (one bank for int8)
and one row of partial sums from C (four banks). With X stored row-major at a pitch of
248 bytes, the A row walks through all eight banks while C sits on the same four, so half
the rows collide and the whole array waits a cycle. That was 30% of all array cycles.

The fix is only a layout change in the compiler:

- X is stored as column groups 32 bytes wide (four bank words per row).
- C is stored as one plane per 8 outputs, also 32 bytes per row.
- Every group and plane starts on a 64-byte boundary.

Rows of both are then four banks apart, so row *t* of A and row *t - 15* of C (the 15-cycle
skew through the array) always land in opposite halves of the banks. The cost is more
copy instructions (one per group) and one epilogue instruction per plane, which is why
it is slower on tiny layers and is worth it here.

## Which helped most, and why

int8 helped most (3.0x) because it removes three of every four array passes, and the
array is where nearly all the time goes. The bank-aware layout came second (1.4x)
because bank conflicts were the largest stall left once the work was int8.

Fusion and double buffering helped little (2 to 3% each) because what they remove was
small to begin with. Each X row is reused across all 128 outputs, so this MLP does about
70 MACs per byte copied and is bound by the array, not by memory. The vector work was
2.5% of cycles and waiting on copies 3.8%. In a layer with less reuse (a batch of one,
or a narrow layer) both would matter much more.
