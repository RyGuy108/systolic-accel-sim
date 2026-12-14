"""A tiny compiler: torch.fx capture -> quantized layers -> accelerator program.

Data layout in DRAM
    activations  [M, K] row-major, int8 or int16
    weights      packed as 8x8 tiles in [k_tile][n_tile] order, zero-padded, so the
                 weights for a K-chunk are one contiguous block
    bias         [N] int32
    logits       [M, N] int32 (last layer only)

Per layer and per block of Mb rows, the scratchpad holds
    bias [N] i32 | C [Mb, N] i32 | Y [Mb, N] act | X [Mb, Kc] act | W [Kc/8 * NT tiles]
and the program loops over K-chunks of Kc inputs, loading X and W for each chunk
and issuing one MATMUL per 8x8 tile. After the last chunk it adds the bias,
applies ReLU and requantizes C into Y, then stores Y (or C for the last layer).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import isa
from .isa import ARRAY_DIM, SPM_BASE, SPM_BYTES, DType, Instr
from .quantize import FloatLayer, QuantLayer, QuantModel, quantize_model

ALIGN = 64


class UnsupportedModel(ValueError):
    pass


# ---------------------------------------------------------------------------
# Capture


def capture(model) -> list[FloatLayer]:
    """Trace a PyTorch model with torch.fx and return its Linear(+ReLU) chain."""
    import torch
    import torch.fx
    import torch.nn.functional as F

    graph = torch.fx.symbolic_trace(model)
    modules = dict(graph.named_modules())
    layers: list[FloatLayer] = []

    def is_relu(node) -> bool:
        if node.op == "call_module":
            return isinstance(modules[node.target], torch.nn.ReLU)
        if node.op == "call_function":
            return node.target in (torch.relu, F.relu)
        return node.op == "call_method" and node.target == "relu"

    def is_flatten(node) -> bool:
        if node.op == "call_module":
            return isinstance(modules[node.target], torch.nn.Flatten)
        if node.op == "call_function":
            return node.target is torch.flatten
        return node.op == "call_method" and node.target in ("flatten", "view", "reshape")

    for node in graph.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op == "call_module" and isinstance(modules[node.target], torch.nn.Linear):
            linear = modules[node.target]
            bias = (linear.bias.detach().double().numpy() if linear.bias is not None
                    else np.zeros(linear.out_features))
            layers.append(FloatLayer(linear.weight.detach().double().numpy(), bias, False))
        elif is_relu(node):
            if not layers or layers[-1].relu:
                raise UnsupportedModel("ReLU must follow a Linear layer")
            layers[-1].relu = True
        elif is_flatten(node):
            if layers:
                raise UnsupportedModel("flatten is only supported before the first Linear")
        else:
            raise UnsupportedModel(f"unsupported operation: {node.format_node()}")
    if not layers:
        raise UnsupportedModel("model has no Linear layers")
    for before, after in zip(layers, layers[1:]):
        if before.weight.shape[0] != after.weight.shape[1]:
            raise UnsupportedModel("Linear layer sizes do not chain")
    return layers


# ---------------------------------------------------------------------------
# Layout helpers


def align(value: int, to: int = ALIGN) -> int:
    return (value + to - 1) // to * to


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def pack_weights(weight: np.ndarray, np_dtype) -> np.ndarray:
    """[K, N] -> tiles [K/8][N/8][8][8], zero-padded, flattened."""
    k, n = weight.shape
    kt, nt = ceil_div(k, ARRAY_DIM), ceil_div(n, ARRAY_DIM)
    padded = np.zeros((kt * ARRAY_DIM, nt * ARRAY_DIM), dtype=np_dtype)
    padded[:k, :n] = weight
    tiles = padded.reshape(kt, ARRAY_DIM, nt, ARRAY_DIM).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(tiles).reshape(-1)


@dataclass
class Options:
    """Phase 4 optimizations; all off is the phase 3 baseline."""

    fuse: bool = False  # bias and ReLU in the last matmul of each tile, no vector ADD/RELU
    double_buffer: bool = False  # async DMA into a second X/W buffer while the array works
    # Store X in 32-byte column groups and C as one 32-byte-wide plane per 8 outputs, so
    # the array's input read and partial-sum read never ask for the same bank.
    bank_layout: bool = False

    @property
    def buffers(self) -> int:
        return 2 if self.double_buffer else 1


@dataclass
class TilePlan:
    """How one layer is split up: rows per block (mb) and inputs per K-chunk (kc)."""

    mb: int
    kc: int
    bias: int
    c: int
    y: int
    x: list[int]
    w: list[int]
    end: int


GROUP = 32  # bytes per row of an X column group or a C plane (four bank words)


def plan_layer(m: int, k: int, n: int, es: int, out_es: int, buffers: int = 1,
               banked: bool = False, budget: int = SPM_BYTES) -> TilePlan:
    nt = ceil_div(n, ARRAY_DIM)
    k_padded = ceil_div(k, ARRAY_DIM) * ARRAY_DIM

    def layout(mb: int, kc: int) -> TilePlan:
        bias = SPM_BASE
        c = bias + align(n * 4)
        c_bytes = nt * align(mb * GROUP) if banked else mb * n * 4
        x_bytes = ceil_div(kc * es, GROUP) * align(mb * GROUP) if banked else mb * kc * es
        y = c + align(c_bytes)
        addr = y + align(mb * n * out_es)
        x = []
        for _ in range(buffers):
            x.append(addr)
            addr += align(x_bytes)
        w = []
        for _ in range(buffers):
            w.append(addr)
            addr += align(kc // ARRAY_DIM * nt * ARRAY_DIM * ARRAY_DIM * es)
        return TilePlan(mb, kc, bias, c, y, x, w, addr)

    def fits(plan: TilePlan) -> bool:
        return plan.end - SPM_BASE <= budget

    # Prefer tall blocks: every block reloads all of the weights.
    mb = min(m, 1024)
    if banked and mb > 1:
        mb -= mb % 2  # keeps every plane on a 64-byte boundary
    while mb > 1 and not fits(layout(mb, ARRAY_DIM)):
        mb = max(1, mb // 2)
    if not fits(layout(mb, ARRAY_DIM)):
        raise UnsupportedModel(f"layer {k}x{n} does not fit the scratchpad")
    kc = ARRAY_DIM
    while kc + ARRAY_DIM <= k_padded and fits(layout(mb, kc + ARRAY_DIM)):
        kc += ARRAY_DIM
    return layout(mb, kc)


# ---------------------------------------------------------------------------
# Code generation


@dataclass
class LayerBuffers:
    weights: int
    bias: int
    output: int


def emit_layer(program: list[Instr], layer: QuantLayer, dtype: DType, m: int,
               x_addr: int, bufs: LayerBuffers, plan: TilePlan, options: Options):
    es = dtype.size
    k, n = layer.k, layer.n
    nt = ceil_div(n, ARRAY_DIM)
    kt_total = ceil_div(k, ARRAY_DIM)
    tile_bytes = ARRAY_DIM * ARRAY_DIM * es
    steps = [(row0, k0) for row0 in range(0, m, plan.mb) for k0 in range(0, k, plan.kc)]
    copy = isa.dma if options.double_buffer else isa.load
    banked = options.bank_layout
    plane = align(plan.mb * GROUP)  # distance between X groups and between C planes

    def a_addr(buf: int, kt: int) -> int:
        if not banked:
            return plan.x[buf] + kt * ARRAY_DIM * es
        group, offset = divmod(kt * ARRAY_DIM * es, GROUP)
        return plan.x[buf] + group * plane + offset

    def c_addr(t: int) -> int:
        return plan.c + (t * plane if banked else t * ARRAY_DIM * 4)

    c_pitch = GROUP if banked else n * 4

    def fetch(index: int):
        row0, k0 = steps[index]
        mb, kc = min(plan.mb, m - row0), min(plan.kc, k - k0)
        buf = index % options.buffers
        src = x_addr + (row0 * k + k0) * es
        if banked:
            for group, col in enumerate(range(0, kc * es, GROUP)):
                program.append(copy(plan.x[buf] + group * plane, src + col, mb,
                                    min(GROUP, kc * es - col), dst_stride=GROUP,
                                    src_stride=k * es))
        else:
            program.append(copy(plan.x[buf], src, mb, kc * es, src_stride=k * es))
        program.append(copy(plan.w[buf], bufs.weights + k0 // ARRAY_DIM * nt * tile_bytes,
                            ceil_div(kc, ARRAY_DIM) * nt, tile_bytes))

    def store_y(row0: int, mb: int):
        dst = bufs.output + row0 * n * es
        if options.double_buffer:
            program.append(isa.dma(dst, plan.y, mb, n * es))
        else:
            program.append(isa.store(dst, plan.y, mb, n * es))

    program.append(isa.load(plan.bias, bufs.bias, 1, n * 4))
    if options.double_buffer:
        fetch(0)
    pending_store = None  # (row0, mb) of a Y block whose store waits for the next step
    for index, (row0, k0) in enumerate(steps):
        mb, kc = min(plan.mb, m - row0), min(plan.kc, k - k0)
        buf = index % options.buffers
        if options.double_buffer:
            program.append(isa.sync())  # this step's copies (issued one step ago) are done
            if index + 1 < len(steps):
                fetch(index + 1)
            if pending_store:
                store_y(*pending_store)  # overlaps with this step's matmuls
                pending_store = None
        else:
            fetch(index)
        kt0, kts = k0 // ARRAY_DIM, ceil_div(kc, ARRAY_DIM)
        for t in range(nt):
            for kt in range(kts):
                last = kt0 + kt == kt_total - 1
                epilogue = {}
                if options.fuse and last:
                    epilogue = dict(bias=plan.bias + t * ARRAY_DIM * 4, relu=layer.relu)
                program.append(isa.matmul(
                    dst=c_addr(t), a=a_addr(buf, kt),
                    w=plan.w[buf] + (kt * nt + t) * tile_bytes,
                    m=mb, k=min(ARRAY_DIM, kc - kt * ARRAY_DIM),
                    n=min(ARRAY_DIM, n - t * ARRAY_DIM), in_type=dtype,
                    a_stride=GROUP if banked else kc * es, dst_stride=c_pitch,
                    acc=(kt0 + kt) > 0, **epilogue))
        if k0 + plan.kc < k:
            continue  # more K-chunks for this block
        # The epilogue works on C as a whole, or plane by plane in the bank layout.
        pieces = ([(c_addr(t), t * ARRAY_DIM, min(ARRAY_DIM, n - t * ARRAY_DIM))
                   for t in range(nt)] if banked else [(plan.c, 0, n)])
        if not options.fuse:
            for c, col, cols in pieces:
                program.append(isa.add(c, c, plan.bias + col * 4, mb, cols, broadcast=True,
                                       dst_stride=c_pitch, a_stride=c_pitch))
                if layer.relu:
                    program.append(isa.relu(c, c, mb, cols, dst_stride=c_pitch,
                                            src_stride=c_pitch))
        if layer.final:
            # C is reused by the next block, so this copy must finish first either way.
            copy_c = isa.dma if options.double_buffer else isa.store
            for c, col, cols in pieces:
                program.append(copy_c(bufs.output + (row0 * n + col) * 4, c, mb, cols * 4,
                                      dst_stride=n * 4, src_stride=c_pitch))
        else:
            for c, col, cols in pieces:
                program.append(isa.requant(plan.y + col * es, c, mb, cols, dtype,
                                           layer.requant_scale, layer.requant_shift,
                                           dst_stride=n * es, src_stride=c_pitch))
            if options.double_buffer:
                pending_store = (row0, mb)
            else:
                store_y(row0, mb)
    if pending_store:
        store_y(*pending_store)
    if options.double_buffer:
        program.append(isa.sync())  # the next layer reads this layer's output


class CompiledModel:
    """A quantized model with its weights on a device, ready to run batches."""

    def __init__(self, quant: QuantModel, device, options: Options | None = None):
        self.quant = quant
        self.device = device
        self.options = options or Options()
        np_dtype = quant.np_dtype
        self.buffers = []
        for layer in quant.layers:
            packed = pack_weights(layer.weight, np_dtype)
            w = device.alloc(packed.nbytes)
            device.write(w, packed)
            b = device.alloc(layer.n * 4)
            device.write(b, layer.bias.astype(np.int32))
            self.buffers.append((w, b))
        self.last_program: list[Instr] = []

    @property
    def dtype(self) -> DType:
        return self.quant.dtype

    def build_program(self, m: int, x_addr: int, outputs: list[int]) -> list[Instr]:
        program: list[Instr] = []
        es = self.dtype.size
        addr = x_addr
        for layer, (w, b), out in zip(self.quant.layers, self.buffers, outputs):
            out_es = 0 if layer.final else es  # the last layer stores C, not Y
            plan = plan_layer(m, layer.k, layer.n, es, out_es, self.options.buffers,
                              self.options.bank_layout)
            emit_layer(program, layer, self.dtype, m, addr, LayerBuffers(w, b, out), plan,
                       self.options)
            addr = out
        program.append(isa.halt())
        return program

    def run_quantized(self, x_q: np.ndarray, trace_path: str | None = None):
        """Run int inputs [M, K]; returns (int32 logits, stats dict)."""
        m = x_q.shape[0]
        es = self.dtype.size
        dev = self.device
        x_addr = dev.alloc(x_q.nbytes)
        outputs = [dev.alloc(m * layer.n * (4 if layer.final else es))
                   for layer in self.quant.layers]
        try:
            dev.write(x_addr, x_q)
            program = self.build_program(m, x_addr, outputs)
            self.last_program = program
            stats = dev.run(program, trace_path)
            logits = dev.read(outputs[-1], (m, self.quant.layers[-1].n), np.int32)
        finally:
            for addr in [x_addr, *outputs]:
                dev.free(addr)
        stats["program_instructions"] = len(program)
        return logits, stats

    def run(self, x: np.ndarray, trace_path: str | None = None):
        """Run float inputs; returns (int32 logits, stats dict)."""
        return self.run_quantized(self.quant.quantize_input(x), trace_path)


def compile_model(model, calibration: np.ndarray, device, dtype: DType = DType.I16,
                  options: Options | None = None) -> CompiledModel:
    """Capture a torch model, quantize it with calibration data and load it on a device."""
    return CompiledModel(quantize_model(capture(model), calibration, dtype), device, options)
