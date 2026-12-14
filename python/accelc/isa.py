"""Python mirror of src/isa.hpp: builds instructions and encodes them."""

from __future__ import annotations

import enum
import struct
from dataclasses import dataclass

SPM_BASE = 0x8000_0000
SPM_BYTES = 256 * 1024
ARRAY_DIM = 8


class Op(enum.IntEnum):
    HALT = 0
    LOAD = 1
    STORE = 2
    DMA = 3
    SYNC = 4
    MATMUL = 5
    ADD = 6
    RELU = 7
    REQUANT = 8


class DType(enum.IntEnum):
    I8 = 0
    I16 = 1
    I32 = 2

    @property
    def size(self) -> int:
        return {DType.I8: 1, DType.I16: 2, DType.I32: 4}[self]

    @property
    def asm(self) -> str:
        return self.name.lower()


ACC, BCAST, BIAS, RELU, REQUANT = 1, 2, 4, 8, 16


@dataclass
class Instr:
    op: Op
    flags: int = 0
    in_type: DType = DType.I8
    out_type: DType = DType.I32
    dst: int = 0
    src0: int = 0
    src1: int = 0
    rows: int = 0
    cols: int = 0
    k: int = 0
    n: int = 0
    dst_stride: int = 0
    src0_stride: int = 0
    src1_stride: int = 0
    bias: int = 0
    scale: int = 0
    shift: int = 0

    def encode(self) -> bytes:
        def fits(value: int, bits: int, name: str) -> int:
            if not 0 <= value < (1 << bits):
                raise ValueError(f"{self.op.name}: {name}={value} does not fit {bits} bits")
            return value

        fits(self.rows, 16, "rows")
        fits(self.dst_stride, 16, "dst_stride")
        fits(self.src0_stride, 16, "src0_stride")
        fits(self.shift, 8, "shift")
        if not -32768 <= self.scale <= 32767:
            raise ValueError(f"scale={self.scale} does not fit 16 bits")
        if self.op == Op.MATMUL:
            shape = self.rows | fits(self.k, 8, "k") << 16 | fits(self.n, 8, "n") << 24
            word6 = self.bias
        else:
            shape = self.rows | fits(self.cols, 16, "cols") << 16
            word6 = fits(self.src1_stride, 16, "src1_stride")
        word0 = int(self.op) | self.flags << 8 | int(self.in_type) << 16 | int(self.out_type) << 24
        return struct.pack(
            "<8I", word0, self.dst, self.src0, self.src1, shape,
            self.dst_stride | self.src0_stride << 16, word6,
            (self.scale & 0xFFFF) | self.shift << 16)


def encode_program(program: list[Instr]) -> bytes:
    return b"".join(instr.encode() for instr in program)


# Constructors that read like the assembly.

def load(dst, src, rows, cols, dst_stride=0, src_stride=0) -> Instr:
    return Instr(Op.LOAD, dst=dst, src0=src, rows=rows, cols=cols,
                 dst_stride=dst_stride, src0_stride=src_stride)


def store(dst, src, rows, cols, dst_stride=0, src_stride=0) -> Instr:
    return Instr(Op.STORE, dst=dst, src0=src, rows=rows, cols=cols,
                 dst_stride=dst_stride, src0_stride=src_stride)


def dma(dst, src, rows, cols, dst_stride=0, src_stride=0) -> Instr:
    return Instr(Op.DMA, dst=dst, src0=src, rows=rows, cols=cols,
                 dst_stride=dst_stride, src0_stride=src_stride)


def sync() -> Instr:
    return Instr(Op.SYNC)


def halt() -> Instr:
    return Instr(Op.HALT)


def matmul(dst, a, w, m, k, n, in_type: DType, a_stride=0, dst_stride=0, acc=False,
           bias=None, relu=False, out_type: DType | None = None, scale=0, shift=0) -> Instr:
    flags = (ACC if acc else 0) | (RELU if relu else 0)
    instr = Instr(Op.MATMUL, in_type=in_type, dst=dst, src0=a, src1=w, rows=m, k=k, n=n,
                  dst_stride=dst_stride, src0_stride=a_stride)
    if bias is not None:
        flags |= BIAS
        instr.bias = bias
    if out_type is not None:
        flags |= REQUANT
        instr.out_type, instr.scale, instr.shift = out_type, scale, shift
    instr.flags = flags
    return instr


def add(dst, a, b, rows, cols, broadcast=False, dst_stride=0, a_stride=0, b_stride=0) -> Instr:
    return Instr(Op.ADD, flags=BCAST if broadcast else 0, dst=dst, src0=a, src1=b, rows=rows,
                 cols=cols, dst_stride=dst_stride, src0_stride=a_stride, src1_stride=b_stride)


def relu(dst, src, rows, cols, dst_stride=0, src_stride=0) -> Instr:
    return Instr(Op.RELU, dst=dst, src0=src, rows=rows, cols=cols, dst_stride=dst_stride,
                 src0_stride=src_stride)


def requant(dst, src, rows, cols, out_type: DType, scale, shift, relu=False,
            dst_stride=0, src_stride=0) -> Instr:
    return Instr(Op.REQUANT, flags=RELU if relu else 0, out_type=out_type, dst=dst, src0=src,
                 rows=rows, cols=cols, scale=scale, shift=shift, dst_stride=dst_stride,
                 src0_stride=src_stride)
