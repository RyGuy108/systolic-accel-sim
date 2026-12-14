"""accelc: a tiny compiler and runtime bindings for the systolic accelerator."""

from .isa import SPM_BASE, DType, Instr, Op, encode_program
from .runtime import Device

__all__ = ["SPM_BASE", "DType", "Device", "Instr", "Op", "encode_program"]
