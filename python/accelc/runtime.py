"""ctypes bindings for the C++ runtime (libaccelrt)."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

from .isa import Instr, encode_program

ROOT = Path(__file__).resolve().parents[2]


def library_path() -> str | None:
    """Where libaccelrt lives: $ACCEL_RT_LIB, else the default CMake build folder."""
    env = os.environ.get("ACCEL_RT_LIB")
    if env:
        return None if env == "none" else env
    for name in ("libaccelrt.so", "libaccelrt.dylib"):
        candidate = ROOT / "build" / name
        if candidate.exists():
            return str(candidate)
    return None


class AccelError(RuntimeError):
    pass


_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    path = library_path()
    if path is None:
        raise AccelError("libaccelrt not found: build with CMake or set ACCEL_RT_LIB")
    lib = ctypes.CDLL(path)
    u32, u64, p = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
    lib.accel_device_create.argtypes = [ctypes.c_int, u32]
    lib.accel_device_create.restype = p
    lib.accel_device_destroy.argtypes = [p]
    lib.accel_last_error.argtypes = [p]
    lib.accel_last_error.restype = ctypes.c_char_p
    lib.accel_alloc.argtypes = [p, u64, ctypes.POINTER(u32)]
    lib.accel_free.argtypes = [p, u32]
    lib.accel_write.argtypes = [p, u32, p, u64]
    lib.accel_read.argtypes = [p, u32, p, u64]
    lib.accel_launch.argtypes = [p, p, u64, ctypes.c_char_p, ctypes.POINTER(u64)]
    lib.accel_wait.argtypes = [p, u64, ctypes.c_char_p, u64]
    _lib = lib
    return lib


class Device:
    """One simulated accelerator. mode is "cycle" (timing) or "functional"."""

    def __init__(self, mode: str = "cycle", dram_mib: int = 64):
        if mode not in ("cycle", "functional"):
            raise ValueError("mode is 'cycle' or 'functional'")
        self._lib = _load()
        self._handle = self._lib.accel_device_create(1 if mode == "cycle" else 0, dram_mib)
        if not self._handle:
            raise AccelError("could not create device")
        self.mode = mode

    def close(self):
        if self._handle:
            self._lib.accel_device_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def _check(self, status: int):
        if status != 0:
            raise AccelError(self._lib.accel_last_error(self._handle).decode())

    def alloc(self, nbytes: int) -> int:
        addr = ctypes.c_uint32()
        self._check(self._lib.accel_alloc(self._handle, nbytes, ctypes.byref(addr)))
        return addr.value

    def free(self, addr: int):
        self._check(self._lib.accel_free(self._handle, addr))

    def write(self, addr: int, array: np.ndarray):
        data = np.ascontiguousarray(array)
        self._check(self._lib.accel_write(self._handle, addr, data.ctypes.data, data.nbytes))

    def read(self, addr: int, shape, dtype) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self._check(self._lib.accel_read(self._handle, addr, out.ctypes.data, out.nbytes))
        return out

    def launch(self, program: list[Instr] | bytes, trace_path: str | None = None) -> int:
        blob = program if isinstance(program, bytes) else encode_program(program)
        handle = ctypes.c_uint64()
        trace = trace_path.encode() if trace_path else None
        self._check(self._lib.accel_launch(self._handle, blob, len(blob), trace,
                                           ctypes.byref(handle)))
        return handle.value

    def wait(self, launch: int) -> dict:
        buffer = ctypes.create_string_buffer(4096)
        self._check(self._lib.accel_wait(self._handle, launch, buffer, len(buffer)))
        return json.loads(buffer.value.decode())

    def run(self, program, trace_path: str | None = None) -> dict:
        return self.wait(self.launch(program, trace_path))
