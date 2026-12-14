"""Runs accelsim on a program plus memory images and reads results back."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SPM = 0x8000_0000
ROOT = Path(__file__).resolve().parents[2]


def accelsim_path() -> str:
    return os.environ.get("ACCELSIM", str(ROOT / "build" / "accelsim"))


def run(program: str, inits: dict[int, np.ndarray], dumps: dict[str, tuple[int, int]],
        extra_args: list[str] | None = None) -> tuple[dict[str, bytes], str]:
    """Assemble and run `program`. Returns the dumped regions and stdout."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "program.s"
        source.write_text(program)
        args = [accelsim_path(), "run", str(source)]
        for index, (address, array) in enumerate(inits.items()):
            image = tmp_path / f"init{index}.bin"
            image.write_bytes(np.ascontiguousarray(array).tobytes())
            args += ["--init", f"{image}@{address:#x}"]
        for name, (address, length) in dumps.items():
            args += ["--dump", f"{address:#x}:{length}:{tmp_path / name}"]
        args += extra_args or []
        result = subprocess.run(args, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"accelsim failed: {result.stderr}")
        return {name: (tmp_path / name).read_bytes() for name in dumps}, result.stdout


def requantize(x: np.ndarray, scale: int, shift: int, relu: bool, dtype) -> np.ndarray:
    """NumPy model of the REQUANT rounding: round half up, then saturate."""
    product = x.astype(np.int64) * scale
    if shift > 0:
        product = (product + (1 << (shift - 1))) >> shift
    if relu:
        product = np.maximum(product, 0)
    info = np.iinfo(dtype)
    return np.clip(product, info.min, info.max).astype(dtype)
