#!/usr/bin/env python3
"""Train a two-layer MLP on MNIST, compile it for the accelerator and compare predictions.

    python scripts/mnist_demo.py                 # int16, all 10,000 test images
    python scripts/mnist_demo.py --dtype int8    # int8 weights and activations
    python scripts/mnist_demo.py --no-opt        # phase 3 code generation (no phase 4 passes)
    python scripts/mnist_demo.py --cycle-batch 64 --trace out/mnist.trace.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from accelc import Device  # noqa: E402
from accelc import mnist  # noqa: E402
from accelc.compiler import Options, compile_model  # noqa: E402
from accelc.isa import DType, encode_program  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "mnist")
    parser.add_argument("--dtype", choices=["int16", "int8"], default="int16")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--test-images", type=int, default=10000)
    parser.add_argument("--cycle-batch", type=int, default=256,
                        help="images to run in the cycle-level simulator (0 to skip)")
    parser.add_argument("--trace", type=Path, help="Chrome trace of the cycle run")
    parser.add_argument("--program", type=Path, help="write the cycle run's program here")
    parser.add_argument("--json", type=Path, help="write the results here")
    parser.add_argument("--no-opt", action="store_true",
                        help="skip fusion, double buffering and the bank-aware layout")
    args = parser.parse_args()
    dtype = {"int16": DType.I16, "int8": DType.I8}[args.dtype]
    options = Options() if args.no_opt else Options(True, True, True)

    train_x, train_y, test_x, test_y = mnist.load(args.data)
    test_x, test_y = test_x[:args.test_images], test_y[:args.test_images]

    start = time.time()
    model = mnist.train(train_x, train_y, epochs=args.epochs)
    with torch.no_grad():
        torch_pred = model(torch.from_numpy(test_x)).argmax(1).numpy()
    print(f"trained in {time.time() - start:.0f}s, PyTorch accuracy "
          f"{(torch_pred == test_y).mean():.2%}")

    results = {"dtype": args.dtype, "test_images": int(len(test_x)),
               "torch_accuracy": float((torch_pred == test_y).mean())}
    calibration = train_x[:2000]

    with Device("functional", dram_mib=128) as dev:
        compiled = compile_model(model, calibration, dev, dtype, options)
        logits, _ = compiled.run(test_x)
        reference = compiled.quant.reference(compiled.quant.quantize_input(test_x))
        sim_pred = logits.argmax(1)
    agree = int((sim_pred == torch_pred).sum())
    print(f"functional sim: bit-exact vs integer reference: {np.array_equal(logits, reference)}")
    print(f"functional sim: same prediction as PyTorch on {agree}/{len(test_x)} images, "
          f"accuracy {(sim_pred == test_y).mean():.2%}")
    results.update(bit_exact=bool(np.array_equal(logits, reference)), agree=agree,
                   sim_accuracy=float((sim_pred == test_y).mean()))

    if args.cycle_batch:
        batch = test_x[:args.cycle_batch]
        with Device("cycle") as dev:
            compiled = compile_model(model, calibration, dev, dtype, options)
            trace = str(args.trace) if args.trace else None
            if args.trace:
                args.trace.parent.mkdir(parents=True, exist_ok=True)
            start = time.time()
            cycle_logits, stats = compiled.run(batch, trace)
        same = np.array_equal(cycle_logits, logits[:len(batch)])
        print(f"cycle sim, {len(batch)} images: {stats['cycles']:,} cycles, array "
              f"utilization {stats['array_utilization']:.1%}, same logits as functional: {same} "
              f"({time.time() - start:.1f}s)")
        results.update(cycle_batch=len(batch), cycle_same_as_functional=bool(same), cycle=stats)
        if args.program:
            args.program.parent.mkdir(parents=True, exist_ok=True)
            args.program.write_bytes(encode_program(compiled.last_program))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    return 0 if results["bit_exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
