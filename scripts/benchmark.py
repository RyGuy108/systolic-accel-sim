#!/usr/bin/env python3
"""Measure each phase 4 optimization on the MNIST MLP in the cycle-level simulator.

    python scripts/benchmark.py             # writes out/benchmark.json and docs/benchmark.svg

Each step adds one optimization to the step before it, on the same trained model and
the same batch of test images. Every step's logits are checked bit for bit against the
NumPy integer model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from accelc import Device, mnist  # noqa: E402
from accelc.compiler import Options, compile_model  # noqa: E402
from accelc.isa import DType  # noqa: E402

STEPS = [
    ("Phase 3 baseline (int16)", DType.I16, Options()),
    ("int8", DType.I8, Options()),
    ("+ fused bias and ReLU", DType.I8, Options(fuse=True)),
    ("+ double-buffered DMA", DType.I8, Options(fuse=True, double_buffer=True)),
    ("+ bank-aware layout", DType.I8, Options(fuse=True, double_buffer=True, bank_layout=True)),
]


def bar_chart(rows: list[dict], path: Path):
    """Horizontal bars of total cycles, one hue, value and speedup at each bar's tip."""
    width, label_w, value_w = 760, 210, 190
    bar_h, gap, top = 22, 16, 44
    height = top + len(rows) * (bar_h + gap) + 28
    plot_w = width - label_w - value_w
    biggest = max(r["cycles"] for r in rows)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Simulated cycles for 256 MNIST images after each optimization">',
        "<style>",
        "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,"
        "sans-serif}.t,.h{fill:#191919}.s{fill:#666666}.bar{fill:#257de0}.axis{stroke:#d0d0d0}",
        ".t{font-size:13px}.s{font-size:12px}.h{font-size:14px;font-weight:600}",
        "@media (prefers-color-scheme: dark){.t,.h{fill:#efefef}.s{fill:#9c9c9c}"
        ".bar{fill:#338ced}.axis{stroke:#444444}}",
        "</style>",
        f'<text class="h" x="0" y="18">Cycles for 256 MNIST images, '
        f'784-128-10 MLP (lower is better)</text>',
        f'<line x1="{label_w}" y1="{top - 8}" x2="{label_w}" y2="{height - 22}" '
        'class="axis" stroke-width="1"/>',
    ]
    for i, row in enumerate(rows):
        y = top + i * (bar_h + gap)
        w = max(2.0, plot_w * row["cycles"] / biggest)
        r = 4
        # Square at the baseline, rounded at the data end.
        out.append(
            f'<path class="bar" d="M{label_w} {y}h{w - r:.1f}'
            f'a{r} {r} 0 0 1 {r} {r}v{bar_h - 2 * r}a{r} {r} 0 0 1 -{r} {r}'
            f'h-{w - r:.1f}z"><title>{row["name"]}: {row["cycles"]:,} cycles</title></path>')
        out.append(f'<text class="t" x="{label_w - 10}" y="{y + 15}" '
                   f'text-anchor="end">{row["name"]}</text>')
        speed = "" if i == 0 else f'  ({row["speedup_vs_previous"]:.2f}x)'
        out.append(f'<text class="t" x="{label_w + w + 8:.1f}" y="{y + 15}">'
                   f'{row["cycles"] / 1e6:.2f}M<tspan class="s">{speed}</tspan></text>')
    total = rows[0]["cycles"] / rows[-1]["cycles"]
    out.append(f'<text class="s" x="{label_w}" y="{height - 6}">Each bar adds one '
               f'optimization to the bar above. Overall {total:.1f}x fewer cycles.</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "mnist")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--json", type=Path, default=ROOT / "out" / "benchmark.json")
    parser.add_argument("--chart", type=Path, default=ROOT / "docs" / "benchmark.svg")
    args = parser.parse_args()

    train_x, train_y, test_x, test_y = mnist.load(args.data)
    model = mnist.train(train_x, train_y, epochs=args.epochs)
    with torch.no_grad():
        torch_pred = model(torch.from_numpy(test_x)).argmax(1).numpy()
    batch = test_x[:args.batch]
    calibration = train_x[:2000]

    rows = []
    for name, dtype, options in STEPS:
        with Device("cycle") as dev:
            compiled = compile_model(model, calibration, dev, dtype, options)
            logits, stats = compiled.run(batch)
        exact = np.array_equal(logits, compiled.quant.reference(
            compiled.quant.quantize_input(batch)))
        # Accuracy over the whole test set comes from the integer model, which the
        # simulator matches bit for bit.
        full = compiled.quant.reference(compiled.quant.quantize_input(test_x)).argmax(1)
        row = {
            "name": name, "dtype": dtype.name.lower(), "fuse": options.fuse,
            "double_buffer": options.double_buffer, "bank_layout": options.bank_layout,
            "cycles": stats["cycles"], "macs_per_cycle": stats["macs"] / stats["cycles"],
            "matrix_bank_stalls": stats["matrix_bank_stalls"],
            "matrix_weight_load": stats["matrix_weight_load"],
            "vector_busy": stats["vector_busy"], "core_wait_dma": stats["core_wait_dma"],
            "instructions": stats["instructions"], "bit_exact": exact,
            "agree_with_pytorch": int((full == torch_pred).sum()),
            "accuracy": float((full == test_y).mean()),
        }
        if rows:
            row["speedup_vs_previous"] = rows[-1]["cycles"] / row["cycles"]
        rows.append(row)
        print(f"{name:28s} {row['cycles']:>10,} cycles  {row['macs_per_cycle']:5.1f} MAC/cycle"
              f"  bank stalls {row['matrix_bank_stalls']:>8,}  DMA wait {row['core_wait_dma']:>7,}"
              f"  vector {row['vector_busy']:>6,}  agree {row['agree_with_pytorch']}/{len(test_x)}"
              f"  exact {exact}")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"batch": args.batch, "steps": rows}, indent=2) + "\n")
    bar_chart(rows, args.chart)
    print(f"wrote {args.json} and {args.chart}")
    return 0 if all(r["bit_exact"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
