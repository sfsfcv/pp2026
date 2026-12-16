import argparse
import csv
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Сравнить конфигурации CUDA и проверить C = A @ B")
    parser.add_argument("executable", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800, 1200, 1600, 2000])
    parser.add_argument("--blocks", type=int, nargs="+", choices=(8, 16, 32), default=[8, 16, 32])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=Path, default=Path("results/cuda_results.csv"))
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.sizes):
        parser.error("Размеры и число повторов должны быть положительными")

    executable = args.executable.resolve(strict=True)
    rng = np.random.default_rng(2026)
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / "input.txt"
        output_path = Path(directory) / "output.txt"
        for n in args.sizes:
            a, b = rng.uniform(-1, 1, (2, n, n))
            expected = a @ b
            with input_path.open("w") as stream:
                stream.write(f"{n}\n")
                np.savetxt(stream, a, fmt="%.17g")
                np.savetxt(stream, b, fmt="%.17g")

            for block in args.blocks:
                subprocess.run(
                    [str(executable), str(input_path), str(output_path), str(block), str(args.repeats)],
                    check=True,
                )
                with output_path.open() as stream:
                    if int(stream.readline()) != n:
                        raise ValueError(f"CUDA вернула неправильный размер для N={n}")
                    actual = np.loadtxt(stream, max_rows=n, ndmin=2)
                    metadata = dict(line.rstrip().split(" ", 1) for line in stream)

                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
                timings = [float(value) for value in metadata["kernel_ms"].split()]
                if len(timings) != args.repeats or not all(math.isfinite(t) and t >= 0 for t in timings):
                    raise ValueError(f"Некорректные замеры для N={n}, block={block}")
                median_ms = statistics.median(timings)
                grid = int(metadata["grid"])
                if int(metadata["block"]) != block or grid != (n + block - 1) // block:
                    raise ValueError(f"Некорректная конфигурация для N={n}, block={block}")
                rows.append({
                    "n": n,
                    "gpu": metadata["gpu"],
                    "block_side": block,
                    "grid_side": grid,
                    "repeats": args.repeats,
                    "kernel_median_ms": median_ms,
                    "kernel_samples_ms": " ".join(map(str, timings)),
                    "transfer_ms": float(metadata["transfer_ms"]),
                    "kernel_gflops": 2 * n**3 / (median_ms * 1e6) if median_ms > 0 else "",
                    "max_abs_error": np.max(np.abs(actual - expected)),
                })
                print(f"N={n}, блок={block}×{block}, ядро={median_ms:.6g} мс, NumPy OK")

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
