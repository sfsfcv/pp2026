import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Графики замеров умножения матриц на CUDA")
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    with args.csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    blocks = sorted({int(row["block_side"]) for row in rows})
    sizes = sorted({int(row["n"]) for row in rows})

    figure, (timing, speed) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for block in blocks:
        configs = sorted(
            (row for row in rows if int(row["block_side"]) == block),
            key=lambda row: int(row["n"]),
        )
        dimensions = [int(row["n"]) for row in configs]
        label = f"{block}×{block}"
        timing.plot(dimensions, [float(row["kernel_median_ms"]) for row in configs], "o-", label=label)
        speed.plot(dimensions, [float(row["kernel_gflops"]) for row in configs], "o-", label=label)

    timing.set(title="Время ядра", ylabel="Медиана, мс", yscale="log")
    speed.set(title="Производительность", ylabel="GFLOPS")
    for axis in (timing, speed):
        axis.set(xlabel="Размер матрицы N", xticks=sizes)
        axis.grid(alpha=0.25)
        axis.legend(title="Блок")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
