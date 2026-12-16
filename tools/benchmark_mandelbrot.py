import argparse
import csv
import statistics
import subprocess
import tempfile
from pathlib import Path

COUNTS = range(2, 9)


def main():
    parser = argparse.ArgumentParser(description="Сравнить разбиения строк при построении фрактала")
    parser.add_argument("executable", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=Path, default=Path("results/mandelbrot.csv"))
    parser.add_argument("--figures", type=Path, default=Path("report/lab5/figures"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Число повторов должно быть положительным")

    import matplotlib.pyplot as plt
    import numpy as np

    executable = args.executable.resolve(strict=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    measurements = []
    summary = {}
    with tempfile.TemporaryDirectory() as directory:
        image = Path(directory) / "render.pgm"
        for view in (1, 2):
            configs = [("serial", 1)]
            configs += [("blocks", threads) for threads in COUNTS]
            configs += [("cyclic", threads) for threads in (*COUNTS, 16)]
            configs += [("simd", threads) for threads in (1, *COUNTS, 16)]
            for mode, threads in configs:
                process = subprocess.run(
                    [str(executable), str(view), mode, str(threads), str(args.repeats), str(image)],
                    capture_output=True, text=True, check=True,
                )
                rows = list(csv.DictReader(process.stdout.splitlines()))
                rendered = image.read_bytes()
                if mode == "serial":
                    reference = rendered
                    plt.imsave(
                        args.figures / f"view{view}.png",
                        np.frombuffer(rendered.split(b"\n", 3)[3], dtype=">u2").reshape(1200, 1600),
                        cmap="magma", vmin=0, vmax=256,
                    )
                elif rendered != reference:
                    raise ValueError(f"Изображение отличается: вид {view}, {mode}, {threads} потоков")
                if len(rows) != args.repeats * threads:
                    raise ValueError(f"Некорректное число замеров: вид {view}, {mode}, {threads} потоков")
                for row in rows:
                    measurements.append({"view": view, "mode": mode, "threads": threads, **row})
                median = statistics.median(float(row["total_ms"]) for row in rows if row["worker"] == "0")
                summary[view, mode, threads] = median
                print(f"Вид {view}, {mode:6s}, {threads:2d} потоков: {median:8.3f} мс")

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=measurements[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(measurements)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for view, axis in enumerate(axes, start=1):
        baseline = summary[view, "serial", 1]
        for mode, label, counts in (
            ("blocks", "Сплошные полосы", tuple(COUNTS)),
            ("cyclic", "Чередование строк", (*COUNTS, 16)),
            ("simd", "Чередование строк и SIMD", (1, *COUNTS, 16)),
        ):
            plotted_counts = counts
            speedups = [baseline / summary[view, mode, t] for t in counts]
            if counts[0] != 1:
                plotted_counts = (1, *counts)
                speedups.insert(0, 1)
            axis.plot(plotted_counts, speedups, marker="o", label=label)
        axis.axhline(7, color="gray", linewidth=1, linestyle="--")
        axis.set(title=f"Вид {view}", xlabel="Число потоков", ylabel="Ускорение")
        axis.set_xticks((1, *COUNTS, 16))
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(args.figures / "speedup.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
