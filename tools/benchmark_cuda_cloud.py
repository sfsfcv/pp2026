import argparse
import csv
import json
import math
import statistics
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZES = (200, 400, 800, 1200, 1600, 2000)
BLOCKS = (8, 16, 32)
COMPILER = "nvcc129u1"
FLAGS = "-O3 -std=c++17 -arch=sm_75"
URL = f"https://godbolt.org/api/compiler/{COMPILER}/compile"


def expected_fingerprint(n):
    row = np.arange(n, dtype=np.int64)[:, None]
    col = np.arange(n, dtype=np.int64)[None, :]
    a = ((11 * row + 13 * col + (row ^ col) % 23) % 17 - 8).astype(np.float64)
    b = ((7 * row + 11 * col + (row ^ col) % 19) % 19 - 9).astype(np.float64)
    fingerprint = 14695981039346656037
    for byte in (a @ b).astype("<i4").tobytes():
        fingerprint = ((fingerprint ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{fingerprint:x}"


def run_on_gpu(n, repeats):
    request = urllib.request.Request(
        URL,
        data=json.dumps({
            "lang": "cuda",
            "source": (ROOT / "tools/cuda_cloud_driver.cu").read_text(),
            "files": [{"filename": "main_cuda.cu", "contents": (ROOT / "src/main_cuda.cu").read_text()}],
            "options": {
                "userArguments": FLAGS,
                "executeParameters": {"args": [str(n), str(repeats)]},
                "compilerOptions": {"executorRequest": True},
                "filters": {"execute": True},
            },
        }).encode(),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    if result.get("code") != 0 or not result.get("didExecute"):
        diagnostics = result.get("buildResult", {}).get("stderr", []) + result.get("stderr", [])
        raise RuntimeError(f"CUDA N={n}: " + "\n".join(line["text"] for line in diagnostics))
    return list(csv.reader(line["text"] for line in result["stdout"]))


def main():
    parser = argparse.ArgumentParser(description="Сравнить CUDA-блоки на GPU Compiler Explorer")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=Path, default=ROOT / "results/cuda_results.csv")
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.sizes):
        parser.error("Размеры и число повторов должны быть положительными")

    rows = []
    for n in args.sizes:
        expected = expected_fingerprint(n)
        measured = run_on_gpu(n, args.repeats)
        if tuple(int(row[1]) for row in measured) != BLOCKS:
            raise ValueError(f"N={n}: получены замеры не для всех блоков")
        for raw_n, raw_block, raw_grid, gpu, capability, driver, runtime, transfer, digest, values in measured:
            block, grid = int(raw_block), int(raw_grid)
            times = [float(value) for value in values.split()]
            if int(raw_n) != n or grid != (n + block - 1) // block:
                raise ValueError(f"N={n}, блок={block}: размер или сетка отличаются")
            if digest != expected:
                raise ValueError(f"N={n}, блок={block}: результат отличается от NumPy")
            if len(times) != args.repeats or not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError(f"N={n}, блок={block}: некорректные времена CUDA")
            median = statistics.median(times)
            rows.append({
                "n": n, "gpu": gpu, "compute_capability": capability, "driver_api": driver,
                "runtime_api": runtime, "compiler": COMPILER, "block_side": block, "grid_side": grid,
                "repeats": args.repeats, "kernel_median_ms": median, "kernel_samples_ms": values,
                "transfer_ms": float(transfer), "kernel_gflops": 2 * n**3 / (median * 1e6),
                "cuda_fnv1a64": digest, "numpy_fnv1a64": expected,
            })
            print(f"{gpu}, N={n}, блок={block}×{block}, ядро={median:.6g} мс, NumPy OK")

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
