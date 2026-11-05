import re
import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

pat = re.compile(r"rep=(\d+) N=(\d+) strategy=(\S+) processes=(\d+) time=([\d.eE+-]+)s compute=([\d.eE+-]+)s")
rows = []
for path in sorted(glob.glob("results/mpi_raw_p*.txt")):
    for line in open(path):
        m = pat.search(line)
        if m:
            rows.append(dict(N=int(m.group(2)), processes=int(m.group(4)),
                             time=float(m.group(5)), compute=float(m.group(6))))

df = pd.DataFrame(rows)
g = df.groupby(["N", "processes"]).agg(
    time_mean=("time", "mean"), time_std=("time", "std"),
    compute_mean=("compute", "mean"), runs=("time", "count")).reset_index()

base = g[g["processes"] == 1].set_index("N")["time_mean"]
g["speedup"] = g.apply(lambda r: base[r["N"]] / r["time_mean"], axis=1)
g["efficiency"] = g["speedup"] / g["processes"]
g.to_csv("results/mpi_results.csv", index=False)
print(g.round(4).to_string(index=False))

os.makedirs("report/lab3/figures", exist_ok=True)
sizes = sorted(g["N"].unique())
procs = sorted(g["processes"].unique())

# 1. Время от числа процессов
plt.figure(figsize=(8, 6))
for N in sizes:
    s = g[g["N"] == N].sort_values("processes")
    plt.plot(s["processes"], s["time_mean"], marker="o", label="N=%d" % N)
plt.yscale("log")
plt.xticks(procs)
plt.xlabel("Число процессов P")
plt.ylabel("Время выполнения, с (лог. шкала)")
plt.title("MPI: время выполнения от числа процессов")
plt.legend()
plt.grid(True, alpha=0.3, which="both")
plt.savefig("report/lab3/figures/time_vs_processes.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Ускорение
plt.figure(figsize=(8, 6))
for N in sizes:
    s = g[g["N"] == N].sort_values("processes")
    plt.plot(s["processes"], s["speedup"], marker="o", label="N=%d" % N)
plt.plot(procs, procs, "--", color="gray", label="идеальное S = P")
plt.xticks(procs)
plt.xlabel("Число процессов P")
plt.ylabel("Ускорение S = T(1) / T(P)")
plt.title("MPI: ускорение от числа процессов")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("report/lab3/figures/speedup_vs_processes.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Эффективность
plt.figure(figsize=(8, 6))
for N in sizes:
    s = g[g["N"] == N].sort_values("processes")
    plt.plot(s["processes"], s["efficiency"], marker="o", label="N=%d" % N)
plt.axhline(1.0, color="gray", linestyle="--", linewidth=1)
plt.xticks(procs)
plt.xlabel("Число процессов P")
plt.ylabel("Эффективность E = S / P")
plt.title("MPI: эффективность распараллеливания")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("report/lab3/figures/efficiency_vs_processes.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Масштабирование по размеру задачи
plt.figure(figsize=(8, 6))
for P in procs:
    s = g[g["processes"] == P].sort_values("N")
    plt.plot(s["N"], s["time_mean"], marker="o", label="P=%d" % P)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Размер матрицы N (лог. шкала)")
plt.ylabel("Время выполнения, с (лог. шкала)")
plt.title("MPI: масштабирование по размеру задачи")
plt.legend()
plt.grid(True, alpha=0.3, which="both")
plt.savefig("report/lab3/figures/time_by_size_scaling.png", dpi=150, bbox_inches="tight")
plt.close()

print("Графики сохранены в report/lab3/figures/")
