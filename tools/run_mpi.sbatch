#!/bin/bash
# Запуск: из корня проекта, sbatch --ntasks=P --job-name=mm_pP tools/run_mpi.sbatch P
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=02:00:00
module load intel/mpi5
cd $SLURM_SUBMIT_DIR
P=$1
mkdir -p results
RAW=results/mpi_raw_p${P}.txt
: > $RAW
for N in 200 400 800 1200 1600 2000; do
  for REP in 1 2 3; do
    LINE=$(mpirun -np $P ./build/matmul_mpi data/input_${N}.txt data)
    echo "rep=${REP} ${LINE}" >> $RAW
  done
done
