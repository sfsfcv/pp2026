#!/bin/bash
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:02:00
hostname
lscpu | grep -E "Model name|Socket|Core|Thread|^CPU\(s\)|MHz|L2|L3"
free -g | head -2
