#!/bin/bash
#SBATCH --job-name=mfimpes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
# Load your site's CUDA module and activate Python/Julia environments before submitting.
"${PAPER_PYTHON:-python}" benchmarks/run.py "$@"
