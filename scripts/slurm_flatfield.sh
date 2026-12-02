#!/bin/bash
# Flat field test: fit a flat field from each gas group and compare it with the water one.
#
# For every GROUP given, fits data/proc/calib/flatfield_GROUP.h5 (scripts/calib_flatfield.py), then
# prints how each module's gain differs from the water flat field (scripts/compare_flatfield.py).
# The water flat field is only made if it is missing; an existing one is never overwritten.
#
# usage (from the repo root, so the job finds the code and .venv):
#     mkdir -p logs
#     sbatch --job-name=flatfield scripts/slurm_flatfield.sh gas_background gas_background2
#
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x_%j.out
# fill in if your cluster needs them:
##SBATCH --partition=
##SBATCH --account=

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: sbatch scripts/slurm_flatfield.sh GROUP [GROUP ...]" >&2
    exit 1
fi

# sbatch runs a copy of this script, so locate the repo from where the job was submitted
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate

echo "flat field test on $(hostname), started $(date)"

if [ ! -f data/proc/calib/flatfield_water.h5 ]; then
    echo "--- no water flat field yet, making it"
    python -u scripts/calib_flatfield.py --name water --group water
fi

for group in "$@"; do
    echo "--- $group"
    python -u scripts/calib_flatfield.py --name "$group" --group "$group"
done

echo "--- comparison with water"
python -u scripts/compare_flatfield.py water "$@"

echo "finished $(date)"
