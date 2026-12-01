#!/bin/bash -l
# Sweep of the hyperparameter search: one array task per run, at most 5 at the same time. Submit from this folder.
# The optional argument is the settings file (default hpo_config.yaml); the array range below fits hpo_config.yaml,
# python run_sweep.py --list --config <file> prints the right command for another file, e.g.
#   sbatch job_sweep.slurm                                         (hpo_config.yaml, 20 runs)
#   sbatch --array=0-8%5 job_sweep.slurm hpo_config_full.yaml      (full-data check, 9 runs)
#SBATCH -o ./job_messages/sweep.out.%A_%a
#SBATCH -e ./job_messages/sweep.err.%A_%a
#SBATCH -D ./
#SBATCH -J hpo_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --mail-type=none
# The longest run (40 epochs) takes about 1 h on an A100
#SBATCH --time=08:00:00
#SBATCH --array=0-19%5

# Same environment as ../gpu_job.slurm: do NOT activate ~/.local/envs/myenv, torch lives in ~/.local
module purge
module load devel/python/3.12_gnu_11.4

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on ${SLURMD_NODENAME}, GPU ${CUDA_VISIBLE_DEVICES}"
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
echo "----------------------------------------"

CONFIG=${1:-hpo_config.yaml}
echo "Settings: ${CONFIG}"
python run_sweep.py ${SLURM_ARRAY_TASK_ID} --config ${CONFIG}
