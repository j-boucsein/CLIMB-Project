#!/bin/bash -l
# Optuna search of the hyperparameter search: 5 workers (one GPU each) that share one study through a journal file
# in results/optuna/<study_name>. Every worker runs trials until the study has optuna.n_trials finished ones, or
# until optuna.worker_hours have passed. Submit from this folder: sbatch job_optuna.slurm [settings file]
# (default hpo_config.yaml, e.g. sbatch job_optuna.slurm hpo_config_full.yaml)
# Submitting it again continues the same study (trials that were running when a job ended stay "RUNNING" in it).
#SBATCH -o ./job_messages/optuna.out.%A_%a
#SBATCH -e ./job_messages/optuna.err.%A_%a
#SBATCH -D ./
#SBATCH -J hpo_optuna
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --mail-type=none
#SBATCH --time=24:00:00
#SBATCH --array=0-4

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
python run_optuna.py --worker ${SLURM_ARRAY_TASK_ID} --config ${CONFIG}
