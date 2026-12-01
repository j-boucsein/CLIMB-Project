# Hyperparameter search

Tunes the hyperparameters of the transformer in `..` (Minimal_SBI_addition) by how well its networks constrain the
parameters of cosmologies they never saw. The training, model and inference code of `..` is imported unchanged.
Nothing outside this folder is written.

## Inner split and score

Uses the `calibration_folds` of `../config_optimized.yaml`:

- Fold 0 (excluded) takes no part in the search.
- Fold 1 is used for validation.
- Folds 2–4 (30 boxes) are used for training, with the same 30 % of their spectra in every run (`spectra_fraction`).

Score, lower is better:

1. Each validation box gives the mean of its network estimates.
2. The true (Ω_m, Ω_b, h) of every box is predicted linearly from these means, with a leave-one-out fit over the 10 validation boxes.
3. Each parameter's leave-one-out residuals give an rms, divided by the std of the flat prior. The score is the sum of the logs of these three ratios.

A score of 0 means no information. Halving the width in one parameter lowers the score by 0.69.

Every result also reports two diagnostics:

- the posterior width from the likelihood of `../inference.py` (degree 1, leave-one-out over the 10 boxes);
- the per-spectrum MSE on the validation boxes.

The kept model state is the epoch with the lowest eval loss, as in `../train_model.py`.

## Files

| file | content |
|---|---|
| `hpo_config.yaml` | split, data fraction, the sweep runs, the Optuna settings and search space |
| `hpo_common.py` | data loading, training of one network, score |
| `run_sweep.py` | one-factor sweep: `--list`, `<index>`, `--summary` |
| `run_optuna.py` | Optuna worker (`--worker k`) and `--summary` (also writes `best_config.yaml`) |
| `job_sweep.slurm`, `job_optuna.slurm` | slurm arrays, at most 5 GPUs at the same time |
| `results/sweep/`, `results/optuna/<study>/` | per run: config, log, weights (format of train_model.py), result json |

## Workflow

Submit the jobs from this folder. For the summaries on the login node, use the same Python as in the slurm scripts:
`module load devel/python/3.12_gnu_11.4`, without `~/.local/envs/myenv`.

1. Run `python run_sweep.py --list`, which shows 20 runs.
   - 5 of them are baseline seeds, which give the noise level.
   - 15 change one hyperparameter each.
2. Submit `sbatch job_sweep.slurm`, an array of 20 tasks with 5 at a time.
   - Runs that are already done are skipped, so the job can be resubmitted after a failure.
   - If you add runs, adapt `--array`.
3. Run `python run_sweep.py --summary`. It lists every run with its difference to the baseline mean, in units of the seed std.
4. Narrow `optuna.search_space` in `hpo_config.yaml` to the hyperparameters that mattered.
5. Submit `sbatch job_optuna.slurm`.
   - It starts 5 workers that share one study.
   - Submitting it again continues the study.
6. Run `python run_optuna.py --summary`.
7. Retrain the 5 folds of `..` with the chosen values, which you copy into `../config_optimized.yaml`, and run `../inference.py`.

## Full-data check

The 30 % sweep found that training length was the only clear effect. At 30 % of the spectra, however, 10 epochs are only 0.23× the training of the production networks. `hpo_config_full.yaml` uses the same split and score with all spectra, so 10 epochs match production per box.

The check has 9 runs:

| Setting | Seeds |
|---|---|
| baseline | 3 |
| 20 epochs | 2 |
| dropout 0.1 | 2 |
| 128×3 model | 2 |

```
python run_sweep.py --list --config hpo_config_full.yaml
sbatch --array=0-8%5 job_sweep.slurm hpo_config_full.yaml
python run_sweep.py --summary --config hpo_config_full.yaml
```

- Results go to `results_full/`.
- The summary ends with the mean over the seeds of every setting.
- The file also holds a narrow Optuna space (epochs, dropout, learning rate). It is meant only for after the check, and is started with `sbatch job_optuna.slurm hpo_config_full.yaml`.

## Things to keep in mind

- **Transferring `n_epochs`.** With 30 % of the spectra and 30 boxes, an epoch has 0.23× the optimiser steps of the full training. A best `n_epochs` found here therefore does not carry over one to one. The final full-data training settles it.
- **Validation boxes and calibration.** The fold 1 boxes are also the calibration boxes of network 1 in `..`. The hyperparameters are chosen with them, which biases their calibration slightly, but only through a handful of numbers. Fold 0 stays untouched.
- **Training noise.** The baseline seeds measure the noise from the training only. Every run uses the same spectra and the same validation boxes.
