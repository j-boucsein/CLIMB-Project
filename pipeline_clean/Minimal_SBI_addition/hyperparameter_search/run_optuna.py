"""Optuna search over the hyperparameters in the optuna block of hpo_config.yaml

    python run_optuna.py --worker 2    one worker: runs trials until the study has optuna.n_trials finished ones
                                       (job_optuna.slurm starts 5 workers; they share the study via a journal file)
    python run_optuna.py --summary     best trials, parameter importances, and the best config as a yaml file

Every trial is scored like a sweep run (hpo_common.py) and writes its files to <results_dir>/optuna/<study_name>.
A trial whose training diverges gets the score DIVERGED_SCORE, worse than a network without any information
(about 0), so the sampler learns to avoid that region. A trial that raises an error (e.g. out of GPU memory) is
marked as failed; after MAX_CONSECUTIVE_FAILURES of them the worker stops, so a bug does not burn the GPU hours.
"""
import argparse
import os
import time

import optuna
import yaml

from hpo_common import (LIKELIHOOD_NAMES, DERIVED_KEYS, SearchData, apply_overrides, get_device, load_hpo_config,
                        make_run_params, train_and_score, triplet)

DIVERGED_SCORE = 1.0
MAX_CONSECUTIVE_FAILURES = 3


def open_study(hpo, worker=0):
    """ Create the study, or load it if another worker already did """
    settings = hpo["optuna"]
    out_dir = os.path.join(hpo["results_dir"], "optuna", settings["study_name"])
    os.makedirs(out_dir, exist_ok=True)

    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(os.path.join(out_dir, "study.journal")))
    sampler = optuna.samplers.TPESampler(seed=settings["sampler_seed"] + worker, n_startup_trials=settings["n_startup_trials"],
                                         multivariate=True, constant_liar=True)
    if settings["pruning"]:
        pruner = optuna.pruners.MedianPruner(n_startup_trials=settings["pruner_startup_trials"],
                                             n_warmup_steps=settings["pruner_warmup_epochs"])
    else:
        pruner = optuna.pruners.NopPruner()

    study = optuna.create_study(study_name=settings["study_name"], storage=storage, sampler=sampler, pruner=pruner,
                                direction="minimize", load_if_exists=True)
    return study, out_dir


def suggest(trial, key, spec):
    """ Draw one hyperparameter of the search space """
    if spec["type"] == "float":
        return trial.suggest_float(key, spec["low"], spec["high"], log=spec.get("log", False))
    if spec["type"] == "int":
        return trial.suggest_int(key, spec["low"], spec["high"], log=spec.get("log", False))
    if spec["type"] == "categorical":
        return trial.suggest_categorical(key, spec["choices"])
    raise ValueError(f"Unknown type {spec['type']!r} of {key} in the search space")


def base_value(base_params, key):
    """ Value of a key of the search space in the base config, including the derived keys """
    model = base_params["model"]
    if key == "model.head_dim":
        return model["d_model"] // model["num_heads"]
    if key == "model.ff_ratio":
        return model["d_ff"] / model["d_model"]
    node = base_params
    for part in key.split("."):
        node = node[part]
    return node


def enqueue_baseline(study, hpo, base_params):
    """ Let the first trial use the base config, if all its values lie inside the search space """
    params = {}
    for key, spec in hpo["optuna"]["search_space"].items():
        value = base_value(base_params, key)
        inside = value in spec["choices"] if spec["type"] == "categorical" else spec["low"] <= value <= spec["high"]
        if not inside:
            print(f"Base config not enqueued: {key} = {value} lies outside the search space")
            return
        params[key] = value
    study.enqueue_trial(params)
    print(f"Enqueued the base config as the first trial: {params}")


def run_worker(hpo, base_params, worker):
    settings = hpo["optuna"]
    study, out_dir = open_study(hpo, worker)

    if worker == 0 and settings["enqueue_baseline"] and len(study.trials) == 0:
        enqueue_baseline(study, hpo, base_params)

    print(f"Worker {worker}: loading the data ...", flush=True)
    data = SearchData(hpo, base_params)
    print(data.description, flush=True)
    device = get_device()

    def objective(trial):
        overrides = {key: suggest(trial, key, spec) for key, spec in settings["search_space"].items()}
        params = make_run_params(hpo, base_params, overrides, settings["seed"], f"trial{trial.number:04d}")
        model = params["model"]
        trial.set_user_attr("worker", worker)
        trial.set_user_attr("model", {key: model[key] for key in ("d_model", "num_heads", "num_layers", "d_ff")})

        def report(epoch, score):
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        result = train_and_score(params, out_dir, data, device, report=report if settings["pruning"] else None)

        trial.set_user_attr("status", result["status"])
        trial.set_user_attr("best_epoch", result["best_epoch"])
        trial.set_user_attr("n_parameters", result["n_parameters"])
        trial.set_user_attr("train_minutes", result["train_minutes"])
        if result["status"] != "ok":
            return DIVERGED_SCORE
        final = result["final"]
        for key in ("rms_over_prior_std", "posterior_std_over_prior_std", "spectrum_mse"):
            if key in final:
                trial.set_user_attr(key, final[key])
        return result["score"]

    failures = []

    def stop_after_failures(study, trial):
        failures.append(trial.state == optuna.trial.TrialState.FAIL)
        if len(failures) >= MAX_CONSECUTIVE_FAILURES and all(failures[-MAX_CONSECUTIVE_FAILURES:]):
            print(f"Worker {worker}: {MAX_CONSECUTIVE_FAILURES} failed trials in a row, stopping")
            study.stop()

    finished_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    study.optimize(objective, timeout=settings["worker_hours"] * 3600, gc_after_trial=True,
                   catch=(RuntimeError, ValueError),
                   callbacks=[optuna.study.MaxTrialsCallback(settings["n_trials"], states=finished_states),
                              stop_after_failures])


def summarise(hpo, base_params, n_best=10):
    study, out_dir = open_study(hpo)
    trials = study.get_trials(deepcopy=False)
    counts = {}
    for trial in trials:
        counts[trial.state.name] = counts.get(trial.state.name, 0) + 1
    print(f"Study {study.study_name}: {len(trials)} trials {counts}")

    complete = [trial for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        return
    complete.sort(key=lambda trial: trial.value)

    keys = list(hpo["optuna"]["search_space"])
    print(f"Best {min(n_best, len(complete))} trials (score lower is better; rms and posterior std in units of the "
          f"prior std, for {', '.join(LIKELIHOOD_NAMES)})")
    for trial in complete[:n_best] + [trial for trial in complete[n_best:] if trial.number == 0]:
        attrs = trial.user_attrs
        params = ", ".join(f"{key.split('.')[-1]}={value:.3g}" if isinstance(value, float) else
                           f"{key.split('.')[-1]}={value}" for key, value in trial.params.items())
        post = attrs.get("posterior_std_over_prior_std")
        print(f"  #{trial.number:4d} {trial.value:+.3f}  rms {triplet(attrs.get('rms_over_prior_std', []))}  "
              f"post {triplet(post) if post else '-'}  epoch {attrs.get('best_epoch')}  "
              f"{attrs.get('train_minutes', 0):.0f} min  {attrs.get('n_parameters', 0) / 1e6:.2f}M"
              + ("  (base config)" if trial.number == 0 and hpo["optuna"]["enqueue_baseline"] else "")
              + f"\n         {params}")

    if len(complete) >= 5:
        try:
            importances = optuna.importance.get_param_importances(study)
            print("Parameter importances (fANOVA): "
                  + ", ".join(f"{key} {value:.2f}" for key, value in importances.items()))
        except (ImportError, RuntimeError, ValueError) as error:
            print(f"No parameter importances: {error!r}")

    # the base config with the best hyperparameters, in the format of config_optimized.yaml
    best = complete[0]
    best_config = apply_overrides(base_params, best.params)
    best_path = os.path.join(out_dir, "best_config.yaml")
    with open(best_path, "w") as f:
        yaml.safe_dump(best_config, f, sort_keys=False)
    print(f"Best trial #{best.number}, its hyperparameters applied to the base config: {best_path}"
          + (f" (derived: {[key for key in best.params if key in DERIVED_KEYS]} -> d_model "
             f"{best_config['model']['d_model']}, d_ff {best_config['model']['d_ff']})"
             if any(key in DERIVED_KEYS for key in best.params) else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", type=int, default=0, help="index of the worker (job_optuna.slurm: array index)")
    parser.add_argument("--summary", action="store_true", help="summarise the study")
    parser.add_argument("--config", default="hpo_config.yaml", help="settings file (default: hpo_config.yaml)")
    args = parser.parse_args()

    hpo, base_params = load_hpo_config(args.config)
    if args.summary:
        summarise(hpo, base_params)
    else:
        # workers that start at the same moment would all try to create the study
        time.sleep(2 * args.worker)
        run_worker(hpo, base_params, args.worker)


if __name__ == "__main__":
    main()
