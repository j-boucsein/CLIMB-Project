"""One-factor sweep around the hyperparameters of the base config (sweep block of hpo_config.yaml)

    python run_sweep.py --list        the runs and their index (= slurm array index)
    python run_sweep.py 3             train and score run 3 (job_sweep.slurm passes $SLURM_ARRAY_TASK_ID)
    python run_sweep.py --summary     table of the finished runs, compared with the spread of the baseline seeds

A run whose result file exists is skipped (unless --force), so the array can simply be submitted again after a
failure. The files of every run are written to <results_dir>/sweep.
"""
import argparse
import os

import numpy as np

from hpo_common import (LIKELIHOOD_NAMES, SearchData, get_device, load_hpo_config, make_run_params, read_results,
                        result_path, train_and_score, triplet)


def expand_sweep(hpo):
    """ The runs of the sweep in a fixed order: the baseline seeds first, then every entry with each of its seeds

    Returns:
        list: one dict (name, setting, overrides, seed) per run. setting is the name without the seed
    """
    sweep = hpo["sweep"]
    runs = [{"name": f"baseline_seed{seed}", "setting": "baseline", "overrides": {}, "seed": seed}
            for seed in sweep["baseline_seeds"]]
    for entry in sweep["runs"]:
        for seed in entry.get("seeds", [0]):
            runs.append({"name": f"{entry['name']}_seed{seed}", "setting": entry["name"], "overrides": entry["overrides"],
                         "seed": seed})

    names = [run["name"] for run in runs]
    assert len(set(names)) == len(names), "Two runs of the sweep have the same name"
    return runs


def list_runs(runs, out_dir, config):
    print(f"{len(runs)} runs, submit with: sbatch --array=0-{len(runs) - 1}%5 job_sweep.slurm {config}")
    for index, run in enumerate(runs):
        done = "done" if os.path.exists(result_path(out_dir, run["name"])) else "    "
        print(f"  {index:3d} {done} {run['name']:22s} {run['overrides']}")


def summarise(runs, out_dir):
    """ Table of all finished runs, sorted by score, with the difference to the mean of the baseline seeds in
    units of their standard deviation """
    results = read_results(out_dir)

    baseline = [results[run["name"]] for run in runs if not run["overrides"] and run["name"] in results]
    baseline_scores = np.array([result["score"] for result in baseline if result["status"] == "ok"])
    if len(baseline_scores) >= 2:
        reference, noise = baseline_scores.mean(), baseline_scores.std(ddof=1)
        ratios = np.array([result["final"]["rms_over_prior_std"] for result in baseline if result["status"] == "ok"])
        print(f"Baseline, {len(baseline_scores)} seeds: score {reference:+.3f} +- {noise:.3f} (std over seeds), "
              f"rms / prior std {triplet(ratios.mean(axis=0))} +- {triplet(ratios.std(axis=0, ddof=1))} "
              f"({', '.join(LIKELIHOOD_NAMES)})")
    else:
        reference, noise = (baseline_scores[0] if len(baseline_scores) else np.nan), np.nan
        print("Fewer than 2 baseline seeds finished, no noise level yet")

    print("Score: sum over (Omega_m, Omega_b, h) of log(leave-one-out rms / prior std) on the validation boxes, "
          "lower is better.\ndiff / noise: difference to the baseline mean in units of the seed std. "
          "rms and posterior std in units of the prior std, MSE per spectrum in units of the training std")
    header = (f"{'run':22s} {'score':>7s} {'diff':>7s} {'/noise':>6s} | {'rms Om Ob h':^17s} | "
              f"{'post. std Om Ob h':^17s} | {'MSE Om Ob h':^17s} | {'epoch':>5s} {'min':>5s} {'params':>7s}")
    print(header)
    print("-" * len(header))

    finished = [results[run["name"]] for run in runs if run["name"] in results]
    for result in sorted(finished, key=lambda r: (r["status"] != "ok", r["score"])):
        if result["status"] != "ok":
            print(f"{result['name']:22s} {result['status']}")
            continue
        final = result["final"]
        diff = result["score"] - reference
        post = final.get("posterior_std_over_prior_std")
        print(f"{result['name']:22s} {result['score']:+7.3f} {diff:+7.3f} {diff / noise:+6.1f} | "
              f"{triplet(final['rms_over_prior_std'])} | {triplet(post) if post else 'failed':^17s} | "
              f"{triplet(final['spectrum_mse'])} | {result['best_epoch']:5d} {result['train_minutes']:5.0f} "
              f"{result['n_parameters'] / 1e6:6.2f}M")

    # Means over the seeds of every setting. The noise of a difference of two means is sigma * sqrt(1/k + 1/n)
    settings = list(dict.fromkeys(run["setting"] for run in runs))
    seeded = {setting: [results[run["name"]] for run in runs if run["setting"] == setting and run["name"] in results
                        and results[run["name"]]["status"] == "ok"] for setting in settings}
    if any(len(finished) > 1 for finished in seeded.values()) and np.isfinite(noise):
        print("\nMeans over the seeds of every setting (diff / noise: in units of the std of the difference of the means)")
        print(f"{'setting':22s} {'seeds':>5s} {'score':>7s} {'diff':>7s} {'/noise':>6s} | {'rms Om Ob h':^17s} | "
              f"{'post. std Om Ob h':^17s} | {'MSE Om Ob h':^17s} | {'min':>5s}")
        for setting, finished in seeded.items():
            if not finished:
                continue
            k = len(finished)
            score = np.mean([result["score"] for result in finished])
            diff_noise = (score - reference) / (noise * np.sqrt(1 / k + 1 / len(baseline_scores)))
            mean_of = lambda key: np.mean([result["final"][key] for result in finished if key in result["final"]], axis=0)
            print(f"{setting:22s} {k:5d} {score:+7.3f} {score - reference:+7.3f} "
                  f"{diff_noise if setting != 'baseline' else 0:+6.1f} | {triplet(mean_of('rms_over_prior_std'))} | "
                  f"{triplet(mean_of('posterior_std_over_prior_std'))} | {triplet(mean_of('spectrum_mse'))} | "
                  f"{np.mean([result['train_minutes'] for result in finished]):5.0f}")

    missing = [run["name"] for run in runs if run["name"] not in results]
    if missing:
        print(f"Not finished: {', '.join(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("index", nargs="?", type=int, help="index of the run to train (see --list)")
    parser.add_argument("--list", action="store_true", help="list the runs")
    parser.add_argument("--summary", action="store_true", help="summarise the finished runs")
    parser.add_argument("--force", action="store_true", help="train the run even if its result exists")
    parser.add_argument("--config", default="hpo_config.yaml", help="settings file (default: hpo_config.yaml)")
    args = parser.parse_args()

    hpo, base_params = load_hpo_config(args.config)
    runs = expand_sweep(hpo)
    out_dir = os.path.join(hpo["results_dir"], "sweep")

    if args.list:
        list_runs(runs, out_dir, args.config)
        return
    if args.summary:
        summarise(runs, out_dir)
        return
    if args.index is None:
        parser.error("give the index of a run, --list or --summary")
    if args.index >= len(runs):
        print(f"Index {args.index}: the sweep has only {len(runs)} runs, nothing to do")
        return

    run = runs[args.index]
    if os.path.exists(result_path(out_dir, run["name"])) and not args.force:
        print(f"{run['name']} is already done, skipped (--force trains it again)")
        return

    # built before the data is loaded, so a bad entry fails in seconds and not after the loading
    params = make_run_params(hpo, base_params, run["overrides"], run["seed"], run["name"])

    print(f"Run {args.index}: {run['name']} {run['overrides']}, loading the data ...", flush=True)
    data = SearchData(hpo, base_params)
    print(data.description, flush=True)

    result = train_and_score(params, out_dir, data, get_device())
    print(f"{run['name']}: {result['status']}, score {result['score']:+.3f} (epoch {result['best_epoch']}), "
          f"files in {out_dir}")


if __name__ == "__main__":
    main()
