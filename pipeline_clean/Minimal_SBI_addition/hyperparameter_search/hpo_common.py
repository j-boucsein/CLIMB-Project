"""Shared code of the hyperparameter search: the inner split of the boxes, training of one network and its score

The search starts from the config of the main pipeline (base_config in hpo_config.yaml) and every run changes
only the hyperparameters it names. The boxes of the excluded calibration folds (fold 0 by default) take no part
in it at all. The networks are trained on the remaining boxes without the validation fold, on a fixed fraction
of their spectra (the same spectra in every run), and scored on the validation fold, i.e. on cosmologies they
have never seen. The eval loss of train_model.py uses other spectra of the training boxes, so it cannot tell
whether a network generalises to a new cosmology.

Score (lower is better). Every validation box gives the mean of the estimates of its spectra. The true
(Omega_m, Omega_b, h) of each box is predicted from these three means by a linear fit to the other validation
boxes (leave-one-out), and

    score = sum_j log( rms of the leave-one-out residuals of parameter j / std of the flat prior of j )

This is roughly the log of the posterior volume relative to the prior: 0 means no information, and halving the
width in one parameter lowers it by 0.69. The final score of a run also reports two diagnostics: the posterior
width from the likelihood of inference.py (degree 1, nested leave-one-out over the validation boxes), and the
per-spectrum MSE on the validation boxes (in units of the training std, 1 = always predicting the mean).
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

HPO_DIR = os.path.dirname(os.path.abspath(__file__))
SBI_DIR = os.path.dirname(HPO_DIR)  # Minimal_SBI_addition, whose training and inference code is reused unchanged
if SBI_DIR not in sys.path:
    sys.path.insert(0, SBI_DIR)

from dataset_functions import get_shuffled_and_split_datasets, get_spectra_reference_point, read_box_parameters
from train_model import initiate_transformer, make_scheduler, train_one_epoch, eval_model, write_to_log_file
from inference import predict_parameters
from likelihood_calibration import LIKELIHOOD_COLUMNS, LIKELIHOOD_NAMES, fit_box_gaussian, leave_one_out_z

# keys that are not in the config of train_model.py but set other entries, so that a search can change the width
# of the model without producing combinations the transformer rejects
DERIVED_KEYS = ("model.head_dim", "model.ff_ratio")


def load_hpo_config(path="hpo_config.yaml"):
    """ Read the settings of the search and the base config it starts from

    Relative paths in the settings (base_config, results_dir) are relative to the folder of the settings file.

    Args:
        path (string, optional): settings file, relative paths are relative to this folder

    Returns:
        dict: the settings, with base_config and results_dir as absolute paths
        dict: the base config with the base_overrides of the settings applied
    """
    path = path if os.path.isabs(path) else os.path.join(HPO_DIR, path)
    with open(path) as f:
        hpo = yaml.safe_load(f)

    config_dir = os.path.dirname(os.path.abspath(path))
    for key in ("base_config", "results_dir"):
        if not os.path.isabs(hpo[key]):
            hpo[key] = os.path.normpath(os.path.join(config_dir, hpo[key]))

    with open(hpo["base_config"]) as f:
        base_params = yaml.safe_load(f)

    return hpo, apply_overrides(base_params, hpo.get("base_overrides") or {})


def apply_overrides(params, overrides):
    """ Copy of a config with some entries changed

    Args:
        params (dict): config in the format of config_optimized.yaml
        overrides (dict): dotted path -> new value, e.g. {"model.dropout": 0.1, "learning_rate": 1e-4}. Two keys
                          are derived: model.head_dim sets d_model = num_heads * head_dim, and model.ff_ratio sets
                          d_ff = ff_ratio * d_model (applied after all other keys)

    Returns:
        dict: the changed copy
    """
    params = copy.deepcopy(params)

    for key, value in overrides.items():
        if key in DERIVED_KEYS:
            continue
        *parents, leaf = key.split(".")
        node = params
        for parent in parents:
            node = node.setdefault(parent, {})
        # a misspelled key would otherwise be added to the config and silently change nothing. The training block
        # is optional in train_model.py, so its keys may be new
        if leaf not in node and parents != ["training"]:
            raise KeyError(f"{key} is not in the base config")
        node[leaf] = value

    model = params["model"]
    if "model.head_dim" in overrides:
        model["d_model"] = int(model["num_heads"] * overrides["model.head_dim"])
    if "model.ff_ratio" in overrides:
        model["d_ff"] = int(round(overrides["model.ff_ratio"] * model["d_model"]))

    return params


def inner_split(hpo, base_params):
    """ Boxes the search leaves out completely, and the validation boxes

    Returns:
        list: names of the boxes of the excluded folds
        list: names of the boxes of the validation fold
    """
    folds = base_params["calibration_folds"]
    assert hpo["validation_fold"] not in hpo["excluded_folds"], "The validation fold must not be excluded"

    excluded = [box for fold in hpo["excluded_folds"] for box in folds[fold]]
    validation = list(folds[hpo["validation_fold"]])
    return excluded, validation


def make_run_params(hpo, base_params, overrides, seed, name):
    """ Config of one run: the base config with the overrides, the seed and the name of the run

    calibration_boxes is set to all boxes the run leaves out (excluded and validation folds), so the saved config
    and checkpoint say which boxes the network never saw
    """
    params = apply_overrides(base_params, overrides)
    params["seed"] = int(seed)
    params["model"]["name"] = name

    excluded, validation = inner_split(hpo, base_params)
    params["calibration_boxes"] = excluded + validation
    params["hyperparameter_search"] = {"validation_boxes": validation, "excluded_boxes": excluded,
                                       "spectra_fraction": hpo["spectra_fraction"], "data_seed": hpo["data_seed"]}

    d_model, num_heads = params["model"]["d_model"], params["model"]["num_heads"]
    if d_model % num_heads or (d_model // num_heads) % 8:
        raise ValueError(f"{name}: d_model // num_heads must be an integer multiple of 8, got {d_model} / {num_heads}")

    return params


def keep_fraction_per_box(dataset, fraction, rng):
    """ Keep the same random fraction of the spectra of every box, in place

    The boxes are told apart by their parameters, which differ between all training boxes
    """
    _, box_index = torch.unique(dataset.y, dim=0, return_inverse=True)
    box_index = box_index.numpy()

    keep = []
    for box in range(box_index.max() + 1):
        rows = np.flatnonzero(box_index == box)
        keep.append(rng.choice(rows, max(1, int(round(fraction * len(rows)))), replace=False))
    keep = torch.from_numpy(np.sort(np.concatenate(keep)))

    dataset.X, dataset.mask, dataset.y = dataset.X[keep], dataset.mask[keep], dataset.y[keep]


class SearchData:
    """ Everything a run needs that does not depend on its hyperparameters, so a process loads it only once

    Attributes:
        train, eval (SpectraCosmoDataset): training and eval spectra of the training boxes, reduced to the fraction
        normalisation (dict): x_params, y_mean, y_std of the training set, as in a checkpoint of train_model.py
        validation (list): per validation box a dict with name, raw specs and masks (all its spectra), true theta
                           (Omega_m, Omega_b, h), and the fixed subsets of spectra used after every epoch and at the end
        prior_lo, prior_hi, prior_std (np.array): flat prior over the range of all boxes, (3,) each
        description (string): one line about the split, for the logs
    """

    def __init__(self, hpo, base_params):
        dataset_dir = base_params["dataset_dir"]
        x_transform = base_params.get("training", {}).get("x_transform", "none")
        excluded, validation = inner_split(hpo, base_params)
        rng = np.random.default_rng(hpo["data_seed"])

        self.train, self.eval, test, y_mean, y_std, x_params = get_shuffled_and_split_datasets(
            dataset_dir, False, x_transform, excluded + validation)
        del test  # the test files of the training boxes are not used by the search
        n_boxes = len(torch.unique(self.train.y, dim=0))
        for dataset in (self.train, self.eval):
            keep_fraction_per_box(dataset, hpo["spectra_fraction"], rng)
        self.normalisation = {"x_params": x_params, "y_mean": y_mean, "y_std": y_std}

        # Flat prior over the range of all simulated boxes, as in inference.py
        boxes = read_box_parameters(os.path.join(dataset_dir, "training_boxes"))
        all_theta = np.array([theta for _, theta in boxes.values()])[:, LIKELIHOOD_COLUMNS]
        self.prior_lo, self.prior_hi = all_theta.min(axis=0), all_theta.max(axis=0)
        self.prior_std = (self.prior_hi - self.prior_lo) / np.sqrt(12)

        n_epoch, n_final = hpo["validation_spectra_per_epoch"], hpo.get("validation_spectra_final")
        self.validation = []
        for box_name in validation:
            specs, masks, y = get_spectra_reference_point(dataset_dir, boxes[box_name][0], boxes_subdir="training_boxes")
            subset = lambda n: None if n is None or n >= len(specs) else np.sort(rng.choice(len(specs), n, replace=False))
            self.validation.append({"name": box_name, "specs": torch.from_numpy(specs), "masks": torch.from_numpy(masks),
                                    "theta": y[0][LIKELIHOOD_COLUMNS], "epoch_subset": subset(n_epoch),
                                    "final_subset": subset(n_final)})

        self.description = (f"{n_boxes} training boxes, {len(self.train)} / {len(self.eval)} training / eval spectra "
                            f"(fraction {hpo['spectra_fraction']:g}), {len(validation)} validation boxes {validation}, "
                            f"excluded {excluded}")


def inverse_regression_loo(theta_true, means):
    """ Leave-one-out residuals of predicting the true parameters of every box linearly from its three box means

    Args:
        theta_true (np.array): true (Omega_m, Omega_b, h) of the boxes, (n_boxes, 3)
        means (np.array): means of the estimates of the boxes, (n_boxes, 3)

    Returns:
        np.array: true minus predicted parameters, (n_boxes, 3)
    """
    n_boxes = len(theta_true)
    design = np.column_stack([np.ones(n_boxes), means])

    residuals = np.empty_like(theta_true)
    for k in range(n_boxes):
        others = np.arange(n_boxes) != k
        coef = np.linalg.lstsq(design[others], theta_true[others], rcond=None)[0]
        residuals[k] = theta_true[k] - design[k] @ coef
    return residuals


def score_validation(model, data, device, final):
    """ Score of a network on the validation boxes (see the module docstring)

    Args:
        model (Transformer): the network
        data (SearchData): the data of the search
        device (torch.device): cpu or cuda
        final (bool): False: the subsets of spectra used after every epoch, no posterior diagnostic.
                      True: the final subsets (default all spectra) and the posterior diagnostic

    Returns:
        dict: score, rms_over_prior_std (3,), spectrum_mse (3,), box_means (n_boxes, 3), and for final=True
              posterior_std_over_prior_std (3,) and posterior_z_rms (3,) (or posterior_error if that failed)
    """
    network = (data.normalisation, model)  # predict_parameters only needs x_params, y_mean and y_std
    y_std = data.normalisation["y_std"].numpy()[LIKELIHOOD_COLUMNS]

    theta_true, means, stds, corrs, n_spectra, mse = [], [], [], [], [], []
    for box in data.validation:
        subset = box["final_subset"] if final else box["epoch_subset"]
        specs, masks = (box["specs"], box["masks"]) if subset is None else (box["specs"][subset], box["masks"][subset])

        estimates = predict_parameters(network, specs, masks, device)[:, LIKELIHOOD_COLUMNS]
        mean, std, corr = fit_box_gaussian(estimates)

        theta_true.append(box["theta"])
        means.append(mean)
        stds.append(std)
        corrs.append(corr)
        n_spectra.append(len(estimates))
        mse.append(np.mean(((estimates - box["theta"]) / y_std) ** 2, axis=0))

    theta_true, means, stds, corrs, n_spectra = map(np.array, (theta_true, means, stds, corrs, n_spectra))

    # a diverged network gives NaN or Inf, on which the fits below would fail
    if not np.isfinite(means).all():
        return {"score": float("nan"), "rms_over_prior_std": [float("nan")] * 3,
                "spectrum_mse": np.mean(mse, axis=0).tolist(), "box_means": means.tolist()}

    ratio = np.sqrt(np.mean(inverse_regression_loo(theta_true, means) ** 2, axis=0)) / data.prior_std
    result = {"score": float(np.sum(np.log(ratio))), "rms_over_prior_std": ratio.tolist(),
              "spectrum_mse": np.mean(mse, axis=0).tolist(), "box_means": means.tolist()}

    if final:
        # Diagnostic only: with 10 boxes the model error C of the likelihood is itself uncertain, so this is
        # noisier than the score, and a network whose outputs barely vary can make the fit fail
        try:
            z, post_std = leave_one_out_z(theta_true, means, stds, corrs, n_spectra, data.prior_lo, data.prior_hi, degree=1)
            result["posterior_std_over_prior_std"] = (post_std.mean(axis=0) / data.prior_std).tolist()
            result["posterior_z_rms"] = np.sqrt(np.mean(z ** 2, axis=0)).tolist()
        except (AssertionError, ValueError, np.linalg.LinAlgError) as error:
            result["posterior_error"] = repr(error)

    return result


def result_path(out_dir, name):
    return os.path.join(out_dir, f"{name}_result.json")


def train_and_score(params, out_dir, data, device, report=None):
    """ Train one network with the hyperparameters of a run config and score it on the validation boxes

    The model state of the epoch with the lowest eval loss is kept, as in train_model.py, so a network retrained
    with the chosen hyperparameters picks its epoch the same way. The validation boxes are scored after every epoch
    (on their per-epoch subsets, for the history and for pruning) and at the end with the kept state.

    Writes <name>_config.yaml, <name>_log.txt, <name>_weights.pt (same format as train_model.py) and
    <name>_result.json to out_dir.

    Args:
        params (dict): run config, from make_run_params
        out_dir (string): folder for the files of the run
        data (SearchData): the data of the search
        device (torch.device): cpu or cuda
        report (callable, optional): called as report(epoch, score) after every epoch. It may raise, e.g. to prune

    Returns:
        dict: the results, as written to <name>_result.json. status "diverged" (score nan) if the eval loss
              was never finite
    """
    name = params["model"]["name"]
    os.makedirs(out_dir, exist_ok=True)
    config_path = os.path.join(out_dir, f"{name}_config.yaml")
    log_path = os.path.join(out_dir, f"{name}_log.txt")
    with open(config_path, "w") as f:
        yaml.safe_dump(params, f, sort_keys=False)

    # fixes the initial weights, the order of the training batches and the dropout
    torch.manual_seed(params["seed"])

    train_loader = DataLoader(data.train, batch_size=params["batch_size"], shuffle=True, pin_memory=True)
    eval_loader = DataLoader(data.eval, batch_size=512, shuffle=False, pin_memory=True)
    len_spectra, len_output = data.train.X.shape[1], data.train.y.shape[1]

    model, criterion, optimizer, grad_clip = initiate_transformer(config_path, len_spectra, len_output)
    model.to(device)
    n_parameters = sum(p.numel() for p in model.parameters())

    n_epochs = params["n_epochs"]
    warmup_frac = float(params.get("training", {}).get("warmup_frac", 0.0))
    scheduler = make_scheduler(optimizer, len(train_loader) * n_epochs, warmup_frac)

    hyperparameters = {key: params[key] for key in ("learning_rate", "weight_decay", "batch_size", "n_epochs", "seed")}
    hyperparameters.update({key: value for key, value in params["model"].items() if key != "name"})
    write_to_log_file(log_path, f"Run {name} on {device}: {n_parameters} parameters, {hyperparameters}", mode="w")
    write_to_log_file(log_path, data.description)

    history = []
    best_eval_loss, best_epoch, best_state = math.inf, None, None
    t_start = time.time()
    for epoch in range(n_epochs):
        t_epoch = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scheduler=scheduler,
                                     grad_clip=grad_clip)
        eval_loss = eval_model(model, eval_loader, criterion, device)[0]
        validation = score_validation(model, data, device, final=False)

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "eval_loss": eval_loss,
                        "score": validation["score"], "rms_over_prior_std": validation["rms_over_prior_std"],
                        "spectrum_mse": validation["spectrum_mse"], "seconds": time.time() - t_epoch})
        write_to_log_file(log_path, f"epoch {epoch + 1:3d}: train {train_loss:.4f}  eval {eval_loss:.4f}  "
                                    f"validation score {validation['score']:+.3f}  rms / prior std "
                                    + " ".join(f"{v:.3f}" for v in validation["rms_over_prior_std"])
                                    + "  spectrum MSE " + " ".join(f"{v:.3f}" for v in validation["spectrum_mse"])
                                    + f"  ({time.time() - t_epoch:.0f} s)")

        if eval_loss < best_eval_loss:
            best_eval_loss, best_epoch = eval_loss, epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        if report is not None:
            report(epoch, validation["score"])

        if not math.isfinite(train_loss):
            break  # diverged, the remaining epochs cannot recover

    result = {"name": name, "hyperparameters": hyperparameters, "n_parameters": n_parameters,
              "best_epoch": best_epoch, "train_minutes": (time.time() - t_start) / 60, "history": history}

    if best_epoch is None:
        result.update(status="diverged", score=float("nan"))
        write_to_log_file(log_path, "The eval loss was never finite, no model state kept")
    else:
        model.load_state_dict(best_state)
        final = score_validation(model, data, device, final=True)
        result.update(status="ok" if math.isfinite(final["score"]) else "diverged", score=final["score"], final=final)

        checkpoint = {"state_dict": best_state, **data.normalisation, "config": params, "len_spectra": len_spectra,
                      "len_output": len_output, "epoch": best_epoch, "eval_loss": best_eval_loss}
        torch.save(checkpoint, os.path.join(out_dir, f"{name}_weights.pt"))

        write_to_log_file(log_path, f"Final (epoch {best_epoch}, lowest eval loss): score {final['score']:+.3f}  "
                                    "rms / prior std " + " ".join(f"{v:.3f}" for v in final["rms_over_prior_std"])
                                    + "  posterior std / prior std "
                                    + " ".join(f"{v:.3f}" for v in final.get("posterior_std_over_prior_std", [])))

    # written to a temporary file and renamed, so a summary that runs at the same time never reads half a file
    path = result_path(out_dir, name)
    with open(path + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(path + ".tmp", path)

    return result


def read_results(out_dir):
    """ All result files in a folder, name -> result dict """
    results = {}
    if os.path.isdir(out_dir):
        for file_name in sorted(os.listdir(out_dir)):
            if file_name.endswith("_result.json"):
                with open(os.path.join(out_dir, file_name)) as f:
                    result = json.load(f)
                results[result["name"]] = result
    return results


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def triplet(values, fmt="{:.3f}"):
    return " ".join(fmt.format(value) for value in values)
