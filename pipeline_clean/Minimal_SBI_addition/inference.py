import os
import numpy as np
import torch
import yaml
from dataset_functions import get_spectra_reference_point, transform_flux, read_hash_mapping, read_box_parameters
from transformer_model import Transformer
from plotting_functions import make_corner_plot, make_posterior_corner_plot
from likelihood_calibration import (LIKELIHOOD_COLUMNS, LIKELIHOOD_NAMES, fit_box_gaussian, fit_calibration, mu_and_s,
                                    posterior_on_grid, sample_posterior, leave_one_out_z)

# folder of this script, so that the files written by train_model.py are found from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_sdss_cache_path(dataset_dir):
    """ Get the path of the filtered SDSS spectra that the data pipeline used for the noise and the masks of a dataset

    Args:
        dataset_dir (string): folder of the dataset (the one that contains Configs_used.txt)

    Returns:
        string: path of the spectra_filtered_<hash>.npz file that belongs to the dataset
    """
    sdss_specs_hash, spectra_cache_file = None, None

    with open(os.path.join(dataset_dir, "Configs_used.txt")) as f:
        for line in f:
            if line.startswith("sdss_specs_hash:"):
                sdss_specs_hash = line.split(":", 1)[1].strip()
            if line.startswith("spectra_cache_file:"):
                spectra_cache_file = line.split(":", 1)[1].strip()

    # a dataset without SDSS noise and SDSS masks has no filtered SDSS spectra ("None" / "null" in the file)
    if sdss_specs_hash in (None, "None") or spectra_cache_file in (None, "None", "null"):
        raise ValueError(f"No filtered SDSS spectra belong to the dataset {dataset_dir} "
                         f"({sdss_specs_hash=}, {spectra_cache_file=} in Configs_used.txt)")

    # the data pipeline writes the filtered spectra into the folder of the unfiltered ones
    return os.path.join(os.path.dirname(spectra_cache_file), f"spectra_filtered_{sdss_specs_hash}.npz")


def get_sdss_spectra_for_inference(cache_path):

    with np.load(cache_path) as npz:
        data_sdss = {
            "flux": npz["flux"],
            "mask": npz["mask"],
            }

    specs = torch.Tensor(data_sdss["flux"])
    mask = torch.from_numpy(data_sdss["mask"]).to(torch.bool) # need to retain the datatype, so cant use torch.Tensor

    assert torch.isfinite(specs[mask]).all(), "X contains NaN or Inf values in the valid pixels"

    return specs, mask


def initialize_trafo_from_saved_state(checkpoint, device):
    """ Initializes Transformer from a saved state

    Args:
        checkpoint (dict): the dict that train_model.py saved for the model, loaded with torch.load
        device (torch.device): cpu or cuda

    Returns:
        model (Transformer): Transformer model object
    """
    params = checkpoint["config"]

    d_model = params['model']['d_model']
    num_heads = params['model']['num_heads']
    num_layers = params['model']['num_layers']
    d_ff = params['model']['d_ff']
    dropout = params['model']['dropout']

    model = Transformer(checkpoint["len_spectra"], checkpoint["len_output"], d_model, num_heads, num_layers, d_ff, dropout).to(device)

    model.load_state_dict(checkpoint["state_dict"])

    return model


def eval_model(model, X, X_mask, device, batch_size=512):
    """ Does model forward pass with given data X

    Args:
        model (Transformer): Transformer model object
        X (torch.Tensor): The input data
        X_mask (torch.Tensor): boolean mask, True for valid pixels
        device (torch.device): cpu or cuda
        batch_size (int, optional): number of spectra per forward pass. The reference box alone has
                                    10000 spectra, which in one pass would not fit into GPU memory

    Returns:
        torch.Tensor: The predicted output of the model
    """
    model.eval()

    y_pred = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            X_batch = X[i:i + batch_size].to(device)
            X_mask_batch = X_mask[i:i + batch_size].to(device)

            y_pred.append(model(X_batch, X_mask_batch).cpu())

    return torch.cat(y_pred)


def predict_parameters(network, specs, masks, device):
    """ Network estimates of (Omega_m, Omega_b, Omega_L, h) for raw spectra, in physical units

    Args:
        network (tuple): (checkpoint, model). The checkpoint holds the flux transform and the normalisation of
                         the parameters that the model was trained with
        specs (torch.Tensor): raw flux, (n_spectra, len_spectra)
        masks (torch.Tensor): boolean mask, True for valid pixels
        device (torch.device): cpu or cuda

    Returns:
        np.array: estimates, (n_spectra, 4)
    """
    checkpoint, model = network

    # The model was trained on transformed flux, so feeding it raw SDSS or reference box spectra
    # would give silently wrong predictions
    y_pred = eval_model(model, transform_flux(specs, masks, checkpoint["x_params"]), masks, device)
    return (y_pred*checkpoint["y_std"] + checkpoint["y_mean"]).numpy()


def calibrate_likelihood(networks, dataset_dir, training_boxes, device, prior_lo, prior_hi, degree):
    """ Fit the likelihood p(theta_hat | theta) on the boxes that were held out of the training

    Every box is predicted by the network of the fold that held it out. Every spectrum of the box (all three
    files) gives one estimate, a Gaussian is fitted to the estimates of each box, and a polynomial in theta is
    fitted through these Gaussians (see likelihood_calibration.py). The posterior of every calibration box is
    then computed from a calibration without it, as a check that the posteriors are neither too narrow nor
    too wide

    Args:
        networks (list): one (checkpoint, model) per fold
        dataset_dir (string): folder of the dataset (the one that contains training_boxes and reference_boxes)
        training_boxes (dict): output of read_box_parameters for the training_boxes folder
        device (torch.device): cpu or cuda
        prior_lo (np.array): lower bounds of the flat prior, (3,)
        prior_hi (np.array): upper bounds of the flat prior, (3,)
        degree (int): degree of the polynomial mu(theta), 1 or 2

    Returns:
        dict: output of fit_calibration, plus the per-box fits it was made from and the leave-one-out check
    """
    box_names, folds, theta_true, means, stds, corrs, n_spectra = [], [], [], [], [], [], []

    for fold, network in enumerate(networks):
        for box_name in network[0]["config"]["calibration_boxes"]:
            hash_name, _ = training_boxes[box_name]
            specs, masks, y = get_spectra_reference_point(dataset_dir, hash_name, boxes_subdir="training_boxes")
            specs = torch.Tensor(specs)
            masks = torch.from_numpy(masks).to(torch.bool) # need to retain the datatype, so cant use torch.Tensor

            theta_hat = predict_parameters(network, specs, masks, device)[:, LIKELIHOOD_COLUMNS]

            mean, std, corr = fit_box_gaussian(theta_hat)
            box_names.append(box_name)
            folds.append(fold)
            theta_true.append(y[0][LIKELIHOOD_COLUMNS])
            means.append(mean)
            stds.append(std)
            corrs.append(corr)
            n_spectra.append(len(theta_hat))

    assert len(set(box_names)) == len(box_names), "A box is held out by more than one network"

    theta_true, means, stds, corrs, n_spectra = map(np.array, (theta_true, means, stds, corrs, n_spectra))
    calibration = fit_calibration(theta_true, means, stds, corrs, degree)

    triplet = lambda values: " ".join(f"{value:.4f}" for value in values)
    mu_fit = mu_and_s(theta_true, calibration)[0]
    print(f"Likelihood calibration on {len(box_names)} held-out boxes from {len(networks)} networks "
          f"({n_spectra.min()}-{n_spectra.max()} spectra each), mu(theta) of degree {degree}")
    print("  box          fold | true (Omega_m, Omega_b, h) | mean of the estimates | its fit | std of the estimates")
    for k, box_name in enumerate(box_names):
        print(f"    {box_name:12s} {folds[k]} | {triplet(theta_true[k])} | {triplet(means[k])} | "
              f"{triplet(mu_fit[k])} | {triplet(stds[k])}")

    # The leave-one-out residuals set the model error C. When they are much larger than the error of a box
    # mean, C and not the number of spectra limits the posterior
    rms = lambda residuals: triplet(np.sqrt(np.mean(residuals**2, axis=0)))
    print(f"  rms residual of the box means, fit: {rms(means - mu_fit)}")
    for other_degree in (1, 2):
        try:
            loo_residuals = fit_calibration(theta_true, means, stds, corrs, other_degree)["loo_residuals"]
        except AssertionError:
            continue  # too few boxes for this degree
        print(f"                     leave-one-out, degree {other_degree}: {rms(loo_residuals)}"
              + ("   <- model error C" if other_degree == degree else ""))
    print(f"  error of a box mean (std / sqrt(N)): {triplet(np.mean(stds / np.sqrt(n_spectra)[:, None], axis=0))}")

    # derivative of mu at the centre of the boxes, by finite differences, also meaningful for degree 2
    center, step = theta_true.mean(axis=0), 1e-4
    slopes = np.array([(mu_and_s((center + step * np.eye(3)[j])[None], calibration)[0][0]
                        - mu_and_s((center - step * np.eye(3)[j])[None], calibration)[0][0]) / (2 * step)
                       for j in range(3)])
    print("  Slopes d mu / d theta at the centre, rows: estimate, columns: true Omega_m, Omega_b, h "
          "(an unbiased estimate has 1 on the diagonal and 0 elsewhere)")
    for j, name in enumerate(LIKELIHOOD_NAMES):
        print(f"    {name:8s} " + " ".join(f"{slope:+.3f}" for slope in slopes[:, j]))
    print("  Correlation of the estimates, averaged over the boxes")
    for j, name in enumerate(LIKELIHOOD_NAMES):
        print(f"    {name:8s} " + " ".join(f"{value:+.3f}" for value in calibration["corr"][j]))

    z, post_std = leave_one_out_z(theta_true, means, stds, corrs, n_spectra, prior_lo, prior_hi, degree)
    print("  Leave-one-out check: posterior of every calibration box from a calibration without it, "
          "z = (true - mean) / std for (Omega_m, Omega_b, h)")
    print("    rms of z            " + " ".join(f"{value:.2f}" for value in np.sqrt(np.mean(z**2, axis=0)))
          + "   (about 1: calibrated, above 1: too narrow, below 1: too wide)")
    print("    fraction |z| < 1    " + " ".join(f"{value:.2f}" for value in np.mean(np.abs(z) < 1, axis=0))
          + "   (0.68 expected)")
    print("    fraction |z| < 2    " + " ".join(f"{value:.2f}" for value in np.mean(np.abs(z) < 2, axis=0))
          + "   (0.95 expected)")
    print("    mean posterior std  " + triplet(post_std.mean(axis=0)))
    for k in np.where(np.any(np.abs(z) > 3, axis=1))[0]:
        print(f"    |z| > 3: {box_names[k]:12s} (fold {folds[k]})  z " + " ".join(f"{value:+.2f}" for value in z[k]))

    calibration.update(box_names=np.array(box_names), folds=np.array(folds), theta_true=theta_true, means=means,
                       stds=stds, corrs=corrs, n_spectra=n_spectra, loo_z=z, loo_posterior_std=post_std)
    return calibration


def report_posterior(estimates, calibration, prior_lo, prior_hi, label, save_path, true_params=None):
    """ Posterior of (Omega_m, Omega_b, h) given the estimates of a set of spectra: printout and corner plot

    Every network gives its own posterior. They all use the same spectra, so they are not multiplied but
    averaged (the same number of samples from each)

    Args:
        estimates (list): one array of network estimates of (Omega_m, Omega_b, h) per network, (n_spectra, 3)
        calibration (dict): output of calibrate_likelihood
        prior_lo (np.array): lower bounds of the flat prior, (3,)
        prior_hi (np.array): upper bounds of the flat prior, (3,)
        label (string): name of the set of spectra, for the printout and the title
        save_path (string): path of the corner plot
        true_params (np.array, optional): true (Omega_m, Omega_b, h) of a simulated box
    """
    samples, per_network = [], []
    for k, theta_hat in enumerate(estimates):
        # the likelihood depends on the estimates only through their mean and their number
        axes, posterior = posterior_on_grid(theta_hat.mean(axis=0), len(theta_hat), calibration, prior_lo, prior_hi)
        network_samples = sample_posterior(axes, posterior, n_samples=200000 // len(estimates), seed=k)
        samples.append(network_samples)
        per_network.append((network_samples.mean(axis=0), network_samples.std(axis=0)))
    samples = np.concatenate(samples)

    title = f"Posterior, {label} ({len(estimates[0])} spectra, average of {len(estimates)} networks)"
    print(f"{title}: mean +- std" + (", z = (true - mean) / std" if true_params is not None else ""))
    for j, name in enumerate(LIKELIHOOD_NAMES):
        mean, std = samples[:, j].mean(), samples[:, j].std()
        line = f"    {name:8s} {mean:.4f} +- {std:.4f}   (prior {prior_lo[j]:.4f} - {prior_hi[j]:.4f})"
        if true_params is not None:
            line += f"   true {true_params[j]:.4f}   z {(true_params[j] - mean) / std:+.2f}"
        print(line)
        print("             per network " + " | ".join(f"{m[j]:.4f} +- {s[j]:.4f}" for m, s in per_network))

    make_posterior_corner_plot(samples, save_path, prior_lo, prior_hi, true_params=true_params, title=title)


def main():
    # The model name, the folds and the degree of the calibration are taken from the standard config. Everything
    # else is read from the files that train_model.py saved for the networks, so it is what they were trained with
    with open("config_optimized.yaml") as f:
        config = yaml.safe_load(f)
    model_name = config['model']['name']
    n_folds = len(config['calibration_folds'])
    degree = config.get('calibration_degree', 1)

    sdss_corner_path = os.path.join(SCRIPT_DIR, "plots", f"{model_name}_SDSS_estimates_cornerplot.pdf")
    sdss_posterior_path = os.path.join(SCRIPT_DIR, "plots", f"{model_name}_SDSS_posterior_cornerplot.pdf")
    calibration_path = os.path.join(SCRIPT_DIR, "model_states", f"{model_name}_likelihood_calibration.npz")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # One network per fold. Loaded to the cpu, because y_mean and y_std are applied to the predictions there.
    # The weights are copied to the device when they are put into the model
    networks = []
    for fold in range(n_folds):
        state_path = os.path.join(SCRIPT_DIR, "model_states", f"{model_name}_fold{fold}_weights.pt")
        checkpoint = torch.load(state_path, map_location="cpu")
        networks.append((checkpoint, initialize_trafo_from_saved_state(checkpoint, device)))

    # the dataset the networks were trained on, needed for the SDSS spectra and the reference boxes
    dataset_dir = networks[0][0]["config"]['dataset_dir']
    assert all(checkpoint["config"]['dataset_dir'] == dataset_dir for checkpoint, _ in networks), \
        "The networks of the folds were trained on different datasets"

    # the SDSS spectra that gave the noise and the masks of this dataset, so they have the same pixels
    cache_path = get_sdss_cache_path(dataset_dir)
    sdss_specs, sdss_masks = get_sdss_spectra_for_inference(cache_path)

    assert sdss_specs.shape[1] == networks[0][0]["len_spectra"], f"SDSS spectra and the spectra the model was trained on have different lengths: {sdss_specs.shape[1]} vs {networks[0][0]['len_spectra']}"

    training_boxes = read_box_parameters(os.path.join(dataset_dir, "training_boxes"))

    # Flat prior over the range of all simulated boxes. Outside of it the calibration would be an extrapolation
    box_params = np.array([box_params for _, box_params in training_boxes.values()])[:, LIKELIHOOD_COLUMNS]
    prior_lo, prior_hi = box_params.min(axis=0), box_params.max(axis=0)

    # The likelihood p(theta_hat | theta) is calibrated on the boxes that were held out of the training
    calibration = calibrate_likelihood(networks, dataset_dir, training_boxes, device, prior_lo, prior_hi, degree)
    np.savez(calibration_path, **calibration)

    # The per-spectrum estimates (printouts and estimates corner plots) are those of the network of fold 0. The
    # posteriors use all networks
    y_pred_sdss = [predict_parameters(network, sdss_specs, sdss_masks, device) for network in networks]

    make_corner_plot(y_pred_sdss[0], sdss_corner_path, save_plot=True)  # no true values for real data, so no lines

    report_posterior([y_pred[:, LIKELIHOOD_COLUMNS] for y_pred in y_pred_sdss], calibration, prior_lo, prior_hi,
                     "SDSS", sdss_posterior_path)

    # predictions and true parameters of every reference box, for the comparison between the boxes below
    ref_predictions = {}

    # every reference box is evaluated on its own, with its own printout and corner plot
    for box_path, hash_name in read_hash_mapping(os.path.join(dataset_dir, "reference_boxes")):
        box_name = os.path.basename(box_path)
        ref_corner_path = os.path.join(SCRIPT_DIR, "plots", f"{model_name}_refbox_{box_name}_estimates_cornerplot.pdf")

        ref_box_specs, ref_box_masks, ref_box_y = get_spectra_reference_point(dataset_dir, hash_name)
        ref_box_specs = torch.Tensor(ref_box_specs)
        ref_box_masks = torch.from_numpy(ref_box_masks).to(torch.bool) # need to retain the datatype, so cant use torch.Tensor

        assert sdss_specs.shape[1] == ref_box_specs.shape[1], f"SDSS and reference box spectra have different lengths: {sdss_specs.shape[1]} vs {ref_box_specs.shape[1]}"

        y_pred_refs = [predict_parameters(network, ref_box_specs, ref_box_masks, device) for network in networks]
        y_pred_ref = y_pred_refs[0]

        print(f"Reference box {box_name} ({len(y_pred_ref)} spectra, network of fold 0): median [16th, 84th percentile] vs true value")
        for name, pred, true in zip(["Omega_m", "Omega_b", "Omega_L", "h"], y_pred_ref.T, ref_box_y[0]):
            lo, med, hi = np.percentile(pred, [16, 50, 84])
            print(f"    {name:8s} {med:.4f} [{lo:.4f}, {hi:.4f}]   true {true:.4f}")

        make_corner_plot(y_pred_ref, ref_corner_path, true_params=ref_box_y[0], save_plot=True)

        ref_posterior_path = os.path.join(SCRIPT_DIR, "plots", f"{model_name}_refbox_{box_name}_posterior_cornerplot.pdf")
        report_posterior([y_pred[:, LIKELIHOOD_COLUMNS] for y_pred in y_pred_refs], calibration, prior_lo, prior_hi,
                         f"reference box {box_name}", ref_posterior_path, true_params=ref_box_y[0][LIKELIHOOD_COLUMNS])

        ref_predictions[box_name] = (y_pred_ref, ref_box_y[0])

    # The reference boxes have the same cosmology and differ only in their initial conditions, so the model
    # should predict the same for all of them. A difference of the medians that is not small compared to the
    # scatter between spectra means that the model uses more than the cosmology
    first_name = list(ref_predictions)[0]
    y_pred_first, y_true_first = ref_predictions[first_name]

    for box_name in list(ref_predictions)[1:]:
        y_pred_box, y_true_box = ref_predictions[box_name]

        # only boxes with the same cosmology can be compared this way (e.g. a held-out training box is skipped)
        if not np.allclose(y_true_box, y_true_first):
            print(f"{box_name} has a different cosmology than {first_name}, not compared")
            continue

        print(f"Difference of the medians, {box_name} - {first_name}, and scatter between spectra "
              f"(half of the 16th to 84th percentile range of {first_name})")
        for name, pred_first, pred_box in zip(["Omega_m", "Omega_b", "Omega_L", "h"], y_pred_first.T, y_pred_box.T):
            difference = np.median(pred_box) - np.median(pred_first)
            lo, hi = np.percentile(pred_first, [16, 84])
            scatter = (hi - lo) / 2
            print(f"    {name:8s} {difference:+.4f}   scatter {scatter:.4f}   ratio {difference/scatter:+.2f}")


if __name__ == "__main__":
    main()